"""CDP Stage 10-5: Content (Piezo) signal processing.
Install at src/signal_processing/content.py, NOT src/preprocessing/content.py.

python -m src.signal_processing.content --self-test
python -m src.signal_processing.content --all
python -m src.signal_processing.content --trial T001 --config profile.json

No automatic spike deletion, normalization or feature selection. The default
profile is byte-identical pass-through. Piezo AC is optional and additive.
Energy and decay summaries are descriptive diagnostics, not final ML features.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from src.kernels.core.configs import signal_config as sc
from src.kernels.core.src.signal_processing import common as cm
from src.kernels.core.src.signal_processing.temperature import (
    atomic_bytes, csv_bytes, write_csv, write_json, sha256, numeric, close_num,
)
from src.kernels.core.src.signal_processing.material import protect_output, provenance_rows

VERSION = 'content_signal_v1'
SPEC = sc.DATASETS['content']
PHASES = SPEC['phases']
ROUND_DIGITS = 6
PROV_FIELDS = ('output_index','phase','segment_id','signal_time_s','source_left_index',
               'source_right_index','source_left_time_us','source_right_time_us','generated',
               'interpolated_piezo')
SUMMARY_FIELDS = ('trial_id','dataset','status','input_samples','output_samples',
                  'shake_samples','stop_samples','large_gaps_before','spike_candidates_before',
                  'generated','interpolated','grid_changed','rebuild_derived','fft_ready_phases',
                  'piezo_ac_exported','source_sha256','output_sha256','signal_csv','report_json','message')


def validate_source_clock(source):
    """Content preprocessing permits repeated millisecond timestamps."""
    try:
        pc = [int(r['time_ms']) for r in source.rows]
        us = [int(r['arduino_time_us']) for r in source.rows]
    except (ValueError, TypeError) as exc:
        raise cm.SignalError('Source clocks must be integer time_ms and arduino_time_us') from exc
    cm.require(bool(pc) and min(pc)>=0 and min(us)>=0,'Negative/empty source clocks')
    cm.require(all(b>=a for a,b in zip(pc,pc[1:])),'Source time_ms backward')
    cm.require(all(b>a for a,b in zip(us,us[1:])),'Source Arduino clock duplicate/backward')
    cm.require('piezo_ac' not in source.headers,'Processed input already has piezo_ac; use original processed data')


def output_headers(source,result):
    return source.headers + (('piezo_ac',) if 'piezo_ac' in result.extra else ())


def rebuild_content(source,result,cfg):
    cm.require(source.dataset==result.dataset=='content','Wrong dataset')
    t=cm.validate_timestamps(result.timestamps_s)
    p=result.phases; x=result.measured['piezo']
    cm.require(set(result.measured)=={'piezo'} and np.all(np.isfinite(x)),
               'Content output contains nonfinite samples; no valid CSV exported')
    dc=cfg['datasets']['content']['dc_removal']
    cm.require(set(result.extra)==({'piezo_ac'} if dc['enabled'] else set()),'Unexpected extra channels')
    starts={phase:float(t[a]) for phase,a,b in cm.phase_segments(p,PHASES)}
    rows=[]
    for i,(ti,phase) in enumerate(zip(t,p)):
        l,r=int(result.source_left_index[i]),int(result.source_right_index[i])
        cm.require(0<=l<=r<len(source.rows),'Invalid source provenance')
        cm.require(source.phases[l]==phase==source.phases[r],'Cross-phase provenance')
        if result.generated[i]:
            cm.require(l<r,'Generated row without two source brackets')
            row=dict.fromkeys(source.headers,'')
            row.update(trial_id=source.trial_id,phase=str(phase),arduino_time_us=format(float(ti)*1e6,'.17g'))
        else:
            cm.require(l==r and abs(float(ti)-float(source.timestamps_s[l]))<=1e-9,
                       'Non-generated row not aligned to source')
            row=dict(source.rows[l])
        if result.requires_rebuild_derived:
            if result.generated[i] or float(x[i])!=source.measured['piezo'][l]:
                row['piezo']=repr(float(x[i]))
            elapsed=float(ti)-starts[str(phase)]
            row.update(time_in_phase_s=round(elapsed,ROUND_DIGITS),
                       shake_time_s=round(float(ti)-starts['shake'],ROUND_DIGITS),
                       stop_time_s=round(elapsed,ROUND_DIGITS) if phase=='shake_stop' else '')
        if dc['enabled']:
            val=float(result.extra['piezo_ac'][i])
            row['piezo_ac']=repr(val) if phase in dc['phases'] else ''
        rows.append(row)
    validate_output(source,result,rows,cfg)
    return rows


def validate_output(source,result,rows,cfg):
    cm.require(len(rows)==len(result.timestamps_s)>0,'Output row count mismatch')
    fields=output_headers(source,result)
    cm.require(all(set(r)==set(fields) for r in rows),'Output schema changed unexpectedly')
    p=np.asarray([r['phase'] for r in rows],dtype=object)
    cm.require(np.array_equal(p,result.phases),'Output phase mismatch')
    t=cm.validate_timestamps([numeric(r,'arduino_time_us')/1e6 for r in rows])
    cm.require(np.allclose(t,result.timestamps_s,rtol=0,atol=1e-9),'Output clock precision loss')
    x=np.asarray([numeric(r,'piezo') for r in rows])
    cm.require(np.all(np.isfinite(x)) and np.array_equal(x,result.measured['piezo']),
               'Piezo serialization mismatch')
    dc=cfg['datasets']['content']['dc_removal']
    for phase,a,b in cm.phase_segments(p,PHASES):
        original_start=source.timestamps_s[np.flatnonzero(source.phases==phase)[0]]
        cm.require(abs(t[a]-original_start)<=1e-9,'Phase start changed')
        if dc['enabled']:
            if phase in dc['phases']:
                ac=np.asarray([numeric(r,'piezo_ac') for r in rows[a:b]])
                cm.require(np.all(np.isfinite(ac)) and np.array_equal(ac,result.extra['piezo_ac'][a:b]),
                           'Invalid AC serialization')
                cm.require(np.allclose(ac,x[a:b]-np.mean(x[a:b]),rtol=1e-12,atol=1e-9),
                           'Invalid phase mean removal')
            else:
                cm.require(all(r['piezo_ac']=='' for r in rows[a:b]),'Unselected phase AC must be blank')
        for i in range(a,b):
            row=rows[i]; l=int(result.source_left_index[i]); r=int(result.source_right_index[i])
            cm.require(row['trial_id']==source.trial_id,'Output trial mismatch')
            elapsed=float(t[i]-t[a])
            cm.require(close_num(numeric(row,'time_in_phase_s'),elapsed),'Invalid time_in_phase_s')
            cm.require(close_num(numeric(row,'shake_time_s'),float(t[i]-t[0])),'Invalid shake_time_s')
            if phase=='shake_stop': cm.require(close_num(numeric(row,'stop_time_s'),elapsed),'Invalid stop_time_s')
            else: cm.require(row['stop_time_s']=='','Shake stop_time_s must be blank')
            if result.generated[i]:
                cm.require(row['time_ms']=='','Synthetic row has invented PC timestamp')
                cm.require(source.timestamps_s[l]<=t[i]+1e-9 and t[i]<=source.timestamps_s[r]+1e-9,
                           'Synthetic time outside source bracket')
            else: cm.require(row['time_ms']==source.rows[l]['time_ms'],'Observed PC timestamp changed')
    if not result.requires_rebuild_derived:
        cm.require([{c:r[c] for c in source.headers} for r in rows]==source.rows,
                   'Pass-through changed existing fields')


def ratio(numerator,denominator):
    if numerator is None or denominator is None or denominator==0: return None
    v=float(numerator)/float(denominator)
    return v if math.isfinite(v) else None


def signal_stats(t,x,gap_factor,segments=None):
    """Descriptive sample stats and observed trapezoid integrals, no gap bridges.

    Energy is in signal-unit squared seconds, NOT mechanical energy. AC mean
    is the arithmetic sample mean of the finite values in this phase. Missing
    intervals and segment boundaries are excluded from both integrals. Stats
    may summarize different coverage before/after resampling; see reports.
    """
    t=np.asarray(t,dtype=float); x=np.asarray(x,dtype=float)
    cm.require(len(t)==len(x) and len(t)>0,'Invalid diagnostic arrays')
    good=np.isfinite(x); v=x[good]; dt=np.diff(t)
    ret=dict(finite_samples=int(good.sum()),missing_samples=int((~good).sum()),
             mean=None,std=None,rms=None,abs_peak=None,min=None,max=None,peak_to_peak=None,
             ac_rms=None,ac_abs_peak=None,energy_integral=None,ac_energy_integral=None,
             integrated_duration_s=0.,integrated_intervals=0,coverage_fraction=None)
    if not len(v): return ret
    mean=float(np.mean(v)); ac=v-mean
    ret.update(mean=mean,std=float(np.std(v)),rms=float(np.sqrt(np.mean(v*v))),
               abs_peak=float(np.max(np.abs(v))),min=float(np.min(v)),max=float(np.max(v)),
               peak_to_peak=float(np.ptp(v)),ac_rms=float(np.sqrt(np.mean(ac*ac))),
               ac_abs_peak=float(np.max(np.abs(ac))))
    valid=good[:-1]&good[1:]
    gaps=cm.gap_indices(t,gap_factor)
    valid[gaps-1]=False
    if segments is not None:
        segments=np.asarray(segments); cm.require(len(segments)==len(t),'Invalid segment length')
        valid &= segments[:-1]==segments[1:]
    if np.any(valid):
        a=x[:-1][valid]; b=x[1:][valid]; widths=dt[valid]
        duration=float(widths.sum())
        ret.update(integrated_duration_s=duration,integrated_intervals=int(valid.sum()),
                   energy_integral=float(np.sum((a*a+b*b)*.5*widths)),
                   ac_energy_integral=float(np.sum(((a-mean)**2+(b-mean)**2)*.5*widths)),
                   coverage_fraction=ratio(duration,float(t[-1]-t[0])))
    # Finite inputs could still overflow during a diagnostic calculation.
    cm.require(all(v is None or math.isfinite(v) for v in ret.values()),'Diagnostic overflow')
    return ret


def decay_preview(t,x,gap_factor,segments=None):
    """Early/late quarter-window AC RMS proxy; not a fitted decay constant.

    Uses a single phase-wide finite sample mean, not separate means for the
    quarters. At least 2 finite samples per window are required. Missing data
    or gaps are flagged; never claim a continuous decay through missing data.
    """
    good=np.isfinite(x); duration=float(t[-1]-t[0])
    d=dict(window_fraction=.25,phase_mean=None,early_samples=0,late_samples=0,
           early_ac_rms=None,late_ac_rms=None,late_over_early=None,
           review_reasons=[])
    if not len(x) or not np.any(good) or duration<=0:
        d['review_reasons'].append('insufficient_observation'); return d
    mean=float(np.mean(x[good])); d['phase_mean']=mean
    early=good&(t<=t[0]+.25*duration); late=good&(t>=t[-1]-.25*duration)
    d['early_samples']=int(early.sum()); d['late_samples']=int(late.sum())
    if early.sum()>=2: d['early_ac_rms']=float(np.sqrt(np.mean((x[early]-mean)**2)))
    if late.sum()>=2: d['late_ac_rms']=float(np.sqrt(np.mean((x[late]-mean)**2)))
    d['late_over_early']=ratio(d['late_ac_rms'],d['early_ac_rms'])
    if d['late_over_early'] is None: d['review_reasons'].append('undefined_ratio')
    if not np.all(good): d['review_reasons'].append('nonfinite_samples')
    if len(cm.gap_indices(t,gap_factor)): d['review_reasons'].append('large_gaps')
    if segments is not None and len(np.unique(segments))>1: d['review_reasons'].append('multiple_segments')
    return d


def phase_report(source,result,cfg):
    d=cfg['diagnostics']; reports=[]; gf=d['gap_factor']
    for phase in PHASES:
        a=source.phases==phase; b=result.phases==phase
        t0=source.timestamps_s[a]; t1=result.timestamps_s[b]
        x0=source.measured['piezo'][a]; x1=result.measured['piezo'][b]; seg=result.segment_id[b]
        before=cm.sampling_info(t0,gf); after=cm.sampling_info(t1,gf)
        before.update(start_s=float(t0[0]),end_s=float(t0[-1]),piezo=signal_stats(t0,x0,gf))
        after.update(start_s=float(t1[0]),end_s=float(t1[-1]),piezo=signal_stats(t1,x1,gf,seg))
        dc=cfg['datasets']['content']['dc_removal']
        if dc['enabled'] and phase in dc['phases']:
            after['piezo_ac']=signal_stats(t1,result.extra['piezo_ac'][b],gf,seg)
        reasons=[]; segments=len(np.unique(seg))
        if after['samples']<d['fft_min_samples']: reasons.append('insufficient_samples')
        if after['large_gaps']: reasons.append('large_gaps')
        if segments>1: reasons.append('multiple_segments')
        jitter=after['max_relative_jitter']
        if jitter is None or jitter>d['fft_max_relative_jitter']+1e-12: reasons.append('sampling_jitter')
        bs=before['piezo']; ats=after['piezo']
        coverage_changed=(not close_num(before['start_s'],after['start_s'],1e-9)
                          or not close_num(before['end_s'],after['end_s'],1e-9)
                          or not close_num(bs['integrated_duration_s'],ats['integrated_duration_s'],1e-9)
                          or bool(bs['missing_samples']))
        comparisons={k+'_after_over_before':ratio(ats[k],bs[k]) for k in
                     ('rms','abs_peak','ac_rms','ac_abs_peak','energy_integral','ac_energy_integral')}
        rec=dict(phase=phase,before=before,after=after,segments=segments,
                 generated=int(result.generated[b].sum()),interpolated={'piezo':int(result.interpolated['piezo'][b].sum())},
                 fft_grid_ready=not reasons,fft_review_reasons=reasons,
                 estimated_nyquist_hz=after['observed_hz']/2 if after['observed_hz'] else None,
                 comparison=comparisons,coverage_changed=coverage_changed)
        if phase=='shake_stop':
            rec['decay_preview_before']=decay_preview(t0,x0,gf)
            rec['decay_preview_after']=decay_preview(t1,x1,gf,seg)
        reports.append(rec)
    return reports


def process_content(trial_id,config=None,*,input_dir=None,run_dir=None):
    """Process one trial; supports a caller-owned run for future signal_main."""
    if run_dir is None:
        batch=run_content(trial_id,config,input_dir=input_dir)
        if batch['fail']: raise cm.SignalError(batch['trials'][0]['message'])
        return batch['trials'][0]
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    trial_id=cm.safe_trial_id(trial_id)
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); root=Path(run_dir).resolve()
    protect_output(root,srcroot)
    expected=srcroot/SPEC['folder']/f'{trial_id}{SPEC["suffix"]}'
    original=expected.read_bytes(); source=cm.load_dataset(trial_id,'content',srcroot)
    cm.require(source.path.read_bytes()==original,'Source changed during load'); validate_source_clock(source)
    result=cm.process_dataset(source,cfg); rows=rebuild_content(source,result,cfg)
    payload=csv_bytes(output_headers(source,result),rows) if result.requires_rebuild_derived or result.extra else original
    reports=phase_report(source,result,cfg)
    gaps=sum(p['before']['large_gaps'] for p in reports)
    spikes=sum(int(d['spike_candidates']) for d in result.diagnostics)
    warnings=list(result.warnings)
    if spikes: warnings.append(f'{spikes} source spike candidates; review only')
    if any(d['nonfinite_samples'] for d in result.diagnostics): warnings.append('Source had nonfinite samples; inspect interpolation history')
    for p in reports:
        if not p['fft_grid_ready']: warnings.append(f'{p["phase"]}: FFT grid review: '+','.join(p['fft_review_reasons']))
        if p['coverage_changed']: warnings.append(f'{p["phase"]}: observed/integrated coverage changed; energy ratio not like-for-like')
    dest=root/'content'/f'{trial_id}{SPEC["suffix"]}'; rep=root/'_reports'/'content'/trial_id
    report=rep/'processing.json'; prov=rep/'provenance.csv'
    cm.require(not dest.exists() and not rep.exists(),'Trial output already exists; use new run')
    rec=dict(trial_id=trial_id,dataset='content',status='WARN' if warnings else 'PASS',
             input_samples=len(source.rows),output_samples=len(rows),
             shake_samples=int(np.sum(result.phases=='shake')),stop_samples=int(np.sum(result.phases=='shake_stop')),
             large_gaps_before=gaps,spike_candidates_before=spikes,generated=int(result.generated.sum()),
             interpolated=int(result.interpolated['piezo'].sum()),grid_changed=bool(result.grid_changed),
             rebuild_derived=bool(result.requires_rebuild_derived),fft_ready_phases=sum(p['fft_grid_ready'] for p in reports),
             piezo_ac_exported=bool(result.extra),source_sha256=sha256(original),output_sha256=sha256(payload),
             signal_csv=str(dest),report_json=str(report),message='; '.join(warnings))
    stop_ratios={}
    for key in ('before','after'):
        shake=reports[0][key]['piezo']; stop=reports[1][key]['piezo']
        stop_ratios[key]={k+'_stop_over_shake':ratio(stop[k],shake[k]) for k in ('rms','ac_rms','energy_integral','ac_energy_integral')}
    details=dict(version=VERSION,common_version=cm.VERSION,profile=cfg['profile'],config_sha256=result.config_sha256,
                 source=str(source.path),summary=rec,phase_comparison=reports,stop_shake_ratios=stop_ratios,
                 history=result.history,source_diagnostics=result.diagnostics,warnings=warnings,local_validation='PASS',
                 baseline_byte_identical=payload==original,
                 clock_note='Arduino clock authoritative; time_ms may repeat in input, is blank for generated rows. shake_time_s continuous from first shake sample, stop_time_s relative to first stop sample.',
                 energy_note='Observed trapezoid of squared signal over finite adjacent pairs, excluding diagnostic gaps and segment boundaries. Units: signal-unit squared seconds, not physical energy. AC uses one arithmetic mean per phase. Different coverage/sample grids may change ratios. No acceptance threshold.',
                 decay_note='Descriptive early/late quarter-of-observed-duration AC RMS using phase-wide mean; not a decay rate, fitted time constant or settling-time estimate. Compare coverage and review reasons; no samples removed.',
                 dc_note='Optional piezo_ac is computed after other processing and only in selected phases. Original piezo column is unaffected by DC removal itself; unselected AC cells blank.',
                 provenance_note='Zero-based source data rows. Time brackets do not include all filter contributors. Generated time_ms blank.',
                 fft_note='Grid readiness only, not spectral validity or sensor bandwidth certification; no FFT performed.')
    try:
        cm.require(source.path.read_bytes()==original,'Source changed before export')
        rep.mkdir(parents=True,exist_ok=False); atomic_bytes(dest,payload); write_csv(prov,PROV_FIELDS,provenance_rows(source,result))
        cm.require(sha256(dest.read_bytes())==rec['output_sha256'],'Output hash mismatch')
        cm.require(source.path.read_bytes()==original,'Source changed during export'); write_json(report,details)
    except Exception:
        dest.unlink(missing_ok=True); shutil.rmtree(rep,ignore_errors=True); raise
    return rec


def run_content(trial_filter=None,config=None,*,input_dir=None,output_dir=None):
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); output=Path(sc.OUTPUT_DIR if output_dir is None else output_dir).resolve()
    protect_output(output,srcroot)
    ids=cm.discover_trials(('content',),srcroot) if trial_filter in (None,'all') else [cm.safe_trial_id(trial_filter)]
    root=output/cfg['profile']/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]); root.mkdir(parents=True,exist_ok=False)
    write_json(root/'run_config.json',dict(version=VERSION,common_version=cm.VERSION,config=cfg,config_sha256=sc.config_hash(cfg),input_dir=str(srcroot),trial_ids=ids,scope='content_only'))
    print(f'\n=== CDP Content Signal Processing | {cfg["profile"]} ===\nConfig SHA256: {sc.config_hash(cfg)}')
    records=[]
    for trial in ids:
        try:
            r=process_content(trial,cfg,input_dir=srcroot,run_dir=root)
            print(f'[{r["status"]}] {trial}: {r["input_samples"]} -> {r["output_samples"]} samples | shake {r["shake_samples"]} | stop {r["stop_samples"]} | gaps {r["large_gaps_before"]} | spikes {r["spike_candidates_before"]} | generated {r["generated"]} | rebuild {r["rebuild_derived"]} | FFT grid {r["fft_ready_phases"]}/2 | AC {r["piezo_ac_exported"]}')
        except Exception as exc:
            r=dict(trial_id=trial,dataset='content',status='FAIL',message=f'{type(exc).__name__}: {exc}')
            print(f'[FAIL] {trial}: {r["message"]}')
        records.append(r)
    counts={s:sum(r['status']==s for r in records) for s in ('PASS','WARN','FAIL')}
    summary=dict(status='FAIL' if counts['FAIL'] or not ids else 'WARN' if counts['WARN'] else 'PASS',trials=len(ids),datasets=len(records),counts=counts,
                 config_sha256=sc.config_hash(cfg),run_dir=str(root),successful_outputs=len(records)-counts['FAIL'])
    if not ids: summary['message']='No content trials discovered'
    write_csv(root/'content_summary.csv',SUMMARY_FIELDS,records); write_json(root/'run_summary.json',summary)
    print(f'\nTrials: {len(ids)} | PASS: {counts["PASS"]} | WARN: {counts["WARN"]} | FAIL: {counts["FAIL"]}\nSignals and reports: {root}')
    if not ids: print('[FAIL] No content trials discovered')
    return dict(summary=summary,trials=records,datasets=records,root=root,fail=counts['FAIL'] if ids else 1)


def self_test():
    """Synthetic 500 Hz data passed through existing Content preprocessing."""
    from src.kernels.core.src.preprocessing import content as pre
    checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append(name)
    def read(path):
        with Path(path).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    # Explicit analytical energy and no bridging of long gaps.
    stats=signal_stats(np.array([0.,1.,2.,10.,11.,12.]),np.full(6,2.),3.)
    check('energy excludes gap',stats['energy_integral']==16. and stats['integrated_duration_s']==4.)
    check('constant signal AC energy zero',stats['ac_energy_integral']==0. and stats['ac_rms']==0.)
    stats2=signal_stats(np.arange(5.),np.array([2.,2.,np.nan,2.,2.]),3.)
    check('energy excludes nonfinite endpoints',stats2['energy_integral']==8. and stats2['integrated_duration_s']==2.)
    stats3=signal_stats(np.arange(5.),np.full(5,2.),3.,np.array([0,0,1,1,1]))
    check('energy excludes segment boundary',stats3['energy_integral']==12.)
    with tempfile.TemporaryDirectory(prefix='cdp_content_test_') as td:
        tmp=Path(td); raw=tmp/'raw'/'content'; inp=tmp/'processed'; out=tmp/'signals'; raw.mkdir(parents=True)
        trial='FUTURE_042'; rawfile=raw/f'{trial}_content.csv'; rows=[]
        for i in range(2750):
            t=i/500.; phase='shake' if i<1750 else 'shake_stop'
            amplitude=6. if phase=='shake' else 6.*math.exp(-2*(t-3.5))
            # Repeated PC milliseconds are intentional, allowed by preprocessing.
            rows.append(dict(trial_id=trial,time_ms=10000+(i//2)*4,arduino_time_us=10000000+2000*i,
                             phase=phase,piezo=20.+amplitude*math.sin(2*math.pi*17*t)+.4*math.sin(2*math.pi*175*t),extra_note='observed'))
        write_csv(rawfile,tuple(rows[0]),rows); rawbytes=rawfile.read_bytes()
        old=pre.RAW_DIR,pre.PROCESSED_DIR
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'content'; pre.preprocess_content(trial)
        finally: pre.RAW_DIR,pre.PROCESSED_DIR=old
        path=inp/'content'/f'{trial}_content.csv'; original=path.read_bytes(); source_rows=read(path)
        def run(cfg=None,t=trial): return run_content(t,cfg,input_dir=inp,output_dir=out)
        def rec(batch): return batch['trials'][0]
        def report(r): return json.loads(Path(r['report_json']).read_text(encoding='utf-8'))
        b=run(); r=rec(b); d=report(r)
        check('baseline export valid',b['fail']==0 and r['output_samples']==2750)
        check('baseline byte identity and repeated PC clock accepted',Path(r['signal_csv']).read_bytes()==original)
        check('phase counts',r['shake_samples']==1750 and r['stop_samples']==1000)
        check('FFT grid ready',r['fft_ready_phases']==2)
        check('baseline energy and RMS unchanged',all(v==1. for p in d['phase_comparison'] for v in p['comparison'].values()))
        check('stop decay proxy decreases',d['phase_comparison'][1]['decay_preview_after']['late_over_early']<1.)
        prov=read(Path(r['report_json']).parent/'provenance.csv')
        check('baseline provenance',len(prov)==2750 and all(p['generated']=='0' and p['source_left_index']==p['source_right_index'] for p in prov))
        cfg=sc.resolve_config({'profile':'dc_test','datasets':{'content':{'dc_removal':{'enabled':True,'method':'phase_mean','phases':['shake_stop']}}}})
        dc=run(cfg); dr=rec(dc); rr=read(dr['signal_csv']); ac=np.array([float(q['piezo_ac']) for q in rr[1750:]])
        check('DC additive only',dc['fail']==0 and dr['piezo_ac_exported'] and not dr['rebuild_derived'] and all({c:q[c] for c in source_rows[i]}==source_rows[i] for i,q in enumerate(rr)))
        check('unselected phase AC blank',all(q['piezo_ac']=='' for q in rr[:1750]))
        check('selected AC zero mean',abs(ac.mean())<1e-10)
        check('AC subtraction exact',np.allclose(ac,np.array([float(q['piezo']) for q in rr[1750:]])-np.mean([float(q['piezo']) for q in rr[1750:]])))
        cfg=sc.resolve_config({'profile':'filter_test','datasets':{'content':{'filtering':{'enabled':True,'method':'moving_average','phases':['shake'],'columns':['piezo'],'window_samples':5,'max_relative_jitter':.05}}}})
        f=run(cfg); fr=rec(f); rr=read(fr['signal_csv']); fd=report(fr)
        check('filter changes only selected phase',f['fail']==0 and fr['rebuild_derived'] and any(float(q['piezo'])!=float(s['piezo']) for q,s in zip(rr[:1750],source_rows[:1750])) and all(float(q['piezo'])==float(s['piezo']) for q,s in zip(rr[1750:],source_rows[1750:])))
        check('filter energy and peak comparisons recorded',fd['phase_comparison'][0]['comparison']['ac_energy_integral_after_over_before']<1. and fd['phase_comparison'][0]['comparison']['abs_peak_after_over_before'] is not None)
        cfg=sc.resolve_config({'profile':'grid_test','datasets':{'content':{'resampling':{'enabled':True,'method':'linear','phases':['shake_stop'],'target_hz':1000.,'max_gap_s':.003}}}})
        g=run(cfg); gr=rec(g); rr=read(gr['signal_csv']); gp=read(Path(gr['report_json']).parent/'provenance.csv')
        check('stop-only upsampling',g['fail']==0 and gr['output_samples']==3749 and gr['stop_samples']==1999 and gr['generated']==999 and gr['shake_samples']==1750)
        check('continuous shake time and stop endpoint',close_num(float(rr[-1]['shake_time_s']),5.498) and close_num(float(rr[-1]['stop_time_s']),1.998))
        check('generated metadata blank',all(q['time_ms']=='' and q['extra_note']=='' for q,p in zip(rr,gp) if p['generated']=='1'))
        check('unselected shake retained',all(float(q['piezo'])==float(s['piezo']) for q,s in zip(rr[:1750],source_rows[:1750])))
        # Downsample only shake, exercising the common anti-alias engine.
        cfg=sc.resolve_config({'profile':'down_test','datasets':{'content':{'resampling':{'enabled':True,'method':'linear','phases':['shake'],'target_hz':250.,'max_gap_s':.003}}}})
        dn=run(cfg); nr=rec(dn)
        check('downsampling uses anti-alias',dn['fail']==0 and nr['shake_samples']==875 and nr['stop_samples']==1000 and any(h.get('anti_alias') is not None for h in report(nr)['history'] if h['operation']=='resampling'))
        # Source gap and unapproved gap resampling.
        bad=read(path); del bad[2100:2106]; write_csv(path,tuple(bad[0]),bad)
        gb=run(); br=rec(gb); bp=report(br)['phase_comparison'][1]
        check('large gap counted and retained',gb['fail']==0 and br['large_gaps_before']==1 and br['output_samples']==2744 and not bp['fft_grid_ready'])
        check('gap energy coverage reported',bp['before']['piezo']['coverage_fraction']<1. and 'large_gaps' in bp['decay_preview_before']['review_reasons'])
        cfg=sc.resolve_config({'profile':'split_grid_test','datasets':{'content':{'resampling':{'enabled':True,'method':'linear','phases':['shake_stop'],'target_hz':1000.,'max_gap_s':.003}}}})
        spl=run(cfg); sr=rec(spl); sp=report(sr)['phase_comparison'][1]
        check('resampling does not bridge long gap',spl['fail']==0 and sp['segments']==2 and not sp['fft_grid_ready'] and sp['after']['large_gaps']==1)
        atomic_bytes(path,original)
        # Missing value recovery is explicit, never implicit.
        bad=read(path); bad[100]['piezo']=''; write_csv(path,tuple(bad[0]),bad)
        bad_run=run()
        check('nonfinite output rejected',bad_run['fail']==1 and not (bad_run['root']/'content'/path.name).exists())
        cfg=sc.resolve_config({'profile':'interp_test','datasets':{'content':{'interpolation':{'enabled':True,'method':'linear','phases':['shake'],'columns':['piezo'],'max_gap_s':.005}}}})
        ip=run(cfg); ir=rec(ip)
        check('explicit interpolation and provenance',ip['fail']==0 and ir['interpolated']==1 and ir['output_samples']==2750 and ir['rebuild_derived'])
        atomic_bytes(path,original)
        bad=read(path); bad[-1]['stop_time_s']='100'; write_csv(path,tuple(bad[0]),bad)
        check('stale derived rejected',run()['fail']==1); atomic_bytes(path,original)
        bad=read(path)[:1750]; write_csv(path,tuple(bad[0]),bad)
        check('missing shake_stop rejected',run()['fail']==1); atomic_bytes(path,original)
        check('missing trial rejected',run(t='NOT_FOUND')['fail']==1)
        check('repeat creates new run',run()['root']!=b['root'])
        for q in source_rows: q['trial_id']='NEW_900'
        write_csv(path.parent/'NEW_900_content.csv',tuple(source_rows[0]),source_rows)
        batch=run(t='all')
        check('all discovery multiple trials',batch['fail']==0 and {r['trial_id'] for r in batch['trials']}=={trial,'NEW_900'})
        check('processed source preserved',path.read_bytes()==original)
        check('raw source preserved',rawfile.read_bytes()==rawbytes)
    print(f'\nSelf-test PASS | {len(checks)} checks')
    for name in checks: print(f'  [PASS] {name}')
    return checks


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--all',action='store_true'); group.add_argument('--trial'); group.add_argument('--self-test',action='store_true')
    parser.add_argument('--config',type=Path,help='Explicit signal profile JSON')
    args=parser.parse_args(argv)
    if args.self_test:
        if args.config is not None: parser.error('--config cannot be used with --self-test')
        self_test(); return 0
    try:
        result=run_content('all' if args.all else args.trial,sc.load_config(args.config)); return int(bool(result['fail']))
    except (ValueError,OSError,csv.Error) as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}'); return 1


if __name__=='__main__':
    raise SystemExit(main())
