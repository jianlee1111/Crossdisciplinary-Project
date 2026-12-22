"""CDP Stage 10-4: Material signal processing.
Install at src/signal_processing/material.py, NOT src/preprocessing/material.py.

python -m src.signal_processing.material --self-test
python -m src.signal_processing.material --all
python -m src.signal_processing.material --trial T001 --config profile.json

IMU and FSR retain separate clocks and grids. No sensor fusion or feature
selection. Successful outputs are committed independently; incomplete pairs
are explicitly marked and must not be used for fused features.
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import statistics
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from src.kernels.core.configs import signal_config as sc
from src.kernels.core.src.signal_processing import common as cm
# Reuse the already deployed, modality-independent CSV/JSON/clock helpers.
from src.kernels.core.src.signal_processing.temperature import (atomic_bytes, csv_bytes, write_csv,
    write_json, sha256, numeric, close_num)

VERSION = 'material_signal_v1'
DATASETS = ('material_imu', 'material_fsr')
PHASES = ('rub_settle', 'rub')
ROUND_DIGITS = 6
SUMMARY_FIELDS = ('trial_id','dataset','status','input_samples','output_samples',
    'baseline_samples','rub_samples','large_gaps_before','spike_candidates_before',
    'generated','interpolated','grid_changed','rebuild_derived','fft_ready_phases',
    'source_sha256','output_sha256','signal_csv','report_json','message')
PAIR_FIELDS = ('trial_id','status','imu_status','fsr_status','pair_available',
    'rub_settle_overlap_s','rub_overlap_s','message')


def protect_output(root, source_root):
    root=Path(root).resolve(); source_root=Path(source_root).resolve()
    for p in (source_root,source_root.parent/'raw',Path(sc.INPUT_DIR),Path(sc.INPUT_DIR).parent/'raw'):
        p=p.resolve()
        cm.require(root!=p and p not in root.parents and root not in p.parents,
                   'Signal output overlaps protected inputs')


def validate_source_clock(source):
    """Match material preprocessing: PC ms may repeat, Arduino us must increase."""
    try:
        pc = [int(r['time_ms']) for r in source.rows]
        us = [int(r['arduino_time_us']) for r in source.rows]
    except (ValueError, TypeError, OverflowError) as exc:
        raise cm.SignalError('Source clocks must be integer time_ms and arduino_time_us') from exc
    cm.require(bool(pc) and min(pc)>=0 and min(us)>=0, 'Negative/empty source clocks')
    cm.require(all(b>=a for a,b in zip(pc,pc[1:])), 'Source time_ms backward')
    cm.require(all(b>a for a,b in zip(us,us[1:])), 'Source Arduino clock duplicate/backward')


def baseline_values(phases, measured):
    cm.require(np.any(phases=='rub_settle'),'Missing rub_settle reference')
    cm.require(all(np.all(np.isfinite(x)) for x in measured.values()),
               'Material output contains nonfinite samples; no valid CSV exported')
    out={c:statistics.mean(float(v) for v in x[phases=='rub_settle']) for c,x in measured.items()}
    cm.require(all(math.isfinite(x) for x in out.values()), 'Nonfinite baseline')
    return out


def rebuild_material(source,result):
    cm.require(source.dataset in DATASETS and source.dataset==result.dataset,'Wrong material dataset')
    t=cm.validate_timestamps(result.timestamps_s); p=result.phases
    cols=sc.DATASETS[source.dataset]['measured_columns']
    cm.require(not result.extra and set(result.measured)==set(cols),'Unexpected output signals')
    base=baseline_values(p,result.measured)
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
            elapsed=float(ti)-starts[str(phase)]
            row.update(time_in_phase_s=round(elapsed,ROUND_DIGITS),
                       rub_time_s=round(elapsed,ROUND_DIGITS) if phase=='rub' else '')
            corrected={}
            for c in cols:
                val=float(result.measured[c][i]); corrected[c]=val-base[c]
                if result.generated[i] or val!=source.measured[c][l]: row[c]=repr(val)
                row[c+'_baseline']=round(base[c],ROUND_DIGITS)
                row[c+'_corrected']=round(corrected[c],ROUND_DIGITS)
            if source.dataset=='material_imu':
                row['acc_corrected_magnitude']=round(math.hypot(*(corrected[c] for c in ('ax','ay','az'))),ROUND_DIGITS)
        rows.append(row)
    validate_output(source,result,rows)
    return rows,base


def validate_output(source,result,rows):
    cm.require(len(rows)==len(result.timestamps_s)>0,'Output row count mismatch')
    cm.require(all(set(r)==set(source.headers) for r in rows),'Output schema changed')
    p=np.array([r['phase'] for r in rows],dtype=object)
    cm.require(np.array_equal(p,result.phases),'Output phase mismatch')
    t=cm.validate_timestamps([numeric(r,'arduino_time_us')/1e6 for r in rows])
    cm.require(np.allclose(t,result.timestamps_s,rtol=0,atol=1e-9),'Output clock precision loss')
    measured={c:np.array([numeric(r,c) for r in rows]) for c in result.measured}
    cm.require(all(np.array_equal(x,result.measured[c]) for c,x in measured.items()),'Signal serialization mismatch')
    base=baseline_values(p,measured)
    for phase,a,b in cm.phase_segments(p,PHASES):
        first=source.timestamps_s[np.flatnonzero(source.phases==phase)[0]]
        cm.require(abs(t[a]-first)<=1e-9,'Phase start changed')
        for i in range(a,b):
            r=rows[i]; elapsed=float(t[i]-t[a]); l=int(result.source_left_index[i]); rr=int(result.source_right_index[i])
            cm.require(r['trial_id']==source.trial_id,'Output trial mismatch')
            cm.require(close_num(numeric(r,'time_in_phase_s'),elapsed),'Invalid time_in_phase_s')
            if phase=='rub': cm.require(close_num(numeric(r,'rub_time_s'),elapsed),'Invalid rub_time_s')
            else: cm.require(r['rub_time_s']=='','Settle rub_time_s must be blank')
            for c,x in measured.items():
                cm.require(close_num(numeric(r,c+'_baseline'),base[c]),f'Invalid {c}_baseline')
                cm.require(close_num(numeric(r,c+'_corrected'),float(x[i])-base[c]),f'Invalid {c}_corrected')
            if source.dataset=='material_imu':
                mag=math.hypot(*(float(measured[c][i])-base[c] for c in ('ax','ay','az')))
                cm.require(close_num(numeric(r,'acc_corrected_magnitude'),mag),'Invalid acc_corrected_magnitude')
            if result.generated[i]:
                cm.require(r['time_ms']=='','Synthetic row has invented PC time')
                cm.require(source.timestamps_s[l]<=t[i]+1e-9 and t[i]<=source.timestamps_s[rr]+1e-9,'Synthetic time outside bracket')
            else: cm.require(r['time_ms']==source.rows[l]['time_ms'],'Observed PC time changed')
    if not result.requires_rebuild_derived: cm.require(rows==source.rows,'Pass-through changed existing rows')


def phase_report(source,result,cfg):
    d=cfg['diagnostics']; reports=[]
    for phase in PHASES:
        a=source.phases==phase; b=result.phases==phase
        def stats(t,signals):
            ret=cm.sampling_info(t,d['gap_factor']); ret.update(start_s=float(t[0]),end_s=float(t[-1]))
            ret['channels']={}
            for c,x in signals.items():
                good=x[np.isfinite(x)]
                ret['channels'][c]=dict(finite_samples=len(good),mean=float(good.mean()) if len(good) else None,
                    std=float(good.std()) if len(good) else None,min=float(good.min()) if len(good) else None,max=float(good.max()) if len(good) else None)
            return ret
        before=stats(source.timestamps_s[a],{c:x[a] for c,x in source.measured.items()})
        after=stats(result.timestamps_s[b],{c:x[b] for c,x in result.measured.items()})
        segs=len(np.unique(result.segment_id[b])); reasons=[]
        if after['samples']<d['fft_min_samples']: reasons.append('insufficient_samples')
        if after['large_gaps']: reasons.append('large_gaps')
        if segs>1: reasons.append('multiple_segments')
        jitter=after['max_relative_jitter']
        if jitter is None or jitter>d['fft_max_relative_jitter']+1e-12: reasons.append('sampling_jitter')
        reports.append(dict(phase=phase,before=before,after=after,segments=segs,
            generated=int(result.generated[b].sum()),interpolated={c:int(m[b].sum()) for c,m in result.interpolated.items()},
            fft_grid_ready=not reasons,fft_review_reasons=reasons,
            estimated_nyquist_hz=after['observed_hz']/2 if after['observed_hz'] else None))
    return reports


def provenance_rows(source,result):
    for i,ti in enumerate(result.timestamps_s):
        l,r=int(result.source_left_index[i]),int(result.source_right_index[i])
        yield dict(output_index=i,phase=str(result.phases[i]),segment_id=int(result.segment_id[i]),
            signal_time_s=repr(float(ti)),source_left_index=l,source_right_index=r,
            source_left_time_us=source.rows[l]['arduino_time_us'],source_right_time_us=source.rows[r]['arduino_time_us'],
            generated=int(result.generated[i]),**{'interpolated_'+c:int(m[i]) for c,m in result.interpolated.items()})


def process_material_sensor(trial_id,dataset,config=None,*,input_dir=None,run_dir):
    """One sensor within a fresh caller-owned run; suitable for signal_main."""
    cm.require(dataset in DATASETS,'Unknown material sensor')
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    trial_id=cm.safe_trial_id(trial_id); spec=sc.DATASETS[dataset]
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); root=Path(run_dir).resolve()
    protect_output(root,srcroot)
    original_path=srcroot/spec['folder']/f'{trial_id}{spec["suffix"]}'
    original=original_path.read_bytes(); source=cm.load_dataset(trial_id,dataset,srcroot)
    cm.require(source.path.read_bytes()==original,'Source changed during load'); validate_source_clock(source)
    result=cm.process_dataset(source,cfg); rows,base=rebuild_material(source,result)
    payload=csv_bytes(source.headers,rows) if result.requires_rebuild_derived else original
    old_base={c:statistics.mean(float(v) for v in x[source.phases=='rub_settle']) if np.all(np.isfinite(x[source.phases=='rub_settle'])) else None for c,x in source.measured.items()}
    reports=phase_report(source,result,cfg)
    gaps=sum(p['before']['large_gaps'] for p in reports)  # one count per phase, not per channel
    spikes=sum(int(d['spike_candidates']) for d in result.diagnostics)
    warnings=list(result.warnings)
    if spikes: warnings.append(f'{spikes} source spike candidates; review only')
    if any(d['nonfinite_samples'] for d in result.diagnostics): warnings.append('Source had nonfinite samples; inspect interpolation history')
    if int(np.sum(result.phases=='rub_settle'))<5: warnings.append('Fewer than five reference samples (existing preprocessing review criterion)')
    for p in reports:
        if not p['fft_grid_ready']: warnings.append(f'{p["phase"]}: FFT grid review: '+','.join(p['fft_review_reasons']))
    dest=root/'material'/f'{trial_id}{spec["suffix"]}'; rep=root/'_reports'/dataset/trial_id
    report=rep/'processing.json'; prov=rep/'provenance.csv'
    cm.require(not dest.exists() and not rep.exists(),'Trial output already exists; use new run')
    rec=dict(trial_id=trial_id,dataset=dataset,status='WARN' if warnings else 'PASS',
        input_samples=len(source.rows),output_samples=len(rows),baseline_samples=int(np.sum(result.phases=='rub_settle')),
        rub_samples=int(np.sum(result.phases=='rub')),large_gaps_before=gaps,spike_candidates_before=spikes,
        generated=int(result.generated.sum()),interpolated=sum(int(m.sum()) for m in result.interpolated.values()),
        grid_changed=bool(result.grid_changed),rebuild_derived=bool(result.requires_rebuild_derived),
        fft_ready_phases=sum(p['fft_grid_ready'] for p in reports),source_sha256=sha256(original),output_sha256=sha256(payload),
        signal_csv=str(dest),report_json=str(report),message='; '.join(warnings))
    details=dict(version=VERSION,common_version=cm.VERSION,profile=cfg['profile'],config_sha256=result.config_sha256,
        source=str(source.path),summary=rec,phase_comparison=reports,baseline_before=old_base,baseline_after=base,
        history=result.history,source_diagnostics=result.diagnostics,warnings=warnings,local_validation='PASS',
        baseline_byte_identical=payload==original,baseline_definition='Arithmetic mean of output rub_settle, separately per channel; not unloaded FSR or guaranteed gravity compensation.',
        provenance_note='Zero-based source data rows. Time brackets do not include all filter contributors. Generated time_ms blank. Interpolated count is channel-row occurrences.',
        fft_note='Grid readiness only, not spectral validity or sensor bandwidth certification; no FFT performed.')
    fields=('output_index','phase','segment_id','signal_time_s','source_left_index','source_right_index','source_left_time_us','source_right_time_us','generated')+tuple('interpolated_'+c for c in result.measured)
    try:
        cm.require(source.path.read_bytes()==original,'Source changed before export')
        rep.mkdir(parents=True,exist_ok=False); atomic_bytes(dest,payload); write_csv(prov,fields,provenance_rows(source,result))
        cm.require(sha256(dest.read_bytes())==rec['output_sha256'],'Output hash mismatch')
        cm.require(source.path.read_bytes()==original,'Source changed during export'); write_json(report,details)
    except Exception:
        dest.unlink(missing_ok=True); shutil.rmtree(rep,ignore_errors=True); raise
    return rec


def pair_report(trial,records,root):
    import json
    by={r['dataset']:r for r in records}; imu=by['material_imu']; fsr=by['material_fsr']
    available=all(r['status']!='FAIL' for r in records)
    status='FAIL' if not available else 'WARN' if any(r['status']=='WARN' for r in records) else 'PASS'
    row=dict(trial_id=trial,status=status,imu_status=imu['status'],fsr_status=fsr['status'],pair_available=available,
             rub_settle_overlap_s='',rub_overlap_s='',message='')
    details=[]
    if available:
        a,b=[json.loads(Path(r['report_json']).read_text(encoding='utf-8'))['phase_comparison'] for r in (imu,fsr)]
        for p,q in zip(a,b):
            phase=p['phase']; x,y=p['after'],q['after']
            overlap=max(0.,min(x['end_s'],y['end_s'])-max(x['start_s'],y['start_s']))
            row[phase+'_overlap_s']=overlap
            details.append(dict(phase=phase,imu_start_s=x['start_s'],fsr_start_s=y['start_s'],
                imu_end_s=x['end_s'],fsr_end_s=y['end_s'],fsr_minus_imu_start_s=y['start_s']-x['start_s'],
                fsr_minus_imu_end_s=y['end_s']-x['end_s'],span_overlap_s=overlap,
                imu_observed_hz=x['observed_hz'],fsr_observed_hz=y['observed_hz']))
            if overlap<=0:
                row['status']='WARN'; row['message']+=f'{phase}: no positive time-span overlap; '
    else: row['message']='Incomplete material pair; do not use for fused features.'
    write_json(root/'_reports'/'material_pair'/trial/'alignment.json',dict(summary=row,phases=details,
        note='Arduino timestamp span comparison only; assumes common clock epoch, not verified here. Span overlap includes possible gaps. No synchronization, pairing, interpolation or fusion performed.'))
    return row


def process_material(trial_id,config=None,*,input_dir=None,run_dir=None):
    """Both sensors; keep a valid sensor if the other fails, mark pair incomplete."""
    if run_dir is None:
        batch=run_material(trial_id,config,input_dir=input_dir)
        return dict(datasets=batch['datasets'],pair=batch['pairs'][0],fail=batch['fail'])
    trial_id=cm.safe_trial_id(trial_id); cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    root=Path(run_dir).resolve(); srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); protect_output(root,srcroot)
    cm.require(not (root/'_reports'/'material_pair'/trial_id/'alignment.json').exists(),
               'Material pair already processed; use new run')
    records=[]
    for dataset in DATASETS:
        try: rec=process_material_sensor(trial_id,dataset,cfg,input_dir=srcroot,run_dir=root)
        except Exception as exc: rec=dict(trial_id=trial_id,dataset=dataset,status='FAIL',message=f'{type(exc).__name__}: {exc}')
        records.append(rec)
    pair=pair_report(trial_id,records,root)
    return dict(datasets=records,pair=pair,fail=sum(r['status']=='FAIL' for r in records))


def run_material(trial_filter=None,config=None,*,input_dir=None,output_dir=None):
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); output=Path(sc.OUTPUT_DIR if output_dir is None else output_dir).resolve(); protect_output(output,srcroot)
    ids=cm.discover_trials(DATASETS,srcroot) if trial_filter in (None,'all') else [cm.safe_trial_id(trial_filter)]
    root=output/cfg['profile']/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]); root.mkdir(parents=True,exist_ok=False)
    write_json(root/'run_config.json',dict(version=VERSION,common_version=cm.VERSION,config=cfg,config_sha256=sc.config_hash(cfg),input_dir=str(srcroot),trial_ids=ids,scope='material_only'))
    print(f'\n=== CDP Material Signal Processing | {cfg["profile"]} ===\nConfig SHA256: {sc.config_hash(cfg)}')
    records=[]; pairs=[]
    for trial in ids:
        result=process_material(trial,cfg,input_dir=srcroot,run_dir=root); records.extend(result['datasets']); pairs.append(result['pair'])
        for r in result['datasets']:
            if r['status']=='FAIL': print(f'[FAIL] {trial}/{r["dataset"]}: {r["message"]}')
            else: print(f'[{r["status"]}] {trial}/{r["dataset"]}: {r["input_samples"]} -> {r["output_samples"]} samples | settle {r["baseline_samples"]} | rub {r["rub_samples"]} | gaps {r["large_gaps_before"]} | generated {r["generated"]} | rebuild {r["rebuild_derived"]} | FFT grid {r["fft_ready_phases"]}/2')
        print(f'  Pair: {result["pair"]["status"]} | both available: {result["pair"]["pair_available"]}')
    counts={s:sum(r['status']==s for r in records) for s in ('PASS','WARN','FAIL')}
    pair_counts={s:sum(r['status']==s for r in pairs) for s in ('PASS','WARN','FAIL')}
    summary=dict(status='FAIL' if counts['FAIL'] else 'WARN' if counts['WARN'] or pair_counts['WARN'] else 'PASS',trials=len(ids),datasets=len(records),counts=counts,pair_counts=pair_counts,config_sha256=sc.config_hash(cfg),run_dir=str(root),successful_outputs=len(records)-counts['FAIL'])
    write_csv(root/'material_summary.csv',SUMMARY_FIELDS,records); write_csv(root/'material_pair_summary.csv',PAIR_FIELDS,pairs); write_json(root/'run_summary.json',summary)
    print(f'\nTrials: {len(ids)} | Datasets: {len(records)} | PASS: {counts["PASS"]} | WARN: {counts["WARN"]} | FAIL: {counts["FAIL"]}')
    print(f'Pairs: PASS {pair_counts["PASS"]} | WARN {pair_counts["WARN"]} | FAIL {pair_counts["FAIL"]}\nSignals and reports: {root}')
    return dict(summary=summary,datasets=records,pairs=pairs,root=root,fail=counts['FAIL'])


def self_test():
    """Exercise real preprocessing and common engine on temporary synthetic data."""
    import json
    from src.kernels.core.src.preprocessing import material as pre
    checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append(name)
    def read(path):
        with Path(path).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    with tempfile.TemporaryDirectory(prefix='cdp_material_test_') as td:
        tmp=Path(td); raw=tmp/'raw'/'material'; inp=tmp/'processed'; out=tmp/'signals'; raw.mkdir(parents=True)
        trial='FUTURE_042'
        for sensor,cols,hz in [('imu',pre.IMU_COLUMNS,200),('fsr',pre.FSR_COLUMNS,50)]:
            rows=[]
            for i in range(19*hz):
                t=i/hz; phase='rub_settle' if i<hz else 'rub'
                row=dict(trial_id=trial,time_ms=10000+i*(1000//hz),arduino_time_us=10000000+i*(1000000//hz),phase=phase,extra_note='observed')
                for j,c in enumerate(cols): row[c]=float(5+j+0.2*math.sin(2*math.pi*5*t)+(.5*math.sin(2*math.pi*11*t) if phase=='rub' else 0))
                rows.append(row)
            write_csv(raw/f'{trial}_material_{sensor}.csv',tuple(rows[0]),rows)
        raw_hashes={p:sha256(p.read_bytes()) for p in raw.glob('*.csv')}
        old=pre.RAW_DIR,pre.PROCESSED_DIR
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'material'; pre.preprocess_material(trial)
        finally: pre.RAW_DIR,pre.PROCESSED_DIR=old
        paths={d:inp/'material'/f'{trial}{sc.DATASETS[d]["suffix"]}' for d in DATASETS}
        originals={d:p.read_bytes() for d,p in paths.items()}
        def run(cfg=None,t=trial): return run_material(t,cfg,input_dir=inp,output_dir=out)
        def by(res,d): return next(r for r in res['datasets'] if r['dataset']==d)
        base=run(); im=by(base,'material_imu'); fs=by(base,'material_fsr')
        check('baseline both sensors valid',base['fail']==0 and base['pairs'][0]['pair_available'])
        check('baseline byte identity',all(Path(by(base,d)['signal_csv']).read_bytes()==originals[d] for d in DATASETS))
        check('independent native counts',im['output_samples']==3800 and fs['output_samples']==950)
        check('phase counts',im['baseline_samples']==200 and im['rub_samples']==3600 and fs['baseline_samples']==50 and fs['rub_samples']==900)
        check('FFT grid ready',im['fft_ready_phases']==fs['fft_ready_phases']==2)
        check('overlap uses Arduino clock',abs(base['pairs'][0]['rub_overlap_s']-17.98)<1e-8)
        p=read(Path(im['report_json']).parent/'provenance.csv')
        check('baseline provenance',len(p)==3800 and all(r['generated']=='0' and r['source_left_index']==r['source_right_index'] for r in p))
        cfg=sc.resolve_config({'profile':'imu_filter_test','datasets':{'material_imu':{'filtering':{'enabled':True,'method':'moving_average','phases':['rub_settle','rub'],'columns':['ax'],'window_samples':5,'max_relative_jitter':.05}}}})
        f=run(cfg); fi=by(f,'material_imu'); ff=by(f,'material_fsr'); rr=read(fi['signal_csv'])
        check('filter independently applied',f['fail']==0 and fi['rebuild_derived'] and not ff['rebuild_derived'] and not fi['grid_changed'])
        check('FSR byte identical under IMU profile',Path(ff['signal_csv']).read_bytes()==originals['material_fsr'])
        check('filtered ax differs',any(float(a['ax'])!=float(b['ax']) for a,b in zip(rr,read(paths['material_imu']))))
        bb={c:statistics.mean(float(r[c]) for r in rr if r['phase']=='rub_settle') for c in pre.IMU_COLUMNS}
        check('IMU baseline and corrected axes',all(close_num(float(r[c+'_baseline']),bb[c]) and close_num(float(r[c+'_corrected']),float(r[c])-bb[c]) for r in rr for c in pre.IMU_COLUMNS))
        check('IMU magnitude rebuilt',all(close_num(float(r['acc_corrected_magnitude']),math.hypot(*(float(r[c])-bb[c] for c in ('ax','ay','az')))) for r in rr))
        cfg=sc.resolve_config({'profile':'fsr_grid_test','datasets':{'material_fsr':{'resampling':{'enabled':True,'method':'linear','phases':['rub'],'target_hz':100.,'max_gap_s':.025}}}})
        g=run(cfg); gf=by(g,'material_fsr'); gr=read(gf['signal_csv']); gp=read(Path(gf['report_json']).parent/'provenance.csv')
        check('FSR upsample only rub',g['fail']==0 and gf['output_samples']==1849 and gf['generated']==899 and gf['baseline_samples']==50)
        check('IMU not forced to FSR grid',Path(by(g,'material_imu')['signal_csv']).read_bytes()==originals['material_imu'])
        check('generated metadata blank',all(r['time_ms']=='' and r['extra_note']=='' for r,p in zip(gr,gp) if p['generated']=='1'))
        check('FSR endpoint preserved',abs(float(gr[-1]['rub_time_s'])-17.98)<1e-8)
        check('FSR corrected rebuilt',all(close_num(float(r['fsr_corrected']),float(r['fsr'])-statistics.mean(float(q['fsr']) for q in gr[:50])) for r in gr))
        # Drop contiguous IMU samples inside rub: source must stay split.
        bad=read(paths['material_imu']); del bad[1000:1006]; write_csv(paths['material_imu'],tuple(bad[0]),bad)
        gap=run(); gi=by(gap,'material_imu'); report=json.loads(Path(gi['report_json']).read_text())
        check('gap counted once not six times',gi['large_gaps_before']==1 and gi['status']=='WARN')
        check('FFT blocked for discontinuous rub',not report['phase_comparison'][1]['fft_grid_ready'] and gi['output_samples']==3794)
        atomic_bytes(paths['material_imu'],originals['material_imu'])
        # Nonfinite input rejected without an explicit repair profile.
        bad=read(paths['material_fsr']); bad[70]['fsr']=''; write_csv(paths['material_fsr'],tuple(bad[0]),bad)
        miss=run(); check('nonfinite sensor rejected',miss['fail']==1 and not miss['pairs'][0]['pair_available'])
        cfg=sc.resolve_config({'profile':'fsr_interp_test','datasets':{'material_fsr':{'interpolation':{'enabled':True,'method':'linear','phases':['rub'],'columns':['fsr'],'max_gap_s':.05}}}})
        fixed=run(cfg); fr=by(fixed,'material_fsr'); check('explicit FSR interpolation',fixed['fail']==0 and fr['interpolated']==1 and fr['generated']==0 and fr['rebuild_derived'])
        atomic_bytes(paths['material_fsr'],originals['material_fsr'])
        bad=read(paths['material_imu']); bad[0]['acc_corrected_magnitude']='999'; write_csv(paths['material_imu'],tuple(bad[0]),bad)
        stale=run(); check('stale magnitude rejected',stale['fail']==1 and by(stale,'material_fsr')['status']!='FAIL')
        atomic_bytes(paths['material_imu'],originals['material_imu'])
        paths['material_fsr'].unlink(); missing=run(); check('missing FSR explicit incomplete pair',missing['fail']==1 and not missing['pairs'][0]['pair_available'] and by(missing,'material_imu')['status']!='FAIL')
        atomic_bytes(paths['material_fsr'],originals['material_fsr'])
        check('new run per execution',run()['root']!=base['root'])
        # Additional ID confirms the batch does not depend on pilot IDs.
        for d,p in paths.items():
            rows=read(p)
            for row in rows: row['trial_id']='NEW_900'
            write_csv(p.parent/f'NEW_900{sc.DATASETS[d]["suffix"]}',tuple(rows[0]),rows)
        batch=run(t='all')
        check('all discovery multiple trials',batch['fail']==0 and batch['summary']['datasets']==4 and {p['trial_id'] for p in batch['pairs']}=={trial,'NEW_900'})
        check('source bytes preserved',all(p.read_bytes()==originals[d] for d,p in paths.items()))
        check('raw bytes preserved',all(sha256(p.read_bytes())==h for p,h in raw_hashes.items()))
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
        result=run_material('all' if args.all else args.trial,sc.load_config(args.config)); return int(bool(result['fail']))
    except (ValueError,OSError,csv.Error) as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}'); return 1


if __name__=='__main__':
    raise SystemExit(main())
