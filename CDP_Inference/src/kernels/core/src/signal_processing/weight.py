"""CDP stage 10-7: Weight signal processing.
Install at src/signal_processing/weight.py, not src/preprocessing/weight.py.
Robot clock is authoritative; no torque-to-mass calibration or event detection.
"""
from __future__ import annotations

import argparse
import csv
import json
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
from src.kernels.core.src.signal_processing.temperature import atomic_bytes, csv_bytes, write_csv, write_json, sha256, numeric, close_num
from src.kernels.core.src.signal_processing.material import protect_output

VERSION = 'weight_signal_v1'
SPEC = sc.DATASETS['weight']
PHASES = SPEC['phases']
CHANNELS = SPEC['measured_columns']
EFFORTS = ('gripper_effort',)
PROV_FIELDS = ('output_index','phase','segment_id','signal_time_s','source_left_index',
               'source_right_index','source_left_time_s','source_right_time_s','generated',
               *('interpolated_'+c for c in CHANNELS))
SUMMARY_FIELDS = ('trial_id','dataset','status','input_samples','output_samples',
    'regrip_samples','lift_samples','hold_samples','large_gaps_before','spike_candidates_before',
    'regrip_observed_hz','lift_observed_hz','hold_observed_hz','generated','interpolated',
    'grid_changed','rebuild_derived',*tuple(c+'_baseline' for c in EFFORTS),
    'source_sha256','output_sha256','signal_csv','report_json','message')


def validate_source_clock(source):
    """Same clock contract as weight preprocessing; PC milliseconds may repeat."""
    t=cm.validate_timestamps(source.timestamps_s)
    pc=np.array([numeric(r,'time_ms') for r in source.rows])
    cm.require(np.all(t>=0) and np.all(np.isfinite(pc)) and np.all(pc>=0),'Invalid source clock')
    cm.require(np.all(np.diff(pc)>=0),'Backward time_ms')


def baseline_values(phases, measured):
    cm.require(set(measured)==set(CHANNELS),'Unexpected weight signals')
    cm.require(np.any(phases=='regrip_hold'),'Missing regrip_hold reference')
    cm.require(all(np.all(np.isfinite(x)) for x in measured.values()),
               'Weight output contains nonfinite samples; no valid CSV exported')
    return {c:statistics.mean(float(v) for v in measured[c][phases=='regrip_hold']) for c in EFFORTS}


def rebuild_weight(source,result):
    cm.require(source.dataset==result.dataset=='weight','Wrong dataset')
    cm.require(not result.extra,'Unexpected additional weight signals')
    t=cm.validate_timestamps(result.timestamps_s); p=result.phases
    starts={phase:float(t[a]) for phase,a,b in cm.phase_segments(p,PHASES)}
    base=baseline_values(p,result.measured); rows=[]
    for i,(ti,phase) in enumerate(zip(t,p)):
        l,r=int(result.source_left_index[i]),int(result.source_right_index[i])
        cm.require(0<=l<=r<len(source.rows),'Invalid source provenance')
        cm.require(source.phases[l]==phase==source.phases[r],'Cross-phase provenance')
        if result.generated[i]:
            cm.require(l<r and source.timestamps_s[l]<=ti+1e-9 and ti<=source.timestamps_s[r]+1e-9,'Generated time outside source bracket')
            row=dict.fromkeys(source.headers,'')
            row.update(trial_id=source.trial_id,phase=str(phase),robot_time_s=repr(float(ti)))
        else:
            cm.require(l==r and abs(float(ti)-float(source.timestamps_s[l]))<=1e-9,'Observed time not aligned to source')
            row=dict(source.rows[l])
        if result.requires_rebuild_derived:
            if result.grid_changed:
                row['time_in_phase_s']=round(float(ti)-starts[phase],6)
                row['lift_time_s']='' if phase=='regrip_hold' else round(float(ti)-starts['lift'],6)
            for c in CHANNELS:
                val=float(result.measured[c][i])
                if result.generated[i] or val!=source.measured[c][l]: row[c]=repr(val)
                if c in EFFORTS and (result.grid_changed or c in result.changed_columns):
                    row[c+'_baseline']=round(base[c],6)
                    row[c+'_delta']=round(val-base[c],6)
        rows.append(row)
    validate_output(source,result,rows)
    return rows,base


def validate_output(source,result,rows):
    cm.require(len(rows)==len(result.timestamps_s)>0,'Output row count mismatch')
    cm.require(all(set(r)==set(source.headers) for r in rows),'Output schema changed')
    p=np.array([r['phase'] for r in rows],dtype=object)
    cm.require(np.array_equal(p,result.phases),'Output phase mismatch')
    t=cm.validate_timestamps([numeric(r,'robot_time_s') for r in rows])
    cm.require(np.allclose(t,result.timestamps_s,rtol=0,atol=1e-9),'Output clock precision loss')
    measured={c:np.array([numeric(r,c) for r in rows]) for c in CHANNELS}
    cm.require(all(np.array_equal(x,result.measured[c]) for c,x in measured.items()),'Signal serialization mismatch')
    base=baseline_values(p,measured); lift=float(t[np.flatnonzero(p=='lift')[0]])
    for phase,a,b in cm.phase_segments(p,PHASES):
        cm.require(abs(t[a]-source.timestamps_s[np.flatnonzero(source.phases==phase)[0]])<=1e-9,'Phase start changed')
        for i in range(a,b):
            row=rows[i]; l=int(result.source_left_index[i])
            cm.require(row['trial_id']==source.trial_id,'Output trial mismatch')
            cm.require(close_num(numeric(row,'time_in_phase_s'),float(t[i]-t[a])),'Invalid time_in_phase_s')
            if phase=='regrip_hold': cm.require(row['lift_time_s']=='','Regrip lift_time_s must be blank')
            else: cm.require(close_num(numeric(row,'lift_time_s'),float(t[i]-lift)),'Invalid lift_time_s')
            for c in EFFORTS:
                cm.require(close_num(numeric(row,c+'_baseline'),base[c]),f'Invalid {c}_baseline')
                cm.require(close_num(numeric(row,c+'_delta'),float(measured[c][i])-base[c]),f'Invalid {c}_delta')
            if result.generated[i]: cm.require(row['time_ms']=='','Synthetic row has invented PC time')
            else: cm.require(row['time_ms']==source.rows[l]['time_ms'],'Observed PC time changed')
    if not result.requires_rebuild_derived: cm.require(rows==source.rows,'Pass-through changed existing rows')


def stats(t,x,gap_factor,segments=None):
    """Descriptive statistics only. Adjacent differences exclude gaps/segments."""
    x=np.asarray(x,dtype=float); t=np.asarray(t,dtype=float)
    finite=np.isfinite(x); good=x[finite]
    ret=dict(finite_samples=int(finite.sum()),mean=None,std=None,min=None,max=None,
             abs_peak=None,rms=None,range=None,max_abs_rate=None,rate_intervals=0,
             covered_duration_s=0.)
    if len(good):
        ret.update(mean=float(good.mean()),std=float(good.std()),min=float(good.min()),
                   max=float(good.max()),abs_peak=float(np.max(np.abs(good))),
                   rms=float(np.sqrt(np.mean(good**2))),range=float(np.ptp(good)))
    adj=finite[:-1]&finite[1:]; adj[cm.gap_indices(t,gap_factor)-1]=False
    if segments is not None: adj &= segments[:-1]==segments[1:]
    if adj.any():
        dt=np.diff(t)[adj]; ret.update(max_abs_rate=float(np.max(np.abs(np.diff(x)[adj]/dt))),
                                       rate_intervals=int(adj.sum()),covered_duration_s=float(dt.sum()))
    cm.require(all(not isinstance(v,float) or math.isfinite(v) for v in ret.values()),'Weight diagnostic overflow')
    return ret


def correlation(a,b):
    valid=np.isfinite(a)&np.isfinite(b); a=a[valid]; b=b[valid]
    if len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0: return None
    r=float(np.corrcoef(a,b)[0,1]); return r if math.isfinite(r) else None


def response_report(t,p,measured,gap_factor,segments=None):
    # Source with missing baseline values is NOT given an invented reference.
    base={}
    for c in EFFORTS:
        x=measured[c][p=='regrip_hold']; base[c]=statistics.mean(float(v) for v in x) if len(x) and np.all(np.isfinite(x)) else None
    phases={}
    for phase,a,b in cm.phase_segments(p,PHASES):
        s=slice(a,b); ts=t[s]; seg=None if segments is None else segments[s]
        channels={c:stats(ts,x[s],gap_factor,seg) for c,x in measured.items()}
        deltas={c:stats(ts,measured[c][s]-base[c],gap_factor,seg) if base[c] is not None else None for c in EFFORTS}
        phases[phase]=dict(sampling=cm.sampling_info(ts,gap_factor),start_s=float(ts[0]),end_s=float(ts[-1]),
            segments=None if seg is None else int(len(np.unique(seg))),channels=channels,effort_delta=deltas)
    contrasts={}
    for c in EFFORTS:
        a=phases['lift']['channels'][c]['mean']; b=phases['lift_hold']['channels'][c]['mean']; ref=base[c]
        contrasts[c]=dict(hold_minus_lift_mean=None if a is None or b is None else b-a,
                          hold_minus_regrip_mean=None if b is None or ref is None else b-ref)
    return dict(effort_baselines=base,phases=phases,effort_contrasts=contrasts)


def provenance_rows(source,result):
    for i,ti in enumerate(result.timestamps_s):
        l,r=int(result.source_left_index[i]),int(result.source_right_index[i])
        yield dict(output_index=i,phase=str(result.phases[i]),segment_id=int(result.segment_id[i]),
            signal_time_s=repr(float(ti)),source_left_index=l,source_right_index=r,
            source_left_time_s=source.rows[l]['robot_time_s'],source_right_time_s=source.rows[r]['robot_time_s'],
            generated=int(result.generated[i]),**{'interpolated_'+c:int(m[i]) for c,m in result.interpolated.items()})


def process_weight(trial_id,config=None,*,input_dir=None,run_dir=None):
    if run_dir is None:
        batch=run_weight(trial_id,config,input_dir=input_dir)
        if batch['fail']: raise cm.SignalError(batch['trials'][0]['message'])
        return batch['trials'][0]
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    trial_id=cm.safe_trial_id(trial_id); srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); root=Path(run_dir).resolve()
    protect_output(root,srcroot)
    path=srcroot/SPEC['folder']/f'{trial_id}{SPEC["suffix"]}'
    original=path.read_bytes(); source=cm.load_dataset(trial_id,'weight',srcroot)
    cm.require(source.path.read_bytes()==original,'Source changed during load'); validate_source_clock(source)
    result=cm.process_dataset(source,cfg); rows,base=rebuild_weight(source,result)
    payload=csv_bytes(source.headers,rows) if result.requires_rebuild_derived else original
    gf=cfg['diagnostics']['gap_factor']
    before=response_report(source.timestamps_s,source.phases,source.measured,gf)
    after=response_report(result.timestamps_s,result.phases,result.measured,gf,result.segment_id)
    sampling={p:before['phases'][p]['sampling'] for p in PHASES}
    warnings=list(result.warnings); spikes=sum(int(d['spike_candidates']) for d in result.diagnostics)
    if spikes: warnings.append(f'{spikes} source spike candidates; review only')
    if any(d['nonfinite_samples'] for d in result.diagnostics): warnings.append('Source nonfinite samples; inspect interpolation history')
    if result.requires_rebuild_derived: warnings.append('Robot signal/grid transformed; review effort, motion and reference changes')
    dest=root/'weight'/f'{trial_id}{SPEC["suffix"]}'; rep=root/'_reports'/'weight'/trial_id; report=rep/'processing.json'
    cm.require(not dest.exists() and not rep.exists(),'Trial output already exists; use new run')
    rec=dict(trial_id=trial_id,dataset='weight',status='WARN' if warnings else 'PASS',input_samples=len(source.rows),output_samples=len(rows),
             regrip_samples=int(np.sum(result.phases=='regrip_hold')),lift_samples=int(np.sum(result.phases=='lift')),hold_samples=int(np.sum(result.phases=='lift_hold')),
             large_gaps_before=sum(s['large_gaps'] for s in sampling.values()),spike_candidates_before=spikes,
             regrip_observed_hz=sampling['regrip_hold']['observed_hz'],lift_observed_hz=sampling['lift']['observed_hz'],hold_observed_hz=sampling['lift_hold']['observed_hz'],
             generated=int(result.generated.sum()),interpolated=sum(int(m.sum()) for m in result.interpolated.values()),
             grid_changed=bool(result.grid_changed),rebuild_derived=bool(result.requires_rebuild_derived),**{c+'_baseline':v for c,v in base.items()},
             source_sha256=sha256(original),output_sha256=sha256(payload),signal_csv=str(dest),report_json=str(report),message='; '.join(warnings))
    details=dict(version=VERSION,common_version=cm.VERSION,profile=cfg['profile'],config_sha256=result.config_sha256,source=str(source.path),summary=rec,
                 sampling=sampling,response_before=before,response_after=after,history=result.history,source_diagnostics=result.diagnostics,
                 warnings=warnings,local_validation='PASS',baseline_byte_identical=payload==original,
                 reference_note='Each effort reference is the sample mean of regrip_hold, not an unloaded tare. Units are unconfirmed. No conversion to mass.',
                 response_note='Phase-wide descriptive statistics only. No detected lift onset, stable-hold selection, torque calibration or final feature selection. Rates exclude diagnostic gaps and segment boundaries; correlations are descriptive, not independent evidence.',
                 provenance_note='Zero-based source rows. Source times are robot_time_s in seconds; time brackets do not identify all filter contributors. Generated PC times and other unknown metadata are blank.')
    try:
        cm.require(source.path.read_bytes()==original,'Source changed before export')
        rep.mkdir(parents=True,exist_ok=False); atomic_bytes(dest,payload); write_csv(rep/'provenance.csv',PROV_FIELDS,provenance_rows(source,result))
        cm.require(sha256(dest.read_bytes())==rec['output_sha256'],'Output hash mismatch'); cm.require(source.path.read_bytes()==original,'Source changed during export'); write_json(report,details)
    except Exception:
        dest.unlink(missing_ok=True); shutil.rmtree(rep,ignore_errors=True); raise
    return rec


def run_weight(trial_filter=None,config=None,*,input_dir=None,output_dir=None):
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); output=Path(sc.OUTPUT_DIR if output_dir is None else output_dir).resolve(); protect_output(output,srcroot)
    ids=cm.discover_trials(('weight',),srcroot) if trial_filter in (None,'all') else [cm.safe_trial_id(trial_filter)]
    root=output/cfg['profile']/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]); root.mkdir(parents=True,exist_ok=False)
    write_json(root/'run_config.json',dict(version=VERSION,common_version=cm.VERSION,config=cfg,config_sha256=sc.config_hash(cfg),input_dir=str(srcroot),trial_ids=ids,scope='weight_only'))
    print(f'\n=== CDP Weight Signal Processing | {cfg["profile"]} ===\nConfig SHA256: {sc.config_hash(cfg)}')
    records=[]
    for trial in ids:
        try:
            r=process_weight(trial,cfg,input_dir=srcroot,run_dir=root)
            rates='/'.join('n/a' if r[k] is None else f'{r[k]:.2f}' for k in ('regrip_observed_hz','lift_observed_hz','hold_observed_hz'))
            print(f'[{r["status"]}] {trial}: {r["input_samples"]} -> {r["output_samples"]} samples | regrip {r["regrip_samples"]} | lift {r["lift_samples"]} | hold {r["hold_samples"]} | gaps {r["large_gaps_before"]} | spikes {r["spike_candidates_before"]} | rates {rates} Hz | generated {r["generated"]} | rebuild {r["rebuild_derived"]}')
        except Exception as exc:
            r=dict(trial_id=trial,dataset='weight',status='FAIL',message=f'{type(exc).__name__}: {exc}'); print(f'[FAIL] {trial}: {r["message"]}')
        records.append(r)
    counts={s:sum(r['status']==s for r in records) for s in ('PASS','WARN','FAIL')}
    summary=dict(status='FAIL' if counts['FAIL'] or not ids else 'WARN' if counts['WARN'] else 'PASS',trials=len(ids),datasets=len(records),counts=counts,config_sha256=sc.config_hash(cfg),run_dir=str(root),successful_outputs=len(records)-counts['FAIL'])
    if not ids: summary['message']='No weight trials discovered'; print('[FAIL] No weight trials discovered')
    write_csv(root/'weight_summary.csv',SUMMARY_FIELDS,records); write_json(root/'run_summary.json',summary)
    print(f'\nTrials: {len(ids)} | PASS: {counts["PASS"]} | WARN: {counts["WARN"]} | FAIL: {counts["FAIL"]}\nSignals and reports: {root}')
    return dict(summary=summary,trials=records,datasets=records,root=root,fail=counts['FAIL'] if ids else 1)


def self_test():
    from src.kernels.core.src.preprocessing import weight as pre
    checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append(name)
    def read(path):
        with Path(path).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    def report(r): return json.loads(Path(r['report_json']).read_text(encoding='utf-8'))
    t=np.array([0.,1.,2.,10.,11.,12.]); x=np.array([0.,2.,4.,500.,502.,504.])
    d=stats(t,x,3.)
    check('rate excludes long gap',d['max_abs_rate']==2. and d['covered_duration_s']==4.)
    d=stats(np.arange(4.),np.array([0.,2.,100.,102.]),3.,np.array([0,0,1,1]))
    check('rate excludes segment boundaries',d['max_abs_rate']==2. and d['rate_intervals']==2)
    check('constant channel correlation undefined',correlation(np.ones(3),np.arange(3.)) is None)
    check('signed effort correlation',close_num(correlation(np.arange(4.),-np.arange(4.)),-1.))
    with tempfile.TemporaryDirectory(prefix='cdp_weight_test_') as td:
        tmp=Path(td); raw=tmp/'raw'/'weight'; raw.mkdir(parents=True); inp=tmp/'processed'; out=tmp/'signals'; trial='FUTURE_042'
        rawfile=raw/f'{trial}_weight_robot.csv'; rows=[]
        for i in range(550):
            t=i/50.; phase='regrip_hold' if i<100 else 'lift' if i<400 else 'lift_hold'
            v=0. if i<100 or i>=400 else .1
            a=0. if i<100 else (i-100)/300. if i<400 else 1.
            wiggle=.04*math.sin(2*math.pi*10*t)
            rows.append(dict(trial_id=trial,time_ms=85000+20*(i//2)*2,robot_time_s=round(t,6),phase=phase,
                gripper_position=.2+.3*a,gripper_velocity=v,gripper_effort=2.+a+wiggle,extra_note='observed'))
        write_csv(rawfile,tuple(rows[0]),rows); rawbytes=rawfile.read_bytes(); old=pre.RAW_DIR,pre.PROCESSED_DIR
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'weight'; pre.preprocess_weight(trial)
        finally: pre.RAW_DIR,pre.PROCESSED_DIR=old
        path=inp/'weight'/rawfile.name; original=path.read_bytes(); source=read(path); fields=tuple(source[0])
        def run(cfg=None,t=trial): return run_weight(t,cfg,input_dir=inp,output_dir=out)
        def rec(b): return b['trials'][0]
        def profile(name,op,params): return sc.resolve_config({'profile':name,'datasets':{'weight':{op:params}}})
        b=run(); r=rec(b); d=report(r); prov=read(Path(r['report_json']).parent/'provenance.csv')
        check('baseline export valid',b['fail']==0 and r['output_samples']==550)
        check('baseline byte identity and repeated PC clock accepted',Path(r['signal_csv']).read_bytes()==original)
        check('phase counts',(r['regrip_samples'],r['lift_samples'],r['hold_samples'])==(100,300,150))
        check('observed rates from robot time',all(close_num(r[k],50.) for k in ('regrip_observed_hz','lift_observed_hz','hold_observed_hz')))
        check('signed regrip effort references',all(close_num(r[c+'_baseline'],v) for c,v in zip(EFFORTS,(2.,))))
        check('hold versus regrip contrast',close_num(d['response_after']['effort_contrasts']['gripper_effort']['hold_minus_regrip_mean'],1.))
        check('lift time starts at lift and continues into hold',source[99]['lift_time_s']=='' and float(source[100]['lift_time_s'])==0 and float(source[400]['lift_time_s'])==6.)
        check('baseline channel statistics unchanged',all(d['response_before']['phases'][p]['channels']==d['response_after']['phases'][p]['channels'] for p in PHASES))
        check('baseline provenance uses robot seconds',all(int(a['source_left_index'])==i==int(a['source_right_index']) and a['generated']=='0' and a['source_left_time_s']==source[i]['robot_time_s'] for i,a in enumerate(prov)))
        filt=profile('effort_filter_test','filtering',dict(enabled=True,method='moving_average',phases=['regrip_hold'],columns=['gripper_effort'],window_samples=5,max_relative_jitter=.05))
        f=rec(run(filt)); rr=read(f['signal_csv'])
        check('filter applies to selected effort',f['rebuild_derived'] and any(float(a['gripper_effort'])!=float(b['gripper_effort']) for a,b in zip(rr[:100],source[:100])))
        check('unselected lift effort unchanged',all(a['gripper_effort']==b['gripper_effort'] for a,b in zip(rr[100:],source[100:])))
        check('unselected channels and metadata exact',all(a[k]==b[k] for a,b in zip(rr,source) for k in fields if k not in ('gripper_effort','gripper_effort_baseline','gripper_effort_delta')))
        base=statistics.mean(float(a['gripper_effort']) for a in rr[:100])
        check('changed effort reference recomputed across phases',all(close_num(float(a['gripper_effort_baseline']),base) and close_num(float(a['gripper_effort_delta']),float(a['gripper_effort'])-base) for a in rr))
        grid=profile('hold_grid_test','resampling',dict(enabled=True,method='linear',phases=['lift_hold'],target_hz=100.,max_gap_s=.05))
        g=rec(run(grid)); rr=read(g['signal_csv']); pp=read(Path(g['report_json']).parent/'provenance.csv')
        check('hold only upsampling',g['output_samples']==699 and g['hold_samples']==299 and g['generated']==149 and g['grid_changed'])
        check('generated PC and auxiliary metadata blank',all(a['time_ms']=='' and a['extra_note']=='' for a,b in zip(rr,pp) if b['generated']=='1'))
        check('no endpoint extrapolation',float(rr[-1]['robot_time_s'])==float(source[-1]['robot_time_s']))
        check('unselected raw signals unchanged',all(a[c]==b[c] for a,b in zip(rr[:400],source[:400]) for c in CHANNELS))
        check('hold relative time rebuilt',close_num(float(rr[-1]['lift_time_s']),float(rr[-1]['robot_time_s'])-float(source[100]['robot_time_s'])))
        check('all effort deltas valid after grid change',all(close_num(float(a[c+'_delta']),float(a[c])-g[c+'_baseline']) for a in rr for c in EFFORTS))
        # Downsampling is explicitly anti-aliased by common.py.
        down=profile('lift_down_test','resampling',dict(enabled=True,method='linear',phases=['lift'],target_hz=25.,max_gap_s=.05))
        g=rec(run(down)); h=report(g)['history']
        check('downsampling uses anti-alias',g['lift_samples']==150 and any(a.get('anti_alias') for a in h))
        bad=read(path); del bad[200:206]; write_csv(path,fields,bad)
        g=rec(run()); check('gap counted once across three channels',g['large_gaps_before']==1 and g['output_samples']==544)
        atomic_bytes(path,original)
        bad=read(path); bad[200]['gripper_effort']=''; write_csv(path,fields,bad)
        check('unfilled nonfinite output rejected',run()['fail']==1)
        interp=profile('effort_interp_test','interpolation',dict(enabled=True,method='linear',phases=['lift'],columns=['gripper_effort'],max_gap_s=.05))
        g=rec(run(interp)); check('explicit interpolation no new rows',g['interpolated']==1 and g['generated']==0 and g['rebuild_derived'] and g['output_samples']==550)
        atomic_bytes(path,original)
        bad=read(path); bad[1]['gripper_effort_delta']='999'; write_csv(path,fields,bad)
        check('stale derived rejected in baseline pass-through',run()['fail']==1)
        atomic_bytes(path,original)
        bad=read(path); bad[400]['lift_time_s']='0'; write_csv(path,fields,bad)
        check('invalid lift time rejected',run()['fail']==1)
        atomic_bytes(path,original)
        bad=read(path); bad[1]['robot_time_s']=bad[0]['robot_time_s']; write_csv(path,fields,bad)
        check('duplicate robot clock rejected',run()['fail']==1)
        atomic_bytes(path,original)
        bad=read(path); bad[1]['time_ms']='0'; write_csv(path,fields,bad)
        check('backward PC clock rejected',run()['fail']==1)
        atomic_bytes(path,original)
        bad=[a for a in read(path) if a['phase']!='lift_hold']; write_csv(path,fields,bad)
        check('missing phase rejected',run()['fail']==1)
        atomic_bytes(path,original)
        check('missing trial rejected',run(t='NOT_FOUND')['fail']==1)
        check('repeat creates new run',run()['root']!=b['root'])
        new=[dict(a,trial_id='NEW_900') for a in source]; write_csv(path.parent/'NEW_900_weight_robot.csv',fields,new)
        batch=run(t='all'); check('all discovery multiple trials',batch['fail']==0 and {a['trial_id'] for a in batch['trials']}=={trial,'NEW_900'})
        # Verify a genuinely different acquisition rate and trial length, not a fixed 550-row contract.
        alternate='RATE_40'; alt=[]
        for phase,count in zip(PHASES,(80,240,120)):
            candidates=[a for a in rows if a['phase']==phase]
            for j in range(count):
                i=len(alt); alt.append(dict(candidates[j],trial_id=alternate,robot_time_s=i/40.,time_ms=85000+25*i))
        write_csv(raw/f'{alternate}_weight_robot.csv',tuple(alt[0]),alt)
        old=pre.RAW_DIR,pre.PROCESSED_DIR
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'weight'; pre.preprocess_weight(alternate)
        finally: pre.RAW_DIR,pre.PROCESSED_DIR=old
        alt_result=rec(run(t=alternate))
        check('different native rate and sample counts',alt_result['output_samples']==440 and (alt_result['regrip_samples'],alt_result['lift_samples'],alt_result['hold_samples'])==(80,240,120) and all(close_num(alt_result[k],40.) for k in ('regrip_observed_hz','lift_observed_hz','hold_observed_hz')))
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
        result=run_weight('all' if args.all else args.trial,sc.load_config(args.config)); return int(bool(result['fail']))
    except (ValueError,OSError,csv.Error) as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}'); return 1

if __name__=='__main__':
    raise SystemExit(main())
