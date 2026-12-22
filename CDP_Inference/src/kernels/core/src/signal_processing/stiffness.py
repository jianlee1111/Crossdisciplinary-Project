"""CDP Stage 10-6: paired FSR/gripper stiffness signal processing.
Install in src/signal_processing/stiffness.py, not src/preprocessing.
Only FSR transforms are allowed; original pairing and time grid are immutable.
Diagnostics are descriptive, not calibrated stiffness or contact detection.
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
from src.kernels.core.src.signal_processing.temperature import atomic_bytes, csv_bytes, write_csv, write_json, sha256, numeric, close_num
from src.kernels.core.src.signal_processing.material import protect_output, provenance_rows

VERSION = 'stiffness_signal_v1'
SPEC = sc.DATASETS['stiffness']
ROBOT = ('gripper_position', 'gripper_velocity', 'gripper_effort')
PROV_FIELDS = ('output_index','phase','segment_id','signal_time_s','source_left_index',
               'source_right_index','source_left_time_us','source_right_time_us','generated',
               *('interpolated_'+c for c in SPEC['measured_columns']))
SUMMARY_FIELDS = ('trial_id','dataset','status','input_samples','output_samples','large_gaps_before',
                  'spike_candidates_before','generated','interpolated','grid_changed','rebuild_derived',
                  'max_abs_match_gap_ms','over_limit_matches','reused_robot_matches','backward_robot_matches',
                  'match_gap_mismatches','fsr_baseline','position_baseline','effort_baseline',
                  'source_sha256','output_sha256','signal_csv','report_json','message')


def matching_report(source):
    """Audit stored pairing, not physical synchronization. Repeated matches allowed."""
    rows=source.rows
    try:
        us=[int(r['arduino_time_us']) for r in rows]
        pc=np.array([float(r['time_ms']) for r in rows]); rt=np.array([float(r['robot_time_ms']) for r in rows]); gap=np.array([float(r['time_gap_ms']) for r in rows])
    except (ValueError,TypeError,OverflowError) as exc:
        raise cm.SignalError('Invalid source clock or missing robot match') from exc
    cm.require(min(us)>=0 and np.all(np.isfinite(pc)) and np.all(pc>=0) and np.all(np.isfinite(rt)) and np.all(np.isfinite(gap)), 'Nonfinite or invalid source clock')
    cm.require(all(b>a for a,b in zip(us,us[1:])), 'Arduino clock duplicate/backward')
    cm.require(np.all(np.diff(pc)>=0), 'PC clock backward')
    absolute=np.abs(gap); limit=SPEC['matching_gap_ms']; differences=np.diff(rt)
    # Importer rounds the signed difference to 3 decimals.
    mismatch=int(np.sum(np.abs((rt-pc)-gap)>0.00051))
    return dict(max_abs_match_gap_ms=float(absolute.max()),mean_abs_match_gap_ms=float(absolute.mean()),
                median_abs_match_gap_ms=float(np.median(absolute)),p95_abs_match_gap_ms=float(np.percentile(absolute,95)),
                mean_signed_match_gap_ms=float(gap.mean()),over_limit_matches=int(np.sum(absolute>limit)),
                reused_robot_matches=int(np.sum(differences==0)),backward_robot_matches=int(np.sum(differences<0)),
                unique_robot_timestamps=int(len(np.unique(rt))),match_gap_mismatches=mismatch,limit_ms=limit)


def rebuild_stiffness(source,result):
    cm.require(source.dataset==result.dataset=='stiffness','Wrong dataset')
    n=len(source.rows); idx=np.arange(n)
    cm.require(not result.grid_changed and not result.extra and not np.any(result.generated) and
               np.array_equal(result.timestamps_s,source.timestamps_s) and np.array_equal(result.phases,source.phases) and
               np.array_equal(result.source_left_index,idx) and np.array_equal(result.source_right_index,idx), 'Stiffness pairing/grid must remain unchanged')
    cm.require(set(result.changed_columns)<={'fsr'},'Only FSR may change')
    for c in ROBOT:
        cm.require(np.array_equal(source.measured[c],result.measured[c]) and not np.any(result.interpolated[c]),f'Robot channel changed: {c}')
    cm.require(all(np.all(np.isfinite(x)) for x in result.measured.values()),'Stiffness output contains nonfinite samples; no valid CSV exported')
    fsr=result.measured['fsr']; pos=result.measured['gripper_position']; eff=result.measured['gripper_effort']
    base=dict(fsr_baseline=float(fsr[0]),position_baseline=float(pos[0]),effort_baseline=float(eff[0]))
    rows=[]; t0=int(source.rows[0]['arduino_time_us'])
    for i,src in enumerate(source.rows):
        row=dict(src)
        expected=dict(squeeze_time_s=(int(src['arduino_time_us'])-t0)/1e6,
            fsr_baseline=base['fsr_baseline'],fsr_delta=float(fsr[i])-base['fsr_baseline'],
            gripper_position_baseline=base['position_baseline'],gripper_position_delta=base['position_baseline']-float(pos[i]),
            gripper_effort_baseline=base['effort_baseline'],gripper_effort_delta=float(eff[i])-base['effort_baseline'])
        for c,v in expected.items():
            digits=9 if c.startswith('gripper_position') else 6
            # Only the two FSR-derived columns depend on the modified signal.
            if result.requires_rebuild_derived and c in ('fsr_baseline','fsr_delta'):
                row[c]=round(v,digits)
            cm.require(close_num(numeric(row,c),v,1.1*10**(-digits)),f'Invalid {c} at row {i}')
        if float(fsr[i])!=source.measured['fsr'][i]: row['fsr']=repr(float(fsr[i]))
        cm.require(all(row[c]==src[c] for c in source.headers if c not in ('fsr','fsr_baseline','fsr_delta')), 'Protected source field changed')
        rows.append(row)
    return rows,base


def response_report(t,fsr,pos,eff,gap_factor,segments=None):
    """Uncalibrated whole-phase previews. No contact threshold or stiffness selection."""
    t=np.asarray(t); fsr=np.asarray(fsr); pos=np.asarray(pos); eff=np.asarray(eff)
    valid=np.isfinite(fsr)&np.isfinite(pos)&np.isfinite(eff)
    report=dict(samples=len(t),finite_paired_samples=int(valid.sum()),fsr_first=None,fsr_last=None,
                fsr_delta_end=None,fsr_min=None,fsr_max=None,fsr_std=None,fsr_delta_auc=None,
                integrated_duration_s=0.,position_delta_end=None,position_range=None,effort_delta_end=None,
                whole_phase_fsr_position_slope=None,fsr_position_correlation=None,whole_phase_effort_position_slope=None,
                max_abs_fsr_rate=None,review_reasons=[])
    if not np.all(valid): report['review_reasons'].append('nonfinite_pairs')
    if not valid.any(): return report
    f=fsr[valid]; p=pos[valid]; e=eff[valid]
    report.update(fsr_min=float(f.min()),fsr_max=float(f.max()),fsr_std=float(f.std()),position_range=float(np.ptp(p)))
    if valid[0]: report['fsr_first']=float(fsr[0])
    if valid[-1]: report['fsr_last']=float(fsr[-1])
    if valid[0] and valid[-1]: report.update(fsr_delta_end=float(fsr[-1]-fsr[0]),position_delta_end=float(pos[0]-pos[-1]),effort_delta_end=float(eff[-1]-eff[0]))
    # Closing positive, as in preprocessing. Regression is descriptive, not a contact-only estimate.
    x=-p; xc=x-x.mean(); denom=float(np.dot(xc,xc))
    if len(x)>=2 and denom>0:
        report['whole_phase_fsr_position_slope']=float(np.dot(xc,f-f.mean())/denom)
        report['whole_phase_effort_position_slope']=float(np.dot(xc,e-e.mean())/denom)
        if np.ptp(f)>0: report['fsr_position_correlation']=float(np.corrcoef(x,f)[0,1])
    else: report['review_reasons'].append('insufficient_displacement_variation')
    adjacent=valid[:-1]&valid[1:]; gaps=cm.gap_indices(t,gap_factor)
    adjacent[gaps-1]=False
    if len(gaps): report['review_reasons'].append('large_gaps')
    if segments is not None: adjacent &= segments[:-1]==segments[1:]
    if adjacent.any():
        dt=np.diff(t)[adjacent]; report['integrated_duration_s']=float(dt.sum())
        report['max_abs_fsr_rate']=float(np.max(np.abs(np.diff(fsr)[adjacent]/dt)))
        if valid[0]: report['fsr_delta_auc']=float(np.sum(((fsr[:-1][adjacent]-fsr[0])+(fsr[1:][adjacent]-fsr[0]))*.5*dt))
    else: report['review_reasons'].append('no_valid_intervals')
    cm.require(all(not isinstance(v,float) or math.isfinite(v) for v in report.values()),'Diagnostic overflow')
    return report


def process_stiffness(trial_id,config=None,*,input_dir=None,run_dir=None):
    if run_dir is None:
        batch=run_stiffness(trial_id,config,input_dir=input_dir)
        if batch['fail']: raise cm.SignalError(batch['trials'][0]['message'])
        return batch['trials'][0]
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    trial_id=cm.safe_trial_id(trial_id); srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); root=Path(run_dir).resolve()
    protect_output(root,srcroot)
    path=srcroot/SPEC['folder']/f'{trial_id}{SPEC["suffix"]}'
    original=path.read_bytes(); source=cm.load_dataset(trial_id,'stiffness',srcroot)
    cm.require(source.path.read_bytes()==original,'Source changed during load')
    matching=matching_report(source); result=cm.process_dataset(source,cfg); rows,base=rebuild_stiffness(source,result)
    payload=csv_bytes(source.headers,rows) if result.requires_rebuild_derived else original
    gf=cfg['diagnostics']['gap_factor']; sampling=cm.sampling_info(source.timestamps_s,gf)
    before=response_report(source.timestamps_s,source.measured['fsr'],source.measured['gripper_position'],source.measured['gripper_effort'],gf)
    after=response_report(result.timestamps_s,result.measured['fsr'],result.measured['gripper_position'],result.measured['gripper_effort'],gf,result.segment_id)
    warnings=list(result.warnings); spikes=sum(int(d['spike_candidates']) for d in result.diagnostics)
    if spikes: warnings.append(f'{spikes} source spike candidates; review only')
    if any(d['nonfinite_samples'] for d in result.diagnostics): warnings.append('Source nonfinite samples; inspect interpolation history')
    for k in ('over_limit_matches','reused_robot_matches','backward_robot_matches','match_gap_mismatches'):
        if matching[k]: warnings.append(f'{k}: {matching[k]}')
    for reason in after['review_reasons']:
        if reason!='large_gaps': warnings.append(f'response preview: {reason}')
    if result.requires_rebuild_derived: warnings.append('FSR transformed; first-sample reference and FSR-position relation require review')
    dest=root/'stiffness'/f'{trial_id}{SPEC["suffix"]}'; rep=root/'_reports'/'stiffness'/trial_id; report=rep/'processing.json'
    cm.require(not dest.exists() and not rep.exists(),'Trial output already exists; use new run')
    rec=dict(trial_id=trial_id,dataset='stiffness',status='WARN' if warnings else 'PASS',input_samples=len(source.rows),output_samples=len(rows),
             large_gaps_before=sampling['large_gaps'],spike_candidates_before=spikes,generated=int(result.generated.sum()),interpolated=int(result.interpolated['fsr'].sum()),
             grid_changed=bool(result.grid_changed),rebuild_derived=bool(result.requires_rebuild_derived),**base,
             **{k:matching[k] for k in ('max_abs_match_gap_ms','over_limit_matches','reused_robot_matches','backward_robot_matches','match_gap_mismatches')},
             source_sha256=sha256(original),output_sha256=sha256(payload),signal_csv=str(dest),report_json=str(report),message='; '.join(warnings))
    details=dict(version=VERSION,common_version=cm.VERSION,profile=cfg['profile'],config_sha256=result.config_sha256,source=str(source.path),summary=rec,
                 sampling=sampling,matching_quality=matching,response_before=before,response_after=after,history=result.history,source_diagnostics=result.diagnostics,
                 warnings=warnings,local_validation='PASS',baseline_byte_identical=payload==original,
                 matching_note='Signed stored gap = robot_time_ms - time_ms, rounded to 3 decimals. Repeated matches and excessive gaps are reported, not repaired. No physical synchronization certification.',
                 reference_note='First squeeze sample defines all references; position delta = initial position - current position. Only FSR and its two derived columns may change.',
                 response_note='Whole-phase descriptive slope and correlation including pre-contact; not calibrated stiffness or contact-only slope. Repeated robot matches may weight estimates. No automatic contact threshold. AUC and rates exclude gaps and nonfinite adjacent pairs.',
                 provenance_note='Zero-based source rows, one-to-one timestamps; time references do not identify all filtering contributors.')
    try:
        cm.require(source.path.read_bytes()==original,'Source changed before export')
        rep.mkdir(parents=True,exist_ok=False); atomic_bytes(dest,payload); write_csv(rep/'provenance.csv',PROV_FIELDS,provenance_rows(source,result))
        cm.require(sha256(dest.read_bytes())==rec['output_sha256'],'Output hash mismatch'); cm.require(source.path.read_bytes()==original,'Source changed during export'); write_json(report,details)
    except Exception:
        dest.unlink(missing_ok=True); shutil.rmtree(rep,ignore_errors=True); raise
    return rec


def run_stiffness(trial_filter=None,config=None,*,input_dir=None,output_dir=None):
    cfg=sc.resolve_config() if config is None else config; sc.validate_config(cfg)
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve(); output=Path(sc.OUTPUT_DIR if output_dir is None else output_dir).resolve(); protect_output(output,srcroot)
    ids=cm.discover_trials(('stiffness',),srcroot) if trial_filter in (None,'all') else [cm.safe_trial_id(trial_filter)]
    root=output/cfg['profile']/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]); root.mkdir(parents=True,exist_ok=False)
    write_json(root/'run_config.json',dict(version=VERSION,common_version=cm.VERSION,config=cfg,config_sha256=sc.config_hash(cfg),input_dir=str(srcroot),trial_ids=ids,scope='stiffness_only'))
    print(f'\n=== CDP Stiffness Signal Processing | {cfg["profile"]} ===\nConfig SHA256: {sc.config_hash(cfg)}')
    records=[]
    for trial in ids:
        try:
            r=process_stiffness(trial,cfg,input_dir=srcroot,run_dir=root)
            print(f'[{r["status"]}] {trial}: {r["input_samples"]} -> {r["output_samples"]} samples | gaps {r["large_gaps_before"]} | spikes {r["spike_candidates_before"]} | max match {r["max_abs_match_gap_ms"]:.3f} ms | reused {r["reused_robot_matches"]} | generated {r["generated"]} | rebuild {r["rebuild_derived"]}')
        except Exception as exc:
            r=dict(trial_id=trial,dataset='stiffness',status='FAIL',message=f'{type(exc).__name__}: {exc}'); print(f'[FAIL] {trial}: {r["message"]}')
        records.append(r)
    counts={s:sum(r['status']==s for r in records) for s in ('PASS','WARN','FAIL')}
    summary=dict(status='FAIL' if counts['FAIL'] or not ids else 'WARN' if counts['WARN'] else 'PASS',trials=len(ids),datasets=len(records),counts=counts,config_sha256=sc.config_hash(cfg),run_dir=str(root),successful_outputs=len(records)-counts['FAIL'])
    if not ids: summary['message']='No stiffness trials discovered'; print('[FAIL] No stiffness trials discovered')
    write_csv(root/'stiffness_summary.csv',SUMMARY_FIELDS,records); write_json(root/'run_summary.json',summary)
    print(f'\nTrials: {len(ids)} | PASS: {counts["PASS"]} | WARN: {counts["WARN"]} | FAIL: {counts["FAIL"]}\nSignals and reports: {root}')
    return dict(summary=summary,trials=records,datasets=records,root=root,fail=counts['FAIL'] if ids else 1)


def self_test():
    from src.kernels.core.src.preprocessing import stiffness as pre
    checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append(name)
    def read(path):
        with Path(path).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    def report(r): return json.loads(Path(r['report_json']).read_text(encoding='utf-8'))
    t=np.array([0.,1.,2.,10.,11.,12.]); f=2*t; p=-t; e=t
    d=response_report(t,f,p,e,3.)
    check('analytic closing slope',close_num(d['whole_phase_fsr_position_slope'],2.))
    check('gap excluded from AUC and derivative',close_num(d['fsr_delta_auc'],48.) and d['integrated_duration_s']==4. and d['max_abs_fsr_rate']==2.)
    d=response_report(t,f,np.zeros(6),e,3.)
    check('constant position no slope',d['whole_phase_fsr_position_slope'] is None)
    with tempfile.TemporaryDirectory(prefix='cdp_stiffness_test_') as td:
        tmp=Path(td); raw=tmp/'raw'/'stiffness'; raw.mkdir(parents=True); inp=tmp/'processed'; out=tmp/'signals'; trial='FUTURE_042'
        rawfile=raw/f'{trial}_stiffness_combined.csv'; rows=[]
        for i in range(400):
            t=i/50.; pc=10000+20*i; rt=10003+40*(i//2); j=i//2
            rows.append(dict(trial_id=trial,time_ms=pc,arduino_time_us=10000000+i*20000,phase='squeeze',fsr=20+4*t+math.cos(2*math.pi*7*t),robot_time_ms=rt,time_gap_ms=rt-pc,gripper_position=.08-.0001*j,gripper_velocity=-.005,gripper_effort=.2+.01*j,extra_note='observed'))
        write_csv(rawfile,tuple(rows[0]),rows); rawbytes=rawfile.read_bytes(); old=pre.RAW_DIR,pre.PROCESSED_DIR
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'stiffness'; pre.preprocess_stiffness(trial)
        finally: pre.RAW_DIR,pre.PROCESSED_DIR=old
        path=inp/'stiffness'/rawfile.name; original=path.read_bytes(); source=read(path); fields=tuple(source[0])
        def run(cfg=None,t=trial): return run_stiffness(t,cfg,input_dir=inp,output_dir=out)
        def rec(b): return b['trials'][0]
        b=run(); r=rec(b); d=report(r); prov=read(Path(r['report_json']).parent/'provenance.csv')
        check('baseline exports',b['fail']==0 and r['output_samples']==400)
        check('baseline byte identity',Path(r['signal_csv']).read_bytes()==original)
        check('first-sample references',r['fsr_baseline']==21. and r['position_baseline']==.08 and r['effort_baseline']==.2)
        check('closing positive',float(source[-1]['gripper_position_delta'])>0)
        check('matching gap sign and reused count',r['match_gap_mismatches']==0 and r['reused_robot_matches']==200 and r['max_abs_match_gap_ms']==17.)
        check('one-to-one provenance',all(int(p['source_left_index'])==i==int(p['source_right_index']) and p['generated']=='0' for i,p in enumerate(prov)))
        check('baseline response identical',d['response_before']==d['response_after'])
        cfg=sc.resolve_config({'profile':'fsr_filter_test','datasets':{'stiffness':{'filtering':{'enabled':True,'method':'moving_average','phases':['squeeze'],'columns':['fsr'],'window_samples':5,'max_relative_jitter':.05}}}})
        b2=run(cfg); r2=rec(b2); rr=read(r2['signal_csv'])
        check('FSR filter applied',b2['fail']==0 and r2['rebuild_derived'] and any(float(a['fsr'])!=float(b['fsr']) for a,b in zip(rr,source)))
        check('pairing and all protected columns exact',all(a[k]==b[k] for a,b in zip(rr,source) for k in fields if k not in ('fsr','fsr_baseline','fsr_delta')))
        check('FSR references rebuilt',all(close_num(float(a['fsr_delta']),float(a['fsr'])-float(rr[0]['fsr'])) and close_num(float(a['fsr_baseline']),float(rr[0]['fsr'])) for a in rr))
        check('no grid change after filter',r2['generated']==0 and not r2['grid_changed'] and r2['output_samples']==400)
        # Reject resampling and independent robot transformations in configuration.
        for name,over in [('resampling forbidden',{'resampling':{'enabled':True,'method':'linear','phases':['squeeze'],'target_hz':100.,'max_gap_s':.05}}),('robot filtering forbidden',{'filtering':{'enabled':True,'method':'moving_average','phases':['squeeze'],'columns':['gripper_effort'],'window_samples':3,'max_relative_jitter':.05}})]:
            rejected=False
            try: sc.resolve_config({'profile':'invalid_test','datasets':{'stiffness':over}})
            except ValueError: rejected=True
            check(name,rejected)
        # Existing gaps are preserved; matching audit does not drop rows.
        bad=read(path); del bad[200:206]; write_csv(path,fields,bad)
        g=rec(run()); check('large gap counted once',g['large_gaps_before']==1 and g['output_samples']==394)
        atomic_bytes(path,original)
        bad=read(path); bad[10]['time_gap_ms']='90'; write_csv(path,fields,bad)
        g=rec(run()); check('inconsistent and excessive matching flagged',g['status']=='WARN' and g['match_gap_mismatches']==1 and g['over_limit_matches']==1)
        atomic_bytes(path,original)
        bad=read(path); bad[100]['fsr']=''; write_csv(path,fields,bad)
        check('unfilled FSR rejected',run()['fail']==1)
        cfg=sc.resolve_config({'profile':'fsr_interp_test','datasets':{'stiffness':{'interpolation':{'enabled':True,'method':'linear','phases':['squeeze'],'columns':['fsr'],'max_gap_s':.05}}}})
        ip=rec(run(cfg)); check('explicit FSR interpolation',ip['interpolated']==1 and ip['generated']==0 and ip['rebuild_derived'])
        atomic_bytes(path,original)
        bad=read(path); bad[100]['gripper_effort']=''; write_csv(path,fields,bad)
        check('missing robot sample rejected even with FSR interpolation',run(cfg)['fail']==1)
        atomic_bytes(path,original)
        bad=read(path); bad[1]['gripper_position_delta']='999'; write_csv(path,fields,bad)
        check('stale robot derived rejected even with FSR filter',run(sc.resolve_config({'profile':'fsr_filter_test','datasets':{'stiffness':{'filtering':{'enabled':True,'method':'moving_average','phases':['squeeze'],'columns':['fsr'],'window_samples':5,'max_relative_jitter':.05}}}}))['fail']==1)
        atomic_bytes(path,original)
        check('missing trial rejected',run(t='NOT_FOUND')['fail']==1)
        check('repeat creates new run',run()['root']!=b['root'])
        new=[dict(a,trial_id='NEW_900') for a in source]; write_csv(path.parent/'NEW_900_stiffness_combined.csv',fields,new)
        batch=run(t='all'); check('all discovery multiple trials',batch['fail']==0 and {a['trial_id'] for a in batch['trials']}=={trial,'NEW_900'})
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
        result=run_stiffness('all' if args.all else args.trial,sc.load_config(args.config)); return int(bool(result['fail']))
    except (ValueError,OSError,csv.Error) as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}'); return 1

if __name__=='__main__':
    raise SystemExit(main())
