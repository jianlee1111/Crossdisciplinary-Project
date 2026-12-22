"""CDP 10-8: post-export validation of explicitly selected signal runs.
Place at src/signal_processing/validate_signals.py. No input files are edited.
Validation replays the current common engine and modality reconstruction in
memory, then checks persisted rows and provenance, and independently screens
phase-local output sampling. It is not independent scientific validation of
the algorithms or a signature/authentication system.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import math
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from src.kernels.core.configs import signal_config as sc
from src.kernels.core.src.signal_processing import common as cm, temperature as te, material as ma, content as co, stiffness as st, weight as we

VERSION = 'signal_validation_v1'
MODULES = {'temperature':te, 'material_imu':ma, 'material_fsr':ma, 'content':co, 'stiffness':st, 'weight':we}
SCOPES = {m+'_only': tuple(d for d,s in sc.DATASETS.items() if s['modality']==m) for m in sc.MODALITIES}
# Contract for the subsequent integration stage: one common manifest and the
# same per-modality summary CSVs used by the individual wrappers.
SCOPES['integrated'] = tuple(sc.DATASETS)
STATUSES = ('PASS','WARN','FAIL')
DEFAULT_REPORT_DIR = sc.INPUT_DIR.parent/'validation'/'signals'
FIELDS = ('trial_id','dataset','status','processing_status','run_dir','input_samples','output_samples',
          'generated','interpolated','large_gaps_before','large_gaps_after','spike_candidates_before',
          'fft_ready_phases','fft_total_phases','baseline_byte_identical','source_sha256','output_sha256',
          'provenance_sha256','processing_report_sha256','config_sha256','signal_csv','message')
PHASE_FIELDS = ('trial_id','dataset','phase','samples','observed_hz','max_relative_jitter','large_gaps','segments',
                'time_domain_status','fft_grid_status','fft_review_reasons')
ISSUE_FIELDS = ('run_dir','trial_id','dataset','severity','message')


def require(ok, message):
    cm.require(ok, message)


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        obj=json.load(f,object_pairs_hook=sc._unique_pairs,parse_constant=sc._invalid_constant)
    require(isinstance(obj,dict), f'Expected JSON object: {path.name}')
    return obj


def parse_csv(payload):
    with io.StringIO(payload.decode('utf-8-sig'), newline='') as f:
        reader=csv.DictReader(f); fields=tuple(reader.fieldnames or ())
        require(bool(fields) and len(set(fields))==len(fields),'Missing/duplicate CSV headers')
        rows=[]
        for i,r in enumerate(reader,2):
            require(None not in r and all(v is not None for v in r.values()),f'Malformed CSV line {i}')
            rows.append(r)
    return fields,rows


def read_csv(path):
    return parse_csv(Path(path).read_bytes())


def number(value):
    v=float(value); require(math.isfinite(v),'Nonfinite numeric value'); return v


def close(a,b,atol=1e-9,rtol=0.):
    return math.isclose(number(a),number(b),abs_tol=atol,rel_tol=rtol)


def integer(value):
    # CSV integer fields are serialized as decimal integers, not floats.
    require(type(value) in (str,int) and str(value).strip().lstrip('-').isdigit(),f'Invalid integer: {value}')
    return int(value)


# Metadata context is independent of numerical transforms. It uses the same
# schema and record/link validators as acquisition, without importing EDA/plots.
def metadata_paths(meta, ids, allowlist=None):
    meta=Path(meta).resolve(); md=meta.parent
    paths=[meta, md/'experiment_details.csv', md/'experiment_plan.csv',
           md/'experiment_plan.sha256', md/'.metadata_pending.json', md/'.acquisition_pending.json']
    paths.extend(sorted((md/'experiment_plan_versions').glob('*.csv')))
    paths.extend(md/'acquisition_runs'/f'{t}.json' for t in ids)
    if allowlist is not None: paths.append(Path(allowlist).resolve())
    return sorted(set(paths),key=str)


def metadata_snapshot(meta, ids, allowlist=None):
    return {str(p):te.sha256(p.read_bytes()) if p.is_file() else None
            for p in metadata_paths(meta,ids,allowlist)}


def ensure_metadata_idle(meta):
    md=Path(meta).parent
    require(not any((md/n).exists() for n in ('.metadata_pending.json','.acquisition_pending.json')),
            'Pending acquisition/metadata transaction; resolve before signal processing')


def fixed_metadata(meta):
    """Read-only metadata registry. Never creates a plan version or opens sensor CSVs."""
    from src.kernels.core.src.acquisition import trial_manager as tm
    meta=Path(meta).resolve(); md=meta.parent
    ensure_metadata_idle(meta)
    details_path=md/'experiment_details.csv'; plan_path=md/'experiment_plan.csv'
    details=tm.read_rows(details_path,tm.DETAILS_COLUMNS,True)
    plan=tm.normalize_plan(tm.read_rows(plan_path,tm.PLAN_COLUMNS)) if plan_path.is_file() else {}
    # Preserve old descriptive runs with partial/no metadata when no fixed-cup registry exists.
    if not plan and not details:
        if meta.is_file() and meta.stat().st_size:
            fields,rows=read_csv(meta)
            if tuple(fields)==tuple(tm.TRIAL_COLUMNS):
                require(not any(r['cup_id'] in tm.CUP_STIFFNESS_LABELS for r in rows),
                        'Fixed-cup trial exists without experiment plan/details')
        return {},{},[],{}
    trials=tm.read_rows(meta,tm.TRIAL_COLUMNS,True)
    records={r['trial_id']:r for r in trials}; pairs=[]; used=set()
    for d in details:
        t=records.get(d['trial_id']); require(t is not None,'Orphan experiment details')
        row=tm.validate_record(t,d,plan)
        require(d['planned_trial_id'] not in used,'Multiple committed trials for one planned slot')
        tm.check_links(t,d,row,pairs); pairs.append((t,d,row)); used.add(d['planned_trial_id'])
    linked={d['trial_id'] for _,d,_ in pairs}
    require(all(t['trial_id'] in linked or (t['cup_id'] not in tm.CUP_STIFFNESS_LABELS and
        t['trial_id'].casefold() not in {k.casefold() for k in plan}) for t in trials), 'Unlinked fixed-cup/plan trial')
    versions={}
    for path in sorted((md/'experiment_plan_versions').glob('*.csv')):
        digest=te.sha256(path.read_bytes()); require(path.stem==digest,'Damaged plan history')
        old=tm.normalize_plan(tm.read_rows(path,tm.PLAN_COLUMNS))
        require(te.sha256(path.read_bytes())==digest and all(plan.get(k)==v for k,v in old.items()),'Historical plan changed')
        versions[digest]=old
    seal=md/'experiment_plan.sha256'
    if not versions and plan and seal.is_file():
        digest=te.sha256(plan_path.read_bytes())
        require(seal.read_text(encoding='ascii').strip()==digest,'Legacy plan seal mismatch')
        versions[digest]=plan
    return records,plan,pairs,versions


def experiment_context(meta,ids,mode,allowlist=None):
    from src.kernels.core.src.acquisition.validate_raw_data import receipt_json, schedule_digest
    meta=Path(meta).resolve(); md=meta.parent
    before=metadata_snapshot(meta,ids,allowlist)
    records,plan,pairs,versions=fixed_metadata(meta)
    by_id={t['trial_id']:(t,d,p) for t,d,p in pairs}
    require(mode in ('ALL_OR_SINGLE_NOT_HOLDOUT_SAFE','DEVELOPMENT_ALLOWLIST','PLANNED_TRAIN_DEVELOPMENT'),'Unknown selection mode')
    require((mode=='DEVELOPMENT_ALLOWLIST')==(allowlist is not None),'Missing/unexpected development allowlist')
    if allowlist is not None:
        fields,allowed=read_csv(allowlist)
        require('trial_id' in fields,'Development CSV requires trial_id')
        dev_ids=[r['trial_id'].strip() for r in allowed]
        require(dev_ids and all(cm.safe_trial_id(t)==t for t in dev_ids) and len({t.casefold() for t in dev_ids})==len(dev_ids),'Invalid development IDs')
        require(set(ids)<=set(dev_ids),'Trial outside development allowlist')
        for col in ('split','planned_split'):
            if col in fields: require(all(r[col].strip().lower() in ('train','training','valid','validation','val','development','dev') for r in allowed),'Non-development split')
    rows=[]
    for tid in ids:
        receipt=md/'acquisition_runs'/f'{tid}.json'
        if tid not in by_id:
            require(tid not in plan and not receipt.exists() and tid.casefold() not in {k.casefold() for k in plan}|{k.casefold() for k in by_id},
                    f'{tid}: planned but not committed or missing metadata links')
            require(mode!='PLANNED_TRAIN_DEVELOPMENT',f'{tid}: no committed planned-train record')
            rows.append(dict(trial_id=tid,context_status='UNVERIFIED_LEGACY_OR_MISSING',schema_profile='',
                             planned_trial_id='',planned_split='',protocol_id='',schedule_sha256=''))
            continue
        t,d,p=by_id[tid]; rec=receipt_json(receipt)
        for k,v in dict(trial_id=tid,planned_trial_id=d['planned_trial_id'],schema_profile=d['schema_profile'],
                        protocol_id=d['protocol_id'],planned_split=p['planned_split']).items():
            require(rec.get(k)==v,f'{tid}: receipt mismatch {k}')
        require(versions.get(rec.get('plan_sha256'),{}).get(d['planned_trial_id'])==p,f'{tid}: historical plan missing/mismatched')
        require(rec.get('completed') is True and rec.get('robot_synchronized') is False and type(rec.get('quality_warning')) is bool,
                f'{tid}: invalid completion/synchronization/quality claim')
        require(rec.get('temperature_target_timing')==rec.get('mass_target_timing')=='manual_pre_trial',f'{tid}: unknown target timing')
        cfg=rec['schedule']; digest=schedule_digest(cfg)
        require(rec.get('schedule_sha256')==digest,f'{tid}: schedule digest mismatch')
        from src.kernels.core.configs.experiment_schedule import build_schedule, build_measurement_windows
        require(rec.get('total_duration_s')==build_schedule(cfg)[-1]['end'],f'{tid}: saved schedule duration mismatch')
        windows=build_measurement_windows(cfg)
        contact=sum(w['end']-w['start'] for w in windows if w['output']=='temperature' and w['csv_phase']=='temp_contact')
        require(contact>0,f'{tid}: missing historical temperature contact')
        if mode=='PLANNED_TRAIN_DEVELOPMENT': require(p['planned_split']=='train',f'{tid}: not planned train')
        if mode=='DEVELOPMENT_ALLOWLIST': require(p['planned_split']!='test',f'{tid}: original planned test; use frozen processing after development')
        row={k:d[k] for k in ('schema_profile','planned_trial_id','session_id','experiment_block_id','condition_id','repeat_id','protocol_id','surface_specimen_id','content_sample_id')}
        row.update(trial_id=tid,planned_split=p['planned_split'],plan_sha256=rec['plan_sha256'],schedule_sha256=digest,
                   temperature_contact_reference_s=contact,acquisition_quality_warning=rec['quality_warning'],context_status='VERIFIED_LINKS')
        rows.append(row)
    require(before==metadata_snapshot(meta,ids,allowlist),'Metadata changed during context resolution')
    return dict(metadata_path=str(meta),allowlist_path=str(Path(allowlist).resolve()) if allowlist is not None else None,
                selection_mode=mode,trial_ids=list(ids),input_sha256=before,rows=rows,
                note='Metadata/receipt links only; raw integrity upstream. No target columns or new split. Not proof of holdout isolation.')


def check_context(root,ids):
    """Replay v2 context during standalone validation; legacy runs remain readable."""
    root=Path(root); cfgdoc=read_json(root/'run_config.json')
    path=root/'experiment_context.json'
    if cfgdoc.get('orchestrator_version')!='signal_main_v2' and not path.exists(): return None
    saved=read_json(path); sel=read_json(root/'selection.json')
    require(saved['trial_ids']==sel['trial_ids']==ids and saved['selection_mode']==sel['mode'],'Metadata selection mismatch')
    require(saved['metadata_path']==sel['context_metadata_source'] and saved['allowlist_path']==sel['development_source'],'Metadata source mismatch')
    current=experiment_context(saved['metadata_path'],ids,saved['selection_mode'],saved['allowlist_path'])
    require(current==saved,'Metadata context changed since processing; create a new run')
    return saved


def manifest(root):
    cfgdoc=read_json(root/'run_config.json'); cfg=cfgdoc['config']; digest=sc.config_hash(cfg)
    require(cfgdoc['config_sha256']==digest,'Run config hash mismatch')
    require(cfgdoc['common_version']==cm.VERSION,'Common engine version mismatch; use matching code')
    scope=cfgdoc['scope']; require(scope in SCOPES,f'Unknown run scope: {scope}')
    ds=SCOPES[scope]
    if scope!='integrated': require(cfgdoc['version']==MODULES[ds[0]].VERSION,'Modality version mismatch')
    ids=cfgdoc['trial_ids']; require(isinstance(ids,list) and ids and all(type(t) is str and cm.safe_trial_id(t)==t for t in ids),'Invalid/empty trial manifest')
    require(len({t.casefold() for t in ids})==len(ids),'Duplicate or case-colliding trials')
    require(root.parent.name==cfg['profile'],'Profile folder does not match config')
    source=Path(cfgdoc['input_dir']).resolve(); ma.protect_output(root,source)
    summary=read_json(root/'run_summary.json')
    manifest_paths=[root/'run_config.json',root/'run_summary.json']
    require(summary['config_sha256']==digest,'Run summary hash mismatch')
    require(integer(summary['trials'])==len(ids),'Run summary trial count mismatch')
    expected={(t,d) for t in ids for d in ds}; records={}
    for modality in dict.fromkeys(sc.DATASETS[d]['modality'] for d in ds):
        summary_path=root/f'{modality}_summary.csv'; manifest_paths.append(summary_path)
        _,rows=read_csv(summary_path)
        for r in rows:
            key=(r['trial_id'],r.get('dataset',modality))
            require(key in expected and sc.DATASETS[key[1]]['modality']==modality and key not in records,f'Unexpected or duplicate summary row {key}')
            require(r['status'] in STATUSES,f'Invalid processing status {key}')
            records[key]=r
    require(set(records)==expected,f'Missing summary records: {sorted(expected-set(records))}')
    counts={s:sum(r['status']==s for r in records.values()) for s in STATUSES}
    require(summary['counts']==counts,'Run summary status counts mismatch')
    if 'datasets' in summary: require(integer(summary['datasets'])==len(expected),'Run summary dataset count mismatch')
    require(integer(summary['successful_outputs'])==len(records)-counts['FAIL'],'Run summary successful output count mismatch')
    require(summary['status'] in STATUSES and (summary['status']=='FAIL')==bool(counts['FAIL']) and not (counts['WARN'] and summary['status']=='PASS'),'Run summary overall status mismatch')
    # No silently accepted extra CSV or processing reports inside a selected run.
    actual=set()
    for d,s in sc.DATASETS.items():
        for p in (root/s['folder']).glob('*'+s['suffix']):
            actual.add((p.name[:-len(s['suffix'])],d))
    require(actual<=expected,f'Undeclared signal CSVs: {sorted(actual-expected)}')
    for p in (root/'_reports').glob('*/*/processing.json'):
        require((p.parent.name,p.parent.parent.name) in expected,f'Undeclared processing report: {p}')
    if 'material_imu' in ds: manifest_paths.append(root/'material_pair_summary.csv')
    context=check_context(root,ids)
    if context is not None: manifest_paths.extend([root/'experiment_context.json',root/'selection.json'])
    return dict(root=root,source=source,config=cfg,digest=digest,ids=ids,datasets=ds,records=records,
                scope=scope,experiment_context=context,manifest_sha256=te.sha256((root/'run_config.json').read_bytes()),
                manifest_hashes={str(p):te.sha256(p.read_bytes()) for p in manifest_paths})


def replay(source,cfg):
    d=source.dataset
    if d=='temperature': te.validate_source_clock(source)
    elif d in ('material_imu','material_fsr'): ma.validate_source_clock(source)
    elif d=='content': co.validate_source_clock(source)
    elif d=='weight': we.validate_source_clock(source)
    else: st.matching_report(source)
    result=cm.process_dataset(source,cfg)
    if d=='temperature': rows,_=te.rebuild_temperature(source,result)
    elif d.startswith('material_'): rows,_=ma.rebuild_material(source,result)
    elif d=='content': rows=co.rebuild_content(source,result,cfg)
    elif d=='stiffness': rows,_=st.rebuild_stiffness(source,result)
    else: rows,_=we.rebuild_weight(source,result)
    headers=co.output_headers(source,result) if d=='content' else source.headers
    return result,headers,rows


def check_saved_rows(source,result,headers,expected,actual_headers,actual):
    require(headers==actual_headers,'Output schema/order mismatch')
    require(len(expected)==len(actual),'Output sample count mismatch')
    spec=sc.DATASETS[source.dataset]; derived=set(spec['derived_columns']); measured=set(spec['measured_columns'])
    for i,(e,a) in enumerate(zip(expected,actual)):
        left=int(result.source_left_index[i]); generated=bool(result.generated[i]); original=source.rows[left]
        for c in headers:
            value=str(e[c]); got=a[c]
            if value==got: continue
            # Observed metadata, unmodified signals and other protected values
            # must preserve original strings. Only replayed numeric transforms
            # receive a small floating point tolerance (cross-platform replay).
            if not generated and c in original and value==original[c]:
                raise cm.SignalError(f'Protected source field changed: {c} at row {i}')
            if value=='' or got=='': raise cm.SignalError(f'Blank/value mismatch: {c} at row {i}')
            if c in derived:
                tol=1.1e-9 if source.dataset=='stiffness' and c.startswith('gripper_position') else 1.1e-6
                ok=close(got,value,tol)
            elif c==spec['timestamp']:
                ok=close(number(got)/spec['timestamp_divisor'],number(value)/spec['timestamp_divisor'])
            elif c in measured or c=='piezo_ac': ok=close(got,value,1e-10,1e-9)
            else: ok=False
            require(ok,f'Output replay mismatch: {c} at row {i}')
    t=cm.validate_timestamps([number(r[spec['timestamp']])/spec['timestamp_divisor'] for r in actual])
    p=np.array([r['phase'] for r in actual],dtype=object); cm.phase_segments(p,spec['phases'])
    require(np.allclose(t,result.timestamps_s,rtol=0,atol=1e-9) and np.array_equal(p,result.phases),'Saved timestamp/phase mismatch')
    for c in measured: require(all(math.isfinite(number(r[c])) for r in actual),f'Nonfinite {c}')
    return t,p


def check_provenance(source,result,payload,actual_rows):
    headers,rows=parse_csv(payload); d=source.dataset
    gen=we.provenance_rows if d=='weight' else te.provenance_rows if d=='temperature' else ma.provenance_rows
    expected=list(gen(source,result))
    require(len(rows)==len(expected)==len(actual_rows),'Provenance count mismatch')
    require(set(headers)==set(expected[0]),'Provenance schema mismatch')
    for i,(a,e) in enumerate(zip(rows,expected)):
        for k,v in e.items():
            if k=='signal_time_s': ok=close(a[k],v)
            else: ok=a[k]==str(v)
            require(ok,f'Provenance mismatch: {k} at row {i}')
        l,r=integer(a['source_left_index']),integer(a['source_right_index'])
        require(0<=l<=r<len(source.rows),'Source bracket out of range')
        require(source.phases[l]==source.phases[r]==a['phase'],'Cross-phase source bracket')
        if a['generated']=='1':
            require(l<r and actual_rows[i]['time_ms']=='','Invalid synthetic metadata')
            require(source.timestamps_s[l]<=number(a['signal_time_s'])+1e-9<=source.timestamps_s[r]+2e-9,'Synthetic time outside bracket')
        else: require(l==r and actual_rows[i]['time_ms']==source.rows[l]['time_ms'],'Observed source metadata mismatch')


def readiness(t,p,result,cfg):
    d=cfg['diagnostics']; rows=[]; spectral=result.dataset in ('material_imu','material_fsr','content')
    for phase,a,b in cm.phase_segments(p,sc.DATASETS[result.dataset]['phases']):
        s=cm.sampling_info(t[a:b],d['gap_factor']); segs=len(np.unique(result.segment_id[a:b])); reasons=[]
        if s['samples']<d['fft_min_samples']: reasons.append('insufficient_samples')
        if s['large_gaps']: reasons.append('large_gaps')
        if segs>1: reasons.append('multiple_segments')
        if s['max_relative_jitter'] is None or s['max_relative_jitter']>d['fft_max_relative_jitter']+1e-12: reasons.append('sampling_jitter')
        rows.append(dict(trial_id=result.trial_id,dataset=result.dataset,phase=phase,samples=s['samples'],observed_hz=s['observed_hz'],
            max_relative_jitter=s['max_relative_jitter'],large_gaps=s['large_gaps'],segments=segs,
            time_domain_status='REVIEW' if s['samples']<2 or s['large_gaps'] or segs>1 else 'BASIC_READY',
            fft_grid_status=('REVIEW' if reasons else 'READY') if spectral else 'NOT_SCREENED',
            fft_review_reasons='; '.join(reasons) if spectral else ''))
    return rows


def validate_one(m,trial,dataset):
    root=m['root']; cfg=m['config']; spec=sc.DATASETS[dataset]; batch=m['records'][trial,dataset]
    record=dict(run_dir=str(root),trial_id=trial,dataset=dataset,processing_status=batch['status'],config_sha256=m['digest'])
    phase_rows=[]
    try:
        dest=root/spec['folder']/f'{trial}{spec["suffix"]}'; rep=root/'_reports'/dataset/trial
        require(batch['status']!='FAIL','Original processing failed: '+batch.get('message',''))
        report_path=rep/'processing.json'; prov_path=rep/'provenance.csv'
        report_bytes=report_path.read_bytes(); report=read_json(report_path); summary=report['summary']
        require(report['local_validation']=='PASS','Local validation commit marker missing')
        require(report['profile']==cfg['profile'] and report['config_sha256']==m['digest'],'Processing report config mismatch')
        require(report['version']==MODULES[dataset].VERSION and report['common_version']==cm.VERSION,'Processing report version mismatch')
        require(summary['trial_id']==trial and summary.get('dataset',dataset)==dataset,'Processing report identity mismatch')
        require(summary['status']==batch['status'],'Processing report status mismatch')
        for k,v in summary.items():
            if k in batch: require(batch[k]==('' if v is None else str(v)),f'Batch/report mismatch: {k}')
        source_path=m['source']/spec['folder']/f'{trial}{spec["suffix"]}'
        source_bytes=source_path.read_bytes(); output_bytes=dest.read_bytes(); prov_bytes=prov_path.read_bytes()
        sh,oh=te.sha256(source_bytes),te.sha256(output_bytes)
        require(summary['source_sha256']==sh,'Processed source SHA256 mismatch')
        require(summary['output_sha256']==oh,'Signal output SHA256 mismatch')
        source=cm.load_dataset(trial,dataset,m['source']); result,headers,expected=replay(source,cfg)
        fields,actual=parse_csv(output_bytes)
        identity=source_bytes==output_bytes
        require(type(report['baseline_byte_identical']) is bool and report['baseline_byte_identical']==identity,'Byte identity flag mismatch')
        if not result.requires_rebuild_derived and not result.extra: require(identity,'Pass-through output is not byte-identical')
        t,p=check_saved_rows(source,result,headers,expected,fields,actual)
        check_provenance(source,result,prov_bytes,actual)
        generated=int(result.generated.sum()); interpolated=sum(int(mask.sum()) for mask in result.interpolated.values())
        gaps=sum(cm.sampling_info(source.timestamps_s[a:b],cfg['diagnostics']['gap_factor'])['large_gaps'] for _,a,b in cm.phase_segments(source.phases,spec['phases']))
        spikes=sum(int(r['spike_candidates']) for r in result.diagnostics)
        checks=dict(input_samples=len(source.rows),output_samples=len(actual),generated=generated,interpolated=interpolated,large_gaps_before=gaps,spike_candidates_before=spikes,
                    grid_changed=bool(result.grid_changed),rebuild_derived=bool(result.requires_rebuild_derived))
        for k,v in checks.items(): require(summary[k]==v and type(summary[k]) is type(v),f'Summary/replay mismatch: {k}')
        # Verify operation history and source diagnostics against replay. Numeric
        # comparisons tolerate small library/platform floating point differences.
        compare_tree(report['history'],result.history,'history')
        compare_tree(report['source_diagnostics'],result.diagnostics,'source_diagnostics')
        phase_rows=readiness(t,p,result,cfg); fft=[r for r in phase_rows if r['fft_grid_status']!='NOT_SCREENED']
        if fft: require(summary['fft_ready_phases']==sum(r['fft_grid_status']=='READY' for r in fft),'FFT readiness count mismatch')
        if dataset=='stiffness': compare_tree(report['matching_quality'],st.matching_report(source),'matching_quality')
        if dataset=='content': require(summary['piezo_ac_exported']==bool(result.extra),'AC export flag mismatch')
        warnings=list(report['warnings']); require(all(isinstance(w,str) for w in warnings),'Invalid warnings')
        if batch['status']=='WARN': warnings.append('Original processing WARN retained')
        if gaps or spikes: warnings.append('Source diagnostic candidates retained; review')
        if any(r['fft_grid_status']=='REVIEW' or r['time_domain_status']=='REVIEW' for r in phase_rows): warnings.append('Phase feature readiness review')
        require(source_path.read_bytes()==source_bytes and dest.read_bytes()==output_bytes and prov_path.read_bytes()==prov_bytes and report_path.read_bytes()==report_bytes,'Input changed during validation')
        record.update(status='WARN' if warnings else 'PASS',input_samples=len(source.rows),output_samples=len(actual),generated=generated,interpolated=interpolated,
            large_gaps_before=gaps,large_gaps_after=sum(r['large_gaps'] for r in phase_rows),spike_candidates_before=spikes,
            fft_ready_phases=sum(r['fft_grid_status']=='READY' for r in fft),fft_total_phases=len(fft),baseline_byte_identical=identity,
            source_sha256=sh,output_sha256=oh,provenance_sha256=te.sha256(prov_bytes),processing_report_sha256=te.sha256(report_bytes),signal_csv=str(dest),message='; '.join(dict.fromkeys(warnings)))
    except Exception as exc:
        record.update(status='FAIL',message=f'{type(exc).__name__}: {exc}'); phase_rows=[]
    return record,phase_rows


def compare_tree(a,b,label):
    if isinstance(b,dict):
        require(isinstance(a,dict) and set(a)==set(b),f'{label}: keys mismatch')
        for k in b: compare_tree(a[k],b[k],f'{label}.{k}')
    elif isinstance(b,(list,tuple)):
        require(isinstance(a,list) and len(a)==len(b),f'{label}: length mismatch')
        for i,(x,y) in enumerate(zip(a,b)): compare_tree(x,y,f'{label}[{i}]')
    elif isinstance(b,(float,np.floating)):
        require(type(a) in (float,int) and close(a,b,1e-9,1e-9),f'{label}: numeric mismatch')
    else: require(a==b and type(a) is type(b),f'{label}: value mismatch')


def pair_check(m,trial,records):
    root=m['root']; _,rows=read_csv(root/'material_pair_summary.csv')
    require(len(rows)==len(m['ids']) and {r['trial_id'] for r in rows}==set(m['ids']),'Material pair summary inventory mismatch')
    row=next(r for r in rows if r['trial_id']==trial)
    report=read_json(root/'_reports'/'material_pair'/trial/'alignment.json'); summary=report['summary']
    for k,v in summary.items(): require(row[k]==str(v),f'Material pair summary mismatch: {k}')
    rr=[records[trial,d] for d in ('material_imu','material_fsr')]
    require(summary['trial_id']==trial and summary['pair_available'] is all(r['processing_status']!='FAIL' for r in rr),'Material pair identity/availability mismatch')
    require([summary['imu_status'],summary['fsr_status']]==[r['processing_status'] for r in rr],'Material pair component status mismatch')
    if not all(r['status']!='FAIL' for r in rr): return
    cfg=m['config']; expected=[]
    # Read already validated actual timestamps, not the saved phase report.
    for phase in sc.DATASETS['material_imu']['phases']:
        spans=[]
        for r in rr:
            _,data=read_csv(r['signal_csv']); t=np.array([number(a['arduino_time_us'])/1e6 for a in data if a['phase']==phase]); s=cm.sampling_info(t,cfg['diagnostics']['gap_factor']); spans.append((float(t[0]),float(t[-1]),s['observed_hz']))
        x,y=spans; overlap=max(0.,min(x[1],y[1])-max(x[0],y[0]))
        expected.append(dict(phase=phase,imu_start_s=x[0],fsr_start_s=y[0],imu_end_s=x[1],fsr_end_s=y[1],fsr_minus_imu_start_s=y[0]-x[0],fsr_minus_imu_end_s=y[1]-x[1],span_overlap_s=overlap,imu_observed_hz=x[2],fsr_observed_hz=y[2]))
        require(close(summary[phase+'_overlap_s'],overlap),'Material pair overlap mismatch')
    compare_tree(report['phases'],expected,'material_alignment')
    expected_status='WARN' if any(r['processing_status']=='WARN' for r in rr) or any(p['span_overlap_s']<=0 for p in expected) else 'PASS'
    require(summary['status']==expected_status,'Material pair status mismatch')


def validate_frequency_exports(root, expected):
    """Validate the separate diagnostic branch's policy, manifest and exact hashes.
    This is an integrity check, not physical anti-alias/feature certification.
    """
    from .frequency import policy
    root=Path(root); out=root/'frequency_domain'
    manifest_doc=read_json(out/'frequency_manifest.json')
    require(manifest_doc==json.loads(json.dumps(expected)) and manifest_doc['policy']==json.loads(json.dumps(policy())), 'Frequency manifest/policy mismatch')
    require(expected['status']=='DIAGNOSTIC_ONLY' and expected['feature_authorized'] is False and expected['training_authorized'] is False, 'Invalid frequency authorization')
    for base, hashes in ((root,expected['source_sha256']),(out,expected['artifact_sha256'])):
        for rel,digest in hashes.items():
            path=(base/rel).resolve(); require(path.is_relative_to(base.resolve()) and te.sha256(path.read_bytes())==digest,'Frequency artifact hash mismatch: '+rel)
    require({str(p.relative_to(out)) for p in out.rglob('*.csv')}==set(expected['artifact_sha256']), 'Frequency artifact inventory mismatch')
    return True


def validate_runs(run_dirs, *, require_complete=False, output_dir=None, write_reports=True):
    """Explicit runs only; no automatic latest-run discovery or mixing profiles."""
    roots=[Path(r).resolve() for r in run_dirs]; require(bool(roots),'No run directories selected')
    require(len(set(roots))==len(roots),'Duplicate run directories')
    out=Path(DEFAULT_REPORT_DIR if output_dir is None else output_dir).resolve()
    if write_reports:
        for root in roots: require(out!=root and root not in out.parents and out not in root.parents,'Validation output overlaps signal run')
        ma.protect_output(out,sc.INPUT_DIR)
        # Preflight even a failed manifest: never write reports into its input tree.
        for root in roots:
            try: declared=read_json(root/'run_config.json').get('input_dir')
            except Exception: declared=None
            if isinstance(declared,str) and declared: ma.protect_output(out,Path(declared))
        signal_root=Path(sc.OUTPUT_DIR).resolve()
        require(out!=signal_root and signal_root not in out.parents and out not in signal_root.parents,'Validation output overlaps project signal tree')
    issues=[]; records=[]; phases=[]; manifests=[]; seen={}; reference=None
    def issue(root,message,trial='',dataset='',severity='FAIL'):
        issues.append(dict(run_dir=str(root),trial_id=trial,dataset=dataset,severity=severity,message=message))
    for root in roots:
        try:
            m=manifest(root)
            if write_reports:
                ma.protect_output(out,m['source'])
                if m['experiment_context'] is not None:
                    md=Path(m['experiment_context']['metadata_path']).parent.resolve()
                    require(out!=md and md not in out.parents and out not in md.parents,'Validation output overlaps metadata tree')
            key=(m['digest'],m['source'],frozenset(m['ids']))
            if reference is None: reference=key
            require(key==reference,'Selected runs differ in config, source root or declared trial set')
            require(not (set(m['records'])&set(seen)),'Duplicate trial/dataset across selected runs')
            seen.update({k:m for k in m['records']}); manifests.append(m)
        except Exception as exc: issue(root,f'{type(exc).__name__}: {exc}')
    for m in manifests:
        local={}
        for trial,dataset in sorted(m['records']):
            rec,pp=validate_one(m,trial,dataset); records.append(rec); phases.extend(pp); local[trial,dataset]=rec
            if rec['status']!='PASS': issue(m['root'],rec['message'],trial,dataset,rec['status'])
            print(f'[{rec["status"]}] {trial}/{dataset}: '+(f'{rec["output_samples"]} samples | source/output/provenance checked' if rec['status']!='FAIL' else rec['message']))
        if {'material_imu','material_fsr'}<=set(m['datasets']):
            for trial in m['ids']:
                try: pair_check(m,trial,local)
                except Exception as exc: issue(m['root'],f'Material pair: {exc}',trial,'material_pair')
        # Detect changes to manifest or summary inventory during validation.
        try:
            require(manifest(m['root'])['manifest_hashes']==m['manifest_hashes'],'Run manifest or summaries changed during validation')
            fp=m['root']/'frequency_domain'/'frequency_manifest.json'
            ip=m['root']/'integration_summary.json'
            integration=read_json(ip) if ip.exists() else {}
            branch=integration.get('frequency_domain',{})
            if fp.exists() or branch.get('status')=='DIAGNOSTIC_ONLY':
                require(fp.is_file() and branch.get('status')=='DIAGNOSTIC_ONLY','Missing or uncommitted frequency manifest')
                validate_frequency_exports(m['root'],branch)
        except Exception as exc: issue(m['root'],f'Run recheck: {exc}')
    expected_trials=sorted(reference[2]) if reference else []
    missing=[(t,d) for t in expected_trials for d in sc.DATASETS if (t,d) not in seen]
    if require_complete:
        for t,d in missing: issue('', 'Missing selected dataset for complete validation',t,d)
    if not records: issue('', 'No datasets validated')
    counts={s:sum(r['status']==s for r in records) for s in STATUSES}; failures=sum(r['severity']=='FAIL' for r in issues)
    full=bool(expected_trials) and not missing and not failures
    summary=dict(version=VERSION,status='FAIL' if failures else 'WARN' if counts['WARN'] else 'PASS',counts=counts,fail_events=failures,
        trial_ids=expected_trials,selected_runs=[str(r) for r in roots],config_sha256=reference[0] if reference else None,
        complete_scope=full,require_complete=require_complete,missing_unselected=[dict(trial_id=t,dataset=d) for t,d in missing],
        validated_outputs=counts['PASS']+counts['WARN'],input_samples=sum(r.get('input_samples',0) for r in records),output_samples=sum(r.get('output_samples',0) for r in records),
        large_gaps_before=sum(r.get('large_gaps_before',0) for r in records),spike_candidates_before=sum(r.get('spike_candidates_before',0) for r in records),
        generated=sum(r.get('generated',0) for r in records),fft_ready_phases=sum(r.get('fft_ready_phases',0) for r in records),fft_total_phases=sum(r.get('fft_total_phases',0) for r in records),
        note='Grid readiness is not spectral validity, physical calibration or final feature eligibility. Replay uses current common engine and wrappers, not independent algorithm implementation.')
    report_root=None
    if write_reports:
        report_root=out/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]); report_root.mkdir(parents=True,exist_ok=False)
        te.write_csv(report_root/'signal_validation.csv',FIELDS,records); te.write_csv(report_root/'phase_readiness.csv',PHASE_FIELDS,phases); te.write_csv(report_root/'issues.csv',ISSUE_FIELDS,issues)
        te.write_json(report_root/'validation_summary.json',summary)
        te.write_json(report_root/'validated_runs.json',dict(runs=[dict(run_dir=str(m['root']),scope=m['scope'],input_dir=str(m['source']),trial_ids=m['ids'],config_sha256=m['digest'],manifest_sha256=m['manifest_sha256'],manifest_hashes=m['manifest_hashes']) for m in manifests]))
    print(f'\nDatasets: {len(records)} | PASS: {counts["PASS"]} | WARN: {counts["WARN"]} | FAIL: {counts["FAIL"]} | validation failure events: {failures}')
    print(f'Complete scope: {full} | Status: {summary["status"]}')
    if report_root: print(f'Validation reports: {report_root}')
    for x in issues:
        if x['severity']=='FAIL': print(f'[FAIL] {x["trial_id"]}/{x["dataset"]}: {x["message"]}')
    return dict(summary=summary,records=records,phases=phases,issues=issues,root=report_root,fail=failures)


def _fixture(root,trial):
    """Synthetic processed fixtures, independently defined from schema/formulae."""
    for dataset,spec in sc.DATASETS.items():
        hz=spec['nominal_hz'] or 40.; n=40; phases=spec['phases']; cols=spec['measured_columns']
        t=np.arange(n*len(phases))/hz+10.; p=np.repeat(phases,n)
        x={c:np.array([10.+j+0.01*i+0.2*math.sin(i*.3+j) for i in range(len(t))]) for j,c in enumerate(cols)}
        if dataset=='stiffness': x['gripper_position']=.08-np.arange(len(t))*.0001
        rows=[]
        for i,phase in enumerate(p):
            elapsed=t[i]-t[phases.index(phase)*n]; pc=round(t[i]*1000)
            r=dict(trial_id=trial,phase=str(phase),time_ms=pc,extra_note='observed')
            r[spec['timestamp']]=round(t[i]*1e6) if spec['timestamp']=='arduino_time_us' else repr(float(t[i]))
            r.update({c:repr(float(v[i])) for c,v in x.items()})
            if dataset!='stiffness': r['time_in_phase_s']=round(elapsed,6)
            if dataset=='temperature':
                base=float(x['temp_C'][:n].mean()); r.update(T0_C=round(base,6),delta_temp_C=round(x['temp_C'][i]-base,6),contact_time_s=round(elapsed,6) if phase=='temp_contact' else '')
            elif dataset.startswith('material_'):
                r['rub_time_s']=round(elapsed,6) if phase=='rub' else ''
                for c,v in x.items():
                    b=float(v[:n].mean()); r[c+'_baseline']=round(b,6); r[c+'_corrected']=round(v[i]-b,6)
                if dataset=='material_imu': r['acc_corrected_magnitude']=round(math.hypot(*(float(x[c][i]-x[c][:n].mean()) for c in ('ax','ay','az'))),6)
            elif dataset=='content': r.update(shake_time_s=round(t[i]-t[0],6),stop_time_s=round(elapsed,6) if phase=='shake_stop' else '')
            elif dataset=='stiffness':
                r.update(squeeze_time_s=round(elapsed,6),robot_time_ms=pc+3,time_gap_ms=3)
                for c in ('fsr','gripper_position','gripper_effort'):
                    dig=9 if c=='gripper_position' else 6; r[c+'_baseline']=round(x[c][0],dig); r[c+'_delta']=round((x[c][0]-x[c][i]) if c=='gripper_position' else (x[c][i]-x[c][0]),dig)
            else:
                r['lift_time_s']=round(t[i]-t[n],6) if phase!='regrip_hold' else ''
                for c in ('gripper_effort',):
                    base=float(x[c][:n].mean()); r[c+'_baseline']=round(base,6); r[c+'_delta']=round(x[c][i]-base,6)
            rows.append(r)
        te.write_csv(root/spec['folder']/f'{trial}{spec["suffix"]}',tuple(rows[0]),rows)


def self_test():
    checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append(name)
    with tempfile.TemporaryDirectory(prefix='cdp_validate_signals_') as td:
        tmp=Path(td); inp=tmp/'processed'; out=tmp/'signals'; reports=tmp/'validation'; trial='FUTURE_042'
        _fixture(inp,trial); _fixture(inp,'NEW_900')
        initial={p:p.read_bytes() for p in inp.rglob('*.csv')}
        def runs(cfg=None):
            return [fn('all',cfg,input_dir=inp,output_dir=out)['root'] for fn in (te.run_temperature,ma.run_material,co.run_content,st.run_stiffness,we.run_weight)]
        dirs=runs()
        def validate(ds=dirs,complete=True,save=False): return validate_runs(ds,require_complete=complete,output_dir=reports,write_reports=save)
        v=validate(save=True); s=v['summary']
        check('all six datasets and future trial IDs',v['fail']==0 and s['complete_scope'] and s['validated_outputs']==12)
        check('baseline byte identity',all(r['baseline_byte_identical'] for r in v['records']))
        check('validation reports saved',all((v['root']/f).exists() for f in ('signal_validation.csv','phase_readiness.csv','issues.csv','validation_summary.json','validated_runs.json')))
        check('phase readiness recorded',len(v['phases'])==24 and s['fft_total_phases']==12)
        check('single modality validation',validate(dirs[:1],False)['fail']==0 and not validate(dirs[:1],False)['summary']['complete_scope'])
        check('required complete scope rejects missing',validate(dirs[:1])['fail']>0)
        # Save and restore test artifacts after deliberate corruption.
        def mutate(path,change,expected):
            original=path.read_bytes()
            try:
                change(path); result=validate(); check(expected,result['fail']>0)
            finally: path.write_bytes(original)
        tdir=dirs[0]; dest=tdir/'temperature'/f'{trial}_temperature.csv'; src=inp/'temperature'/dest.name
        prov=tdir/'_reports'/'temperature'/trial/'provenance.csv'; report=prov.parent/'processing.json'
        mutate(dest,lambda p:p.write_bytes(p.read_bytes()+b'\n'),'output hash tamper rejected')
        mutate(src,lambda p:p.write_bytes(p.read_bytes()+b'\n'),'source hash tamper rejected')
        def bad_prov(p):
            fields,rows=read_csv(p); rows[0]['source_left_index']='99'; te.write_csv(p,fields,rows)
        mutate(prov,bad_prov,'provenance corruption rejected')
        def bad_json(p,key,val):
            o=read_json(p); o[key]=val; te.write_json(p,o)
        mutate(report,lambda p:bad_json(p,'config_sha256','0'*64),'report hash mismatch rejected')
        mutate(tdir/'run_config.json',lambda p:bad_json(p,'config_sha256','0'*64),'manifest hash mismatch rejected')
        mutate(tdir/'run_summary.json',lambda p:bad_json(p,'counts',{'PASS':0,'WARN':0,'FAIL':0}),'manifest counts mismatch rejected')
        mutate(report,lambda p:bad_json(p,'history',[]),'processing history mismatch rejected')
        ap=dirs[1]/'_reports'/'material_pair'/trial/'alignment.json'
        mutate(ap,lambda p:bad_json(p,'phases',[]),'material alignment mismatch rejected')
        original=dest.read_bytes(); dest.unlink()
        try: check('missing output rejected',validate()['fail']>0)
        finally: dest.write_bytes(original)
        other=te.run_temperature('all',input_dir=inp,output_dir=out)['root']
        check('duplicate dataset rejected',validate([*dirs,other])['fail']>0)
        one=te.run_temperature(trial,input_dir=inp,output_dir=out)['root']
        check('mismatched trial set rejected',validate([one,*dirs[1:]])['fail']>0)
        cfg=sc.resolve_config({'profile':'validation_experiment','datasets':{
            'temperature':{'resampling':{'enabled':True,'method':'linear','phases':['temp_contact'],'target_hz':8.,'max_gap_s':.3}},
            'content':{'dc_removal':{'enabled':True,'method':'phase_mean','phases':['shake_stop']}},
            'stiffness':{'filtering':{'enabled':True,'method':'moving_average','phases':['squeeze'],'columns':['fsr'],'window_samples':5,'max_relative_jitter':.05}}}})
        experimental=runs(cfg); ev=validate(experimental)
        check('experimental replay accepted',ev['fail']==0 and ev['summary']['complete_scope'])
        check('synthetic sample provenance validated',ev['summary']['generated']>0)
        check('mixed profiles rejected',validate([experimental[0],*dirs[1:]])['fail']>0)
        try:
            validate_runs(dirs,output_dir=inp/'unsafe')
        except cm.SignalError: blocked=True
        else: blocked=False
        check('validation output cannot overlap source tree',blocked and not (inp/'unsafe').exists())
        check('source bytes unchanged',all(p.read_bytes()==b for p,b in initial.items()))
        check('restored baseline still passes',validate()['fail']==0)
    print(f'\nSelf-test PASS | {len(checks)} checks')
    for c in checks: print(f'  [PASS] {c}')
    return checks


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--run-dir',nargs='+',action='append',metavar='PATH',help='Explicit run paths; may be repeated')
    parser.add_argument('--require-complete',action='store_true',help='Require all six datasets per declared trial')
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_REPORT_DIR)
    args=parser.parse_args(argv)
    if args.self_test: self_test(); return 0
    print('\n=== CDP Signal Validation ===')
    try:
        v=validate_runs([p for group in args.run_dir for p in group],require_complete=args.require_complete,output_dir=args.output_dir)
        return 1 if v['fail'] else 0
    except Exception as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}'); return 1


if __name__=='__main__':
    raise SystemExit(main())
