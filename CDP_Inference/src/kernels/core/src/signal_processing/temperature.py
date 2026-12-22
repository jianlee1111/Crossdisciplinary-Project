"""CDP Stage 10-3: Temperature signal processing and export.
Install as src/signal_processing/temperature.py (NOT src/preprocessing).

    python -m src.signal_processing.temperature --self-test
    python -m src.signal_processing.temperature --all
    python -m src.signal_processing.temperature --trial T001 --config profile.json

Only writes new runs under data/signals/<profile>/<run_id>/. The original
processed CSV stays untouched. Baseline exports byte-identical CSV copies.
Synthetic grid rows have no observed PC time_ms or unknown source metadata.
Arduino timestamps are in microseconds; generated timestamps may be fractional.
The provenance CSV is separate, with zero-based source row indices.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from src.kernels.core.configs import signal_config as sc
from src.kernels.core.src.signal_processing import common as cm

VERSION = 'temperature_signal_v1'
SPEC = sc.DATASETS['temperature']
PHASES = SPEC['phases']
DERIVED = SPEC['derived_columns']
ROUND_DIGITS = 6  # same as existing preprocessing
DERIVED_TOL = 1.1e-6  # permits existing six-decimal rounding


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, ensure_ascii=False,
                                  allow_nan=False) + '\n').encode('utf-8'))


def csv_bytes(fields, rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction='raise')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')


def write_csv(path, fields, rows):
    atomic_bytes(path, csv_bytes(fields, rows))


def close_num(a, b, tol=DERIVED_TOL):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol


def numeric(row, key):
    return cm.read_numeric(str(row[key]), key, 'output')


def validate_source_clock(source):
    # Processed input has actual integer clocks, unlike a reconstructed grid.
    try:
        pc = [int(r['time_ms']) for r in source.rows]
        us = [int(r['arduino_time_us']) for r in source.rows]
    except (ValueError, TypeError) as exc:
        raise cm.SignalError('Source clocks must be integer time_ms and arduino_time_us') from exc
    cm.require(len(pc) > 0 and min(pc) >= 0 and min(us) >= 0,
               'Negative/empty source clocks')
    cm.require(all(b > a for a,b in zip(pc,pc[1:])), 'Source time_ms duplicate/backward')
    cm.require(all(b > a for a,b in zip(us,us[1:])), 'Source Arduino clock duplicate/backward')


def rebuild_temperature(source, result):
    """Keep existing columns, rebuild phase times and temperature dependencies.

    Nonfinite output is rejected instead of silently using a partial baseline.
    Unknown extra source fields are blank on synthetic rows, never fabricated.
    Original measured fields on filtered rows refer to processed values; see
    provenance and the preserved processed input for the actual measurement.
    """
    cm.require(source.dataset == result.dataset == 'temperature', 'Wrong dataset')
    t = cm.validate_timestamps(result.timestamps_s)
    phases = result.phases
    values = np.asarray(result.measured['temp_C'], dtype=float)
    cm.require(len(values) == len(t) and np.all(np.isfinite(values)),
               'Temperature output contains nonfinite samples; no valid CSV exported')
    segs = cm.phase_segments(phases, PHASES)
    baseline = values[phases == 'temp_baseline']
    cm.require(len(baseline) > 0, 'Missing baseline samples')
    t0 = statistics.mean(float(v) for v in baseline)
    cm.require(math.isfinite(t0), 'Nonfinite baseline mean')
    starts = {p: float(t[a]) for p,a,b in segs}
    out = []
    for i,(ti,p,v) in enumerate(zip(t,phases,values)):
        l,r = int(result.source_left_index[i]),int(result.source_right_index[i])
        cm.require(0 <= l <= r < len(source.rows), 'Invalid source provenance')
        cm.require(source.phases[l] == p == source.phases[r], 'Cross-phase provenance')
        if result.generated[i]:
            cm.require(l < r, 'Generated row without two source brackets')
            row = dict.fromkeys(source.headers, '')
            row.update(trial_id=source.trial_id, phase=str(p),
                       arduino_time_us=format(float(ti)*1e6,'.17g'))
            # time_ms is intentionally blank: no actual PC timestamp exists.
        else:
            cm.require(l == r and abs(float(ti)-float(source.timestamps_s[l])) <= 1e-9,
                       'Non-generated row not aligned to its source')
            row = dict(source.rows[l])
        if result.requires_rebuild_derived:
            if result.generated[i] or float(v) != source.measured['temp_C'][l]:
                row['temp_C'] = repr(float(v))
            phase_t = float(ti)-starts[str(p)]
            row.update(time_in_phase_s=round(phase_t, ROUND_DIGITS),
                       contact_time_s=round(phase_t, ROUND_DIGITS) if p == 'temp_contact' else '',
                       T0_C=round(t0, ROUND_DIGITS), delta_temp_C=round(float(v)-t0, ROUND_DIGITS))
        out.append(row)
    validate_output(source, result, out)
    return out, t0


def validate_output(source, result, rows):
    """Local validation before export; cross-modality validation is Stage 10-8."""
    n = len(rows)
    cm.require(n == len(result.timestamps_s) and n > 0, 'Output row count mismatch')
    cm.require(all(set(row) == set(source.headers) for row in rows), 'Output schema changed')
    p = np.asarray([r['phase'] for r in rows], dtype=object)
    cm.require(np.array_equal(p,result.phases), 'Output phase mismatch')
    t = cm.validate_timestamps(np.asarray([numeric(r,'arduino_time_us')/1e6 for r in rows]))
    cm.require(np.allclose(t,result.timestamps_s,rtol=0,atol=1e-9), 'Output clock precision loss')
    x = np.asarray([numeric(r,'temp_C') for r in rows])
    cm.require(np.all(np.isfinite(x)) and np.array_equal(x,result.measured['temp_C']), 'Temperature serialization mismatch')
    t0 = statistics.mean(float(v) for v in x[p == 'temp_baseline'])
    for phase,a,b in cm.phase_segments(p,PHASES):
        # No phase boundary is shifted to an invented start time.
        first_source = float(source.timestamps_s[np.flatnonzero(source.phases==phase)[0]])
        cm.require(abs(t[a]-first_source) <= 1e-9, 'Phase start changed')
        for i in range(a,b):
            r=rows[i]; elapsed=float(t[i]-t[a]); l=int(result.source_left_index[i]); rr=int(result.source_right_index[i])
            cm.require(r['trial_id']==source.trial_id,'Output trial mismatch')
            cm.require(close_num(numeric(r,'time_in_phase_s'),elapsed),'Invalid time_in_phase_s')
            cm.require(close_num(numeric(r,'T0_C'),t0),'Invalid T0_C')
            cm.require(close_num(numeric(r,'delta_temp_C'),float(x[i])-t0),'Invalid delta_temp_C')
            if phase == 'temp_contact':
                cm.require(close_num(numeric(r,'contact_time_s'),elapsed),'Invalid contact_time_s')
            else:
                cm.require(r['contact_time_s']=='','Baseline contact_time_s must be blank')
            if result.generated[i]:
                cm.require(r['time_ms']=='','Synthetic row has invented PC timestamp')
                cm.require(source.timestamps_s[l] <= t[i]+1e-9 and t[i] <= source.timestamps_s[rr]+1e-9,'Synthetic time outside source bracket')
            else:
                cm.require(r['time_ms']==source.rows[l]['time_ms'],'Observed PC timestamp changed')
    if not result.requires_rebuild_derived:
        cm.require(rows == source.rows, 'Pass-through changed existing rows')


def phase_report(source, result, cfg):
    reports=[]
    for phase in PHASES:
        a=source.phases==phase; b=result.phases==phase
        before=source.measured['temp_C'][a]; after=result.measured['temp_C'][b]
        def stats(t,x):
            good=x[np.isfinite(x)]
            return {**cm.sampling_info(t,cfg['diagnostics']['gap_factor']),
                    'finite_samples':len(good), 'mean_C':float(good.mean()) if len(good) else None,
                    'min_C':float(good.min()) if len(good) else None,
                    'max_C':float(good.max()) if len(good) else None}
        reports.append(dict(phase=phase,before=stats(source.timestamps_s[a],before),
                            after=stats(result.timestamps_s[b],after),
                            generated=int(result.generated[b].sum()),
                            interpolated=int(result.interpolated['temp_C'][b].sum())))
    return reports


def provenance_rows(source,result):
    for i in range(len(result.timestamps_s)):
        l,r=int(result.source_left_index[i]),int(result.source_right_index[i])
        yield dict(output_index=i,phase=str(result.phases[i]),segment_id=int(result.segment_id[i]),
                   signal_time_s=repr(float(result.timestamps_s[i])),source_left_index=l,source_right_index=r,
                   source_left_time_us=source.rows[l]['arduino_time_us'],source_right_time_us=source.rows[r]['arduino_time_us'],
                   generated=int(result.generated[i]),interpolated_temp_C=int(result.interpolated['temp_C'][i]))


PROV_FIELDS=('output_index','phase','segment_id','signal_time_s','source_left_index','source_right_index',
             'source_left_time_us','source_right_time_us','generated','interpolated_temp_C')
SUMMARY_FIELDS=('trial_id','status','input_samples','output_samples','baseline_samples','contact_samples',
                'T0_before_C','T0_after_C','large_gaps_before','spike_candidates_before','generated','interpolated',
                'grid_changed','rebuild_derived','source_sha256','output_sha256','signal_csv','report_json','message')


def process_temperature(trial_id, config=None, *, input_dir=None, run_dir=None):
    """Process one trial. run_dir is a fresh, caller-owned signal run directory.

    Without run_dir, allocate a separate run and return its one trial result.
    The run manifest is managed by run_temperature() (also used by CLI).
    """
    if run_dir is None:
        batch=run_temperature(trial_id,config,input_dir=input_dir)
        if batch['fail']:
            raise cm.SignalError(batch['trials'][0]['message'])
        return batch['trials'][0]
    cfg=sc.resolve_config() if config is None else config
    sc.validate_config(cfg)
    trial_id=cm.safe_trial_id(trial_id)
    root=Path(run_dir).resolve()
    srcroot=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve()
    cm.require(not (root==srcroot or srcroot in root.parents or root in srcroot.parents), 'Input and signal run directories overlap')
    # Do not allow direct callers to save under the project's raw/processed trees.
    for protected in (Path(sc.INPUT_DIR),Path(sc.INPUT_DIR).parent/'raw'):
        protected=protected.resolve()
        cm.require(root!=protected and protected not in root.parents and root not in protected.parents,
                   'Signal output overlaps protected input tree')
    expected=srcroot/SPEC['folder']/f'{trial_id}{SPEC["suffix"]}'
    original=expected.read_bytes()
    digest=sha256(original)
    source=cm.load_dataset(trial_id,'temperature',srcroot)
    cm.require(source.path.read_bytes()==original,'Source changed during loading')
    validate_source_clock(source)
    result=cm.process_dataset(source,cfg)
    rows,t0=rebuild_temperature(source,result)
    # Exact byte preservation for pass-through (including encoding/newlines).
    payload=original if not result.requires_rebuild_derived else csv_bytes(source.headers,rows)
    baseline=source.measured['temp_C'][source.phases=='temp_baseline']
    old_t0=statistics.mean(float(v) for v in baseline) if np.all(np.isfinite(baseline)) else None
    gaps=sum(int(d['large_gaps']) for d in result.diagnostics)
    spikes=sum(int(d['spike_candidates']) for d in result.diagnostics)
    warnings=list(result.warnings)
    if spikes: warnings.append(f'{spikes} source spike candidates; review only')
    if any(d['nonfinite_samples'] for d in result.diagnostics): warnings.append('Source had nonfinite samples; inspect interpolation history')
    if any(p['after']['samples']<2 for p in phase_report(source,result,cfg)): warnings.append('A phase has fewer than two output samples')
    status='WARN' if warnings else 'PASS'
    dest=root/'temperature'/f'{trial_id}{SPEC["suffix"]}'
    rep=root/'_reports'/'temperature'/trial_id
    report=rep/'processing.json'; prov=rep/'provenance.csv'
    cm.require(not dest.exists() and not rep.exists(),'Trial output already exists; use a new run')
    row=dict(trial_id=trial_id,status=status,input_samples=len(source.rows),output_samples=len(rows),
             baseline_samples=int(np.sum(result.phases=='temp_baseline')),contact_samples=int(np.sum(result.phases=='temp_contact')),
             T0_before_C=old_t0,T0_after_C=t0,large_gaps_before=gaps,spike_candidates_before=spikes,
             generated=int(result.generated.sum()),interpolated=int(result.interpolated['temp_C'].sum()),
             grid_changed=bool(result.grid_changed),rebuild_derived=bool(result.requires_rebuild_derived),
             source_sha256=digest,output_sha256=sha256(payload),signal_csv=str(dest),report_json=str(report),
             message='; '.join(warnings))
    details=dict(version=VERSION,common_version=cm.VERSION,profile=cfg['profile'],config_sha256=result.config_sha256,
                 source=str(source.path),summary=row,phase_comparison=phase_report(source,result,cfg),
                 history=result.history,source_diagnostics=result.diagnostics,warnings=warnings,
                 provenance_note='Indices are zero-based source data rows; brackets describe time alignment, not all filter contributors. Generated time_ms is blank.',
                 local_validation='PASS',baseline_byte_identical=payload==original,
                 T0_definition='Arithmetic mean of all finite output temp_baseline samples; all output samples must be finite.',
                 clock_note='arduino_time_us is authoritative; synthetic grid timestamps may be fractional microseconds; contact time starts at first observed contact sample.')
    try:
        cm.require(source.path.read_bytes()==original,'Source changed before export')
        rep.mkdir(parents=True,exist_ok=False)
        atomic_bytes(dest,payload)
        write_csv(prov,PROV_FIELDS,provenance_rows(source,result))
        cm.require(sha256(dest.read_bytes())==row['output_sha256'],'Output hash mismatch')
        cm.require(source.path.read_bytes()==original,'Source changed during export')
        write_json(report,details)  # successful trial commit marker
    except Exception:
        dest.unlink(missing_ok=True)
        shutil.rmtree(rep,ignore_errors=True)
        raise
    return row


def run_temperature(trial_filter=None,config=None,*,input_dir=None,output_dir=None):
    """Run all discovered trials or one trial; independent failures are recorded."""
    cfg=sc.resolve_config() if config is None else config
    sc.validate_config(cfg)
    source_root=Path(sc.INPUT_DIR if input_dir is None else input_dir).resolve()
    output_root=Path(sc.OUTPUT_DIR if output_dir is None else output_dir).resolve()
    for protected in (source_root,Path(sc.INPUT_DIR).resolve(),(Path(sc.INPUT_DIR).parent/'raw').resolve()):
        cm.require(output_root!=protected and protected not in output_root.parents and output_root not in protected.parents,
                   'Output directory overlaps protected inputs')
    ids=cm.discover_trials(['temperature'],source_root) if trial_filter in (None,'all') else [cm.safe_trial_id(trial_filter)]
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]
    root=output_root/cfg['profile']/run_id
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'run_config.json',dict(version=VERSION,common_version=cm.VERSION,config=cfg,
        config_sha256=sc.config_hash(cfg),input_dir=str(source_root),trial_ids=ids,scope='temperature_only'))
    print(f'\n=== CDP Temperature Signal Processing | {cfg["profile"]} ===')
    print(f'Config SHA256: {sc.config_hash(cfg)}')
    records=[]
    for trial in ids:
        try:
            r=process_temperature(trial,cfg,input_dir=source_root,run_dir=root)
            print(f'[{r["status"]}] {trial}: {r["input_samples"]} -> {r["output_samples"]} samples | '
                  f'baseline {r["baseline_samples"]} | contact {r["contact_samples"]} | '
                  f'T0 {r["T0_after_C"]:.4f} C | generated {r["generated"]} | rebuild {r["rebuild_derived"]}')
        except Exception as exc:
            r=dict(trial_id=trial,status='FAIL',message=f'{type(exc).__name__}: {exc}')
            print(f'[FAIL] {trial}: {r["message"]}')
        records.append(r)
    counts={s:sum(r['status']==s for r in records) for s in ('PASS','WARN','FAIL')}
    summary=dict(status='FAIL' if counts['FAIL'] else 'WARN' if counts['WARN'] else 'PASS',
                 trials=len(ids),counts=counts,config_sha256=sc.config_hash(cfg),run_dir=str(root),
                 successful_outputs=sum(r['status']!='FAIL' for r in records))
    write_csv(root/'temperature_summary.csv',SUMMARY_FIELDS,records)
    write_json(root/'run_summary.json',summary)
    print(f'\nTrials: {len(ids)} | PASS: {counts["PASS"]} | WARN: {counts["WARN"]} | FAIL: {counts["FAIL"]}')
    print(f'Signals and reports: {root}')
    return dict(summary=summary,trials=records,root=root,fail=counts['FAIL'])


def self_test():
    """Use actual temperature preprocessing, then run profiles on temporary CSVs."""
    from src.kernels.core.src.preprocessing import temperature as pre
    checks=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    with tempfile.TemporaryDirectory(prefix='cdp_temperature_test_') as td:
        tmp=Path(td); inp=tmp/'processed'; out=tmp/'signals'; raw=tmp/'raw'
        raw.mkdir(); (inp/'temperature').mkdir(parents=True)
        trial='FUTURE_042'; fields=tuple(pre.REQUIRED_COLUMNS)+('extra_note',)
        rows=[]
        for i in range(80):
            phase='temp_baseline' if i<20 else 'temp_contact'
            temp=20.+(i%2)*.5 if i<20 else 20.+(i-20)*.25+(.5 if i%2 else 0)
            rows.append(dict(trial_id=trial,time_ms=10000+i*250,arduino_time_us=10000000+i*250000,
                             phase=phase,temp_C=temp,extra_note='observed'))
        write_csv(raw/f'{trial}_temperature.csv',fields,rows)
        old_raw,old_processed=pre.RAW_DIR,pre.PROCESSED_DIR
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'temperature'; pre.preprocess_temperature(trial)
        finally:
            pre.RAW_DIR=old_raw; pre.PROCESSED_DIR=old_processed
        src=inp/'temperature'/f'{trial}_temperature.csv'
        # Older preprocessors intentionally drop unknown raw fields. Add an
        # observed-only extra column to the temporary processed test fixture.
        with src.open(newline='',encoding='utf-8-sig') as f:
            fixture=list(csv.DictReader(f))
        if 'extra_note' not in fixture[0]:
            for row in fixture: row['extra_note']='observed'
            write_csv(src,tuple(fixture[0]),fixture)
        original=src.read_bytes()
        def run(cfg=None,t=trial): return run_temperature(t,cfg,input_dir=inp,output_dir=out)
        def read(path):
            with Path(path).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
        base=run(); b=base['trials'][0]
        check('baseline byte identity',Path(b['signal_csv']).read_bytes()==original)
        check('baseline counts and T0',b['input_samples']==b['output_samples']==80 and b['T0_after_C']==20.25)
        check('baseline provenance',all(r['generated']=='0' and r['source_left_index']==r['source_right_index'] for r in read(Path(b['report_json']).parent/'provenance.csv')))
        fcfg=sc.resolve_config({'profile':'moving_test','datasets':{'temperature':{'filtering':{'enabled':True,'method':'moving_average','phases':list(PHASES),'columns':['temp_C'],'window_samples':3,'max_relative_jitter':.05}}}})
        f=run(fcfg)['trials'][0]; fr=read(f['signal_csv'])
        check('filter reconstructs derived',f['rebuild_derived'] and not f['grid_changed'] and f['output_samples']==80)
        check('filtered temperature actually differs',any(float(a['temp_C'])!=float(b['temp_C']) for a,b in zip(fr,read(src))))
        check('filtered baseline consistent',all(close_num(float(r['T0_C']),statistics.mean(float(q['temp_C']) for q in fr if q['phase']=='temp_baseline')) for r in fr))
        rconfig=sc.resolve_config({'profile':'grid_test','datasets':{'temperature':{'resampling':{'enabled':True,'method':'linear','phases':['temp_contact'],'target_hz':8.,'max_gap_s':.3}}}})
        r=run(rconfig)['trials'][0]; rr=read(r['signal_csv']); pr=read(Path(r['report_json']).parent/'provenance.csv')
        check('upsample contact only',r['output_samples']==139 and r['generated']==59 and r['baseline_samples']==20)
        check('synthetic metadata blank',all(row['time_ms']=='' and row['extra_note']=='' for row,p in zip(rr,pr) if p['generated']=='1'))
        check('no endpoint extrapolation',float(rr[-1]['contact_time_s'])==14.75)
        check('unselected baseline identical',rr[:20]==read(src)[:20])
        check('source preserved',src.read_bytes()==original)
        check('repeat creates new run',run()['root']!=base['root'])
        missing=run(t='NOT_FOUND'); check('missing trial explicit fail',missing['fail']==1 and not list(missing['root'].rglob('*_temperature.csv')))
        # Create a stale/invalid derived value; baseline must not silently fix it.
        bad=read(src); bad[0]['T0_C']='999'; write_csv(src,tuple(bad[0]),bad)
        check('stale derived rejected',run()['fail']==1)
        atomic_bytes(src,original)
        # Missing interior temperature can be filled only by explicit interpolation.
        bad=read(src); bad[25]['temp_C']=''; write_csv(src,tuple(bad[0]),bad)
        check('unfilled nonfinite rejected',run()['fail']==1)
        icfg=sc.resolve_config({'profile':'interp_test','datasets':{'temperature':{'interpolation':{'enabled':True,'method':'linear','phases':['temp_contact'],'columns':['temp_C'],'max_gap_s':.6}}}})
        ir=run(icfg)['trials'][0]
        check('explicit interpolation reconstructs',ir['status']!='FAIL' and ir['interpolated']==1 and ir['generated']==0 and ir['rebuild_derived'])
        atomic_bytes(src,original)
        check('all discovery',run_temperature('all',input_dir=inp,output_dir=out)['fail']==0)
        check('raw preserved',len(list(raw.glob('*.csv')))==1)
        # New P002: 5 s baseline + 20 s contact at 4 Hz. Retain legacy checks.
        trial20='FUTURE_020'; rows20=[]
        for i in range(100):
            rows20.append(dict(trial_id=trial20,time_ms=10000+i*250,arduino_time_us=10000000+i*250000,
                phase='temp_baseline' if i<20 else 'temp_contact',temp_C=20.+(i%2)*.5 if i<20 else 20.+(i-20)*.25,extra_note='observed'))
        write_csv(raw/f'{trial20}_temperature.csv',fields,rows20)
        try:
            pre.RAW_DIR=raw; pre.PROCESSED_DIR=inp/'temperature'; pre.preprocess_temperature(trial20)
        finally:
            pre.RAW_DIR=old_raw; pre.PROCESSED_DIR=old_processed
        src20=inp/'temperature'/f'{trial20}_temperature.csv'; bytes20=src20.read_bytes()
        b20=run(t=trial20)['trials'][0]; rr20=read(b20['signal_csv'])
        check('20s baseline identity and sample count',b20['input_samples']==b20['output_samples']==100 and b20['baseline_samples']==20 and b20['contact_samples']==80 and Path(b20['signal_csv']).read_bytes()==bytes20)
        check('20s T0 and observed endpoint',b20['T0_after_C']==20.25 and float(rr20[-1]['contact_time_s'])==19.75)
        r20=run(rconfig,t=trial20)['trials'][0]
        check('20s resampling no extrapolation',r20['output_samples']==179 and r20['generated']==79 and float(read(r20['signal_csv'])[-1]['contact_time_s'])==19.75)
        check('both temperature protocols supported',run_temperature('all',input_dir=inp,output_dir=out)['fail']==0 and src20.read_bytes()==bytes20)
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
        cfg=sc.load_config(args.config)
        result=run_temperature('all' if args.all else args.trial,cfg)
        return int(bool(result['fail']))
    except (ValueError,OSError,csv.Error) as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}')
        return 1


if __name__=='__main__':
    raise SystemExit(main())
