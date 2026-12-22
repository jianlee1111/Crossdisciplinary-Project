"""CDP 11-2: shared, read-only feature engine.
Install as src/feature_extraction/common.py (NOT signal_processing/common.py).
No label access, no fitting, no feature CSV export. Explicit validated handoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from collections import Counter
from types import MappingProxyType

import numpy as np
from src.kernels.core.configs import feature_config as fc, signal_config as sc
from src.kernels.core.src.signal_processing import common as sig, validate_signals as vs
from src.kernels.core.src.feature_extraction.time_axis import phase_microseconds, endpoint_indices

VERSION = 'common_feature_v3'
DEVELOPMENT_MODES = ('DEVELOPMENT_ALLOWLIST', 'PLANNED_TRAIN_DEVELOPMENT')
MAX_WINDOWS = 100_000
RUN_ARTIFACTS = ('run_config.json','run_summary.json','integration_summary.json','selection.json',
                 'input_manifest_before.csv','input_manifest_after_processing.csv','input_manifest_after_validation.csv')
VALIDATION_ARTIFACTS = ('signal_validation.csv','phase_readiness.csv','issues.csv','validation_summary.json','validated_runs.json')

class FeatureError(ValueError):
    """Broken input contract; stop the run rather than emit features."""

class Unavailable(ValueError):
    """A valid input cannot support a particular feature."""


def require(ok, message):
    if not ok:
        raise FeatureError(message)


def available(ok, message):
    if not ok:
        raise Unavailable(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    obj = json.loads(data.decode('utf-8-sig'), object_pairs_hook=fc.unique_pairs, parse_constant=fc.invalid_constant)
    require(isinstance(obj,dict),'Expected JSON object')
    return obj


def read_checked(path, expected):
    data = Path(path).read_bytes()
    require(digest(data)==expected, f'Artifact SHA256 mismatch: {path}')
    return data


def indexed(rows, keys):
    result={}
    for row in rows:
        k=tuple(row[c] for c in keys)
        require(k not in result,f'Duplicate record: {k}')
        result[k]=row
    return result


def readonly(a):
    a=np.asarray(a)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Handoff:
    path: Path
    run_dir: Path
    validation_dir: Path
    source_dir: Path
    config_sha256: str
    trial_ids: tuple
    selection_mode: str
    signal_config: dict
    records: dict
    readiness: dict
    artifact_hashes: dict
    signal_handoff_version: str
    experiment_context: dict | None = None

    def context_binding(self):
        """Reference only: never pass labels or metadata fields into X."""
        path=self.run_dir/'experiment_context.json'
        return dict(signal_handoff_version=self.signal_handoff_version,
                    experiment_context_path=str(path) if self.experiment_context is not None else None,
                    experiment_context_sha256=self.artifact_hashes[path] if self.experiment_context is not None else None,
                    context_verified_trial_count=sum(r['context_status']=='VERIFIED_LINKS' for r in self.experiment_context['rows']) if self.experiment_context is not None else 0)

    def recheck(self):
        """Recheck all bound files, including those not requested by a profile."""
        for p,h in self.artifact_hashes.items():
            read_checked(p,h)
        if self.experiment_context is not None:
            ctx=self.experiment_context
            vs.ensure_metadata_idle(ctx['metadata_path'])
            require(vs.metadata_snapshot(ctx['metadata_path'],list(self.trial_ids),ctx['allowlist_path'])==ctx['input_sha256'],
                    'Experiment metadata changed since signal processing; create a new signal run')


def load_handoff(path, *, optimization=False):
    """Only accept a complete integrated run; no latest-run discovery.
    optimization=True requires a verified planned-train scope or recorded
    development allowlist. Neither proves group independence. Legacy v1
    remains readable without claiming verified experiment context.
    """
    path=Path(path).resolve(); payload=path.read_bytes(); h=json_bytes(payload)
    root=Path(h['signal_run_dir']).resolve(); vr=Path(h['validation_dir']).resolve()
    version=h['version']; v2=version=='signal_main_v2'
    require(version in ('signal_main_v1','signal_main_v2') and path==root/'feature_handoff.json','Invalid handoff identity/version')
    require(h['complete_scope'] is True and h['status'] in ('PASS','WARN'),'Handoff not complete/valid')
    ids=h['trial_ids']; datasets=tuple(sc.DATASETS)
    require(type(ids) is list and bool(ids) and all(type(t) is str and sig.safe_trial_id(t)==t for t in ids),'Invalid trial scope')
    require(len({t.casefold() for t in ids})==len(ids),'Duplicate trial IDs')
    require(set(h['datasets'])==set(datasets) and len(h['datasets'])==len(datasets),'Incomplete dataset scope')
    expected={root/n for n in RUN_ARTIFACTS}|{vr/n for n in VALIDATION_ARTIFACTS}
    if v2: expected.add(root/'experiment_context.json')
    else: require(not (root/'experiment_context.json').exists() and 'experiment_context_path' not in h,'Legacy handoff cannot contain v2 context')
    raw=h['artifact_sha256']; hashes={Path(p).resolve():v for p,v in raw.items()}
    require(len(hashes)==len(raw) and set(hashes)==expected,'Handoff artifact inventory mismatch')
    files={p:read_checked(p,k) for p,k in hashes.items()}
    cfgdoc=json_bytes(files[root/'run_config.json']); cfg=cfgdoc['config']; dh=sc.config_hash(cfg)
    require(dh==h['config_sha256']==cfgdoc['config_sha256'],'Signal config hash mismatch')
    require(cfgdoc['scope']=='integrated' and cfgdoc['trial_ids']==ids and cfgdoc['common_version']==sig.VERSION,'Run scope/engine mismatch')
    require(cfgdoc['version']==version and (cfgdoc.get('orchestrator_version')=='signal_main_v2')==v2,'Signal orchestrator version mismatch')
    source=Path(cfgdoc['input_dir']).resolve()
    summary=json_bytes(files[vr/'validation_summary.json']); integration=json_bytes(files[root/'integration_summary.json'])
    require(summary['complete_scope'] is True and summary['status'] in ('PASS','WARN') and summary['fail_events']==0,'Validation not complete')
    require(summary['trial_ids']==sorted(ids) and summary['config_sha256']==dh and [Path(p).resolve() for p in summary['selected_runs']]==[root],'Validation scope mismatch')
    require(integration['complete_scope'] is True and integration['feature_handoff_ready'] is True and integration['integration_failure_events']==0,'Integration failed')
    require(integration['config_sha256']==dh and integration['trial_ids']==ids and integration['status']==h['status'] and Path(integration['validation_dir']).resolve()==vr,'Integration identity mismatch')
    sel=json_bytes(files[root/'selection.json']); mode=h['selection_mode']
    require(integration['version']==version,'Integration version mismatch')
    modes=('DEVELOPMENT_ALLOWLIST','ALL_OR_SINGLE_NOT_HOLDOUT_SAFE')+ (('PLANNED_TRAIN_DEVELOPMENT',) if v2 else ())
    require(mode==sel['mode']==integration['selection_mode'] and mode in modes and sel['trial_ids']==ids,'Selection mismatch')
    require(not optimization or mode in DEVELOPMENT_MODES,'Optimization requires a pre-reserved development scope')
    context=None
    if v2:
        cp=root/'experiment_context.json'
        require(Path(h['experiment_context_path']).resolve()==cp and h['experiment_context_sha256']==hashes[cp],'Experiment context binding mismatch')
        context=json_bytes(files[cp])
        require(context['trial_ids']==ids and context['selection_mode']==mode,'Experiment context scope mismatch')
        require(vs.check_context(root,ids)==context,'Experiment context replay mismatch')
        require([r['trial_id'] for r in context['rows']]==ids,'Experiment context trial inventory mismatch')
        if mode=='PLANNED_TRAIN_DEVELOPMENT':
            require(all(r['context_status']=='VERIFIED_LINKS' and r['planned_split']=='train' for r in context['rows']),'Unverified planned-train scope')
        for p,k in context['input_sha256'].items():
            if k is not None:
                p=Path(p).resolve(); require(p not in hashes or hashes[p]==k,'Context digest conflict'); hashes[p]=k
    if mode=='DEVELOPMENT_ALLOWLIST':
        dev=Path(sel['development_source']).resolve(); dbytes=read_checked(dev,sel['development_sha256']); headers,rows=vs.parse_csv(dbytes)
        require('trial_id' in headers and set(ids)<={r['trial_id'].strip() for r in rows},'Trial outside development allowlist')
        for column in ('split','planned_split'):
            if column in headers:
                require(all(r[column].strip().lower() in {'train','training','valid','validation','val','development','dev'} for r in rows),'Non-development split in allowlist')
        hashes[dev]=digest(dbytes)
    manifests=json_bytes(files[vr/'validated_runs.json'])['runs']
    require(len(manifests)==1,'Expected one validated integrated run')
    m=manifests[0]
    require(Path(m['run_dir']).resolve()==root and Path(m['input_dir']).resolve()==source and m['scope']=='integrated' and m['config_sha256']==dh and m['trial_ids']==ids,'Validated manifest mismatch')
    mp={Path(p).resolve():v for p,v in m['manifest_hashes'].items()}
    expected_manifest={root/'run_config.json',root/'run_summary.json',root/'material_pair_summary.csv'}|{root/f'{mod}_summary.csv' for mod in sc.MODALITIES}
    if v2: expected_manifest.update((root/'experiment_context.json',root/'selection.json'))
    require(set(mp)==expected_manifest and m['manifest_sha256']==mp[root/'run_config.json'],'Manifest inventory mismatch')
    for p,k in mp.items():
        require(p not in hashes or hashes[p]==k,'Manifest digest conflict'); read_checked(p,k); hashes[p]=k
    _,rows=vs.parse_csv(files[vr/'signal_validation.csv']); records=indexed(rows,('trial_id','dataset'))
    require(set(records)=={(t,d) for t in ids for d in datasets},'Missing or extra validation record')
    counts=Counter(r['status'] for r in rows)
    require(not counts['FAIL'] and summary['counts']=={s:counts[s] for s in ('PASS','WARN','FAIL')} and summary['validated_outputs']==len(rows),'Validation counts mismatch')
    _,pr=vs.parse_csv(files[vr/'phase_readiness.csv']); readiness=indexed(pr,('trial_id','dataset','phase'))
    require(set(readiness)=={(t,d,p) for t in ids for d in datasets for p in sc.DATASETS[d]['phases']},'Phase readiness scope mismatch')
    for (t,d),r in records.items():
        s=sc.DATASETS[d]; name=f'{t}{s["suffix"]}'; dest=root/s['folder']/name; src=source/s['folder']/name; rep=root/'_reports'/d/t
        require(r['status'] in ('PASS','WARN') and r['config_sha256']==dh and Path(r['run_dir']).resolve()==root and Path(r['signal_csv']).resolve()==dest.resolve(),'Invalid dataset validation record')
        for p,k in ((dest,'output_sha256'),(src,'source_sha256'),(rep/'provenance.csv','provenance_sha256'),(rep/'processing.json','processing_report_sha256')):
            p=p.resolve(); require(p not in hashes or hashes[p]==r[k],'Conflicting digest'); hashes[p]=r[k]
    hashes[path]=digest(payload)
    hand=Handoff(path,root,vr,source,dh,tuple(ids),mode,cfg,records,readiness,hashes,version,context)
    hand.recheck()
    return hand


@dataclass(frozen=True)
class Phase:
    trial_id: str
    dataset: str
    phase: str
    t: np.ndarray  # seconds since first observation of original phase
    absolute_time: np.ndarray
    columns: dict
    row_indices: np.ndarray
    segment_id: np.ndarray
    generated: np.ndarray
    interpolated: np.ndarray  # any measured channel interpolated on row
    gaps: tuple  # right indices of breaks, local to phase/window
    median_dt: float | None
    max_jitter: float | None
    fft_status: str
    fft_reasons: str
    review: tuple
    source_sha256: str
    output_sha256: str
    provenance_sha256: str
    window_id: str | None = None
    window_bounds: tuple | None = None
    upstream_fft_min_samples: int = 32
    upstream_fft_max_jitter: float = .05


def build_phase(*, trial_id,dataset,phase,t,columns,rows,segments,generated,interpolated,
                fft_status='NOT_SCREENED',fft_reasons='',review=(),gap_factor=3.,
                source_sha256='',output_sha256='',provenance_sha256='',relative=None,
                window_id=None,window_bounds=None,upstream_fft_min_samples=32,upstream_fft_max_jitter=.05):
    t=np.asarray(t,dtype=float); sig.validate_timestamps(t)
    seg=np.asarray(segments,dtype=int); n=len(t)
    require(len(seg)==len(rows)==len(generated)==len(interpolated)==n,'Phase length mismatch')
    require(all(len(v)==n for v in columns.values()),'Column length mismatch')
    require(np.all(np.diff(seg)>=0),'Segment order mismatch')
    info=sig.sampling_info(t,gap_factor)
    gaps=tuple(sorted(set(map(int,sig.gap_indices(t,gap_factor)))|set(map(int,np.flatnonzero(np.diff(seg)!=0)+1))))
    return Phase(trial_id,dataset,phase,readonly(t-t[0] if relative is None else np.asarray(relative,float)),readonly(t),
        MappingProxyType({k:readonly(np.asarray(v,float)) for k,v in columns.items()}),readonly(np.asarray(rows,int)),readonly(seg),
        readonly(np.asarray(generated,bool)),readonly(np.asarray(interpolated,bool)),gaps,info['median_dt_s'],info['max_relative_jitter'],
        fft_status,fft_reasons,tuple(review),source_sha256,output_sha256,provenance_sha256,window_id,window_bounds,upstream_fft_min_samples,upstream_fft_max_jitter)


def load_phases(handoff,trial,dataset,config=None):
    """Read only validated signal CSV plus its row provenance. No labels."""
    cfg=fc.resolve_config() if config is None else config; fc.validate_config(cfg)
    require((trial,dataset) in handoff.records,'Trial/dataset outside validated scope')
    spec=sc.DATASETS[dataset]; r=handoff.records[trial,dataset]
    path=handoff.run_dir/spec['folder']/f'{trial}{spec["suffix"]}'
    rep=handoff.run_dir/'_reports'/dataset/trial
    fields,rows=vs.parse_csv(read_checked(path,r['output_sha256'])); pf,prov=vs.parse_csv(read_checked(rep/'provenance.csv',r['provenance_sha256']))
    report=json_bytes(read_checked(rep/'processing.json',r['processing_report_sha256']))
    required={'trial_id','phase',spec['timestamp'],*spec['measured_columns'],*spec['derived_columns']}
    if dataset=='stiffness': required|={'time_gap_ms','robot_time_ms'}
    require(required<=set(fields) and len(rows)==len(prov)==int(r['output_samples']),'Signal schema/count mismatch')
    require(all(z['trial_id']==trial for z in rows),'Trial ID mismatch')
    def numeric(c): return np.array([float(z[c]) if z[c].strip() else np.nan for z in rows])
    t=numeric(spec['timestamp'])/spec['timestamp_divisor']; sig.validate_timestamps(t)
    p=np.array([z['phase'] for z in rows]); spans=sig.phase_segments(p,spec['phases'])
    require({'output_index','phase','segment_id','signal_time_s','generated','source_left_index','source_right_index'}<=set(pf),'Provenance fields missing')
    require(all(int(z['output_index'])==i and z['phase']==p[i] and math.isclose(float(z['signal_time_s']),t[i],abs_tol=1e-9,rel_tol=0) for i,z in enumerate(prov)),'Provenance row mismatch')
    segment=np.array([int(z['segment_id']) for z in prov]); require(np.all(np.diff(segment)>=0),'Segment order mismatch')
    ic=[c for c in pf if c.startswith('interpolated_')]; require(set(ic)=={'interpolated_'+c for c in spec['measured_columns']},'Interpolation provenance missing')
    require(all(z[c] in ('0','1') for z in prov for c in ['generated',*ic]),'Invalid provenance flag')
    generated=np.array([z['generated']=='1' for z in prov]); inter=np.array([any(z[c]=='1' for c in ic) for z in prov])
    # Only registry-approved sensor columns; no arbitrary extra metadata.
    values={c:numeric(c) for c in required-{'trial_id','phase',spec['timestamp']}}
    require(all(np.isfinite(values[c]).all() for c in spec['measured_columns']),'Nonfinite measured signal in validated data')
    if 'piezo_ac' in fields and dataset=='content': values['piezo_ac']=numeric('piezo_ac')
    output={}; gf=min(cfg['diagnostics']['gap_factor'],handoff.signal_config['diagnostics']['gap_factor'])
    for ph,a,b in spans:
        pr=handoff.readiness[trial,dataset,ph]; require(int(pr['samples'])==b-a,'Phase count mismatch')
        notes=[]
        if r['status']=='WARN': notes.append('Upstream dataset WARN retained; inspect processing report')
        if pr['time_domain_status']=='REVIEW': notes.append('Upstream time-domain review')
        if any(generated[a:b]): notes.append('Generated signal samples present')
        if any(inter[a:b]): notes.append('Interpolated measured values present')
        relative=phase_microseconds([z[spec['timestamp']] for z in rows[a:b]]) if dataset=='temperature' else None
        output[ph]=build_phase(trial_id=trial,dataset=dataset,phase=ph,t=t[a:b],relative=relative,columns={c:v[a:b] for c,v in values.items()},rows=np.arange(a,b),segments=segment[a:b],generated=generated[a:b],interpolated=inter[a:b],fft_status=pr['fft_grid_status'],fft_reasons=pr['fft_review_reasons'],review=notes,gap_factor=gf,source_sha256=r['source_sha256'],output_sha256=r['output_sha256'],provenance_sha256=r['provenance_sha256'],upstream_fft_min_samples=handoff.signal_config['diagnostics']['fft_min_samples'],upstream_fft_max_jitter=handoff.signal_config['diagnostics']['fft_max_relative_jitter'])
    return output


def finite(x):
    x=np.asarray(x,dtype=float); available(x.size>0 and np.isfinite(x).all(),'Empty/nonfinite feature input'); return x


def vector(x):
    x=finite(x); available(x.ndim in (1,2),'Invalid signal dimensions')
    return np.linalg.norm(x,axis=1) if x.ndim==2 and x.shape[1]>1 else x.reshape(-1)


def rms(x):
    x=finite(x); scale=float(np.max(np.abs(x)))
    return 0. if scale==0 else float(scale*np.sqrt(np.mean((x/scale)**2)))


def slope(x,y):
    x,y=finite(x).reshape(-1),finite(y).reshape(-1)
    available(len(x)==len(y) and len(x)>=2 and np.ptp(x)>0,'Insufficient samples or constant predictor')
    xc=x-x.mean(); yc=y-y.mean(); return float(np.dot(xc,yc)/np.dot(xc,xc))


def correlation(x,y):
    x,y=finite(x).reshape(-1),finite(y).reshape(-1)
    available(len(x)==len(y) and len(x)>=3 and np.ptp(x)>0 and np.ptp(y)>0,'Constant signal or insufficient paired samples')
    return float(np.corrcoef(x,y)[0,1])


def adjacent(p,x):
    x=finite(x); available(x.ndim==1 and len(x)==len(p.t),'Adjacent input length mismatch')
    good=np.ones(len(x)-1,dtype=bool)
    for i in p.gaps: good[i-1]=False
    available(good.any(),'No observed adjacent interval outside gaps')
    return np.diff(p.t)[good],np.diff(x)[good],good


def integral(p,x):
    x=finite(x); dt,_,good=adjacent(p,x)
    return float(np.sum(dt*(x[:-1][good]+x[1:][good])/2))


def divide(a,b):
    available(math.isfinite(a) and math.isfinite(b) and b!=0,'Zero/nonfinite denominator or numerator')
    return a/b


def point(p,x,target,tol=1e-6):
    x=finite(x); t=p.t; available(len(t)==len(x) and math.isfinite(target),'Invalid point request')
    exact=endpoint_indices(t,target,tol)
    if len(exact): return float(x[exact[np.argmin(abs(t[exact]-target))]]),False
    j=int(np.searchsorted(t,target)); available(0<j<len(t),f'{target:g}s not bracketed; observed end={t[-1]:.6g}s; no extrapolation')
    available(j not in p.gaps,'Requested time lies in a gap/segment boundary')
    return float(x[j-1]+(x[j]-x[j-1])*(target-t[j-1])/(t[j]-t[j-1])),True


def spectrum(p,x,diagnostics):
    x=finite(x); n=len(p.t)
    available(p.fft_status=='READY',f'Upstream FFT grid not READY: {p.fft_reasons or p.fft_status}')
    available(not p.gaps and len(np.unique(p.segment_id))==1,'FFT crosses gap or segment')
    available(n>=max(diagnostics['fft_min_samples'],p.upstream_fft_min_samples) and p.median_dt is not None and p.max_jitter<=min(diagnostics['fft_max_relative_jitter'],p.upstream_fft_max_jitter)+1e-12,'FFT sample/jitter condition not met')
    available(len(x)==n,'FFT input length mismatch'); x=x.reshape(n,-1); centered=x-x.mean(axis=0)
    available(np.any(centered!=0),'No AC variation for spectrum')
    power=np.sum(np.abs(np.fft.rfft(centered*np.hanning(n)[:,None],axis=0))**2,axis=1)
    if n%2==0: power[1:-1]*=2
    else: power[1:]*=2
    hz=np.fft.rfftfreq(n,p.median_dt)[1:]; power=power[1:]
    available(np.isfinite(power).all() and power.sum()>0,'Invalid/zero spectral power')
    return hz,power/power.sum()


def slice_phase(p,a,b,*,window_id=None,bounds=None,gap_factor=3.):
    child=build_phase(trial_id=p.trial_id,dataset=p.dataset,phase=p.phase,t=p.absolute_time[a:b],columns={c:v[a:b] for c,v in p.columns.items()},rows=p.row_indices[a:b],segments=p.segment_id[a:b],generated=p.generated[a:b],interpolated=p.interpolated[a:b],fft_status=p.fft_status,fft_reasons=p.fft_reasons,review=p.review,gap_factor=gap_factor,source_sha256=p.source_sha256,output_sha256=p.output_sha256,provenance_sha256=p.provenance_sha256,relative=p.t[a:b],window_id=window_id,window_bounds=bounds,upstream_fft_min_samples=p.upstream_fft_min_samples,upstream_fft_max_jitter=p.upstream_fft_max_jitter)
    return replace(child,gaps=tuple(sorted(set(child.gaps)|{i-a for i in p.gaps if a<i<b})))


def generate_windows(p,plan,diagnostics):
    """Half-open time windows, segment-local. Last sample + local median dt is
    a nominal coverage boundary, not a generated measurement. Drop partial tail.
    Keep original phase-relative timestamps and zero-based signal row indices.
    """
    require((p.dataset,p.phase)==(plan['dataset'],plan['phase']),'Window plan/phase mismatch')
    width=float(plan['duration_s']); overlap=float(plan['overlap']); step=width*(1-overlap)
    require(math.isfinite(width) and width>0 and math.isfinite(step) and step>0 and 0<=overlap<1,'Invalid window plan')
    tol=min(diagnostics['endpoint_tolerance_s'],width*1e-6,step*1e-6); windows=[]; attempted=0
    for a,b in sig.blocks(len(p.t),p.gaps):
        t=p.t[a:b]
        if len(t)<2: continue
        dt=float(np.median(np.diff(t))); coverage=float(t[-1]+dt)
        count=max(0,math.floor((coverage-t[0]-width+tol)/step)+1)
        attempted+=count; require(attempted<=MAX_WINDOWS,'Window plan exceeds safety limit')
        for i in range(count):
            lo=float(t[0]+i*step); hi=lo+width
            left=a+int(np.searchsorted(t,lo-tol)); right=a+int(np.searchsorted(t,hi-tol))
            if right-left<2: continue
            # A complete nominal interval must actually have nearby observations
            # at both ends; do not silently accept a sparse/partial window.
            if p.t[left]-lo>dt+tol or hi-p.t[right-1]>dt+tol: continue
            w=slice_phase(p,left,right,window_id=f'{plan["id"]}:{len(windows)}',bounds=(lo,hi),gap_factor=diagnostics['gap_factor'])
            if not w.gaps: windows.append(w)
    return windows


def provenance(p,columns,role):
    return dict(dataset=p.dataset,phase=p.phase,role=role,columns=list(columns),samples=len(p.t),
        start_s=float(p.t[0]),end_s=float(p.t[-1]),first_signal_row=int(p.row_indices[0]),last_signal_row=int(p.row_indices[-1]),
        segments=sorted(set(map(int,p.segment_id))),gap_right_signal_rows=[int(p.row_indices[i]) for i in p.gaps],
        generated_rows=int(p.generated.sum()),interpolated_rows_any_channel=int(p.interpolated.sum()),
        signal_sha256=p.output_sha256,source_sha256=p.source_sha256,provenance_sha256=p.provenance_sha256,
        window_id=p.window_id,window_bounds=p.window_bounds)


def calculate(f,inputs,diagnostics):
    """Registry operation dispatcher. Inputs include reference dependencies;
    reference values are already reflected in validated corrected columns."""
    p,mat=inputs[0]; x=vector(mat); t=p.t; op=f.operation; notes=[]
    if op in ('mean','std','rms','peak','range','max','ac_rms'):
        funcs={'mean':np.mean,'std':np.std,'rms':rms,'peak':lambda v:np.max(abs(v)),
               'range':np.ptp,'max':np.max,'ac_rms':lambda v:rms(v-v.mean())}; val=funcs[op](x)
    elif op=='pair_slope': val=slope(mat[:,1],mat[:,0])
    elif op=='pair_corr': val=correlation(mat[:,0],mat[:,1])
    elif op=='last': val=x[-1]
    elif op=='delta': val=x[-1]-x[0]
    elif op=='slope': val=slope(t,x)
    elif op in ('diff_rms','max_rate'):
        dt,dx,_=adjacent(p,x); val=rms(dx) if op=='diff_rms' else np.max(abs(dx/dt))
    elif op in ('auc','energy'): val=integral(p,x if op=='auc' else x*x)
    elif op in fc.MULTI_INPUT:
        p2,mat2=inputs[1]; y=vector(mat2)
        if op=='energy_ratio': val=divide(integral(p,x*x),integral(p2,y*y))
        elif op=='ac_power_ratio': val=divide(float(np.var(x)),float(np.var(y)))
        else: val=x.mean()-y.mean()
    elif op=='point':
        val,estimated=point(p,x,f.params[0],diagnostics['endpoint_tolerance_s'])
        if estimated: notes.append('Local linear bracket estimate; no extrapolation')
    elif op=='window_slope':
        lo,hi=f.params; eps=diagnostics['endpoint_tolerance_s']; mask=(t>=lo-eps)&(t<=hi+eps); z=t[mask]
        available(len(z)>=f.min_samples and p.median_dt is not None,'Insufficient slope-window samples')
        tolerance=diagnostics['slope_endpoint_intervals']*p.median_dt
        available(z[0]-lo<=tolerance+eps and hi-z[-1]<=tolerance+eps,'Slope window coverage insufficient')
        if z[0]>lo+eps or z[-1]<hi-eps: notes.append(f'Observed slope window [{z[0]:.6g},{z[-1]:.6g}]s, not exact endpoints')
        val=slope(z,x[mask])
    elif op=='last_mean':
        width=f.params[0]; available(p.median_dt is not None and t[-1]-t[0]+p.median_dt>=width-diagnostics['endpoint_tolerance_s'],'Insufficient final window duration')
        v=x[t>=t[-1]-width]; available(len(v)>=f.min_samples,'Insufficient final-window samples'); val=v.mean()
    elif op.startswith('fft_'):
        hz,power=spectrum(p,mat,diagnostics)
        if op=='fft_peak': val=hz[np.argmax(power)]
        elif op=='fft_centroid': val=np.dot(hz,power)
        elif op=='fft_entropy':
            q=power[power>0]; available(len(power)>1,'Entropy requires multiple bins'); val=-np.sum(q*np.log(q))/np.log(len(power))
        else:
            lo,hi=f.params; available(hi<=.5/p.median_dt+1e-9,'Band exceeds observed Nyquist'); mask=(hz>=lo)&(hz<hi); available(mask.any(),'No FFT bin in requested band'); val=power[mask].sum()
        notes.append('Provisional spectrum; physical bandwidth/aliasing not established')
    elif op=='decay':
        available(not p.gaps and p.median_dt is not None and p.max_jitter<=min(diagnostics['fft_max_relative_jitter'],p.upstream_fft_max_jitter)+1e-12,'Decay requires contiguous near-uniform samples')
        width=f.params[0]; eps=diagnostics['endpoint_tolerance_s']; centered=x-x.mean(); centers=[]; logs=[]
        for i in range(int(math.floor((t[-1]-t[0]+p.median_dt+eps)/width))):
            lo=t[0]+i*width; hi=lo+width; mask=(t>=lo-eps)&(t<hi-eps)
            if mask.sum()<max(3,int(.8*width/p.median_dt)): continue
            v=rms(centered[mask]); available(v>0,'Zero envelope RMS'); centers.append((lo+hi)/2); logs.append(math.log(v))
        available(len(centers)>=3,'Fewer than three complete decay bins'); val=slope(centers,logs); notes.append('Exploratory log RMS envelope, not physical decay constant')
    else: raise FeatureError(f'Unsupported operation: {op}')
    available(math.isfinite(float(val)),'Nonfinite calculated feature'); return float(val),notes


@dataclass(frozen=True)
class FeatureResult:
    trial_id: str
    key: str
    value: float | None
    status: str
    reason: str
    unit: str
    dependencies: tuple
    window_id: str | None = None


def evaluate(trial,f,loaded,config,*,window=None):
    """loaded = {dataset: {phase: Phase}}; missing dependency -> BLOCKED.
    Integrity errors must be handled before this call, not swallowed as missing.
    """
    d=config['diagnostics']; deps=[]; notes=[]; inputs=[]
    def result(value,status,why):
        return FeatureResult(trial,fc.feature_key(f),value,status,why,f.unit,tuple(deps),window.window_id if window is not None else None)
    if f.operation=='deferred': return result(None,'DEFERRED',f.note)
    try:
        if window is not None:
            available(fc.window_eligible(f) and (window.dataset,window.phase)==(f.requirements[0].dataset,f.requirements[0].phase),'Window incompatible feature')
        for i,r in enumerate(f.requirements):
            p=window if i==0 and window is not None else loaded.get(r.dataset,{}).get(r.phase)
            available(p is not None,f'Missing dependency {r.dataset}/{r.phase}')
            require(p.trial_id==trial and (p.dataset,p.phase)==(r.dataset,r.phase),'Cross-trial/dataset feature dependency')
            deps.append(provenance(p,r.columns,fc.dependency_role(f,i)))
            available(all(c in p.columns for c in r.columns),'Missing required signal column')
            mat=finite(np.column_stack([p.columns[c] for c in r.columns])); available(len(mat)>=fc.required_samples(f,i,config),'Insufficient required samples')
            notes.extend(p.review)
            if p.gaps: notes.append('Gaps/segment breaks: observed-only calculation; review coverage')
            if r.dataset=='stiffness' and any(c.startswith('gripper_') for c in r.columns):
                gap=p.columns.get('time_gap_ms'); available(gap is not None and np.isfinite(gap).all() and np.max(abs(gap))<=sc.DATASETS['stiffness']['matching_gap_ms'],'Invalid/excessive robot matching gap')
            inputs.append((p,mat))
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            value,extra=calculate(f,inputs,d)
        notes.extend(extra)
        if f.note and f.operation!='point': notes.append(f.note)
        return result(value,'REVIEW' if notes else 'READY','; '.join(dict.fromkeys(notes)) or 'Calculation conditions met')
    except (Unavailable,FloatingPointError) as exc:
        return result(None,'BLOCKED','; '.join(dict.fromkeys([str(exc),*notes])))


def load_trial(handoff,trial,config):
    """Load all datasets needed by the selected modalities, keeping references."""
    require(trial in handoff.trial_ids,'Unknown trial')
    needed={r.dataset for f in fc.selected_features(config) for r in f.requirements}
    return {d:load_phases(handoff,trial,d,config) for d in sc.DATASETS if d in needed}


def preview(handoff,config,*,trial=None,calculate_values=False):
    """Read-only smoke test; optional in-memory trial and window calculations."""
    fc.validate_config(config); ids=handoff.trial_ids if trial is None else (trial,); counts=Counter(); window_counts=Counter(); datasets=0
    features=fc.selected_features(config)
    for tid in ids:
        loaded=load_trial(handoff,tid,config); datasets+=len(loaded)
        if calculate_values:
            for f in features: counts[evaluate(tid,f,loaded,config).status]+=1
        for plan in config['windows']:
            wins=generate_windows(loaded[plan['dataset']][plan['phase']],plan,config['diagnostics']); window_counts['windows']+=len(wins)
            if calculate_values:
                for w in wins:
                    for k in plan['features']: window_counts[evaluate(tid,fc.FEATURE_REGISTRY[k],loaded,config,window=w).status]+=1
    handoff.recheck()
    return dict(trials=len(ids),datasets=datasets,feature_config_sha256=fc.config_hash(config),status_counts=dict(counts),window_counts=dict(window_counts))


def self_test():
    from src.kernels.core.src.signal_processing import signal_main as sm
    checks=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    def rejects(name,fn,errors=(ValueError,OSError)):
        try: fn()
        except errors: check(name,True)
        else: check(name,False)
    def phase(t,x,*,dataset='content',name='shake',segments=None,columns=None,fft='READY'):
        n=len(t)
        return build_phase(trial_id='FUTURE_042',dataset=dataset,phase=name,t=t,columns=columns or {'piezo':x},rows=np.arange(n),segments=np.zeros(n,int) if segments is None else segments,generated=np.zeros(n,bool),interpolated=np.zeros(n,bool),fft_status=fft)
    cfg=fc.resolve_config(); d=cfg['diagnostics']; ext=fc.resolve_config({'profile':'extended_v1','feature_set':'extended'})
    check('RMS and population standard deviation', math.isclose(rms([3,4]),math.sqrt(12.5)) and np.std([1,3])==1)
    check('OLS slope and Pearson correlation',math.isclose(slope([0,1,2],[1,3,5]),2) and math.isclose(correlation([1,2,3],[3,2,1]),-1))
    rejects('constant predictor blocked',lambda:slope([1,1],[2,3]))
    rejects('constant correlation blocked',lambda:correlation([1,1,1],[1,2,3]))
    rejects('zero denominator blocked',lambda:divide(1,0))
    p=phase([0,1,2,10,11],[2]*5)
    check('gap excluded from integral',p.gaps==(3,) and integral(p,np.ones(5)*2)==6)
    check('gap excluded from adjacent differences',len(adjacent(p,np.arange(5))[0])==3)
    rejects('point inside gap blocked',lambda:point(p,np.arange(5),5))
    check('inclusive microsecond endpoint',point(phase([0,5.000001,6],[0,1,2]),[0,1,2],5)==(1.,False))
    check('phase clock exact before conversion', np.array_equal(phase_microseconds(['243000000','252999999','258000001']),[0.,9.999999,15.000001]))
    check('point interpolation tracked',point(p,np.arange(5),1.5)==(1.5,True))
    rejects('point extrapolation blocked',lambda:point(p,np.arange(5),12))
    s=phase(np.arange(10)/10,np.ones(10),segments=[0]*5+[1]*5)
    check('provenance boundary excluded despite uniform time',s.gaps==(5,) and math.isclose(integral(s,np.ones(10)),.8))
    t=np.arange(500)/500; x=np.sin(2*np.pi*25*t); p=phase(t,x)
    hz,power=spectrum(p,np.column_stack([x,2*x]),d)
    check('axis power summed and normalized',math.isclose(hz[np.argmax(power)],25) and math.isclose(power.sum(),1))
    rejects('FFT upstream review blocked',lambda:spectrum(replace(p,fft_status='REVIEW'),x,d))
    rejects('FFT segment blocked',lambda:spectrum(s,np.ones(10),d))
    rejects('FFT constant blocked',lambda:spectrum(p,np.ones(500),d))
    rejects('stricter upstream FFT minimum retained',lambda:spectrum(replace(p,upstream_fft_min_samples=501),x,d))
    p2=phase(np.arange(100)/100,np.sin(2*np.pi*10*np.arange(100)/100))
    b=fc.FEATURE_REGISTRY['content.shake_band_50_150_fraction']
    check('FFT actual Nyquist checked',evaluate('FUTURE_042',b,{'content':{'shake':p2}},ext).status=='BLOCKED')
    plan=dict(id='test',dataset='content',phase='shake',duration_s=.2,overlap=.5,features=['content.shake_rms'])
    wins=generate_windows(p,plan,d)
    check('half-open overlapping windows',len(wins)==9 and all(len(w.t)==100 for w in wins) and wins[1].row_indices[0]==50)
    plan2=dict(plan,duration_s=.3,overlap=0)
    check('windows do not cross preserved boundaries',len(generate_windows(s,plan2,d))==2 and all(not w.gaps for w in generate_windows(s,plan2,d)))
    check('partial tail dropped',len(generate_windows(p,plan2,d))==3)
    f=fc.FEATURE_REGISTRY['content.shake_rms']; r=evaluate('FUTURE_042',f,{'content':{'shake':p}},cfg,window=wins[0])
    check('window retains signal row provenance',r.status=='REVIEW' and r.dependencies[0]['first_signal_row']==0 and r.dependencies[0]['last_signal_row']==99)
    check('missing dependency blocked without zero',evaluate('FUTURE_042',f,{},cfg).value is None)
    check('deferred feature remains blank',evaluate('FUTURE_042',fc.FEATURE_REGISTRY['stiffness.contact_onset_time'],{},ext).status=='DEFERRED')
    tp=phase(np.arange(60)/4,np.arange(60),dataset='temperature',name='temp_contact',columns={'delta_temp_C':np.arange(60)})
    ref=phase(np.arange(20)/4,np.ones(20),dataset='temperature',name='temp_baseline',columns={'temp_C':np.ones(20)})
    loaded={'temperature':{'temp_contact':tp,'temp_baseline':ref}}
    check('15 second endpoint unavailable at 14.75s',evaluate('FUTURE_042',fc.FEATURE_REGISTRY['temperature.deltaT15'],loaded,cfg).status=='BLOCKED')
    check('last observed temperature remains distinct',evaluate('FUTURE_042',fc.FEATURE_REGISTRY['temperature.deltaT_contact_end'],loaded,ext).value==59)
    check('observed late slope marked review',evaluate('FUTURE_042',fc.FEATURE_REGISTRY['temperature.slope_10_15'],loaded,cfg).status=='REVIEW')
    with tempfile.TemporaryDirectory(prefix='cdp_common_feature_') as td:
        root=Path(td); source=root/'processed'; out=root/'signals'; val=root/'validation'
        for tid in ('FUTURE_042','NEW_900'): vs._fixture(source,tid)
        original={p:p.read_bytes() for p in source.rglob('*.csv')}
        run=sm.run_signals('all',input_dir=source,output_dir=out,validation_dir=val)
        hp=run['root']/'feature_handoff.json'; hand=load_handoff(hp)
        check('integrated handoff accepted',len(hand.records)==12 and len(hand.trial_ids)==2)
        check('v2 context bound without target features',hand.signal_handoff_version=='signal_main_v2' and hand.context_binding()['context_verified_trial_count']==0 and hand.experiment_context['trial_ids']==list(hand.trial_ids))
        md=Path(hand.experiment_context['metadata_path']).parent; md.mkdir(exist_ok=True)
        pending=md/'.acquisition_pending.json'; pending.write_text('{}')
        try:
            rejects('pending context blocks handoff reload',lambda:load_handoff(hp))
            rejects('pending context blocks existing handoff recheck',hand.recheck)
        finally: pending.unlink()
        mp=Path(hand.experiment_context['metadata_path']); mp.write_text('trial_id\nFUTURE_042\n')
        try: rejects('new metadata invalidates previously absent binding',hand.recheck)
        finally: mp.unlink()
        cp=hand.run_dir/'experiment_context.json'; old=cp.read_bytes(); cp.write_bytes(old+b'\n')
        try: rejects('context artifact tampering rejected',lambda:load_handoff(hp))
        finally: cp.write_bytes(old)
        phases=load_trial(hand,'FUTURE_042',cfg)
        check('all six datasets loaded',set(phases)==set(sc.DATASETS))
        check('phase relative time and immutable arrays',phases['weight']['lift'].t[0]==0 and not phases['weight']['lift'].t.flags.writeable)
        check('no arbitrary metadata loaded','extra_note' not in phases['temperature']['temp_contact'].columns)
        results=[evaluate('FUTURE_042',f,phases,ext) for f in fc.selected_features(ext)]
        check('all 82 registered candidates dispatched',len(results)==82 and sum(r.status=='DEFERRED' for r in results)==7)
        check('feature values and statuses consistent',all((r.value is None)==(r.status in ('BLOCKED','DEFERRED')) for r in results))
        check('trial read-only preview',preview(hand,cfg,calculate_values=True)['trials']==2)
        wc=fc.resolve_config({'profile':'window_test','windows':[dict(plan,duration_s=.02)]})
        wp=preview(hand,wc,calculate_values=True)
        check('configured windows preview',wp['window_counts']['windows']>0 and wp['window_counts']['windows']==sum(wp['window_counts'].get(k,0) for k in ('READY','REVIEW','BLOCKED','DEFERRED')))
        ec=sc.resolve_config({'profile':'feature_engine_experiment','datasets':{'temperature':{'resampling':{'enabled':True,'method':'linear','phases':['temp_contact'],'target_hz':8.,'max_gap_s':.3}},'content':{'dc_removal':{'enabled':True,'method':'phase_mean','phases':['shake_stop']}}}})
        er=sm.run_signals('FUTURE_042',ec,input_dir=source,output_dir=out,validation_dir=val)
        eh=load_handoff(er['root']/'feature_handoff.json'); ep=load_trial(eh,'FUTURE_042',ext)
        check('experimental handoff and generated rows',len(ep['temperature']['temp_contact'].t)==79 and ep['temperature']['temp_contact'].generated.sum()==39)
        check('phase selective AC column preserved',np.isnan(ep['content']['shake'].columns['piezo_ac']).all() and np.isfinite(ep['content']['shake_stop'].columns['piezo_ac']).all())
        check('experimental extended preview',sum(preview(eh,ext,calculate_values=True)['status_counts'].values())==82)

        rejects('unrestricted run rejected for optimization',lambda:load_handoff(hp,optimization=True))
        dev=root/'development.csv'; dev.write_text('trial_id,split\nNEW_900,train\n',encoding='utf-8')
        dr=sm.run_signals('all',input_dir=source,output_dir=out,validation_dir=val,development_trials=dev)
        dh=dr['root']/'feature_handoff.json'; check('development allowlist verified',load_handoff(dh,optimization=True).trial_ids==('NEW_900',))
        dev.write_text('trial_id,split\nNEW_900,test\n',encoding='utf-8')
        rejects('changed development list rejected',lambda:load_handoff(dh,optimization=True))
        for title,path in [('signal CSV',run['root']/'content'/'FUTURE_042_content.csv'),('provenance',run['root']/'_reports'/'content'/'FUTURE_042'/'provenance.csv'),('validation report',hand.validation_dir/'phase_readiness.csv'),('processed source',source/'content'/'FUTURE_042_content.csv')]:
            old=path.read_bytes(); path.write_bytes(old+b'\n')
            rejects(title+' change rejected',lambda:load_handoff(hp)); path.write_bytes(old)
        check('source unchanged',all(p.read_bytes()==b for p,b in original.items()))
        check('restored handoff accepted',len(load_handoff(hp).records)==12)
    print(f'\nSelf-test PASS | {len(checks)} checks')
    for name in checks: print(f'  [PASS] {name}')
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true'); parser.add_argument('--handoff',type=Path)
    parser.add_argument('--config',type=Path); parser.add_argument('--extended',action='store_true')
    parser.add_argument('--trial'); parser.add_argument('--preview',action='store_true'); parser.add_argument('--optimization',action='store_true')
    args=parser.parse_args(argv)
    if args.self_test: return self_test()
    if args.handoff is None: parser.error('--handoff is required (or --self-test)')
    if args.config and args.extended: parser.error('Choose --config or --extended')
    try:
        config=fc.resolve_config({'profile':'extended_v1','feature_set':'extended'}) if args.extended else fc.load_config(args.config)
        hand=load_handoff(args.handoff,optimization=args.optimization)
        result=preview(hand,config,trial=args.trial,calculate_values=args.preview)
        print(f'=== CDP Common Feature Extraction | {config["profile"]} ===')
        print(f'Signal config SHA256: {hand.config_sha256}\nFeature config SHA256: {result["feature_config_sha256"]}')
        print(f'Trials: {result["trials"]} | Loaded datasets: {result["datasets"]} | Selection: {hand.selection_mode}')
        if args.preview: print('In-memory feature preview: '+json.dumps(result['status_counts'],sort_keys=True))
        print('Window checks: '+json.dumps(result['window_counts'],sort_keys=True))
        print('Input integrity: PASS | Read-only check; no feature CSV exported')
        if not args.optimization: print('[NOTE] Pilot/inspection only; not evidence of holdout isolation.')
        return 0
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}'); return 1


if __name__=='__main__':
    raise SystemExit(main())
