"""Separate frequency-domain candidate branch of signal_main (no training handoff).
Uses existing strict resample_block twice; no gap bridges or guard relaxation.
Welch spectra here are diagnostics, not replacement of registered FFT definitions.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from src.kernels.core.configs import signal_config as sc
from . import common as cm, temperature as io

VERSION='frequency_branch_v1'
PHASE_FIELDS=('trial_id','dataset','phase','status','reason','source_samples','segments','gaps','grid_samples','windows','window_coverage','rms_ratio_min','rms_ratio_max','psd_tv_max','peak_shift_hz_max','source_sha256')
SEG_FIELDS=('trial_id','dataset','phase','segment','source_start_row','source_end_row','source_samples','grid_samples','windows','status','reason','intermediate_hz','target_hz','aa_cutoff_hz')

def policy():
    return dict(sc.FREQUENCY_BRANCH, version=VERSION, anti_alias_order=cm.AA_ORDER, anti_alias_cutoff_fraction=cm.AA_CUTOFF_FRACTION, anti_alias_max_jitter=cm.AA_MAX_RELATIVE_JITTER)

def groups(ds):
    return {'acc':('ax','ay','az'),'gyro':('gx','gy','gz')} if ds=='material_imu' else {'piezo':('piezo',)}

def spectra(x, hz):
    n=int(hz*sc.FREQUENCY_BRANCH['window_s']); step=n//2
    cm.require(n>=32 and len(x)>=n,'Insufficient samples for complete Welch window')
    sig=cm.scipy_signal()
    f,p=sig.welch(x,fs=hz,window='hann',nperseg=n,noverlap=n-step,detrend='constant',scaling='density',axis=0)
    cm.require(np.isfinite(p).all() and np.all(p>=0),'Invalid PSD')
    return f,p,1+(len(x)-n)//step

def phase(t, values, ds):
    """Return candidate grids, per-segment diagnostics and a weighted Welch PSD.
    Direct nominal interpolation is a diagnostic comparator ONLY, not approved.
    RMS compares observed samples with grid over matched support; weighting differs.
    """
    hz=float(sc.DATASETS[ds]['nominal_hz']); cfg=sc.FREQUENCY_BRANCH
    t=cm.validate_timestamps(t); t=t-t[0]; cols=tuple(values)
    x=np.column_stack([values[c] for c in cols]); cm.require(len(x)==len(t) and np.isfinite(x).all(),'Invalid signal values')
    cuts=np.r_[0,np.flatnonzero(np.diff(t)>cfg['gap_periods']/hz+1e-12)+1,len(t)]
    segments=[]; grids=[]; summed=None; comparison=None; total_windows=0; covered=0.; ratios=[]
    for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        ts=t[a:b]-t[a]; xs=x[a:b]; n=int(hz*cfg['window_s'])
        r=dict(segment=i,source_start_row=int(a),source_end_row=int(b-1),source_samples=int(b-a),grid_samples=0,windows=0,status='DEFERRED',reason='',intermediate_hz=hz*cfg['intermediate_factor'],target_hz=hz,aa_cutoff_hz=cm.AA_CUTOFF_FRACTION*hz)
        segments.append(r)
        if len(ts)<2 or ts[-1]<(n-1)/hz-1e-12:
            r['reason']='Short segment: no complete Welch window'; continue
        try:
            # First stage never reduces measured median/average rate. The existing
            # function guards even this stage; an unusually fast source is deferred.
            hi=hz*cfg['intermediate_factor']; avg=(len(ts)-1)/ts[-1]
            cm.require(hi>=max(cm.sampling_info(ts)['observed_hz'],avg),'Intermediate rate below observed source rate')
            up=cm.resample_block(ts,dict(zip(cols,xs.T)),hi)
            cm.require(up.anti_alias is None,'Unexpected first-stage downsampling')
            down=cm.resample_block(up.timestamps_s,up.values,hz)
            cm.require(down.anti_alias is not None,'Mandatory second-stage anti-alias absent')
            g=down.timestamps_s; y=np.column_stack([down.values[c] for c in cols]);
            if len(g)<n: r['reason']='Grid too short for complete Welch window'; continue
            direct=np.column_stack([np.interp(g,ts,xs[:,j]) for j in range(len(cols))])
            f,p,w=spectra(y,hz); _,q,w2=spectra(direct,hz); cm.require(w==w2,'Window mismatch')
            summed=p*w if summed is None else summed+p*w; comparison=q*w if comparison is None else comparison+q*w
            total_windows+=w; covered+=(n+(w-1)*(n//2)-1)/hz
            orig=xs[ts<=g[-1]+1e-12]; orig=orig-orig.mean(axis=0); yy=y-y.mean(axis=0)
            for before,after in zip(np.sqrt(np.mean(orig**2,axis=0)),np.sqrt(np.mean(yy**2,axis=0))):
                if before>1e-12: ratios.append(float(after/before))
            grids.append((i,g+t[a],y)); r.update(status='CANDIDATE',reason='Protected two-stage grid; physical bandwidth not certified',grid_samples=len(g),windows=w)
        except cm.SignalError as exc:
            r['reason']=str(exc)
    result=dict(source_samples=len(t),segments=len(segments),gaps=len(segments)-1,grid_samples=sum(r['grid_samples'] for r in segments),windows=total_windows,window_coverage=covered/t[-1] if t[-1]>0 else 0.,rms_ratio_min=min(ratios,default=None),rms_ratio_max=max(ratios,default=None),psd_tv_max=None,peak_shift_hz_max=None)
    rows=[]; tv=[]; shift=[]
    if total_windows:
        p=summed/total_windows; q=comparison/total_windows; mask=(f>0)&(f<=cm.AA_CUTOFF_FRACTION*hz)
        for name,channels in groups(ds).items():
            idx=[cols.index(c) for c in channels]; a=p[:,idx].sum(axis=1); b=q[:,idx].sum(axis=1)
            if a[mask].sum()>0 and b[mask].sum()>0:
                aa=a[mask]/a[mask].sum(); bb=b[mask]/b[mask].sum(); tv.append(float(.5*np.abs(aa-bb).sum())); shift.append(float(abs(f[mask][np.argmax(aa)]-f[mask][np.argmax(bb)])))
            for k in range(len(f)):
                rows.append(dict(channel_group=name,frequency_hz=float(f[k]),protected_psd=float(a[k]),direct_nominal_psd_diagnostic=float(b[k]),comparison_band=bool(mask[k])))
        result.update(psd_tv_max=max(tv,default=None),peak_shift_hz_max=max(shift,default=None))
    return result,segments,grids,rows

def run_branch(root, inventory, context):
    """Called by signal_main only after existing source/output/provenance validation.
    Also usable for offline archive tests; caller must establish live integrity.
    """
    root=Path(root); out=root/'frequency_domain'; cm.require(not out.exists(),'Frequency output already exists')
    ids=context['trial_ids']; cm.require(context['selection_mode']=='PLANNED_TRAIN_DEVELOPMENT' and len(set(ids))==len(ids) and len(context['rows'])==len(ids) and {r['trial_id'] for r in context['rows']}==set(ids) and all(r['planned_split']=='train' and r['context_status']=='VERIFIED_LINKS' for r in context['rows']),'Verified planned train required')
    inv={(r['trial_id'],r['dataset']):r for r in inventory}; cm.require(len(inv)==len(inventory),'Duplicate inventory'); cm.require(not any(r['inspection_status']=='BLOCKED_INTEGRITY' for r in inventory),'Run-level integrity failure')
    out.mkdir(); reports=[]; segments=[]; sources={}
    for trial in ids:
        cm.safe_trial_id(trial)
        for ds,phases in sc.FREQUENCY_BRANCH['phases'].items():
            spec=sc.DATASETS[ds]; cols=spec['measured_columns']; r=inv[trial,ds]
            path=root/spec['folder']/(trial+spec['suffix']); usable=r['inspection_status'] in ('AVAILABLE','REVIEW'); data=[]; reason=r['inspection_status']; digest=None
            if usable:
                cm.require(r['processing_status'] in ('PASS','WARN') and r['validation_status'] in ('PASS','WARN'),'Unvalidated input')
                payload=path.read_bytes(); digest=io.sha256(payload); cm.require(digest==r['source_sha256']==r['output_sha256'],'Baseline input hash mismatch')
                from .validate_signals import parse_csv
                _,data=parse_csv(payload); cm.require(data and all(x['trial_id']==trial for x in data),'Trial mismatch')
                us=[int(x['arduino_time_us']) for x in data]; cm.require(all(b>a for a,b in zip(us,us[1:])),'Invalid source clock')
                cm.phase_segments([x['phase'] for x in data],spec['phases']); sources[str(path.relative_to(root))]=digest
                if ds=='content':
                    v=np.array([float(x['piezo']) for x in data]);
                    if not (np.isfinite(v).all() and np.all(v==np.floor(v)) and np.all((v>=0)&(v<=16383))): usable=False; reason='INVALID ADC'
            for ph in phases:
                prefix=dict(trial_id=trial,dataset=ds,phase=ph); rec=dict(prefix,status='UNAVAILABLE',reason=reason,source_sha256=digest)
                if usable:
                    qq=[x for x in data if x['phase']==ph]; cm.require(len(qq)>0,'Missing phase'); base=int(qq[0]['arduino_time_us']); t=np.array([int(x['arduino_time_us'])-base for x in qq],dtype=float)/1e6
                    result,seg,grid,psd=phase(t,{c:np.array([float(x[c]) for x in qq]) for c in cols},ds)
                    rec.update(result,status='CANDIDATE' if result['windows'] else 'DEFERRED',reason='Diagnostic spectrum only; no feature authorization' if result['windows'] else 'No complete protected window')
                    segments.extend(dict(prefix,**s) for s in seg)
                    if grid:
                        target=out/ds/trial/ph
                        io.write_csv(target/'uniform_signal.csv',('segment','time_in_phase_s',*cols), (dict(segment=i,time_in_phase_s=float(tt),**dict(zip(cols,map(float,yy)))) for i,g,y in grid for tt,yy in zip(g,y)))
                        io.write_csv(target/'welch_psd.csv',('channel_group','frequency_hz','protected_psd','direct_nominal_psd_diagnostic','comparison_band'),psd)
                reports.append(rec)
    io.write_csv(out/'phase_summary.csv',PHASE_FIELDS,reports); io.write_csv(out/'segment_summary.csv',SEG_FIELDS,segments)
    cm.require(all(io.sha256((root/p).read_bytes())==h for p,h in sources.items()),'Source changed during frequency processing')
    artifacts={str(p.relative_to(out)):io.sha256(p.read_bytes()) for p in sorted(out.rglob('*.csv'))}
    summary=dict(policy=policy(),trial_ids=ids,status='DIAGNOSTIC_ONLY',feature_authorized=False,training_authorized=False,phase_counts={s:sum(r['status']==s for r in reports) for s in ('CANDIDATE','DEFERRED','UNAVAILABLE')},source_sha256=sources,artifact_sha256=artifacts)
    io.write_json(out/'frequency_manifest.json',summary)
    return summary

def self_test():
    hz=200.; t=np.arange(4000)/hz; x=np.sin(2*np.pi*23*t); v={'ax':x,'ay':x*.5,'az':x*.1,'gx':x,'gy':x*.5,'gz':x*.1}; checks=[]
    def check(name,ok):
        assert ok,name; checks.append(name)
    r,s,g,p=phase(t,v,'material_imu'); check('known 23Hz tone',max((a for a in p if a['channel_group']=='acc'),key=lambda a:a['protected_psd'])['frequency_hz']==23)
    check('mandatory anti-alias',all(a['aa_cutoff_hz']==80 for a in s if a['status']=='CANDIDATE'))
    check('uniform output',all(np.allclose(np.diff(tt),1/hz,rtol=0,atol=1e-10) for _,tt,_ in g))
    check('no extrapolation',g[0][1][0]>=t[0] and g[-1][1][-1]<=t[-1]+1e-12)
    keep=np.r_[0:1800,1850:4000]; rr,ss,gg,pp=phase(t[keep],{k:z[keep] for k,z in v.items()},'material_imu'); check('gap segmentation',rr['gaps']==1 and len(gg)==2 and gg[0][1][-1]<t[1850]<=gg[1][1][0]+1e-12)
    check('short segment deferred',phase(t[:20],{k:z[:20] for k,z in v.items()},'material_imu')[0]['windows']==0)
    jitter=t+np.sin(np.arange(len(t)))*.0006; rj,_,_,pj=phase(jitter,v,'material_imu'); check('jittered tone',rj['windows']>0 and max((a for a in pj if a['channel_group']=='acc'),key=lambda a:a['protected_psd'])['frequency_hz']==23)
    check('original arrays unchanged',np.array_equal(v['ax'],x))
    try: cm.resample_block(jitter,{'x':x},100.)
    except cm.SignalError: check('existing strict downsampling guard retained',True)
    else: check('existing strict downsampling guard retained',False)
    print(f'Frequency branch self-test PASS | {len(checks)} checks'); return len(checks)
