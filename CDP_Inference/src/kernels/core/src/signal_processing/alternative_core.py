"""Pure signal candidate calculations. No labels, no disk writes, no global config mutation."""
from __future__ import annotations
import numpy as np
from scipy import signal, stats
from src.kernels.core.configs import processing_profiles as p, signal_config as sc
from . import common as cm, frequency as fq
from .adc_review import classify

class CandidateUnavailable(ValueError):
    pass

def require(ok, msg):
    if not ok: raise ValueError(msg)

def vec(rows, col):
    a=np.array([float(r[col]) for r in rows],float)
    require(len(a)>0 and np.isfinite(a).all(),f'Invalid {col}')
    return a

def clock(rows, col='arduino_time_us', scale=1e6):
    if col=='arduino_time_us':
        a=np.array([int(r[col]) for r in rows],dtype=np.int64); a=(a-a[0])/scale
    else: a=vec(rows,col)/scale; a=a-a[0]
    require(np.all(np.diff(a)>0),'Nonincreasing time')
    return a

def splits(t,hz):
    return list(zip(np.r_[0,np.flatnonzero(np.diff(t)>p.GAP_PERIODS/hz+1e-12)+1], np.r_[np.flatnonzero(np.diff(t)>p.GAP_PERIODS/hz+1e-12)+1,len(t)]))

def rms(x): return float(np.sqrt(np.mean(np.square(x))))

def basic(x):
    return dict(mean=float(np.mean(x)),std=float(np.std(x)),rms=rms(x),peak=float(np.max(np.abs(x))),range=float(np.ptp(x)))

def robust(x):
    q=np.percentile(x,[5,25,50,75,95]); return dict(median=float(q[2]),iqr=float(q[3]-q[1]),p95_p05=float(q[4]-q[0]),mad=float(np.median(np.abs(x-q[2]))))

def fsr_features(rows, profile):
    base=[r for r in rows if r['phase']=='rub_settle']; rub=[r for r in rows if r['phase']=='rub']; t=clock(rub)
    b=vec(base,'fsr'); x=vec(rub,'fsr')
    def mask(a):
        flags=np.array([classify(v,p.ADC_NEAR_HIGH_FRACTION)[0] for v in a]); require(not np.any(flags=='INVALID'),'Invalid ADC')
        return np.isin(flags,('IN_RANGE',)) if profile=='FSR_NEAR_RAIL_MASK' else flags!='RAIL' if profile=='FSR_RAIL_MASK' else np.ones(len(a),bool)
    mb,m=mask(b),mask(x); require(mb.mean()>=p.ADC_MIN_RETAIN and m.mean()>=p.ADC_MIN_RETAIN and mb.sum()>=2 and m.sum()>=2,'Insufficient retained ADC support')
    zero=np.median(b[mb]) if profile=='FSR_ROBUST' else np.mean(b[mb]); y=x-zero
    if profile=='FSR_ROBUST': f=robust(y[m])
    else:
        f=basic(y[m]); valid=m[:-1]&m[1:]&(np.diff(t)<=p.GAP_PERIODS/50+1e-12)
        f['diff_rms']=rms(np.diff(y)[valid]) if valid.any() else None
    return {'fsr_'+k:v for k,v in f.items()},dict(baseline_samples=len(b),rub_samples=len(x),baseline_retained=int(mb.sum()),rub_retained=int(m.sum()),baseline=float(zero),masked_rub=int((~m).sum()))

def imu_time(rows):
    b=[r for r in rows if r['phase']=='rub_settle']; r=[r for r in rows if r['phase']=='rub']; out={}; audit={}
    for prefix,cols in fq.groups('material_imu').items():
        base=np.column_stack([vec(b,c) for c in cols]); raw=np.column_stack([vec(r,c) for c in cols]); center=base.mean(axis=0); mag=np.linalg.norm(raw-center,axis=1); f=basic(mag)
        for k in (('rms','std','peak','range') if prefix=='acc' else ('rms','std')): out[prefix+'_'+k]=f[k]
        audit[prefix+'_baseline_norm']=float(np.linalg.norm(center))
    audit['baseline_samples']=len(b); audit['rub_samples']=len(r); return out,audit

def protected_grids(rows, ds, window_s):
    """Same guarded two-stage resample as frequency.phase; shorter windows can recover earlier short segments."""
    hz=float(sc.DATASETS[ds]['nominal_hz']); t=clock(rows); cols=tuple(sc.DATASETS[ds]['measured_columns']); x={c:vec(rows,c) for c in cols}; n=round(hz*window_s); grids=[]; diag=[]
    for i,(a,b) in enumerate(splits(t,hz)):
        tt=t[a:b]-t[a]; rec=dict(segment=i,source_samples=int(b-a),source_start_row=int(a),source_end_row=int(b-1),grid_samples=0,status='DEFERRED',reason='short segment')
        if len(tt)>=2 and tt[-1]>=(n-1)/hz-1e-12:
            try:
                hi=hz*sc.FREQUENCY_BRANCH['intermediate_factor']; cm.require(hi>=max(cm.sampling_info(tt)['observed_hz'],(len(tt)-1)/tt[-1]),'Intermediate rate below source')
                up=cm.resample_block(tt,{c:v[a:b] for c,v in x.items()},hi); cm.require(up.anti_alias is None,'Unexpected first-stage downsampling')
                down=cm.resample_block(up.timestamps_s,up.values,hz); cm.require(down.anti_alias is not None,'Missing anti-alias filter')
                g=down.timestamps_s; y=np.column_stack([down.values[c] for c in cols]); cm.require(len(g)>=n,'Grid too short')
                grids.append((i,g+t[a],y)); rec.update(status='CANDIDATE',reason='',grid_samples=len(g))
            except cm.SignalError as e: rec['reason']=str(e)
        diag.append(rec)
    return t,hz,cols,grids,diag

def welch(grids,hz,window_s,notch=False):
    n=round(hz*window_s); summed=None; windows=0; coverage=0.; transformed=[]
    for i,t,y in grids:
        if notch:
            require(hz==500,'Notch is Piezo only'); b,a=signal.iirnotch(p.NOTCH_HZ,p.NOTCH_Q,fs=hz)
            y=signal.filtfilt(b,a,y,axis=0,padtype='odd') # independently, no cross-gap state
        require(len(y)>=n and np.isfinite(y).all(),'Invalid Welch input')
        f,s=signal.welch(y,fs=hz,window='hann',nperseg=n,noverlap=n//2,detrend='constant',scaling='density',axis=0)
        w=1+(len(y)-n)//(n-n//2); summed=s*w if summed is None else summed+s*w; windows+=w; coverage+=(n+(w-1)*(n-n//2)-1)/hz; transformed.append((i,t,y))
    if windows==0: raise CandidateUnavailable('No full Welch window')
    return f,summed/windows,windows,coverage,transformed

def spectral_metrics(f,psd,cutoff,bands):
    """Peak/centroid/entropy use positive bins; band fractions use fixed physical bin edges."""
    k=(f>0)&(f<=cutoff); h=f[k]; q=psd[k]; require(len(q)>1 and np.isfinite(q).all() and np.all(q>=0),'Invalid in-band PSD')
    if q.sum()<=0: raise CandidateUnavailable('Zero in-band PSD')
    q=q/q.sum(); pos=q[q>0]
    out=dict(dominant_frequency=float(h[np.argmax(q)]),spectral_centroid=float(h@q),spectral_entropy=float(-np.sum(pos*np.log(pos))/np.log(len(q))))
    den=energy_band(f,psd,1.,cutoff)
    if den<=0: raise CandidateUnavailable('No positive integrated band energy')
    for lo,hi in bands: out[f'band_{lo}_{hi}_integrated_fraction']=energy_band(f,psd,lo,hi)/den
    return out

def energy_band(f,psd,lo,hi):
    # Treat each positive PSD bin as constant over its center +/- df/2;
    # intersect with identical physical band edges for either window size.
    df=f[1]-f[0]; widths=np.maximum(0.,np.minimum(f+df/2,hi)-np.maximum(f-df/2,lo)); widths[f<=0]=0
    return float(np.sum(psd*widths))

def frequency_features(rows,ds,window_s,notch=False,prepared=None):
    t,hz,cols,grids,diag=prepared if prepared is not None else protected_grids(rows,ds,window_s)
    f,s,w,covered,transformed=welch(grids,hz,window_s,notch)
    out={}; spectra={}; band=((5,20),(20,50)) if ds=='material_imu' else ((5,50),(50,150))
    for g,cc in fq.groups(ds).items():
        psd=s[:,[cols.index(c) for c in cc]].sum(axis=1); spectra[g]=psd
        out.update({g+'_'+k:v for k,v in spectral_metrics(f,psd,cm.AA_CUTOFF_FRACTION*hz,band).items()})
    if ds=='content':
        x=np.concatenate([y[:,0] for _,_,y in transformed]); ac=x-x.mean(); out.update(ac_rms=rms(ac),ac_std=float(np.std(ac)),ac_peak=float(np.max(np.abs(ac))))
    return out,dict(windows=w,segments=len(diag),valid_segments=len(grids),coverage=float(covered/t[-1]),grid_samples=sum(len(g) for _,g,_ in grids),notch=notch,window_s=window_s),f,spectra,diag

def bracket(t,target,max_ms):
    require(np.all(np.diff(t)>0),'Robot t_rel not increasing'); right=np.searchsorted(t,target,side='left'); l=np.maximum(right-1,0); r=np.minimum(right,len(t)-1)
    exact=(right<len(t))&np.isclose(t[r],target,rtol=0,atol=1e-8); l=np.where(exact,r,l)
    ok=(target>=t[0])&(target<=t[-1])&((t[r]-t[l])<=max_ms+1e-8)
    return ok,l,r

def slope(x,y,rob=False):
    if len(x)<3 or np.ptp(x)<=1e-9: return None
    # Theil-Sen robust to isolated outliers; logged units only.
    return float(stats.theilslopes(y,x).slope if rob else np.polyfit(x,y,1)[0])

def stiffness_features(rows,robot):
    t=vec(rows,'time_ms'); fsr=vec(rows,'fsr'); require(all(classify(x,p.ADC_NEAR_HIGH_FRACTION)[0]!='INVALID' for x in fsr),'Invalid stiffness ADC'); rt=vec(robot,'t_rel')*1000; rp=vec(robot,'gripper_joint_1_pos'); re=vec(robot,'gripper_joint_1_eff'); ok,l,r=bracket(rt,t,p.ROBOT_MAX_BRACKET_MS)
    # Use same FSR support for nearest vs interpolated, no boundary extrapolation.
    nearest=vec(rows,'gripper_position'); effort=vec(rows,'gripper_effort'); ok &= np.abs(vec(rows,'time_gap_ms'))<=80
    require(ok.mean()>=p.ROBOT_MIN_COVERAGE,'Insufficient bracketed matching coverage')
    fsr=fsr[ok]; ip=np.interp(t[ok],rt,rp); ie=np.interp(t[ok],rt,re)
    def features(pos,eff,rob=False):
        d=pos[0]-pos; fd=fsr-fsr[0]; return dict(stiffness_proxy=slope(d,fd,rob),effort_position_slope=slope(d,eff,rob),position_delta=float(d[-1]),position_range=float(np.ptp(pos)),gripper_effort_mean=float(np.mean(eff)),gripper_effort_std=float(np.std(eff)))
    return {'STIFF_NEAREST_MATCHED':features(nearest[ok],effort[ok]),'STIFF_LINEAR_MATCHED':features(ip,ie),'STIFF_ROBUST_LINEAR':features(ip,ie,True)},dict(samples=len(t),matched=int(ok.sum()),coverage=float(ok.mean()),max_bracket_ms=float(np.max((rt[r]-rt[l])[ok])),reused_nearest=int(len(t)-len(set(vec(rows,'robot_time_ms')))))

def weight_features(rows, *, min_support=0.8):
    require(0.75<=min_support<=0.8,"Invalid Weight support threshold")
    phase={k:[r for r in rows if r['phase']==k] for k in ('regrip_hold','lift','lift_hold')}; raw={}; match={}; smooth={}; coverage={}; half=p.WEIGHT_MEDIAN_SAMPLES//2
    for k,rr in phase.items():
        t=clock(rr,'robot_time_s',1); x=vec(rr,'gripper_effort'); raw[k]=x; a=[]; b=[]
        for i,j in splits(t,50):
            if j-i>=p.WEIGHT_MEDIAN_SAMPLES:
                win=np.lib.stride_tricks.sliding_window_view(x[i:j],p.WEIGHT_MEDIAN_SAMPLES); a.extend(x[i+half:j-half]); b.extend(np.median(win,axis=1))
        match[k]=np.array(a); smooth[k]=np.array(b); coverage[k]=len(a)/len(x)
    def feat(z):
        h=z['lift_hold']; l=z['lift']; b=z['regrip_hold']; return dict(gripper_effort_mean=float(h.mean()),gripper_effort_std=float(h.std()),gripper_effort_max=float(h.max()),gripper_lift_effort_peak=float(np.max(np.abs(l))),gripper_effort_delta_mean=float(h.mean()-b.mean()),gripper_effort_delta_rms=rms(h-b.mean()),gripper_lift_minus_hold_effort=float(l.mean()-h.mean()))
    rr=feat(raw); dd={k:rr[k] for k in ('gripper_effort_delta_mean','gripper_effort_delta_rms','gripper_lift_minus_hold_effort')}; dd.update({'hold_'+k:v for k,v in robust(raw['lift_hold']).items()})
    valid=all(len(match[k])>=2 and coverage[k]>=min_support for k in phase)
    return {'WEIGHT_RAW':rr,'WEIGHT_RAW_MATCHED':feat(match) if valid else {},'WEIGHT_SMOOTH':feat(smooth) if valid else {},'WEIGHT_DYNAMIC':dd,'WEIGHT_COMBINED':dict(rr,**dd)},dict(coverage, smoothing_support_valid=valid)
