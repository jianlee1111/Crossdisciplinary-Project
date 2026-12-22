"""Portable deterministic per-trial feature definitions (no labels or fitted state)."""
import numpy as np
from ..signal_processing.content import PROFILES,protected,spectrum,metrics
REFERENCE_COLUMNS=['shake_dominant_frequency_welch_v1','shake_spectral_centroid_welch_v1','shake_spectral_entropy_welch_v1','shake_band_50_150_fraction_welch_v1','stop_dominant_frequency_welch_v1','stop_spectral_centroid_welch_v1','stop_band_5_50_fraction_welch_v1']
VIEWS=['baseline_content_time','baseline_content_frequency','baseline_content_combined','reference_rf7']+[p+'_'+d for p in PROFILES for d in ('frequency','ac_time','combined')]
def rms(x): return float(np.sqrt(np.mean(x*x)))
def ratio(a,b):
    if b<=1e-12: raise ValueError('Zero denominator')
    return float(a/b)
def energy(t,x,gap):
    dt=np.diff(t); ok=dt<=gap+1e-12; return float(np.sum(dt[ok]*(x[:-1][ok]**2+x[1:][ok]**2)/2))
def extract(d,rules,only=None):
    """d is QC-passed processed dataframe, exactly one trial. Return views and diagnostics."""
    views={}; diag=[]; errors={}; phases={}; raw={}; ac={}
    for ph,pre in [('shake','shake'),('shake_stop','stop')]:
        a=d[d.phase==ph]; t=a.time_in_phase_s.to_numpy(float); x=a.piezo.to_numpy(float); phases[pre]=(t,x); y=x-x.mean(); raw.update({pre+'_rms':rms(x),pre+'_std':float(x.std()),pre+'_peak':float(np.max(np.abs(x)))}); ac.update({pre+'_ac_rms':rms(y),pre+'_ac_peak':float(np.max(np.abs(y)))})
    t,x=phases['shake']; u,y=phases['stop'];
    try:
        raw['shake_energy']=energy(t,x,rules['max_gap_s']); raw['stop_energy_ratio']=ratio(energy(u,y,rules['max_gap_s']),raw['shake_energy']); ac['stop_to_shake_ac_power_ratio']=ratio(y.var(),x.var()); centered=y-y.mean(); centers=[]; vals=[]
        for i in range(8):
            m=(u>=i*.25)&(u<(i+1)*.25)
            if m.sum()>=100: centers.append((i+.5)*.25); vals.append(np.log(max(rms(centered[m]),1e-12)))
        if len(vals)<4 or not (u<.5).any() or not (u>=1.5).any(): raise ValueError('Insufficient decay support')
        ac['stop_decay_log_rms_slope']=float(np.polyfit(centers,vals,1)[0]); ac['stop_early_rms']=rms(centered[u<.5]); ac['stop_late_rms']=rms(centered[u>=1.5]); ac['stop_late_early_ratio']=ratio(ac['stop_late_rms'],ac['stop_early_rms']); views['baseline_content_time']={**raw,**ac}
    except ValueError as e: errors['baseline_content_time']=str(e)
    for p,(window,notch) in PROFILES.items():
        if only and only not in (p+'_frequency',p+'_ac_time',p+'_combined') and not (p=='FREQ_BASELINE' and only in ('baseline_content_frequency','baseline_content_combined','reference_rf7')): continue
        freq={}; act={}; legacy={}
        try:
            for pre,(t,x) in phases.items():
                grids=protected(t,x,window,rules); f,z,v,a=spectrum(grids,window,notch,rules); diag.append(dict(profile=p,phase=pre,**a)); freq.update({pre+'_'+key:value for key,value in metrics(f,z).items()}); centered=v-v.mean(); act.update({pre+'_ac_rms':rms(centered),pre+'_ac_std':float(centered.std()),pre+'_ac_peak':float(np.max(np.abs(centered)))})
                if p=='FREQ_BASELINE': legacy.update({pre+'_'+key+'_welch_v1':value for key,value in metrics(f,z,legacy=True).items()})
            act['stop_to_shake_ac_power_ratio']=ratio(act['stop_ac_rms']**2,act['shake_ac_rms']**2); views.update({p+'_frequency':freq,p+'_ac_time':act,p+'_combined':{**freq,**act}})
            if p=='FREQ_BASELINE':
                views['baseline_content_frequency']=legacy; views['reference_rf7']={k:legacy[k] for k in REFERENCE_COLUMNS}
                if 'baseline_content_time' in views: views['baseline_content_combined']={**views['baseline_content_time'],**legacy}
        except ValueError as e: errors[p]=str(e)
    for p in list(views):
        if not np.isfinite(list(views[p].values())).all(): errors[p]='Nonfinite features'; del views[p]
    return views,diag,errors
