"""Phase-local protected frequency profiles; numerical core reused from CDP."""
import numpy as np
from scipy import signal
from . import reference_kernel as k
PROFILES={'FREQ_BASELINE':(1.,False),'FREQ_NOTCH':(1.,True),'FREQ_SHORT':(.5,False),'FREQ_NOTCH_SHORT':(.5,True)}
def protected(t,x,window,rules):
    hz=500; n=round(hz*window); grids=[]; cuts=np.r_[0,np.flatnonzero(np.diff(t)>rules['max_gap_s']+1e-12)+1,len(t)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        tt=t[a:b]-t[a]
        if len(tt)<2 or tt[-1]<(n-1)/hz-1e-12: continue
        try:
            k.require(1000>=max(k.sampling_info(tt)['observed_hz'],(len(tt)-1)/tt[-1]),'Intermediate rate below source'); up=k.resample_block(tt,{'piezo':x[a:b]},1000); k.require(up.anti_alias is None,'Unexpected first stage downsampling'); down=k.resample_block(up.timestamps_s,up.values,hz); k.require(down.anti_alias is not None,'Missing anti-alias filter'); k.require(len(down.timestamps_s)>=n,'Grid too short')
        except k.SignalError: continue
        grids.append((down.timestamps_s+t[a],down.values['piezo']))
    return grids

def spectrum(grids,window,notch,rules):
    n=round(500*window); summed=None; windows=0; values=[]; covered=0
    for t,x in grids:
        if notch:
            b,a=signal.iirnotch(rules['notch_hz'],rules['notch_q'],fs=500); x=signal.filtfilt(b,a,x,padtype='odd')
        f,p=signal.welch(x,fs=500,window='hann',nperseg=n,noverlap=n//2,detrend='constant',scaling='density'); w=1+(len(x)-n)//(n-n//2); summed=p*w if summed is None else summed+p*w; windows+=w; covered+=(n+(w-1)*(n-n//2)-1)/500; values.append(x)
    if not windows: raise ValueError('No complete protected Welch window')
    p=summed/windows; y=np.concatenate(values); return f,p,y,dict(windows=windows,segments=len(grids),covered_s=covered)

def metrics(f,p,legacy=False):
    mask=(f>0)&(f<=200); h=f[mask]; q=p[mask];
    if not np.isfinite(q).all() or q.sum()<=0: raise ValueError('Zero/invalid PSD')
    z=q/q.sum(); pos=z[z>0]; r=dict(dominant_frequency=float(h[np.argmax(z)]),spectral_centroid=float(h@z),spectral_entropy=float(-np.sum(pos*np.log(pos))/np.log(len(z))))
    def band(lo,hi):
        if legacy: return float(z[(h>=lo)&(h<hi)].sum())
        df=f[1]-f[0]; weights=np.maximum(0.,np.minimum(f+df/2,hi)-np.maximum(f-df/2,lo)); weights[f<=0]=0; return float(p@weights)
    den=1. if legacy else band(1,200)
    if den<=0: raise ValueError('Zero integrated band power')
    for lo,hi in ((5,50),(50,150)): r[f'band_{lo}_{hi}_fraction' if legacy else f'band_{lo}_{hi}_integrated_fraction']=band(lo,hi)/den
    return r
