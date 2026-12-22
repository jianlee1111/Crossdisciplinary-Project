import numpy as np, pandas as pd
from .arduino_clock import normalize_rows
RAW_COLUMNS=['trial_id', 'time_ms', 'arduino_time_us', 'phase', 'piezo']
def require(ok,msg):
    if not ok: raise ValueError(msg)

def preprocess(rows,tid,c,rules):
    require(rows and all(r['trial_id']==tid for r in rows),'Trial mismatch')
    require(all(set(r)==set(RAW_COLUMNS) for r in rows),'Raw schema mismatch'); norm,wraps=normalize_rows(rows); d=pd.DataFrame(norm); d['arduino_time_us']=d.arduino_time_us.astype('int64'); d['time_ms']=d.time_ms.astype('int64'); d['piezo']=d.piezo.astype(float)
    t=d.arduino_time_us.to_numpy(); pc=d.time_ms.to_numpy(); x=d.piezo.to_numpy(); require(np.all(np.diff(t)>0) and np.all(np.diff(pc)>=0),'Invalid clock'); require(np.isfinite(x).all() and np.all((x>=0)&(x<=rules['adc_max'])&(x==np.floor(x))),'Invalid ADC (14-bit)')
    require(list(dict.fromkeys(d.phase))==['shake','shake_stop'],'Missing/reversed phase'); d['shake_time_s']=(t-t[0])/1e6; d['time_in_phase_s']=d.groupby('phase').arduino_time_us.transform(lambda z:(z-z.iloc[0])/1e6); d['stop_time_s']=d.time_in_phase_s.where(d.phase=='shake_stop',np.nan); audit=[]
    for phase,start,end in [('shake',47500,51000),('shake_stop',51000,53000)]:
        a=d[d.phase==phase]; v=a.piezo.to_numpy(); u=a.arduino_time_us.to_numpy(); require(len(a)>=2 and a.time_ms.between(start,end-1).all(),'Phase/time mismatch'); dt=np.diff(u)/1e6; hz=1/np.median(dt); duration=(end-start)/1000; coverage=len(a)/(duration*c['sample_hz']); rail=np.mean((v==0)|(v==rules['adc_max'])); span=(u[-1]-u[0])/1e6; reasons=[]; warnings=[]
        if not rules['min_hz']<=hz<=rules['max_hz']: reasons.append('sampling_rate')
        if not rules['min_phase_coverage']<=coverage<=rules['max_phase_coverage'] or span<duration*rules['min_phase_coverage']: reasons.append('coverage')
        if max(a.time_ms.iloc[0]-start,end-a.time_ms.iloc[-1])>duration*1000*(1-rules['min_phase_coverage']): reasons.append('phase_edge_loss')
        if rail>rules['max_rail_fraction']: reasons.append('ADC_rail_fraction')
        if np.ptp(v)==0: reasons.append('constant_signal')
        gaps=int(np.sum(dt>rules['max_gap_s']+1e-12));
        if gaps: warnings.append('timestamp_gap')
        if rail>0: warnings.append('ADC_rail')
        if wraps: warnings.append('clock_rollover')
        audit.append(dict(trial_id=tid,phase=phase,samples=len(a),median_hz=float(hz),coverage=float(coverage),max_gap_ms=float(max(dt)*1000),gaps=gaps,rail_fraction=float(rail),ac_rms=float(v.std()),status='BLOCKED' if reasons else 'WARN' if warnings else 'PASS',reason=';'.join(reasons+warnings)))
    return d,audit
