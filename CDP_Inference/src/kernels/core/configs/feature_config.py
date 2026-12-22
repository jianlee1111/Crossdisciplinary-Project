"""CDP 11-1: static feature registry and configuration contract.
Place in configs/feature_config.py. No sensor files, NumPy, EDA imports,
feature calculations, model fitting or label access. Definitions are migrated
from src/eda/analyze_features.py (eda_candidate_v1); calculation is Roadmap 11-2+.
"""
import argparse
import copy
import hashlib
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from types import MappingProxyType
from src.kernels.core.configs.data_schema import FEATURE_SCHEMAS
from src.kernels.core.configs.signal_config import DATASETS, MODALITIES, DIAGNOSTIC_DEFAULTS

CONFIG_VERSION = 1
REGISTRY_VERSION = 'feature_registry_v1'
PROJECT_DIR = Path(__file__).resolve().parents[1]
MIN_FFT_SAMPLES = DIAGNOSTIC_DEFAULTS['fft_min_samples']

@dataclass(frozen=True)
class Requirement:
    dataset: str
    phase: str
    columns: tuple


@dataclass(frozen=True)
class Feature:
    modality: str
    name: str
    feature_set: str
    family: str
    requirements: tuple
    operation: str
    definition: str
    unit: str
    min_samples: int = 1
    params: tuple = ()
    note: str = ''


# ============================================================
# 1. Candidate registry. Extend here; baseline names are checked
#    against the actual data_schema.py rather than hardcoded counts.
# ============================================================
def build_registry():
    result = []
    def req(dataset, phase, *columns):
        return Requirement(dataset, phase, columns)
    def add(m, name, r, op, definition, unit, *, family='time',
            extended=False, n=1, params=(), note=''):
        result.append(Feature(m, name, 'extended' if extended else 'baseline',
                              family, tuple(r), op, definition, unit, n, params, note))

    m = 'temperature'
    b = req(m,'temp_baseline','temp_C'); c = req(m,'temp_contact','delta_temp_C')
    add(m,'T0',[b],'mean','Mean measured baseline temperature','deg C')
    for seconds in (5,15):
        add(m,f'deltaT{seconds}',[c,b],'point',f'Delta temperature at observed contact time {seconds}s; no extrapolation',
            'deg C',n=2,params=(seconds,),family='thermal',note='Local bracket estimate is REVIEW; no estimate across a large gap.')
    for start,end in ((0,5),(10,15)):
        add(m,f'slope_{start}_{end}',[c,b],'window_slope',f'OLS delta temperature slope on observed samples in [{start},{end}]s',
            'deg C/s',n=3,params=(start,end),family='thermal')
    add(m,'deltaT_contact_end',[c,b],'last','Last observed contact delta (not deltaT15)','deg C',extended=True,family='thermal')
    add(m,'contact_delta_auc',[c,b],'auc','Trapezoid integral of delta temperature over observed non-gap intervals','deg C*s',extended=True,n=2,family='thermal')
    add(m,'contact_last5_mean',[c,b],'last_mean','Mean delta in final five observed seconds','deg C',extended=True,n=2,params=(5,),family='thermal')
    add(m,'contact_max_abs_rate',[c,b],'max_rate','Maximum absolute adjacent rate, excluding large gaps','deg C/s',extended=True,n=2,family='thermal')
    add(m,'thermal_time_constant',[c,b],'deferred','Fit a physically justified thermal response model','s',extended=True,family='thermal',note='Model form, identifiability and equilibrium assumption not yet verified.')

    m = 'material'; acc_cols=('ax_corrected','ay_corrected','az_corrected'); gyro_cols=('gx_corrected','gy_corrected','gz_corrected')
    ar=req('material_imu','rub',*acc_cols); gr=req('material_imu','rub',*gyro_cols)
    ab=req('material_imu','rub_settle','ax','ay','az'); gb=req('material_imu','rub_settle','gx','gy','gz')
    fr=req('material_fsr','rub','fsr_corrected'); fb=req('material_fsr','rub_settle','fsr')
    for suffix,op in (('rms','rms'),('std','std'),('peak','peak'),('range','range')):
        add(m,'acc_'+suffix,[ar,ab],op,f'{suffix} of corrected acceleration vector magnitude','g',n=2)
    for suffix in ('rms','std'):
        add(m,'gyro_'+suffix,[gr,gb],suffix,f'{suffix} of corrected angular velocity vector magnitude','deg/s',n=2)
    for suffix,op in (('mean','mean'),('std','std'),('rms','rms'),('range','range'),('peak','peak'),('diff_rms','diff_rms')):
        add(m,'fsr_'+suffix,[fr,fb],op,f'{suffix} of corrected FSR; adjacent differences exclude large gaps','ADC counts',n=2)
    for prefix,r,ref in (('acc',ar,ab),('gyro',gr,gb)):
        for suffix,op,unit in (('dominant_frequency','fft_peak','Hz'),('spectral_centroid','fft_centroid','Hz'),('spectral_entropy','fft_entropy','1')):
            add(m,f'{prefix}_{suffix}',[r,ref],op,'Hann-windowed, per-axis mean-removed, summed one-sided spectral power',unit,
                extended=True,family='frequency',n=MIN_FFT_SAMPLES)
        for lo,hi in ((5,20),(20,50)):
            add(m,f'{prefix}_band_{lo}_{hi}_fraction',[r,ref],'fft_band',f'Fraction of non-DC spectral power in [{lo},{hi}) Hz','1',
                extended=True,family='frequency',n=MIN_FFT_SAMPLES,params=(lo,hi))
    add(m,'imu_fsr_window_association',[ar,fr,ab,fb],'deferred','Association between aligned vibration and contact pressure windows','1',
        extended=True,family='sensor_relationship',note='Define common time reference, alignment tolerance and window size first.')

    m='content'; shake=req(m,'shake','piezo'); stop=req(m,'shake_stop','piezo')
    for prefix,r in (('shake',shake),('stop',stop)):
        for suffix,op in (('rms','rms'),('std','std'),('peak','peak')):
            add(m,f'{prefix}_{suffix}',[r],op,f'{suffix} of processed piezo ADC; DC retained','ADC counts',n=2,
                note='Raw RMS/peak can include DC offset; compare AC candidates.')
    add(m,'shake_energy',[shake],'energy','Integral of squared processed piezo over observed non-gap intervals','ADC counts^2*s',n=2,note='DC and observed duration affect value.')
    add(m,'stop_energy_ratio',[stop,shake],'energy_ratio','Observed stop squared-signal integral / observed shake integral','1',n=2,note='DC and unequal phase durations affect ratio.')
    for prefix,r in (('shake',shake),('stop',stop)):
        add(m,f'{prefix}_ac_rms',[r],'ac_rms','RMS after subtracting phase mean (preview statistic only)','ADC counts',extended=True,n=2)
        for suffix,op,unit in (('dominant_frequency','fft_peak','Hz'),('spectral_centroid','fft_centroid','Hz'),('spectral_entropy','fft_entropy','1')):
            add(m,f'{prefix}_{suffix}',[r],op,'Hann-windowed mean-removed one-sided spectral power',unit,extended=True,family='frequency',n=MIN_FFT_SAMPLES)
        for lo,hi in ((5,50),(50,150)):
            add(m,f'{prefix}_band_{lo}_{hi}_fraction',[r],'fft_band',f'Fraction of non-DC spectral power in [{lo},{hi}) Hz','1',extended=True,family='frequency',n=MIN_FFT_SAMPLES,params=(lo,hi))
    add(m,'stop_to_shake_ac_power_ratio',[stop,shake],'ac_power_ratio','Ratio of phase-mean-removed mean square (duration-normalized)','1',extended=True,n=2)
    add(m,'stop_decay_log_rms_slope',[stop],'decay','OLS slope of log AC RMS across complete 0.25s stop bins','1/s',extended=True,family='decay',n=16,params=(.25,),note='Exploratory proxy; phase-mean DC estimate and envelope choice not final.')
    add(m,'shake_peak_rate',[shake],'deferred','Rate of distinct physical vibration peaks','1/s',extended=True,family='dynamics',note='Peak height/prominence, minimum separation and noise scale not fixed.')
    add(m,'stop_settling_time',[stop],'deferred','Time until vibration envelope stays below a reference threshold','s',extended=True,family='decay',note='Noise reference and threshold not fixed.')

    m='stiffness'; f=req(m,'squeeze','fsr'); p=req(m,'squeeze','gripper_position'); e=req(m,'squeeze','gripper_effort'); fd=req(m,'squeeze','fsr_delta')
    for name,op,definition,unit,r in (
        ('fsr_delta','delta','Last minus first processed FSR','ADC counts',f),('fsr_max','max','Maximum processed FSR','ADC counts',f),
        ('fsr_mean','mean','Mean processed FSR','ADC counts',f),('fsr_std','std','Population standard deviation of processed FSR','ADC counts',f),
        ('fsr_slope','slope','OLS processed FSR vs observed squeeze time','ADC counts/s',f),('fsr_auc','auc','Integral of baseline-corrected FSR over observed non-gap intervals','ADC counts*s',fd),
        ('position_delta','delta','Last minus first closing-positive gripper position delta','logged position',req(m,'squeeze','gripper_position_delta')),('position_range','range','Range of processed gripper position','logged position',p),
        ('gripper_effort_mean','mean','Mean processed gripper effort','logged effort',e),('gripper_effort_max','max','Signed maximum processed gripper effort','logged effort',e),
        ('gripper_effort_std','std','Population standard deviation of processed gripper effort','logged effort',e)):
        add(m,name,[r],op,definition,unit,n=2)
    pair=req(m,'squeeze','fsr_delta','gripper_position_delta')
    add(m,'stiffness_proxy',[pair],'pair_slope','OLS FSR change vs closing-positive displacement over whole squeeze; not physical stiffness','ADC counts/logged position',n=3,family='sensor_relationship',note='Closing-positive convention follows preprocessing; physical displacement calibration and contact onset not verified.')
    add(m,'effort_position_slope',[req(m,'squeeze','gripper_effort','gripper_position_delta')],'pair_slope','OLS effort vs closing-positive displacement','logged effort/logged position',extended=True,n=3,family='sensor_relationship')
    add(m,'fsr_max_abs_rate',[f],'max_rate','Maximum adjacent FSR rate excluding gaps','ADC counts/s',extended=True,n=2)
    add(m,'contact_onset_time',[f,p],'deferred','First verified physical contact','s',extended=True,family='dynamics',note='Contact threshold and persistence not calibrated.')
    add(m,'post_contact_stiffness_proxy',[pair],'deferred','FSR-position slope after verified contact onset','ADC counts/logged position',extended=True,family='sensor_relationship',note='Requires calibrated contact segmentation.')

    m='weight'
    for joint in ('gripper',):
        h=req(m,'lift_hold',joint+'_effort'); l=req(m,'lift',joint+'_effort'); ref=req(m,'regrip_hold',joint+'_effort')
        for suffix in ('mean','std','max'):
            add(m,f'{joint}_effort_{suffix}',[h],suffix,f'{suffix} of processed effort in lift_hold (max is signed)','logged effort',n=2)
        add(m,f'{joint}_lift_effort_peak',[l],'peak','Maximum absolute processed effort during lift','logged effort',n=2)
        add(m,f'{joint}_position_mean',[req(m,'lift_hold',joint+'_position')],'mean','Mean processed position during lift_hold','logged position',n=2)
        d=req(m,'lift_hold',joint+'_effort_delta')
        for suffix in ('mean','rms'):
            add(m,f'{joint}_effort_delta_{suffix}',[d,ref],suffix,f'{suffix} of effort difference from loaded regrip_hold','logged effort',extended=True,n=2)
        add(m,f'{joint}_lift_minus_hold_effort',[l,h],'mean_difference','Mean lift effort minus mean lift_hold effort','logged effort',extended=True,n=2)
    add(m,'stable_hold_effort_mean',[req(m,'lift_hold','gripper_effort','gripper_velocity')],'deferred','Effort in verified stable hold subinterval','logged effort',extended=True,family='dynamics',note='Stationarity criteria and gripper velocity units not fixed.')
    for m in MODALITIES:
        expected=set(FEATURE_SCHEMAS[m][3:])
        actual=[f.name for f in result if f.modality==m and f.feature_set=='baseline']
        if len(actual)!=len(set(actual)) or set(actual)!=expected:
            raise ValueError(f'{m}: baseline registry/schema mismatch: missing={sorted(expected-set(actual))}, extra={sorted(set(actual)-expected)}')
    keys=[(f.modality,f.name) for f in result]
    if len(keys)!=len(set(keys)): raise ValueError('Duplicate feature registry key')
    return tuple(result)


# The registry order for baseline columns follows the existing export schema.
_candidates = build_registry()
REGISTRY = tuple(
    next(f for f in _candidates if f.modality == m and f.name == n)
    for m in MODALITIES for n in FEATURE_SCHEMAS[m][3:]
) + tuple(f for f in _candidates if f.feature_set == 'extended')

def feature_key(feature):
    return f'{feature.modality}.{feature.name}'

FEATURE_REGISTRY = MappingProxyType({feature_key(f): f for f in REGISTRY})
# An appended dependency from a reference phase is not the measured window.
# These operators genuinely consume every input, including cross-phase inputs.
MULTI_INPUT = frozenset({'mean_difference','energy_ratio','ac_power_ratio'})
WINDOW_OPERATIONS = frozenset({'mean','std','rms','peak','range','max','ac_rms',
                               'slope','diff_rms','max_rate','auc','energy',
                               'pair_slope','pair_corr','fft_peak','fft_centroid',
                               'fft_entropy','fft_band'})
OPERATIONS = WINDOW_OPERATIONS | MULTI_INPUT | {'point','window_slope','last',
                                               'delta','last_mean','decay','deferred'}
# Policies are part of the contract, not options that a profile can disable.
SAFETY_RULES = dict(require_validated_handoff=True, recheck_artifact_hashes=True,
    no_target_or_group_as_feature=True, no_label_dependent_calculation=True,
    no_extrapolation=True, missing_value='blank_with_reason',
    no_automatic_spike_removal=True, no_gap_bridging=True,
    no_per_trial_normalization=True, no_imputation_or_scaling_here=True,
    require_fft_readiness_and_actual_nyquist=True, window_no_phase_crossing=True,
    window_no_segment_crossing=True, window_no_padding=True,
    window_inherit_trial_group=True, no_automatic_cross_sensor_window_join=True,
    verified_development_scope_required_for_optimization=True,
    allowed_development_modes=('DEVELOPMENT_ALLOWLIST','PLANNED_TRAIN_DEVELOPMENT'),
    preserve_experiment_context_outside_features=True)

class ConfigError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ConfigError(message)


def dependency_role(f, i):
    """Return analysis/reference role; reference still requires finite input."""
    r = f.requirements[i]
    if i > 0 and f.operation not in MULTI_INPUT and r.phase == DATASETS[r.dataset]['reference_phase']:
        return 'reference'
    return 'analysis'


def required_samples(f, i, config):
    if dependency_role(f, i) == 'reference':
        return 1
    if f.family == 'frequency':
        return max(f.min_samples, config['diagnostics']['fft_min_samples'])
    return f.min_samples


def window_eligible(f):
    return (f.operation in WINDOW_OPERATIONS and
            sum(dependency_role(f,i) == 'analysis' for i in range(len(f.requirements))) == 1)


def validate_registry(registry=REGISTRY):
    seen = set()
    for f in registry:
        k = feature_key(f)
        require(k not in seen, f'Duplicate feature {k}'); seen.add(k)
        require(f.modality in MODALITIES and f.feature_set in ('baseline','extended'), f'Invalid feature {k}')
        require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', f.name) is not None, f'Invalid name {k}')
        require(f.name not in {x for s in FEATURE_SCHEMAS.values() for x in s[:3]}, f'Metadata feature {k}')
        require(f.operation in OPERATIONS and f.requirements and type(f.min_samples) is int and f.min_samples >= 1, f'Invalid operation/dependencies {k}')
        require(f.operation != 'deferred' or (f.feature_set == 'extended' and bool(f.note)), f'Deferred definition incomplete {k}')
        require((f.family == 'frequency') == f.operation.startswith('fft_'), f'Frequency definition mismatch {k}')
        for r in f.requirements:
            require(r.dataset in DATASETS, f'Unknown dataset {k}')
            s = DATASETS[r.dataset]
            require(s['modality']==f.modality and r.phase in s['phases'], f'Invalid dataset/phase {k}')
            allowed = set(s['measured_columns']) | set(s['derived_columns'])
            require(bool(r.columns) and len(set(r.columns))==len(r.columns) and set(r.columns)<=allowed, f'Invalid dependency columns {k}')
        require(len(f.requirements)>=2 if f.operation in MULTI_INPUT else True, f'Missing ratio/difference dependency {k}')
        require(len(f.requirements[0].columns)==2 if f.operation in {'pair_slope','pair_corr'} else True, f'Paired operation needs two columns {k}')
        nparams = {'point':1,'window_slope':2,'last_mean':1,'fft_band':2,'decay':1}.get(f.operation,0)
        require(len(f.params)==nparams and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in f.params), f'Invalid parameters {k}')
        if nparams==2: require(f.params[1]>f.params[0], f'Invalid interval {k}')
        if f.operation in {'last_mean','decay'}: require(f.params[0]>0, f'Invalid duration {k}')
        if f.operation=='fft_band':
            rate=DATASETS[f.requirements[0].dataset]['nominal_hz']
            require(rate is None or f.params[1]<=rate/2, f'Band beyond nominal Nyquist {k}')
    for m in MODALITIES:
        names=[f.name for f in registry if f.modality==m and f.feature_set=='baseline']
        require(names==list(FEATURE_SCHEMAS[m][3:]),f'Baseline order/schema mismatch: {m}')
    return True


def default_config():
    return dict(version=CONFIG_VERSION, profile='baseline', feature_set='baseline',
                modalities=list(MODALITIES), include=[], exclude=[],
                diagnostics=dict(gap_factor=DIAGNOSTIC_DEFAULTS['gap_factor'],
                    fft_min_samples=MIN_FFT_SAMPLES,
                    fft_max_relative_jitter=DIAGNOSTIC_DEFAULTS['fft_max_relative_jitter'],
                    endpoint_tolerance_s=1e-6, slope_endpoint_intervals=1.5),
                windows=[])


def number(v, name, lo, hi=None, strict=False):
    require(type(v) in (int,float) and math.isfinite(v), f'{name}: finite number required')
    require((v>lo if strict else v>=lo) and (hi is None or v<=hi), f'{name}: out of range')


def unique_list(v, name, allowed, nonempty=False):
    require(type(v) is list and all(type(x) is str for x in v), f'{name}: string list required')
    require(len(v)==len(set(v)) and (bool(v) or not nonempty), f'{name}: duplicate or empty list')
    require(set(v)<=set(allowed), f'{name}: unknown entries {sorted(set(v)-set(allowed))}')


def merge(base, override, path='config'):
    require(type(override) is dict, f'{path}: object required')
    require(set(override)<=set(base), f'{path}: unknown keys {sorted(set(override)-set(base))}')
    out=copy.deepcopy(base)
    for k,v in override.items():
        out[k]=merge(base[k],v,f'{path}.{k}') if type(base[k]) is dict else copy.deepcopy(v)
    return out


def _selected(config):
    # Explicit includes add extended definitions even in a baseline selection;
    # baseline profile name remains reserved for the unmodified defaults.
    include,exclude=set(config['include']),set(config['exclude'])
    return tuple(f for f in REGISTRY if f.modality in config['modalities'] and
                 (f.feature_set=='baseline' or config['feature_set']=='extended' or feature_key(f) in include)
                 and feature_key(f) not in exclude)


def validate_config(config):
    validate_registry()
    require(type(config) is dict and set(config)==set(default_config()), 'Invalid config keys')
    require(type(config['version']) is int and config['version']==CONFIG_VERSION, 'Unsupported config version')
    p=config['profile']; require(type(p) is str and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}',p) is not None,'Invalid profile')
    require(p.upper() not in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))},'Reserved Windows profile name')
    require(config['feature_set'] in ('baseline','extended'),'feature_set must be baseline or extended (baseline + extended)')
    unique_list(config['modalities'],'modalities',MODALITIES,True)
    for k in ('include','exclude'): unique_list(config[k],k,FEATURE_REGISTRY)
    require(not set(config['include']) & set(config['exclude']),'include/exclude overlap')
    for k in config['include']+config['exclude']:
        require(FEATURE_REGISTRY[k].modality in config['modalities'],f'Feature outside modality scope: {k}')
    require(all(FEATURE_REGISTRY[k].operation!='deferred' for k in config['include']), 'Deferred features cannot be explicitly activated')
    require(all(FEATURE_REGISTRY[k].feature_set=='baseline' or config['feature_set']=='extended' for k in config['exclude']), 'Cannot exclude an unselected feature')
    selected=_selected(config); keys={feature_key(f) for f in selected}
    require(all(any(f.modality==m and f.operation!='deferred' for f in selected) for m in config['modalities']), 'No calculable feature for selected modality')
    d=config['diagnostics']; require(type(d) is dict and set(d)==set(default_config()['diagnostics']),'Invalid diagnostics keys')
    # Gap definition fixed to the upstream contract; do not loosen readiness.
    require(type(d['gap_factor']) in (float,int) and d['gap_factor']==DIAGNOSTIC_DEFAULTS['gap_factor'],'gap_factor must match upstream default; runtime uses stricter upstream/feature checks')
    require(type(d['fft_min_samples']) is int and d['fft_min_samples']>=MIN_FFT_SAMPLES,'fft_min_samples below upstream default')
    number(d['fft_max_relative_jitter'],'fft_max_relative_jitter',0,DIAGNOSTIC_DEFAULTS['fft_max_relative_jitter'])
    number(d['endpoint_tolerance_s'],'endpoint_tolerance_s',0,1e-6)
    number(d['slope_endpoint_intervals'],'slope_endpoint_intervals',0,1.5)
    windows=config['windows']; require(type(windows) is list,'windows must be a list')
    seen=set()
    for w in windows:
        require(type(w) is dict and set(w)=={'id','dataset','phase','duration_s','overlap','features'},'Invalid window plan keys')
        i=w['id']; require(type(i) is str and re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}',i) is not None and i.casefold() not in seen,'Invalid/duplicate window ID'); seen.add(i.casefold())
        require(type(w['dataset']) is str and w['dataset'] in DATASETS,'Unknown window dataset')
        spec=DATASETS[w['dataset']]; require(w['phase'] in spec['phases'],'Invalid window phase')
        number(w['duration_s'],'duration_s',0,strict=True); number(w['overlap'],'overlap',0)
        require(w['overlap']<1,'Window overlap must be < 1')
        unique_list(w['features'],'window features',keys,True)
        for k in w['features']:
            f=FEATURE_REGISTRY[k]; r=f.requirements[0]
            require(window_eligible(f) and (r.dataset,r.phase)==(w['dataset'],w['phase']),f'Window incompatible feature {k}')
    if p.casefold()=='baseline': require(config==default_config(),'Use a distinct named profile for non-default feature settings')
    return True


def resolve_config(overrides=None):
    cfg=default_config() if overrides is None else merge(default_config(),overrides)
    validate_config(cfg)
    return cfg


def unique_pairs(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,f'Duplicate JSON key: {k}'); out[k]=v
    return out


def invalid_constant(value):
    raise ConfigError(f'Invalid JSON constant: {value}')


def load_config(path=None):
    if path is None: return resolve_config()
    with Path(path).open(encoding='utf-8-sig') as f:
        return resolve_config(json.load(f,object_pairs_hook=unique_pairs,parse_constant=invalid_constant))


def selected_features(config, modality=None, *, include_deferred=True):
    validate_config(config)
    require(modality is None or modality in MODALITIES,'Unknown modality')
    return tuple(f for f in _selected(config) if (modality is None or f.modality==modality) and (include_deferred or f.operation!='deferred'))


def registry_records(config=None):
    cfg=resolve_config() if config is None else config
    validate_config(cfg)
    keys={feature_key(f) for f in _selected(cfg)}
    out=[]
    for f in REGISTRY:
        row=asdict(f); row['key']=feature_key(f)
        row['selected']=row['key'] in keys
        row['definition_status']='DEFERRED' if f.operation=='deferred' else 'DEFINED'
        row['window_eligible']=window_eligible(f)
        row['requirements']=[dict(asdict(r),role=dependency_role(f,i),min_samples=required_samples(f,i,cfg)) for i,r in enumerate(f.requirements)]
        out.append(row)
    return out


def config_hash(config):
    validate_config(config)
    payload=dict(config=config,registry_version=REGISTRY_VERSION,registry=registry_records(config),
                 data_contract=DATASETS,safety=SAFETY_RULES,baseline_schema=FEATURE_SCHEMAS)
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write_template(path, *, extended=False):
    path=Path(path)
    require(path.suffix.lower()=='.json','Template must be JSON')
    require(not path.resolve().is_relative_to((PROJECT_DIR/'data').resolve()), 'Do not write into data/')
    cfg=resolve_config({'profile':'extended_v1','feature_set':'extended'}) if extended else resolve_config()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(cfg,f,indent=2,allow_nan=False); f.write('\n')
    return path


def self_test():
    from dataclasses import replace
    checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append(name)
    def reject(name,fn):
        try: fn()
        except (ConfigError,FileExistsError): check(name,True)
        else: check(name,False)
    base=resolve_config(); ext=resolve_config({'profile':'extended_v1','feature_set':'extended'})
    check('baseline schema and order',validate_registry() and len(selected_features(base))==sum(len(v)-3 for v in FEATURE_SCHEMAS.values())==42)
    check('extended registry coverage',len(REGISTRY)==len(FEATURE_REGISTRY)==len(selected_features(ext))==82)
    check('deferred candidates retained but not calculable',sum(f.operation=='deferred' for f in selected_features(ext))==7 and len(selected_features(ext,include_deferred=False))==75)
    check('modality counts',[len(selected_features(ext,m)) for m in MODALITIES]==[10,23,24,16,9])
    check('fresh defaults',default_config()==base and default_config()['diagnostics'] is not base['diagnostics'])
    f=FEATURE_REGISTRY['temperature.deltaT15']; check('exact 15s definition without extrapolation',f.params==(15,) and SAFETY_RULES['no_extrapolation'])
    f=FEATURE_REGISTRY['material.acc_dominant_frequency']; check('FFT reference dependency distinct',required_samples(f,0,ext)==32 and required_samples(f,1,ext)==1)
    f=FEATURE_REGISTRY['content.stop_energy_ratio']; check('ratio dependencies both measured',all(dependency_role(f,i)=='analysis' for i in range(2)))
    check('signed effort max distinct from absolute peak',FEATURE_REGISTRY['weight.gripper_effort_max'].operation=='max' and FEATURE_REGISTRY['weight.gripper_lift_effort_peak'].operation=='peak')
    cfg=resolve_config({'profile':'custom','modalities':['content'],'include':['content.shake_ac_rms'],'exclude':['content.shake_peak']})
    check('explicit feature inclusion and exclusion',len(selected_features(cfg))==8 and 'content.shake_ac_rms' in {feature_key(f) for f in selected_features(cfg)} and 'content.shake_peak' not in {feature_key(f) for f in selected_features(cfg)})
    w=dict(id='rub_1s',dataset='material_imu',phase='rub',duration_s=1.,overlap=.5,features=['material.acc_rms'])
    wc=resolve_config({'profile':'window_test','windows':[w]})
    check('explicit window plan accepted',wc['windows']==[w] and not base['windows'])
    check('hash deterministic and profile-sensitive',config_hash(base)==config_hash(resolve_config()) and config_hash(base)!=config_hash(ext) and config_hash(base)!=config_hash(wc))
    check('no label dependencies',all(not set(r.columns)&{s[2] for s in FEATURE_SCHEMAS.values()} for f in REGISTRY for r in f.requirements))
    reject('unknown config key',lambda:resolve_config({'bogus':True}))
    reject('baseline cannot change',lambda:resolve_config({'feature_set':'extended'}))
    reject('unsafe profile name',lambda:resolve_config({'profile':'../bad'}))
    reject('reserved Windows profile',lambda:resolve_config({'profile':'CON'}))
    reject('unknown feature',lambda:resolve_config({'profile':'x','include':['content.bad']}))
    reject('duplicate feature',lambda:resolve_config({'profile':'x','include':['content.shake_ac_rms']*2}))
    reject('overlapping include/exclude',lambda:resolve_config({'profile':'x','include':['content.shake_rms'],'exclude':['content.shake_rms']}))
    reject('feature outside modality',lambda:resolve_config({'profile':'x','modalities':['content'],'include':['temperature.T0']}))
    reject('deferred activation',lambda:resolve_config({'profile':'x','include':['stiffness.contact_onset_time']}))
    reject('looser FFT jitter',lambda:resolve_config({'profile':'x','diagnostics':{'fft_max_relative_jitter':.1}}))
    reject('too few FFT samples',lambda:resolve_config({'profile':'x','diagnostics':{'fft_min_samples':16}}))
    reject('nonfinite diagnostic',lambda:resolve_config({'profile':'x','diagnostics':{'fft_max_relative_jitter':float('nan')}}))
    reject('invalid overlap',lambda:resolve_config({'profile':'x','windows':[dict(w,overlap=1)]}))
    reject('invalid window duration',lambda:resolve_config({'profile':'x','windows':[dict(w,duration_s=0)]}))
    reject('cross-sensor window feature',lambda:resolve_config({'profile':'x','windows':[dict(w,features=['material.fsr_rms'])]}))
    reject('cross-phase ratio window',lambda:resolve_config({'profile':'x','windows':[dict(w,dataset='content',phase='shake_stop',features=['content.stop_energy_ratio'])]}))
    reject('duplicate window ID',lambda:resolve_config({'profile':'x','windows':[w,dict(w,id='RUB_1S')]}))
    reject('registry baseline schema mismatch',lambda:validate_registry(REGISTRY[1:]))
    reject('registry invalid dependency',lambda:validate_registry((replace(REGISTRY[0],requirements=(Requirement('temperature','temp_baseline',('liquid_temp_C',)),)),)+REGISTRY[1:]))
    with tempfile.TemporaryDirectory(prefix='cdp_feature_config_') as td:
        p=Path(td)/'baseline.json'; write_template(p)
        check('baseline template round-trip',load_config(p)==base and config_hash(load_config(p))==config_hash(base))
        reject('template no overwrite',lambda:write_template(p))
        e=Path(td)/'extended.json'; write_template(e,extended=True)
        check('extended template round-trip',load_config(e)==ext)
        b=Path(td)/'bad.json'; b.write_text('{"profile":"x","profile":"y"}',encoding='utf-8')
        reject('duplicate JSON key',lambda:load_config(b))
        b.write_text('{"diagnostics":{"fft_max_relative_jitter":NaN}}',encoding='utf-8')
        reject('JSON NaN rejected',lambda:load_config(b))
    print(f'Self-test PASS | {len(checks)} checks')
    for name in checks: print(f'  [PASS] {name}')
    return len(checks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    p.add_argument('--extended',action='store_true',help='Use extended candidate profile, or write its template')
    a=p.add_mutually_exclusive_group()
    a.add_argument('--check',action='store_true')
    a.add_argument('--show',action='store_true')
    a.add_argument('--list-features',action='store_true')
    a.add_argument('--write-template',type=Path)
    a.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.config and (args.extended or args.write_template or args.self_test): p.error('--config cannot be combined with --extended, --write-template or --self-test')
    if args.extended and args.self_test: p.error('--extended cannot be combined with --self-test')
    try:
        if args.self_test: self_test(); return 0
        if args.write_template: print(f'Template created: {write_template(args.write_template,extended=args.extended)}'); return 0
        cfg=resolve_config({'profile':'extended_v1','feature_set':'extended'}) if args.extended else load_config(args.config)
        if args.show: print(json.dumps(cfg,indent=2,allow_nan=False)); return 0
        if args.list_features: print(json.dumps(registry_records(cfg),indent=2,allow_nan=False)); return 0
        selected=selected_features(cfg); deferred=sum(f.operation=='deferred' for f in selected)
        print(f'=== CDP Feature Configuration | {cfg["profile"]} ===')
        print(f'Registry: {REGISTRY_VERSION} | Config version: {CONFIG_VERSION}')
        for m in MODALITIES:
            fs=selected_features(cfg,m); all_fs=[f for f in REGISTRY if f.modality==m]
            print(f'{m}: baseline {sum(f.feature_set=="baseline" for f in all_fs)} | extended {sum(f.feature_set=="extended" for f in all_fs)} | selected {len(fs)} | deferred {sum(f.operation=="deferred" for f in fs)}')
        print(f'Registry candidates: {len(REGISTRY)} | Selected: {len(selected)} | Defined: {len(selected)-deferred} | Deferred: {deferred}')
        print(f'Window plans: {len(cfg["windows"])} | Feature config SHA256: {config_hash(cfg)}')
        print('[NOTE] Definitions only. DEFINED does not mean runtime-ready. No features computed.')
        print('[NOTE] deltaT15 requires a valid observation/bracket at 15s; no extrapolation.')
        print('Config validation: PASS (static only)')
        return 0
    except (ConfigError,OSError,json.JSONDecodeError) as exc:
        print(f'[FAIL] {exc}',file=sys.stderr); return 1

if __name__=='__main__':
    raise SystemExit(main())
