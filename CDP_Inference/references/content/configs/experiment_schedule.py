"""Fixed 68-second Content-only protocol; source schedule from user."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT/'configs/experiment_schedule.json'
EXPECTED = [('open',3),('level',5),('reach_j3',6),('reach_j2',6),('j4_after',4),('pre_move',4),('settle',2),('approach',7.5),('hold',1),('lift',6),('lift_hold',3),('shake',3.5),('shake_stop',2),('lower',6),('release',3),('home',6)]
def load_config():
    c=json.loads(CONFIG_PATH.read_text(encoding='utf-8-sig'))
    t=0; expected=[]
    for phase,duration in EXPECTED:
        expected.append(dict(phase=phase,start_s=t,end_s=t+duration)); t+=duration
    if c['schedule']!=expected or c['record_phases']!=['shake','shake_stop'] or c['sample_hz']!=500 or c['baud']!=460800:
        raise ValueError('Protocol mismatch: expected fixed 68s / C 500Hz / shake and shake_stop')
    if c['piezo_channel'] not in ('piezo1','piezo2') or c['labels']!={'0':'Water','1':'Cooking Oil','2':'Honey'} or c['cups']!=['CUP_A','CUP_B'] or c['seed']!=42:
        raise ValueError('Invalid fixed experiment settings')
    if not c['sensor_placement_id'].strip() or not c['protocol_id'].strip(): raise ValueError('Missing protocol/placement ID')
    return c
def build_schedule(c=None): return (c or load_config())['schedule']
def build_measurement_windows(c=None):
    c=c or load_config(); return [s for s in c['schedule'] if s['phase'] in c['record_phases']]
def get_current_phase(t,c): return next((s['phase'] for s in c['schedule'] if s['start_s']<=t<s['end_s']),None)
def show_schedule(c=None):
    c=c or load_config(); print('\n=== Robot Schedule ===')
    for s in c['schedule']: print(f"{s['start_s']:6.2f}s {s['phase']:12} start\n{s['end_s']:6.2f}s {s['phase']:12} end")
    print('Total duration: 68.00s\n=== Sensor Measurement Windows ===')
    for s in build_measurement_windows(c): print(f"C / {s['phase']}: {s['start_s']:.2f} ~ {s['end_s']:.2f}s")
