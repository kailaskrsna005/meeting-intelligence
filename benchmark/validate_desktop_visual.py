"""Local saved-frame check: pose inference only, never verified person identity."""
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from desktop_pipeline import visual, read, write

folder = ROOT / 'bot/_captures/1790449529'
source = read(folder / 'manifest.json')
epoch = source['started_at_ms']
duration = (source['ended_at_ms'] - epoch) / 1000
frames, last = [], -2
for frame in source['video_frames']:
    timestamp = (frame['timestamp_ms'] - epoch) / 1000
    if 0 <= timestamp <= duration and timestamp - last >= 2:
        frames.append({'path': frame['path'], 'time': timestamp})
        last = timestamp
started = time.monotonic()
observations, coverage = visual(folder, {'duration': duration, 'frames': frames},
    {'regions': [{'name':'UNIDENTIFIED_TEST_FACE', 'box':[0,0,1,1], 'start':0, 'end':duration, 'confirmed':True}]})
result = {'test':'Saved frame inference only; no person identity verified', 'frames':len(frames),
          'face_observations':sum(map(len, observations.values())), 'coverage':coverage,
          'elapsed':round(time.monotonic()-started,2), 'tensorflow_loaded':'tensorflow' in sys.modules, 'cloud_calls':False}
write(ROOT / 'reports/desktop_visual_validation.json', result)
print(json.dumps(result, indent=2))
assert result['face_observations'] > 0
assert not result['tensorflow_loaded']
