"""Bounded, cached per-person visible-orientation classification after capture."""
import hashlib
import json
import time
from pathlib import Path
from jev_probe import classify


def analyze(folder, observations, duration, classifier=classify, budget_seconds=120):
    folder = Path(folder)
    cache = folder / 'analysis_cache' / 'jev_v2_face_crop'
    cache.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + budget_seconds
    rows, calls, failures = {}, 0, 0
    # Interleave participants so a slow provider cannot consume the budget on one person.
    selected = []
    for pid, samples in observations.items():
        last = -float('inf')
        rows[pid] = {'samples': [], 'errors': 0}
        for sample in sorted(samples,key=lambda x:x['timestamp']):
            if sample['timestamp']-last >= 2:
                selected.append((sample['timestamp'],pid,sample))
                last=sample['timestamp']
    for timestamp,pid,sample in sorted(selected):
        if time.monotonic() >= deadline or failures >= 3:
            break
        path = folder / sample['frame_path']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = cache / (digest+'.json')
        try:
            if target.exists():
                result=json.loads(target.read_text(encoding='utf-8'))
            else:
                if calls >= 120: break
                calls += 1
                result=classifier(path)
                target.write_text(json.dumps(result),encoding='utf-8')
            answer=result['answers']['visible_orientation']
            rows[pid]['samples'].append(dict(timestamp=timestamp, frame_path=sample['frame_path'],
                label=answer['choice'], confidence=answer['confidence']))
        except Exception:
            failures += 1
            rows[pid]['errors'] += 1
    for row in rows.values():
        valid=[s for s in row['samples'] if s['label'] in ('camera_facing','turned_away') and s['confidence'] >= .8]
        # Actual sampled time bins, never multiply a single observation into coverage.
        row['coverage_pct']=min(100,100*sum(min(2,max(0,duration-s['timestamp'])) for s in valid)/max(1,duration))
        row['classified_samples']=len(valid)
        row['camera_facing_pct']=(round(100*sum(s['label']=='camera_facing' for s in valid)/len(valid),1)
            if len(valid)>=5 and row['coverage_pct']>=20 else None)
        row['status']='measured' if row['camera_facing_pct'] is not None else 'insufficient_coverage'
    return {'model':'typesafe/jev-1.14','experimental':True,'sample_interval_seconds':2,
        'note':'Visible orientation, not mental attention. Only confidence >=0.8 is aggregated; at least five samples and 20% coverage required.',
        'api_calls':calls,'errors':failures,'participants':rows}
