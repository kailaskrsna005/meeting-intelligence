"""Test local head-pose inference on saved frames, without claiming face identity."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from analyze_capture import visual_observations

folder = Path(sys.argv[1])
manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
epoch = manifest['started_at_ms']
frames = [f for f in manifest.get('video_frames', []) if epoch <= f['timestamp_ms'] <= manifest['ended_at_ms']]
# Separate diagnostic fixture only. Never overwrite the source manifest or a person's report.
fixture = dict(manifest, video_frames=[dict(f, participant_id='UNIDENTIFIED_TEST_FACE') for f in frames])
observations = visual_observations(folder, fixture, epoch).get('UNIDENTIFIED_TEST_FACE', [])
result = {'capture_id': folder.name, 'test': 'local face/head-pose inference only; identity not established',
          'sampled_frames': len(frames), 'single_face_observations': len(observations),
          'cloud_calls': False, 'identity_verified': False,
          'observations': observations}
output = ROOT / 'reports' / f'vision_validation_{folder.name}.json'
output.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k != 'observations'}, indent=2), flush=True)
print(f'Evidence saved: {output}', flush=True)
