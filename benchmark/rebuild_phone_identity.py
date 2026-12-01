"""Offline identity replay using saved provider outputs; no network calls."""
import sys, json, shutil, hashlib, socket
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
for p in ('bot','app','llm','vision'): sys.path.insert(0,str(ROOT/p))
from analyze_capture import analyze_capture
from combined import CombinedResult
from quality_checks import capture_quality
folder = ROOT/'bot/_captures/1792524192_90932c'
out = folder/'report'
backup = folder/'report_history/before_sole_remote_fix'
if not backup.exists(): shutil.copytree(out, backup)
evidence = json.loads((backup/'analysis_evidence.json').read_text())
observations = json.loads((backup/'engagement.json').read_text())
extracted = CombinedResult.model_validate(json.loads(next((folder/'analysis_cache').glob('extraction_*.json')).read_text()))
def transcribe(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return json.loads((folder/'analysis_cache'/f'deepgram_{digest}.json').read_text())
with patch('socket.socket.connect', side_effect=RuntimeError('Offline replay prohibits network')), \
     patch('analyze_capture.visual_observations', return_value=observations), \
     patch('jev_analysis.analyze', return_value=evidence.get('jev',{})):
    analyze_capture(folder, transcriber=transcribe, extractor=lambda _:extracted, use_jev=True)
quality = capture_quality(folder,out)
(out/'validation.json').write_text(json.dumps(quality,indent=2))
turns=json.loads((out/'utterances.json').read_text())
assert all(t['identity_source']=='sole_remote_participant' for t in turns)
assert all(t['speaker']=='spaces/bRpts-mILdkB/devices/106' for t in turns)
print(json.dumps({'turns_named':len(turns),'inference':'sole_remote_participant','quality':quality},indent=2))
