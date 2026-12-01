"""Actual ASR + LLM test using only fictional, locally synthesized speech.

Run create_generated_speech.ps1 first. Identity metadata is a synthetic fixture;
this verifies the integration, not real Meet's participant protocol.
"""
import array
import json
import sys
import time
import wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bot'))
from capture_store import TrackCapture
from analyze_capture import analyze_capture
from test_bot_pipeline import metadata_messages
from test_regressions import encode

root = Path(__file__).resolve().parents[1]
folder = root / 'bot' / '_captures' / f'generated_meeting_{time.time_ns()}'
capture = TrackCapture(folder)
capture.started_at_ms = 1000
roster, collections = metadata_messages()
capture.metadata_message('roster', roster, 1000)
capture.metadata_message('collections', collections, 1000)
start = 1000
for who, source in [('alice', '101'), ('bob', '202')]:
    with wave.open(str(root / 'tests' / 'generated_speech' / f'{who}.wav')) as f:
        assert f.getsampwidth() == 2
        rate, channels = f.getframerate(), f.getnchannels()
        raw = array.array('h', f.readframes(f.getnframes()))
    samples = [sum(raw[i:i + channels]) / channels / 32768 for i in range(0, len(raw), channels)]
    for i in range(0, len(samples), rate):
        chunk = samples[i:i + rate]
        capture.audio_chunk(who, encode(chunk), rate, len(chunk), start + i / rate * 1000,
                            [{'source': source, 'audio_level': .2, 'fresh': True}])
    start += len(samples) / rate * 1000 + 1000
capture.ended_at_ms = start
capture.close()
manifest_path = folder / 'manifest.json'
manifest = json.loads(manifest_path.read_text())
manifest['session_kind'] = 'synthetic_fixture'
manifest_path.write_text(json.dumps(manifest, indent=2))
report = analyze_capture(folder, root / 'reports' / 'generated_validation', analyze_video=False)
assert report.summary, 'Summary extraction unavailable'
assert any('Friday' in d for d in report.decisions), 'Release decision missing'
assert any(i.get('owner') == 'Bob' and 'Thursday' in (i.get('due') or '')
           and 'test' in i['task'].lower() for i in report.action_items), 'Bob testing task/deadline missing'
assert any(i.get('owner') == 'Alice' and 'Friday' in (i.get('due') or '')
           and 'slide' in i['task'].lower() for i in report.action_items), 'Alice slides task/deadline missing'
assert report.pending_topics, 'Unresolved screen-sharing question missing'
assert 'Alice:' in report.transcript and 'Bob:' in report.transcript, 'Speaker labels missing'
print(json.dumps({'result': 'PASS', 'summary': report.summary, 'decisions': report.decisions,
                  'tasks': report.action_items, 'pending_topics': report.pending_topics,
                  'report': str(root / 'reports' / 'generated_validation' / 'report.html')}, indent=2))
