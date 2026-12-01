"""Real hosted ASR/LLM integration test with fictional synthesized speech only."""
import argparse
import json
import shutil
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from desktop_pipeline import read, write, stage, transcribe, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-cloud', action='store_true')
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error('--allow-cloud explicitly permits synthetic audio/text API tests')
    folder = ROOT / 'desktop_sessions' / 'synthetic_validation'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {'duration':0, 'mode':'synthetic_fixture', 'frames':[], 'tracks':{},
                'warnings':['SYNTHETIC TEST: fictional generated voices, fixture names and channel timing; not a live desktop or speaker-accuracy validation.']}
    offset = 0
    for label, person in [('mic','alice'), ('remote','bob')]:
        source = ROOT / 'tests/generated_speech' / (person+'.wav')
        shutil.copyfile(source, folder / (label+'.wav'))
        with wave.open(str(source), 'rb') as audio:
            length = audio.getnframes()/audio.getframerate()
        manifest['tracks'][label] = {'path':label+'.wav','offset':offset}
        offset += length + 1
    manifest['duration'] = offset
    write(folder / 'manifest.json', manifest)
    write(folder / 'config.json', {'monitor':1,'duration':offset,'fixture':True})
    transcribe(folder)
    review = read(folder / 'transcript.json')
    for row in review['rows']:
        row['name'] = 'Alice' if row['track']=='mic' else 'Bob'
    write(folder / 'review.json', review)
    result = report(folder)
    checks = {'summary': bool(result.summary),
              'exactly_two_distinct_tasks': len(result.action_items) == 2,
              'friday_decision': any('Friday' in d for d in result.decisions),
              'bob_test_task': any(i.get('owner')=='Bob' and 'test' in i['task'].lower() and 'Thursday' in (i.get('due') or '') for i in result.action_items),
              'alice_slides_task': any(i.get('owner')=='Alice' and 'slide' in i['task'].lower() and 'Friday' in (i.get('due') or '') for i in result.action_items),
              'unresolved_topic': bool(result.pending_topics),
              'unknown_vision_unavailable': all(p.engagement_unavailable for p in result.participants)}
    write(folder / 'validation.json', checks)
    print(json.dumps(checks,indent=2),flush=True)
    if not all(checks.values()):
        raise SystemExit('Some expected report fields did not match; inspect the saved report')


if __name__ == '__main__':
    main()
