"""Explicit cloud comparison of timed capture audio; caches provider evidence."""
import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in ('bot', 'audio'):
    sys.path.insert(0, str(ROOT / directory))
from analysis_inputs import crop_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory')
    parser.add_argument('--allow-cloud', action='store_true', required=True,
                        help='Send cropped audio to configured Deepgram and Groq services')
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from transcribe_deepgram import transcribe_deepgram
    from transcribe_groq import transcribe_groq
    folder = Path(args.capture_directory)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    output = folder / 'asr_comparison'
    output.mkdir(exist_ok=True)
    jobs = []
    for track in manifest['tracks']:
        if track['health'] != 'nonzero_audio':
            continue
        clip = output / f'{track["label"]}.wav'
        offset = crop_recording(folder / track['path'], clip, track['start_ms'],
                                manifest['started_at_ms'], manifest['ended_at_ms'])
        if offset is not None:
            for provider, fn in [('deepgram', transcribe_deepgram), ('groq', transcribe_groq)]:
                jobs.append((track['label'], provider, fn, clip))

    def run(job):
        label, provider, fn, clip = job
        path = output / f'{label}.{provider}.json'
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
        started = time.monotonic()
        row = {'track': label, 'provider': provider, 'clip': str(clip)}
        try:
            row['result'] = fn(str(clip))
        except Exception as exc:
            row['error'] = type(exc).__name__
        row['elapsed_seconds'] = round(time.monotonic() - started, 2)
        path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding='utf-8')
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, jobs))
    (output / 'comparison.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    for row in rows:
        result = row.get('result', {})
        text = result.get('text') or ' '.join(s.get('text', '') for s in result.get('segments', []))
        print(json.dumps({'track': row['track'], 'provider': row['provider'],
                          'seconds': row['elapsed_seconds'], 'text': text, 'error': row.get('error')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
