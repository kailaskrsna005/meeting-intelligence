"""Compare AssemblyAI with Deepgram on identical timed tracks, preserving reports."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in ('bot', 'audio'):
    sys.path.insert(0, str(ROOT / directory))
from analysis_inputs import crop_recording
from transcribe_assemblyai import CACHE_NAMESPACE, is_available, transcribe_assemblyai
from transcribe_deepgram import transcribe_deepgram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory')
    parser.add_argument('--allow-cloud', action='store_true', help='Upload the timed tracks to the selected comparison services')
    parser.add_argument('--dry-run', action='store_true', help='Check prerequisites without uploading or writing files')
    args = parser.parse_args()
    folder = Path(args.capture_directory).resolve()
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    tracks = [t for t in manifest['tracks'] if t['health'] == 'nonzero_audio']
    if args.dry_run:
        print(json.dumps({'capture': folder.name, 'tracks': [t['label'] for t in tracks],
            'recording_seconds': (manifest['ended_at_ms'] - manifest['started_at_ms']) / 1000,
            'assemblyai_key_configured': is_available(), 'uploads': False}, indent=2))
        return
    if not args.allow_cloud:
        parser.error('--allow-cloud is required to send audio for this comparison')
    if not is_available():
        parser.error('Set ASSEMBLYAI_API_KEY in the project .env before running the comparison')
    output = folder / 'assemblyai_comparison'
    output.mkdir(exist_ok=True)
    rows = []
    for track in tracks:
        clip = output / f'{track["label"]}.wav'
        if crop_recording(folder / track['path'], clip, track['start_ms'], manifest['started_at_ms'], manifest['ended_at_ms']) is None:
            continue
        digest = hashlib.sha256(clip.read_bytes()).hexdigest()
        for provider, namespace in [('deepgram', 'deepgram'), ('assemblyai', CACHE_NAMESPACE)]:
            cache = folder / 'analysis_cache' / f'{namespace}_{digest}.json'
            cache.parent.mkdir(exist_ok=True)
            started = time.monotonic()
            row = {'track': track['label'], 'provider': provider, 'sha256': digest, 'cached': cache.exists()}
            try:
                if cache.exists():
                    result = json.loads(cache.read_text(encoding='utf-8'))
                else:
                    result = (transcribe_assemblyai(clip, job_path=cache.with_suffix('.job.json'))
                              if provider == 'assemblyai' else transcribe_deepgram(str(clip)))
                    cache.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
                row['result'] = result
                row['text'] = ' '.join(segment.get('text', '') for segment in result['segments'])
            except Exception as exc:
                row['error'] = type(exc).__name__
                print(f'{track["label"]} {provider}: {type(exc).__name__}', flush=True)
            row['elapsed_seconds'] = round(time.monotonic() - started, 2)
            rows.append(row)
            (output / 'comparison.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# AssemblyAI / Deepgram listening comparison', '',
             'Both providers received the same timed WAV bytes. Cached runs are not latency measurements.',
             'No word-error rate or winner is claimed without a corrected reference transcript.', '']
    for row in rows:
        lines.extend([f'## {row["track"]} — {row["provider"]}', '',
                      row.get('text') or f'Error: {row.get("error", "No speech returned")}', ''])
    (output / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')
    print(str(output / 'comparison.md'), flush=True)
    if any('error' in row for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
