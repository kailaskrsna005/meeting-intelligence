"""Test full-recording AssemblyAI diarization, without a meeting bot."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'audio'))
from extract_audio import extract_wav
from transcribe_assemblyai import transcribe_assemblyai, CACHE_NAMESPACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--allow-cloud', action='store_true')
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error('--allow-cloud is required to upload this recording to AssemblyAI')
    source = args.recording.resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = ROOT / 'reports' / 'botfree_evaluation' / digest[:16]
    output.mkdir(parents=True, exist_ok=True)
    audio = output / 'audio.wav'
    if not audio.exists():
        extract_wav(str(source), str(audio))
    cache = output / f'{CACHE_NAMESPACE}_diarize_v1.json'
    if cache.exists():
        result = json.loads(cache.read_text(encoding='utf-8'))
    else:
        result = transcribe_assemblyai(audio, job_path=cache.with_suffix('.job.json'), diarize=True)
        cache.write_text(json.dumps(result, indent=2), encoding='utf-8')
    speakers = sorted({s['speaker'] for s in result['segments']} - {'UNKNOWN'})
    lines = ['# Bot-free diarization trial', '', f'Source: {source.name}',
             f'Speaker clusters found: {len(speakers)} ({", ".join(speakers)})', '',
             'Full recording, automatic speaker count, no real-name inference. '
             'Cluster count alone is not an accuracy measurement. Listen and label turns before claiming a pass.', '']
    for segment in result['segments']:
        lines.append(f"[{segment['start']:.2f}–{segment['end']:.2f}] Speaker {segment['speaker']}: {segment['text']}")
    (output / 'transcript.md').write_text('\n\n'.join(lines), encoding='utf-8')
    print(json.dumps({'source': source.name, 'speakers': speakers, 'segments': len(result['segments']),
                      'transcript': str(output / 'transcript.md')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
