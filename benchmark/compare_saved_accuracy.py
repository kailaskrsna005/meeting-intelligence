"""Resumable comparison; never modifies saved recordings or their reviews."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'audio'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
from transcribe_assemblyai import transcribe_assemblyai
from transcribe_deepgram import transcribe_and_diarize

OUT = ROOT / 'reports/accuracy_comparison_2026-10-14'

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--provider', choices=['assemblyai_auto', 'assemblyai_en_hi', 'assemblyai_u2', 'assemblyai_known_count', 'assemblyai_verbatim', 'assemblyai_fullspeech', 'assemblyai_context', 'deepgram_multi', 'deepgram_fullspeech'], required=True)
    parser.add_argument('--fixture', help='Run one fixture name only')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fixtures = [(f'{sid}_{track}', ROOT / f'desktop_sessions/three_person_{sid}/{track}.wav')
                for sid in ('1791913130', '1791913340', '1791913573') for track in ('remote', 'mic')]
    fixtures.append(('ami', ROOT / 'data/benchmarks/ES2002a/ES2002a.Mix-Headset.first3min.wav'))
    summary = []
    for name, path in fixtures:
        if args.fixture and name != args.fixture:
            continue
        with path.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        for provider in (args.provider,):
            cache = OUT / f'{name}_{provider}.json'
            start = time.monotonic()
            print(f'Running {name} {provider}', flush=True)
            try:
                if cache.exists():
                    result = json.loads(cache.read_text(encoding='utf-8'))
                else:
                    if provider.startswith('assemblyai_'):
                        result = transcribe_assemblyai(path, diarize=True,
                            language='en' if provider in ('assemblyai_known_count','assemblyai_verbatim','assemblyai_fullspeech','assemblyai_context') else 'en-hi' if provider == 'assemblyai_en_hi' else 'auto',
                            disfluencies=provider in ('assemblyai_verbatim','assemblyai_fullspeech'),
                            keyterms=['Acme','ICP','GTM','MCP','Alex','Jordan','Taylor','Sam'] if provider=='assemblyai_context' else None,
                            speakers_expected=(4 if name=='ami' else 1 if name.endswith('_mic') else 2) if provider in ('assemblyai_known_count','assemblyai_verbatim') else None,
                            model='universal-2' if provider == 'assemblyai_u2' else 'universal-3-5-pro',
                            job_path=cache.with_suffix('.job.json'), timeout_seconds=300)
                    else:
                        result = transcribe_and_diarize(str(path),
                            language='en' if name=='ami' and provider=='deepgram_fullspeech' else 'multi',
                            filler_words=provider=='deepgram_fullspeech')
                    result['source_sha256'] = digest
                    result['wall_seconds'] = round(time.monotonic()-start, 2)
                    save(cache, result)
                assert result['source_sha256'] == digest, 'Source changed; use a new comparison directory'
                segments = result['segments']
                item = dict(fixture=name, provider=provider, segments=len(segments),
                    speakers=len({s.get('speaker') for s in segments}),
                    words=sum(len(s.get('words', [])) for s in segments), wall_seconds=result.get('wall_seconds'))
                (OUT / f'{name}_{provider}.txt').write_text('\n'.join(
                    f"[{s['start']:.2f}-{s['end']:.2f}] {s.get('speaker')}: {s['text']}" for s in segments), encoding='utf-8')
            except Exception as exc:
                item = dict(fixture=name, provider=provider, error=type(exc).__name__)
            summary.append(item)
            save(OUT / f'{provider}_run_summary.json', summary)
            print(json.dumps(item), flush=True)

if __name__ == '__main__':
    main()
