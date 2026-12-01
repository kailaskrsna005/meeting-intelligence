"""Replay saved ASR and extraction locally; no provider calls or source edits."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from analyze_capture import analyze_capture


def validate(folder, output):
    baseline_dir = folder / 'report'
    baseline = json.loads((baseline_dir / 'report.json').read_text(encoding='utf-8'))
    evidence = json.loads((baseline_dir / 'analysis_evidence.json').read_text(encoding='utf-8'))
    results = {t['track']: t['transcription'] for t in evidence['tracks'] if t.get('transcription')}
    checksums = {t['track']: hashlib.sha256(Path(t['clip']).read_bytes()).hexdigest()
                 for t in evidence['tracks'] if t.get('transcription')}

    def transcribe(path):
        label = path.stem
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[label]:
            raise ValueError('Replay audio does not match the cached ASR input')
        return results[label]

    extracted = SimpleNamespace(summary=baseline.get('summary', ''),
        decisions=baseline.get('decisions', []), pending_topics=baseline.get('pending_topics', []),
        action_items=[SimpleNamespace(model_dump=lambda row=row: row) for row in baseline.get('action_items', [])])
    output.mkdir(parents=True, exist_ok=True)
    review = folder / 'local_review/speaker_verification.json'
    summaries = []
    for mode in ('automatic_only', 'human_verified'):
        report_dir = output / mode
        analyze_capture(folder, report_dir, transcriber=transcribe,
                        extractor=lambda _: extracted, analyze_video=False,
                        speaker_verification=review if mode == 'human_verified' else None,
                        additional_warnings=['LOCAL IDENTITY REPLAY: cached ASR and previous summary reused; summary is not regenerated for changed speaker names.'])
        turns = json.loads((report_dir / 'utterances.json').read_text())
        audit = json.loads((report_dir / 'analysis_evidence.json').read_text())
        summaries.append({'mode': mode, 'utterances': len(turns),
                          'named_utterances': sum(not t['speaker'].startswith('UNKNOWN_') for t in turns),
                          'identity_sources': sorted({t.get('identity_source') or 'unresolved' for t in turns}),
                          'timeline': audit['speaker_timeline']})
    result = {'capture_id': folder.name, 'results': summaries,
              'cloud_calls': 0, 'note': 'Missing historical speaker activity cannot be reconstructed. Human names remain explicitly verified.'}
    (output / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.capture_directory, args.output_dir), indent=2))
