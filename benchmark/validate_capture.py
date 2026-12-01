"""Build an auditable report from cached ASR comparison and explicit speaker review."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in ('bot', 'llm'):
    sys.path.insert(0, str(ROOT / directory))
from analyze_capture import analyze_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory')
    parser.add_argument('--provider', choices=['deepgram', 'groq'], default='deepgram')
    parser.add_argument('--speaker-verification')
    parser.add_argument('--allow-cloud-report', action='store_true', required=True,
                        help='Send the cached transcript to configured Groq/Gemini for extraction')
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from combined import extract_all
    folder = Path(args.capture_directory)
    output = folder / f'validation_{args.provider}'
    output.mkdir(exist_ok=True)

    def transcribe(path):
        cached = json.loads((folder / 'asr_comparison' / f'{Path(path).stem}.{args.provider}.json').read_text(encoding='utf-8'))
        if 'result' not in cached:
            raise ValueError('Cached provider transcription failed')
        return dict(cached['result'], backend=args.provider, source='cached comparison of timed audio')

    def extract(transcript):
        result = extract_all(transcript)
        (output / 'extraction.json').write_text(
            result.model_dump_json(indent=2) if result else 'null', encoding='utf-8')
        return result

    report = analyze_capture(folder, output_dir=output, transcriber=transcribe, extractor=extract,
                             speaker_verification=args.speaker_verification,
                             additional_warnings=[
                                 'VALIDATION DRAFT: ASR providers disagree on some wording. No manually corrected word-level reference is available; transcript and derived findings require review.',
                                 'Speaking-time figures use ASR utterance spans and are approximate, not independently measured voice activity.',
                             ])
    utterances = json.loads((output / 'utterances.json').read_text(encoding='utf-8'))
    evidence = json.loads((output / 'analysis_evidence.json').read_text(encoding='utf-8'))
    checks = {
        'report_formats_exist': all((output / f'report.{suffix}').exists() for suffix in ['html', 'md', 'json']),
        'timestamps_within_recording': all(0 <= u['start'] < u['end'] <= report.duration_seconds for u in utterances),
        'transcript_nonempty': bool(report.transcript.strip()),
        'summary_nonempty': bool(report.summary.strip()),
        'unknown_speech_present': any(u['speaker'].startswith('UNKNOWN_') for u in utterances),
        'manual_speaker_labels_applied': bool(evidence['speaker_verification']),
        'automatic_identity_validated': False,
        'transcription_accuracy_scored': False,
        'visual_engagement_available': any(not p.engagement_unavailable for p in report.participants),
        'positive_decision_task_accuracy_validated': False,
    }
    (output / 'validation_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2), flush=True)
    print((output / 'extraction.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
