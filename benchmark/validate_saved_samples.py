"""Repeatable saved-recording validation, plus labeled AMI diarization scoring.

Run from the project root. Uses the already-configured transcription/LLM/vision
providers on project test recordings. Saves raw ASR output to support review.
"""
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'audio'))
sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
OUT = ROOT / 'reports' / 'additional_validation'
OUT.mkdir(parents=True, exist_ok=True)


def save(results):
    (OUT / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


def benchmark_ami():
    from ami_ground_truth import load_ground_truth
    from diarize import diarize
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    def annotation(turns):
        result = Annotation()
        for i, turn in enumerate(turns):
            if turn['end'] > turn['start']:
                result[Segment(turn['start'], turn['end']), i] = turn['speaker']
        return result

    reference_turns = load_ground_truth(str(ROOT / 'data/benchmarks/ES2002a/annotations'), 'ES2002a', 180)
    reference = annotation(reference_turns)
    started = time.monotonic()
    print('AMI: running LOCAL pyannote only; benchmark audio is not uploaded.', flush=True)
    response = {'turns': diarize(str(ROOT / 'data/benchmarks/ES2002a/ES2002a.Mix-Headset.first3min.wav'))}
    (OUT / 'ami_local_diarization.json').write_text(json.dumps(response, indent=2), encoding='utf-8')
    hypothesis = annotation(response['turns'])
    details = DiarizationErrorRate(collar=0.0, skip_overlap=False)(
        reference, hypothesis, uem=Timeline([Segment(0, 180)]), detailed=True)
    result = {
        'name': 'AMI ES2002a, first 180 seconds', 'seconds': round(time.monotonic() - started, 2),
        'reference_speakers': len(reference.labels()), 'detected_speakers': len(hypothesis.labels()),
        'provider': 'local pyannote/speaker-diarization-3.1',
        'metric': 'DER, zero collar, overlapping speech included, evaluation interval 0–180s',
        'details': {key: float(value) for key, value in details.items()},
        'der_percent': round(float(details['diarization error rate']) * 100, 2),
    }
    print('AMI_RESULT ' + json.dumps(result), flush=True)
    return result


def main():
    results = {'recordings': [], 'benchmark': None}
    print('Loading analysis engine once for both video samples...', flush=True)
    import main as engine
    import transcribe_deepgram as deepgram
    original = deepgram.transcribe_and_diarize
    cases = [
        ('meet_60sec', 'Meet - nrd-shew-asq - Google Chrome 2026-08-23 15-16-11.mp4'),
        ('meeting_5min', 'sample1.5min.mp4'),
    ]
    for label, filename in cases:
        output = OUT / label
        output.mkdir(exist_ok=True)
        def saved_transcriber(path, _output=output):
            result = original(path)
            (_output / 'raw_transcription.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            return result
        deepgram.transcribe_and_diarize = saved_transcriber
        started = time.monotonic()
        print(f'\nVALIDATING {filename}', flush=True)
        try:
            report = engine.run(str(ROOT / 'data/sample_meetings' / filename), output_dir=str(output))
            raw_path = output / 'raw_transcription.json'
            raw = json.loads(raw_path.read_text(encoding='utf-8')) if raw_path.exists() else None
            row = {
                'file': filename, 'report': str(output / 'report.html'),
                'processing_seconds': round(time.monotonic() - started, 2),
                'duration_seconds': report.duration_seconds,
                'raw_speaker_count': len({t['speaker'] for t in raw.get('turns', [])}) if raw else None,
                'transcription_backend': 'Deepgram' if raw else 'Fallback used; inspect run log',
                'reported_speaking_participants': len([p for p in report.participants if p.speaking_time_seconds > 0]),
                'visible_roster_count': len(report.present),
                'measured_participants': [p.model_dump() for p in report.participants],
                'summary_present': bool(report.summary), 'decisions': report.decisions,
                'tasks': report.action_items, 'pending_topics': report.pending_topics,
                'warnings': report.analysis_warnings, 'linking_suspect': report.linking_suspect,
                'transcript_words_approx': len(report.transcript.split()),
                'ground_truth_status': 'No manual speaker/transcript labels; successful output is not an accuracy measurement',
            }
        except Exception as exc:
            traceback.print_exc()
            row = {'file': filename, 'error': f'{type(exc).__name__}: {exc}'}
        results['recordings'].append(row)
        save(results)
        print('VIDEO_RESULT ' + json.dumps(row), flush=True)
    deepgram.transcribe_and_diarize = original
    try:
        results['benchmark'] = benchmark_ami()
    except Exception as exc:
        traceback.print_exc()
        results['benchmark'] = {'error': f'{type(exc).__name__}: {exc}'}
    save(results)
    print(f'Validation results: {OUT / "results.json"}', flush=True)


if __name__ == '__main__':
    main()
