"""Read-only evidence checks; passing file checks is not an accuracy benchmark."""
import json
from pathlib import Path


def read_optional(path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def capture_quality(folder, report_dir):
    folder, report_dir = Path(folder), Path(report_dir)
    manifest = read_optional(folder / 'manifest.json', {})
    report = read_optional(report_dir / 'report.json', {})
    evidence = read_optional(report_dir / 'analysis_evidence.json', {})
    utterances = read_optional(report_dir / 'utterances.json', [])
    review = read_optional(folder / 'local_review/speaker_verification.json', None)
    stale = bool(report) and review != evidence.get('speaker_verification')
    rows = []

    def add(key, label, state, detail):
        rows.append(dict(key=key, label=label, state=state, detail=detail))

    add('audio', 'Recorded audio', 'pass' if manifest.get('usable_audio') else 'missing',
        f"{sum(t.get('health') == 'nonzero_audio' for t in manifest.get('tracks', []))} audible transport tracks; listen to confirm separation.")
    coverage = [t['recording_interval_received_pct'] for t in evidence.get('tracks', [])
                if 'recording_interval_received_pct' in t]
    add('coverage', 'Received audio samples', 'pass' if coverage and min(coverage) >= 95 else 'review',
        f'Minimum track coverage: {min(coverage):.1f}%. Gaps may omit speech.' if coverage else 'Build a report to measure received-sample coverage.')
    duration = report.get('duration_seconds', 0)
    valid = bool(utterances) and all(0 <= u['start'] < u['end'] <= duration for u in utterances)
    incomplete = any('transcription failed' in w.lower() for w in report.get('analysis_warnings', []))
    add('transcript', 'Transcript and timing', 'pass' if valid and not incomplete and report.get('transcript', '').strip() else 'missing',
        'At least one track failed transcription; rebuild or inspect provider errors.' if incomplete else 'Timestamp bounds checked; wording still needs listening review.')
    total = sum(max(0, u['end'] - u['start']) for u in utterances)
    named = sum(max(0, u['end'] - u['start']) for u in utterances if not u['speaker'].startswith('UNKNOWN_'))
    manual = bool((evidence.get('speaker_verification') or {}).get('tracks'))
    inferred = any(u.get('identity_source') in ('active_speaker_timeline', 'caption_text_and_time_match') for u in utterances)
    named_pct = round(100 * named / total, 1) if total else 0
    add('identity', 'Speaker names', 'review' if manual or inferred or named_pct < 100 else 'pass',
        f'{named_pct:.1f}% of speech spans named. ' + ('Uses human-verified labels for this recording.' if manual else
        'Uses inferred activity/caption matches; check names and timing by listening.' if inferred else
        'Automatic evidence only; check for name swaps by listening.'))
    failed_extraction = any('extraction failed' in w.lower() for w in report.get('analysis_warnings', []))
    add('summary', 'Summary, decisions and tasks',
        ('pass' if report.get('findings_status') == 'human_reviewed' else 'review') if report.get('summary', '').strip() and not failed_extraction else 'missing',
        'Extraction completed; generated claims are unconfirmed until reviewed. Source citations do not verify interpretation.' if report.get('summary') and not failed_extraction else 'Summary extraction is missing or failed. Rebuild after checking provider access.')
    people = report.get('participants', [])
    measured = [p for p in people if p.get('engagement_pct') is not None and not p.get('engagement_unavailable', True)]
    add('vision', 'Per-person visual engagement', 'pass' if people and len(measured) == len(people) else 'review',
        f'{len(measured)} of {len(people)} participant rows have sufficient named face observations. Camera-off or unmatched faces remain unavailable.')
    exports = ['report.html', 'report.json', 'report.md', 'transcript.txt', 'utterances.json', 'analysis_evidence.json', 'engagement.json']
    add('exports', 'Report downloads', 'pass' if all((report_dir / f).is_file() for f in exports) else 'missing',
        'HTML, JSON, Markdown, transcript and analysis evidence files checked.')
    add('review', 'Speaker review applied', 'review' if stale else 'pass',
        'Speaker labels changed after this report. Rebuild to apply them.' if stale else 'Report matches the saved speaker review.')
    return {'capture_id': folder.name, 'report_stale': stale, 'checks': rows,
            'status': 'needs_review' if any(r['state'] != 'pass' for r in rows) else 'checks_passed',
            'note': 'These checks verify available evidence and files. Transcript accuracy, name correctness and visual interpretation require human review.'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory')
    args = parser.parse_args()
    folder = Path(args.capture_directory)
    print(json.dumps(capture_quality(folder, folder / 'report'), indent=2))
