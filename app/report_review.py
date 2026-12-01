"""Local report review. No ASR, LLM calls or source transcript rewriting."""
import hashlib
import json
import tempfile
import time
from pathlib import Path
from desktop_pipeline import read, write


def revision(folder, output):
    source = (output / 'report.json').read_bytes()
    if (folder / 'review.json').exists():
        source += (folder / 'review.json').read_bytes()
    speaker_review = folder / 'local_review/speaker_verification.json'
    if speaker_review.exists():
        source += speaker_review.read_bytes()
    return hashlib.sha256(source).hexdigest()


def detail(folder, output):
    if not (output / 'report.json').exists():
        return None
    token = revision(folder, output)
    approved = read(folder / 'export_review.json') if (folder / 'export_review.json').exists() else {}
    data = read(output / 'report.json')
    return {'revision': token, 'approved': approved.get('revision') == token,
            'summary': data.get('summary', ''), 'decisions': data.get('decisions', []),
            'action_items': data.get('action_items', []), 'pending_topics': data.get('pending_topics', []),
            'warnings': data.get('analysis_warnings', [])}


def save(folder, output, body):
    from report_generator import generate_report
    from build_report import MeetingReport
    if not isinstance(body, dict) or body.get('confirmed') is not True:
        raise ValueError('Confirm that you reviewed the speaker names, transcript and report before exporting')
    current = detail(folder, output)
    if current is None or body.get('revision') != current['revision']:
        raise ValueError('The report changed. Reload this meeting before saving your report review')

    def text(value, limit, empty=True):
        if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
            raise ValueError('Invalid or oversized report text')
        return value.strip()

    def lines(value):
        if not isinstance(value, list) or len(value) > 100:
            raise ValueError('Use at most 100 report entries')
        return [text(v, 4000, False) for v in value]

    tasks = body.get('action_items')
    if not isinstance(tasks, list) or len(tasks) > 100:
        raise ValueError('Use at most 100 tasks')
    clean = []
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError('Invalid task')
        clean.append({'task': text(task.get('task'), 4000, False),
                      'owner': None if task.get('owner') is None else text(task.get('owner'), 100) or None,
                      'due': None if task.get('due') is None else text(task.get('due'), 200) or None})
    value = read(output / 'report.json')
    value.update(summary=text(body.get('summary'), 20000), decisions=lines(body.get('decisions')),
                 action_items=clean, pending_topics=lines(body.get('pending_topics')))
    value['findings_status'] = 'human_reviewed'
    # Edits invalidate machine citations. Preserve them in report_before_review.
    value['claim_evidence'] = []
    model = MeetingReport.model_validate(value)
    # Complete rendering before replacing any current export. Preserve the first
    # machine-generated report and an audit record of the submitted review.
    with tempfile.TemporaryDirectory(prefix='report-review-', dir=output.parent) as staging:
        generate_report(model, read(output / 'engagement.json'), staging)
        if not (output / 'report_before_review.json').exists():
            write(output / 'report_before_review.json', read(output / 'report.json'))
        (folder / 'export_review.json').unlink(missing_ok=True)
        for name in ('report.html', 'report.md', 'report.json', 'transcript.txt'):
            Path(staging, name).replace(output / name)
    write(folder / 'export_review.json', {'revision': revision(folder, output),
        'reviewed_at': time.time(), 'source_revision': current['revision'],
        'confirmed': True, 'edits': {k: value[k] for k in ('summary','decisions','action_items','pending_topics')}})
    return detail(folder, output)
