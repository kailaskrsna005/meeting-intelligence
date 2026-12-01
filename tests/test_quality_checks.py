import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from quality_checks import capture_quality


class QualityChecksTests(unittest.TestCase):
    def test_missing_report_never_passes_and_stale_manual_review_is_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            report_dir = folder / 'report'
            report_dir.mkdir()
            result = capture_quality(folder, report_dir)
            self.assertEqual(result['status'], 'needs_review')
            self.assertEqual(next(c for c in result['checks'] if c['key'] == 'transcript')['state'], 'missing')
            (report_dir / 'report.json').write_text(json.dumps({'transcript': 'Alice: Hello', 'duration_seconds': 3}))
            (folder / 'local_review').mkdir()
            review = {'tracks': [{'track': 'TRACK_00', 'participant_name': 'Alice'}]}
            (folder / 'local_review/speaker_verification.json').write_text(json.dumps(review))
            self.assertTrue(capture_quality(folder, report_dir)['report_stale'])
            (report_dir / 'analysis_evidence.json').write_text(json.dumps({'speaker_verification': review}))
            result = capture_quality(folder, report_dir)
            self.assertFalse(result['report_stale'])
            self.assertEqual(next(c for c in result['checks'] if c['key'] == 'identity')['state'], 'review')

    def test_time_bounds_and_unavailable_vision_remain_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'report.json').write_text(json.dumps({'transcript': 'Unknown: hello', 'summary': 'Hello',
                'duration_seconds': 3, 'participants': [{'engagement_pct': None, 'engagement_unavailable': True}]}))
            (folder / 'utterances.json').write_text(json.dumps([{'start': 1, 'end': 4, 'speaker': 'UNKNOWN_TRACK_00'}]))
            rows = {r['key']: r for r in capture_quality(folder, folder)['checks']}
            self.assertEqual(rows['transcript']['state'], 'missing')
            self.assertEqual(rows['vision']['state'], 'review')
            self.assertEqual(rows['identity']['state'], 'review')


if __name__ == '__main__':
    unittest.main()
