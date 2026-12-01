"""Offline regressions for recording integrity and required report deliverables."""
import array
import base64
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for folder in ('aggregator', 'output', 'llm', 'bot'):
    sys.path.insert(0, str(ROOT / folder))
from capture_store import TrackCapture
from build_report import build_report
from report_generator import generate_report


def encode(values):
    return base64.b64encode(array.array('f', values).tobytes()).decode()


class CaptureTests(unittest.TestCase):
    def test_trimmed_packet_event_timestamp_matches_written_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.audio_chunk('a', encode([.2] * 800), 8000, 800, 1000)
            capture.audio_chunk('a', encode([.2] * 800), 8000, 800, 1050)
            capture.close()
            events = [json.loads(s) for s in (Path(folder) / 'events.jsonl').read_text().splitlines()]
            chunks = [e for e in events if e['event'] == 'chunk']
            self.assertEqual(chunks[1]['start_ms'], 1100)
            self.assertEqual(chunks[1]['sample_count'], 400)

    def test_silence_gaps_and_duplicate_packets_preserve_time(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.new_track('a', {'label': 'browser-label'})
            capture.audio_chunk('a', encode([0.5] * 800), 8000, 800, 1000)
            capture.audio_chunk('a', encode([0.0] * 800), 8000, 800, 1100)
            capture.audio_chunk('a', encode([0.25] * 800), 8000, 800, 1400)
            capture.audio_chunk('a', encode([0.25] * 800), 8000, 800, 1400)
            capture.close()
            capture.close()
            capture.audio_chunk('a', encode([1.0]), 8000, 1, 2000)
            with wave.open(str(Path(folder) / 'TRACK_00.wav')) as f:
                self.assertEqual(f.getnframes(), 4000)
                data = array.array('h', f.readframes(f.getnframes()))
            self.assertTrue(all(s == 0 for s in data[800:3200]))
            self.assertAlmostEqual(data[0] / 32767, .5, places=4)
            manifest = json.loads((Path(folder) / 'manifest.json').read_text())
            self.assertEqual(manifest['tracks'][0]['label'], 'TRACK_00')
            self.assertTrue(manifest['usable_audio'])
            self.assertFalse(manifest['identity_verified'])

    def test_invalid_format_and_silent_capture_are_not_success(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.audio_chunk('a', encode([0.] * 80), 8000, 80, 1000)
            capture.audio_chunk('a', encode([1.] * 80), 16000, 80, 1010)
            capture.audio_chunk('b', encode([float('nan')]), 8000, 1, 1000)
            capture.close()
            manifest = json.loads((Path(folder) / 'manifest.json').read_text())
            self.assertFalse(manifest['usable_audio'])
            self.assertIn('a', manifest['errors'])
            self.assertIn('b', manifest['errors'])


class ReportTests(unittest.TestCase):
    def test_deliverables_render_and_escape_transcript(self):
        report = build_report(
            'UNKNOWN_SPEAKER: <script>alert(1)</script>',
            [{'speaker': 'p1', 'start': 0, 'end': 3}, {'speaker': 'p2', 'start': 4, 'end': 6}],
            {}, [], speaker_names={'p1': 'Alice', 'p2': 'Bob'}, duration_seconds=12,
            video_coverage={'p1': 100, 'p2': 0},
            engagement_by_person={'p1': [{'timestamp': 1, 'engaged': True}, {'timestamp': 2, 'engaged': False}]},
            summary='Agreed to test capture.', decisions=['Test on Monday'],
            action_items=[{'task': 'Run test', 'owner': 'Bob', 'due': 'Monday'}],
            present=[{'name': 'Bob', 'camera_on': False}],
            analysis_warnings=['Identity pending review'],
        )
        self.assertEqual(report.participants[0].engagement_pct, 50)
        self.assertTrue(report.participants[1].engagement_unavailable)
        with tempfile.TemporaryDirectory() as folder:
            paths = generate_report(report, {}, folder)
            html = Path(paths['html']).read_text(encoding='utf-8')
            md = Path(paths['markdown']).read_text(encoding='utf-8')
            for value in ('Agreed to test capture.', 'Visual engagement', '50.0%', 'unavailable', 'Bob', 'Identity pending review'):
                self.assertIn(value, html)
                self.assertIn(value, md)
            self.assertNotIn('<script>', html)
            self.assertIn('&lt;script&gt;', html)
            self.assertIn('Who was in the meeting', html)
            self.assertEqual(json.loads(Path(paths['json']).read_text())['summary'], report.summary)
            self.assertEqual(Path(paths['transcript']).read_text(), report.transcript)

    def test_all_screen_share_is_unavailable_not_inattentive(self):
        report = build_report('', [{'speaker': 'p', 'start': 0, 'end': 10}], {}, [],
                              video_coverage={'p': 100}, presentation_windows=[(0, 10)],
                              engagement_by_person={'p': [{'timestamp': 5, 'engaged': False}]})
        self.assertIsNone(report.participants[0].engagement_pct)
        self.assertTrue(report.participants[0].engagement_unavailable)


if __name__ == '__main__':
    unittest.main()
