"""Regressions for admission boundaries and scoped human speaker verification."""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bot'))
from analysis_inputs import crop_recording, interval_coverage, load_speaker_verification
from analyze_capture import analyze_capture


class AnalysisInputTests(unittest.TestCase):
    def test_crop_excludes_prejoin_and_preserves_late_track_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            source, dest = Path(temp) / 'source.wav', Path(temp) / 'clip.wav'
            with wave.open(str(source), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\x01\x00' * 8000 + b'\x02\x00' * 8000 + b'\x03\x00' * 8000)
            self.assertEqual(crop_recording(source, dest, 0, 1000, 2000), 0)
            with wave.open(str(dest)) as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), b'\x02\x00' * 8000)
            self.assertEqual(crop_recording(source, dest, 1500, 1000, 2000), .5)
            self.assertIsNone(crop_recording(source, dest, 3000, 1000, 2000))

    def test_coverage_uses_union_and_only_recorded_interval(self):
        self.assertEqual(interval_coverage([
            {'start': -10, 'end': 1}, {'start': 0, 'end': 1},
            {'start': 2, 'end': 3}, {'start': 4, 'end': 20}], 4), 50)

    def test_verified_identity_is_scoped_and_raw_metadata_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            manifest = {'usable_audio': True, 'started_at_ms': 1000, 'ended_at_ms': 3000,
                        'participants': [{'participant_id': 'pA', 'name': 'Alice'}],
                        'tracks': [{'track_id': 'a', 'label': 'TRACK_00', 'path': 'TRACK_00.wav',
                                    'start_ms': 0, 'health': 'nonzero_audio', 'output_slot': 0}],
                        'identity_verified': False}
            (folder / 'manifest.json').write_text(json.dumps(manifest))
            (folder / 'events.jsonl').write_text(json.dumps({'event': 'chunk', 'track_id': 'a',
                'start_ms': 0, 'sample_count': 32000, 'sample_rate': 8000}))
            with wave.open(str(folder / 'TRACK_00.wav'), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\x01\x00' * 32000)
            review = {'capture_id': folder.name, 'started_at_ms': 1000, 'ended_at_ms': 2000,
                      'tracks': [{'track': 'TRACK_00', 'output_slot': 0,
                                  'participant_name': 'Alice', 'human_identity_verified': True}]}
            sidecar = folder / 'review.json'
            sidecar.write_text(json.dumps(review))
            def transcribe(path):
                with wave.open(str(path)) as wav:
                    self.assertEqual(wav.getnframes(), 16000)
                return {'segments': [{'words': [
                    {'start': .1, 'end': .5, 'word': 'Reviewed'},
                    {'start': 1.1, 'end': 1.5, 'word': 'Unreviewed'},
                    {'start': 2.1, 'end': 3, 'word': 'Outside'}]}]}
            extraction = SimpleNamespace(summary='Fixture.', decisions=[], action_items=[], pending_topics=[])
            report = analyze_capture(folder, transcriber=transcribe, extractor=lambda _: extraction,
                                     analyze_video=False, speaker_verification=sidecar)
            self.assertIn('Alice: Reviewed', report.transcript)
            self.assertIn('UNKNOWN_TRACK_00: Unreviewed', report.transcript)
            self.assertNotIn('Outside', report.transcript)
            self.assertEqual(report.duration_seconds, 2)
            self.assertTrue(any('human listening' in w for w in report.analysis_warnings))
            self.assertFalse(json.loads((folder / 'manifest.json').read_text())['identity_verified'])
            review['capture_id'] = 'different-call'
            sidecar.write_text(json.dumps(review))
            with self.assertRaises(ValueError):
                load_speaker_verification(sidecar, folder, manifest)


if __name__ == '__main__':
    unittest.main()
