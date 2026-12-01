import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from speaker_timeline import attribute_windows
from capture_store import TrackCapture
from analyze_capture import analyze_capture, speech_face_links
from test_regressions import encode

USERS = {pid: {'participant_id': pid, 'name': name} for pid, name in [('a', 'Alice'), ('b', 'Bob')]}


def sample(t, pid):
    return dict(event='speaker_activity', timestamp_ms=t * 1000, participant_id=pid)


def chunk(start, end, **extra):
    return dict(start=start, end=end, participant_id=None, rms=.1, **extra)


class SpeakerTimelineTests(unittest.TestCase):
    def test_face_links_require_same_participant_and_observed_time(self):
        turns = [{'speaker': pid, 'start': 1, 'end': 2} for pid in ['a', 'b', 'UNKNOWN_TRACK_00']]
        result = speech_face_links(turns, {'a': [{'timestamp': 1.5, 'frame_path': 'frames/a.jpg'},
                                               {'timestamp': 3, 'frame_path': 'frames/later.jpg'}],
                                          'b': [{'timestamp': .5, 'frame_path': 'frames/earlier.jpg'}]})
        self.assertEqual([r['status'] for r in result], ['linked', 'unavailable', 'unavailable'])
        self.assertEqual(result[0]['frame_paths'], ['frames/a.jpg'])
        self.assertIsNone(result[2]['participant_id'])

    def resolve(self, chunks, samples, **others):
        return attribute_windows({'track': chunks, **others}, samples, 0, USERS)[0]['track']

    def test_transport_can_switch_people_without_learning_track_owner(self):
        events = [sample(0, 'a'), sample(.25, 'a'), sample(.5, None),
                  sample(.75, 'b'), sample(1, 'b')]
        result = self.resolve([chunk(0, .25), chunk(.25, .5), chunk(.75, 1)], events)
        self.assertEqual([c['participant_id'] for c in result], ['a', None, 'b'])

    def test_stale_or_single_sample_and_missing_levels_abstain(self):
        for events in ([sample(0, 'a')], [sample(0, 'a'), sample(2, 'a')]):
            self.assertIsNone(self.resolve([chunk(0, .25)], events)[0]['participant_id'])
        c = chunk(0, .25)
        del c['rms']
        self.assertIsNone(self.resolve([c], [sample(0, 'a'), sample(.25, 'a')])[0]['participant_id'])

    def test_concurrent_audio_and_unknown_participants_abstain(self):
        events = [sample(0, 'a'), sample(.25, 'a')]
        self.assertIsNone(self.resolve([chunk(0, .25)], events, other=[chunk(.1, .2)])[0]['participant_id'])
        self.assertIsNone(self.resolve([chunk(0, .25)], [sample(0, 'stranger'), sample(.25, 'stranger')])[0]['participant_id'])

    def test_conflicts_and_duplicates_cannot_inflate_evidence(self):
        events = [sample(0, 'a'), sample(.1, 'a'), sample(.1, 'a'), sample(.1, None)]
        self.assertIsNone(self.resolve([chunk(0, .25)], events)[0]['participant_id'])
        events = [sample(0, 'a'), dict(sample(.25, 'a'), conflict=True)]
        self.assertIsNone(self.resolve([chunk(0, .25)], events)[0]['participant_id'])

    def test_source_resolution_is_time_scoped_and_conflicts_block(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.metadata.users.update(USERS)
            capture.metadata.outputs['101'] = {'participant_id': 'a'}
            capture.speaker_activity(0, [{'source': '101'}], [])
            capture.metadata.outputs['101'] = {'participant_id': 'b'}
            capture.speaker_activity(250, [{'source': '101'}], [])
            capture.speaker_activity(500, [{'source': '101'}], ['a'])
            capture.speaker_activity(750, [{'source': '101'}, {'source': 'unknown'}], [])
            capture.close()
            events = [json.loads(s) for s in (Path(folder) / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['participant_id'] for e in events], ['a', 'b', None, None])
            self.assertTrue(events[2]['conflict'])
            self.assertEqual(capture.named_activity_samples, 2)

    def test_report_attributes_automatic_names_without_manual_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.metadata.users.update(USERS)
            capture.started_at_ms, capture.ended_at_ms = 1000, 3000
            for index in range(9):
                timestamp = 1000 + index * 250
                pid = 'a' if index < 4 else 'b'
                capture.speaker_activity(timestamp, [], [pid])
                if index < 8:
                    capture.audio_chunk('reused-slot', encode([.2] * 2000), 8000, 2000, timestamp)
            capture.close()
            report = analyze_capture(folder, analyze_video=False,
                transcriber=lambda _: {'segments': [{'words': [
                    {'start': .1, 'end': .6, 'word': 'Approved.'},
                    {'start': 1.1, 'end': 1.6, 'word': 'Agreed.'}]}]},
                extractor=lambda _: SimpleNamespace(summary='Fixture only', decisions=[], action_items=[], pending_topics=[]))
            self.assertIn('Alice: Approved.', report.transcript)
            self.assertIn('Bob: Agreed.', report.transcript)
            turns = json.loads((Path(folder) / 'report/utterances.json').read_text())
            self.assertTrue(all(t['identity_source'] == 'active_speaker_timeline' for t in turns))
            self.assertEqual(capture.tracks['reused-slot']['identity_status'], 'unresolved')

    def test_caption_disagreement_cannot_silently_relabel_named_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.metadata.users.update(USERS)
            capture.metadata.outputs['101'] = {'participant_id': 'a'}
            capture.started_at_ms, capture.ended_at_ms = 1000, 3000
            phrase = 'We will complete the report on Friday'
            capture.audio_chunk('track', encode([.2] * 16000), 8000, 16000, 1000,
                                [{'source': '101', 'fresh': True, 'audio_level': .2}])
            capture.captions[('b', 1)] = dict(participant_id='b', caption_id=1,
                first_seen_ms=2000, last_seen_ms=2500, text=phrase)
            capture.close()
            report = analyze_capture(folder, analyze_video=False,
                transcriber=lambda _: {'segments': [{'words': [{'start': .1, 'end': 1.5, 'word': phrase}]}]},
                extractor=lambda _: SimpleNamespace(summary='Fixture only', decisions=[], action_items=[], pending_topics=[]))
            self.assertIn('UNKNOWN_TRACK_00:', report.transcript)
            self.assertTrue(any('Conflicting caption' in w for w in report.analysis_warnings))


if __name__ == '__main__':
    unittest.main()
