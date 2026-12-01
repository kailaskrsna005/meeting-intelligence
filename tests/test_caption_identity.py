import base64
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bot'))
from caption_identity import decode_caption, match_caption
from capture_store import TrackCapture
from test_bot_pipeline import field


class CaptionIdentityTests(unittest.TestCase):
    def test_paragraph_matches_multiple_caption_sentences_but_not_a_short_subset(self):
        users = {'a': {'name': 'Alice'}, 'b': {'name': 'Bob'}}
        first = 'We have decided to demonstrate the meeting analyzer on Friday'
        second = 'I will prepare the presentation slides by Thursday'
        utterance = {'start': 0, 'end': 12, 'text': first + '. ' + second}
        captions = [dict(participant_id='a', caption_id=1, first_seen_ms=2000, last_seen_ms=6000, text=first),
                    dict(participant_id='a', caption_id=2, first_seen_ms=7000, last_seen_ms=12000, text=second)]
        result = match_caption(utterance, captions, users, 1000)
        self.assertEqual(result['participant_id'], 'a')
        self.assertEqual(result['caption_ids'], [1, 2])
        self.assertIsNone(match_caption(utterance, captions[:1], users, 1000))
        self.assertIsNone(match_caption(utterance, [captions[0], dict(captions[1], participant_id='b')], users, 1000))
        self.assertIsNone(match_caption(utterance, captions + [dict(c, participant_id='b') for c in captions], users, 1000))

    def test_caption_identity_reaches_report_without_changing_track_metadata(self):
        from analyze_capture import analyze_capture
        from test_regressions import encode
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.started_at_ms, capture.ended_at_ms = 1000, 3000
            capture.metadata.users['a'] = {'participant_id': 'a', 'name': 'Alice'}
            capture.audio_chunk('transport', encode([.2] * 16000), 8000, 16000, 1000)
            message = field(1, field(1, 'a') + field(2, 7) + field(3, 1) + field(6, 'We will finish the report Friday'))
            capture.metadata_message('captions', base64.b64encode(message).decode(), 2500)
            capture.close()
            report = analyze_capture(folder, analyze_video=False,
                transcriber=lambda _: {'segments': [{'words': [{'start': .1, 'end': 1.4, 'word': 'We will finish the report Friday'}]}]},
                extractor=lambda _: SimpleNamespace(summary='Fixture', decisions=[], action_items=[], pending_topics=[]))
            self.assertIn('Alice: We will finish', report.transcript)
            self.assertTrue(any('caption text' in w for w in report.analysis_warnings))

    def test_both_wire_versions_and_revision_order(self):
        old = field(1, field(1, 'alice') + field(2, 7) + field(3, 1) + field(6, 'We will test'))
        new = field(1, field(1, 7) + field(2, 2) + field(3, field(6, 'alice') + field(3, 'We will test on Friday')))
        encode = lambda value: base64.b64encode(value).decode()
        self.assertEqual(decode_caption('captions', encode(old))['participant_id'], 'alice')
        self.assertEqual(decode_caption('captions_v2', encode(new))['text'], 'We will test on Friday')
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.metadata_message('captions', encode(old), 1000)
            capture.metadata_message('captions_v2', encode(new), 2000)
            capture.metadata_message('captions', encode(old), 3000)
            latest = list(capture.captions.values())[0]
            self.assertEqual(latest['version'], 2)
            self.assertEqual(latest['first_seen_ms'], 1000)
            self.assertEqual(latest['last_seen_ms'], 2000)
            capture.close()

    def test_matching_abstains_on_ambiguity_short_speech_or_old_caption(self):
        users = {'a': {'name': 'Alice'}, 'b': {'name': 'Bob'}}
        utterance = {'start': 1, 'end': 4, 'text': 'We will ship the report on Friday'}
        caption = {'participant_id': 'a', 'caption_id': 1, 'first_seen_ms': 2500,
                   'last_seen_ms': 5000, 'text': utterance['text']}
        self.assertEqual(match_caption(utterance, [caption], users, 1000)['participant_id'], 'a')
        self.assertIsNone(match_caption(utterance, [caption, dict(caption, participant_id='b')], users, 1000))
        self.assertIsNone(match_caption(dict(utterance, text='yes okay'), [caption], users, 1000))
        self.assertIsNone(match_caption(dict(utterance, start=40, end=45), [caption], users, 1000))
        self.assertIsNone(match_caption(utterance, [caption], {}, 1000))


if __name__ == '__main__':
    unittest.main()
