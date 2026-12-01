"""Synthetic protocol and report wiring tests, not speech-recognition accuracy tests."""
import base64
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from meet_metadata import MeetMetadata, fields
from capture_store import TrackCapture
from analyze_capture import analyze_capture, source_for_word
from test_regressions import encode


def integer(value):
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def field(number, value):
    if isinstance(value, str):
        value = value.encode()
    if isinstance(value, bytes):
        return integer(number * 8 + 2) + integer(len(value)) + value
    return integer(number * 8) + integer(value)


def metadata_messages():
    users = b''.join(field(2, field(1, pid) + field(2, name) + field(4, 1))
                     for pid, name in [('pA', 'Alice'), ('pB', 'Bob')])
    roster = field(2, field(2, users))
    outputs = b''.join(field(2, field(2, 1) + field(4, source) + field(6, pid))
                       for source, pid in [('101', 'pA'), ('202', 'pB')])
    collection = field(1, field(2, field(3, outputs)))
    return base64.b64encode(roster).decode(), base64.b64encode(zlib.compress(collection)).decode()


class MetadataTests(unittest.TestCase):
    def test_conflicting_and_duplicate_audio_identity_cannot_force_a_name(self):
        self.assertIsNone(source_for_word(0, 1, [dict(start=0, end=1, participant_id=p) for p in ['a', 'b']]))
        self.assertIsNone(source_for_word(0, 1, [dict(start=0, end=.4, participant_id='a')] * 3))

    def test_video_identity_disagreement_abstains_and_presenter_self_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            roster, collection = metadata_messages()
            capture.metadata_message('roster', roster, 900)
            capture.metadata_message('collections', collection, 900)
            capture.ui_video_identity('video', 'pB', 1000)
            capture.video_frame('video', '101', 1100, base64.b64encode(b'fixture').decode())
            self.assertIsNone(capture.video_frames[-1]['participant_id'])
            self.assertEqual(capture.video_frames[-1]['identity_source'], 'conflicting_video_identity')
            capture.metadata.users['pA']['is_self'] = True
            self.assertIsNone(capture.metadata.resolve('101'))
            capture.metadata.users['pB']['parent_id'] = 'pA'
            self.assertIsNone(capture.metadata.resolve('202'))
            capture.close()

    def test_collection_compression_variants_and_invalid_packets(self):
        import gzip
        roster, compressed = metadata_messages()
        raw = zlib.decompress(base64.b64decode(compressed))
        compressor = zlib.compressobj(wbits=-15)
        raw_deflate = compressor.compress(raw) + compressor.flush()
        for packet in (raw, gzip.compress(raw), raw_deflate, zlib.compress(raw)):
            metadata = MeetMetadata()
            metadata.consume('roster', roster)
            metadata.consume('collections', base64.b64encode(packet).decode())
            self.assertEqual(metadata.resolve('101')['name'], 'Alice')
        for packet in (b'garbage', zlib.compress(b'x' * (4 * 1024 * 1024 + 1))):
            with self.assertRaises(ValueError):
                MeetMetadata().consume('collections', base64.b64encode(packet).decode())

    def test_names_resolve_from_protocol_not_track_order(self):
        roster, collection = metadata_messages()
        metadata = MeetMetadata()
        metadata.consume('collections', collection)
        self.assertIsNone(metadata.resolve('101'))
        metadata.consume('roster', roster)
        self.assertEqual(metadata.resolve('101')['name'], 'Alice')
        self.assertEqual(metadata.resolve('202')['name'], 'Bob')
        self.assertIsNone(metadata.resolve('999'))
        with self.assertRaises(ValueError):
            fields(b'\x12\xff')

    def test_word_crossing_speaker_boundary_abstains(self):
        chunks = [{'start': 0, 'end': 1, 'participant_id': 'a'},
                  {'start': 1, 'end': 2, 'participant_id': 'b'}]
        self.assertIsNone(source_for_word(.9, 1.1, chunks))
        self.assertEqual(source_for_word(1.1, 1.2, chunks), 'b')

    def test_same_transport_switches_people_and_pipeline_preserves_both(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = TrackCapture(folder)
            capture.started_at_ms, capture.ended_at_ms = 1000, 3000
            roster, collection = metadata_messages()
            capture.metadata_message('roster', roster, 900)
            capture.metadata_message('collections', collection, 900)
            for start, source in [(1000, '101'), (2000, '202')]:
                capture.audio_chunk('same-transport', encode([.2] * 8000), 8000, 8000, start,
                                    [{'source': source, 'audio_level': .2, 'fresh': True}])
            capture.close()
            def transcribe(_path):
                return {'segments': [{'words': [
                    {'start': .1, 'end': .8, 'word': 'We approved the prototype.'},
                    {'start': 1.1, 'end': 1.8, 'word': 'I will run the test tomorrow.'}]}]}
            extraction = SimpleNamespace(summary='Synthetic wiring test: approved prototype.',
                                         decisions=['Approve prototype'], action_items=[], pending_topics=[])
            report = analyze_capture(folder, transcriber=transcribe, extractor=lambda _: extraction, analyze_video=False)
            self.assertIn('Alice: We approved', report.transcript)
            self.assertIn('Bob: I will', report.transcript)
            self.assertEqual({p.name for p in report.participants}, {'Alice', 'Bob'})
            self.assertTrue(all(p.engagement_unavailable for p in report.participants))
            self.assertTrue((Path(folder) / 'report' / 'report.html').exists())


if __name__ == '__main__':
    unittest.main()
