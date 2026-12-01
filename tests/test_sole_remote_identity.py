import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bot'))
from sole_remote_identity import sole_remote_identity

class SoleRemoteTests(unittest.TestCase):
    def setUp(self):
        self.users = [{'participant_id': 'bot', 'is_self': True},
                      {'participant_id': 'a', 'is_self': False, 'name': 'Alice'}]
        self.m = {'started_at_ms': 10, 'participants': self.users, 'tracks': [
            {'track_id': 't', 'health': 'nonzero_audio', 'capture_source': 'meet_playback', 'stream_ids': ['decoder']}]}
        self.e = [{'event': 'metadata', 'timestamp_ms': 5, 'users': {u['participant_id']: u for u in self.users}}]

    def test_automatic_single_remote(self):
        self.assertEqual(sole_remote_identity(self.m, self.e)['participant_id'], 'a')

    def test_departed_or_unnamed_or_presentation_blocks(self):
        for extra in ({'participant_id': 'b'}, {'participant_id': 'share', 'parent_id': 'a'}):
            events = copy.deepcopy(self.e)
            events[0]['users'][extra['participant_id']] = extra
            self.assertIsNone(sole_remote_identity(self.m, events))

    def test_missing_roster_and_multiple_audio_block(self):
        self.assertIsNone(sole_remote_identity(self.m, []))
        self.m['tracks'].append(dict(self.m['tracks'][0], track_id='other'))
        self.assertIsNone(sole_remote_identity(self.m, self.e))

    def test_decoder_id_is_not_conflicting_rtp_but_unknown_source_is(self):
        for source, expected in [('decoder', True), ('unknown-rtp', False)]:
            e = self.e + [{'event': 'chunk', 'identity_blocked': True, 'sources': [{'source': source}]}]
            self.assertEqual(sole_remote_identity(self.m, e) is not None, expected)
        self.assertIsNone(sole_remote_identity(self.m, self.e + [{'event': 'speaker_activity', 'conflict': True}]))

if __name__ == '__main__': unittest.main()
