import unittest

from vision.identity_mapping import unique_face_links
from llm.schema import ActionItem


class IdentityMappingTests(unittest.TestCase):
    def test_colliding_face_links_preserve_both_audio_speakers(self):
        original = {"SPEAKER_00": "PERSON_00", "SPEAKER_01": "PERSON_00", "SPEAKER_02": "PERSON_01"}
        accepted, rejected = unique_face_links(original)
        self.assertEqual(accepted, {"SPEAKER_02": "PERSON_01"})
        self.assertEqual(len(rejected), 2)
        turns = [{"speaker": speaker, "start": i, "end": i + 1} for i, speaker in enumerate(original)]
        resolved = [{**turn, "speaker": accepted.get(turn["speaker"], turn["speaker"])} for turn in turns]
        self.assertEqual(len({turn["speaker"] for turn in resolved}), 3)
        self.assertEqual(turns[0]["speaker"], "SPEAKER_00")

    def test_unique_links_and_empty_mapping(self):
        mapping = {"SPEAKER_00": "PERSON_01", "SPEAKER_01": "PERSON_00"}
        self.assertEqual(unique_face_links(mapping), (mapping, {}))
        self.assertEqual(unique_face_links({}), ({}, {}))

    def test_unknown_task_owner_is_not_presented_as_named(self):
        for label in ("PERSON_00", "SPEAKER_01", "UNKNOWN_SPEAKER", "UNKNOWN_TRACK_02"):
            self.assertIsNone(ActionItem(task="Send slides", owner=label).owner)
        self.assertEqual(ActionItem(task="Send slides", owner="Alice").owner, "Alice")
