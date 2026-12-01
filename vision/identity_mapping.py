"""Conservative identity resolution without erasing diarization evidence."""
from collections import Counter


def unique_face_links(mapping: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Abstain on all collisions: face correlation cannot prove voice equivalence.

    Diarization may over-split one person, but assigning several voice clusters
    to the same face can also erase real camera-off speakers. Preserve the
    original labels until stronger identity evidence resolves the collision.
    """
    counts = Counter(mapping.values())
    accepted = {speaker: face for speaker, face in mapping.items() if counts[face] == 1}
    rejected = {speaker: face for speaker, face in mapping.items() if counts[face] > 1}
    return accepted, rejected
