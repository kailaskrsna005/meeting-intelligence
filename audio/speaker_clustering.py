"""Offline speaker attribution by global clustering.

Why this exists, and why it is a genuinely different algorithm from the
live path rather than the same one run later:

The live attempt matched each utterance against a registry ONE AT A
TIME, in order. That design has three failures baked in, and all three
showed up in real sessions:
  - Cold start. The first speaker is compared against an empty registry,
    so they are unidentifiable by construction.
  - Ordering. An early borderline call creates an identity that then
    attracts everything near it, and nothing reconsiders the split. One
    person speaking alone produced four "voices".
  - No global view. Whether two utterances are the same person was
    decided without reference to every other utterance in the meeting.

Offline, none of those constraints exist. Every utterance embedding for
the whole meeting is available at once, so the question stops being
"does this match something I have seen so far" and becomes "how do these
N points group" -- which is a clustering problem with a well-understood
answer, not a threshold problem.

It is also much cheaper than the alternative. pyannote runs ~3.2x slower
than real time (a 5-minute meeting costs ~16 minutes and dominates the
whole pipeline). ECAPA embedding runs ~0.13x real time, and clustering a
few hundred vectors is instant.

WHAT IT STILL CANNOT DO: overlapping speech. Each utterance is assigned
to exactly one speaker, so two people talking at once are attributed to
whoever dominates that stretch. pyannote's overlap-aware segmentation
handles this properly; this does not. That limitation is inherent to
attributing whole utterances, not a tuning matter.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).parent))
from fast_speaker_id import group_words_into_utterances  # noqa: E402
from voice_identity import _cosine_distance, _embed_segment, _load_waveform  # noqa: E402

# Where to cut the dendrogram, in cosine distance. Grounded in the
# measurement recorded in voice_identity: genuinely different people
# measured 0.460 and 0.606 apart, while same-person pairs measured
# 0.234-0.379. 0.42 sits inside that gap, nearer the same-person side
# because average-linkage clustering already smooths individual noisy
# pairs -- a single bad distance cannot split a cluster the way it can
# break a pairwise threshold decision.
CLUSTER_DISTANCE_THRESHOLD = 0.42

# Utterances shorter than this are not clustered. They are assigned
# afterwards to whichever cluster they are nearest, because a short
# embedding is too noisy to define a cluster but is usually still good
# enough to be placed near the right one. Letting them participate in
# clustering lets noise create spurious speakers -- exactly what the
# live path did.
MIN_CLUSTER_SECONDS = 1.5


# An utterance quieter than this is dropped before clustering. Whisper
# does not reliably return empty text for silence -- it invents fluent
# sentences -- and this path transcribes a whole recording at once, so it
# bypasses the per-chunk gate in transcript_engine. Confirmed here too:
# a recording whose audio ended early produced "Thank"/"you." after the
# end, and each fragment became its own "speaker". Third distinct code
# path where this gate turned out to be needed.
SILENCE_RMS_THRESHOLD = 60.0


def _rms(waveform, sample_rate: int, start: float, end: float) -> float:
    a, b = int(start * sample_rate), int(end * sample_rate)
    chunk = waveform[max(a, 0):min(b, len(waveform))]
    if chunk.size == 0:
        return 0.0
    # _load_waveform returns float32 in [-1, 1]; scale to 16-bit so the
    # threshold means the same thing as everywhere else in the project.
    return float(np.sqrt(np.mean(np.square(chunk.astype(np.float64)))) * 32768.0)


def embed_utterances(audio_path: str, utterances: list[dict]) -> list[dict]:
    """Attach an "embedding" to each utterance (None where unusable)."""
    waveform, sample_rate = _load_waveform(audio_path)
    for utt in utterances:
        utt["seconds"] = utt["end"] - utt["start"]
        if _rms(waveform, sample_rate, utt["start"], utt["end"]) < SILENCE_RMS_THRESHOLD:
            utt["embedding"] = None
            utt["silent"] = True
            continue
        utt["silent"] = False
        utt["embedding"] = _embed_segment(waveform, sample_rate, utt["start"], utt["end"])
    return utterances


def cluster_utterances(
    utterances: list[dict], threshold: float = CLUSTER_DISTANCE_THRESHOLD
) -> list[dict]:
    """Group utterances by speaker and label them SPEAKER_00, SPEAKER_01...

    Labels are assigned in order of first appearance, so they are stable
    for a given recording rather than depending on cluster ordering.
    """
    strong = [u for u in utterances if u.get("embedding") is not None and u["seconds"] >= MIN_CLUSTER_SECONDS]

    if not strong:
        for utt in utterances:
            utt["speaker"] = None
        return utterances

    if len(strong) == 1:
        strong[0]["cluster"] = 0
    else:
        vectors = np.vstack([u["embedding"] for u in strong])
        n = len(vectors)
        condensed = np.array(
            [_cosine_distance(vectors[i], vectors[j]) for i in range(n) for j in range(i + 1, n)]
        )
        # Average linkage: a cluster's distance to another is the mean over
        # all pairs, so one noisy utterance cannot split a speaker the way
        # it would under single/complete linkage.
        # linkage() takes the CONDENSED distance vector directly. Passing it
        # through squareform() first hands it a square matrix, which it
        # interprets as observation vectors rather than distances -- that
        # silently produced 12 "speakers" for a 2-person recording.
        labels = fcluster(linkage(condensed, method="average"), t=threshold, criterion="distance")
        for utt, label in zip(strong, labels):
            utt["cluster"] = int(label)

    centroids: dict[int, np.ndarray] = {}
    for cluster_id in {u["cluster"] for u in strong}:
        members = [u["embedding"] for u in strong if u["cluster"] == cluster_id]
        centroids[cluster_id] = np.mean(members, axis=0)

    # Short utterances: nearest centroid rather than their own cluster.
    for utt in utterances:
        if utt.get("cluster") is not None:
            continue
        if utt.get("embedding") is None:
            utt["cluster"] = None
            continue
        if utt.get("silent"):
            utt["cluster"] = None
            continue
        utt["cluster"] = min(centroids, key=lambda c: _cosine_distance(utt["embedding"], centroids[c]))

    # Name clusters by first appearance so labels don't depend on the
    # clustering algorithm's internal ordering.
    order: dict[int, str] = {}
    for utt in sorted(utterances, key=lambda u: u["start"]):
        cluster_id = utt.get("cluster")
        if cluster_id is None:
            utt["speaker"] = None
            continue
        if cluster_id not in order:
            order[cluster_id] = f"SPEAKER_{len(order):02d}"
        utt["speaker"] = order[cluster_id]
    return utterances


def attribute_recording(
    audio_path: str, transcript_result: dict, threshold: float = CLUSTER_DISTANCE_THRESHOLD
) -> list[dict]:
    """Whole recording: transcript -> utterances -> embeddings -> speakers."""
    words: list[dict] = []
    for segment in transcript_result.get("segments", []):
        words.extend(segment.get("words") or [])
    if not words:
        return []

    utterances = group_words_into_utterances(words)
    embed_utterances(audio_path, utterances)
    return cluster_utterances(utterances, threshold)


def to_turns(utterances: list[dict]) -> list[dict]:
    """Convert to the {"speaker", "start", "end"} shape the rest of the
    pipeline expects from diarization, merging adjacent utterances by the
    same speaker so downstream speaking-time maths isn't fragmented."""
    turns: list[dict] = []
    for utt in sorted(utterances, key=lambda u: u["start"]):
        if utt.get("speaker") is None:
            continue
        if turns and turns[-1]["speaker"] == utt["speaker"] and utt["start"] - turns[-1]["end"] < 1.0:
            turns[-1]["end"] = utt["end"]
        else:
            turns.append({"speaker": utt["speaker"], "start": utt["start"], "end": utt["end"]})
    return turns


if __name__ == "__main__":
    import json

    sys.path.insert(0, str(Path(__file__).parent))
    from transcribe_groq import transcribe_groq

    path = sys.argv[1]
    print(f"Transcribing '{path}'...")
    result = transcribe_groq(path)
    print("Embedding + clustering utterances...")
    utterances = attribute_recording(path, result)

    speakers = sorted({u["speaker"] for u in utterances if u.get("speaker")})
    print(f"\n{len(utterances)} utterances, {len(speakers)} speaker(s): {speakers}\n")
    for utt in utterances:
        if utt.get("silent"):
            continue
        mins, secs = divmod(int(utt["start"]), 60)
        print(f"  [{mins:02d}:{secs:02d}] {utt.get('speaker') or '???':10} {utt['text'][:70]}")
