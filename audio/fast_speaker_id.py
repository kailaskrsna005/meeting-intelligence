"""Live speaker attribution without diarization.

The problem this exists to solve, measured rather than assumed: the
pyannote path takes 39-45 seconds to process a 15-second chunk, i.e.
1.5-3x SLOWER than real time. For a live transcript that is not a
latency you can buffer away -- the lag grows without bound, so ten
minutes into a meeting the view is roughly twenty minutes behind and
never recovers.

The observation that removes it: we are already asking pyannote for two
things, and only need one of them cheaply.

  1. WHERE the speaker changes  -- Whisper's word timestamps already
     imply this. A pause between words is where a turn plausibly ends.
  2. WHO each stretch belongs to -- our own ECAPA voice registry already
     answers this, and it is the part we actually trust, because it is
     what keeps VOICE_XX stable across chunks.

So: group the transcript's words into utterances by pause, embed each
utterance with ECAPA, match against the registry. No segmentation model,
no clustering. Measured cost on this CPU: 157 ms to embed 1s of audio,
649 ms for 5s -- about 2 seconds for a whole 15-second chunk, against
39-45 seconds for pyannote.

WHAT THIS GIVES UP, honestly:
  - Pause boundaries are a proxy for turn boundaries. Someone
    interrupting mid-sentence, or two people overlapping, lands inside
    one utterance and gets attributed to whoever dominates it. Pyannote
    handles overlap properly; this does not.
  - A speaker change with no pause between words is invisible here.
  - Utterances shorter than MIN_SEGMENT_SECONDS carry unreliable
    embeddings, so they inherit the previous speaker rather than being
    guessed at independently.

That is a real accuracy cost, and it is the right trade for the LIVE
lane specifically: an approximately-attributed transcript that keeps up
is worth more during a meeting than a precisely-attributed one that
falls ever further behind. The slow lane still runs full pyannote
afterwards, so the REPORT keeps the accurate attribution. Live is a
preview; the report is the record.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from voice_identity import (  # noqa: E402
    MATCH_THRESHOLD,
    MIN_ENROLL_SECONDS,
    MIN_SEGMENT_SECONDS,
    _cosine_distance,
    _embed_segment,
    _load_waveform,
)

# A gap longer than this between consecutive words is treated as a
# possible turn boundary. Chosen from how speech actually behaves:
# within-sentence word gaps are typically well under 0.3s, while the
# hand-off between two speakers usually leaves a clear beat. Too small
# and every breath splits an utterance into fragments too short to
# embed; too large and a genuine speaker change gets swallowed.
PAUSE_GAP_SECONDS = 0.35

# Below this, an utterance is treated as a continuation of whoever spoke
# last rather than being matched on its own. Short embeddings are
# genuinely unreliable -- voice_identity records a measured case where a
# 1.6s clip scored 0.454 against its OWN speaker while different people
# scored 0.572-0.599 -- so a brief "yeah" or "cool" is far more likely to
# be the current speaker continuing than a new person appearing.
#
# Confirmed on a real solo session: one person talking alone produced
# five spurious "Unknown" speakers, every one of them a short
# interjection ("Yeah, yeah, yeah", "I mean, it's okay", "Cool. Let's do
# it.") that failed a flat threshold and got invented as a new identity.
CONTINUATION_SECONDS = 2.0

# Distance allowance added for short audio, tapering to zero by
# ENROLL_LENGTH. Short embeddings sit further from their own speaker's
# profile, so a FIXED threshold is simply the wrong shape for
# variable-length utterances: it is too tight for a 1.5s clip and about
# right for a 4s one. Sized from the measurement above -- 0.454 for a
# genuinely-same 1.6s clip needs a little over 0.45 to match, while
# different speakers at 0.572+ still stay out.
SHORT_AUDIO_TOLERANCE = 0.08
ENROLL_LENGTH = 4.0


# Two registry voices closer than this are the same person and get
# merged. MUCH tighter than MATCH_THRESHOLD, and grounded in the same
# measurement recorded in voice_identity: genuinely different people
# measured 0.460 and 0.606 apart, while same-person pairs measured
# 0.234-0.379. 0.30 sits well below the closest different-people pair,
# so a merge needs far stronger evidence than a match.
#
# Needed because enrolment is one-way and self-reinforcing. Confirmed on
# a real solo session: one person speaking alone produced four voices --
# a single utterance that happened to fall outside the threshold enrolled
# as a new person, and then attracted every later utterance near it.
# Nothing reconsidered the split. Same failure, and same fix, as
# vision/face_identity.py's merge pass.
VOICE_MERGE_THRESHOLD = 0.30


def merge_voice_registry(registry: list[dict], threshold: float = VOICE_MERGE_THRESHOLD) -> dict[str, str]:
    """Fold near-duplicate voices together, in place. Returns
    {old_id: surviving_id} so callers can rewrite already-shown lines.

    Count-weighted, largest-first, repeating until nothing qualifies --
    so a chain of fragments collapses onto the best-evidenced profile
    rather than onto whichever pair happened to be compared first.
    """
    remap: dict[str, str] = {}
    while len(registry) > 1:
        best = None
        for i in range(len(registry)):
            for j in range(i + 1, len(registry)):
                d = _cosine_distance(registry[i]["embedding"], registry[j]["embedding"])
                if d < threshold and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break

        _, i, j = best
        keep, drop = (registry[i], registry[j]) if registry[i]["count"] >= registry[j]["count"] else (registry[j], registry[i])
        total = keep["count"] + drop["count"]
        keep["embedding"] = (keep["embedding"] * keep["count"] + drop["embedding"] * drop["count"]) / total
        keep["count"] = total
        registry.remove(drop)

        remap[drop["id"]] = keep["id"]
        for old, new in list(remap.items()):
            if new == drop["id"]:
                remap[old] = keep["id"]
    return remap


def _threshold_for(seconds: float) -> float:
    """Match threshold scaled for how much audio backs the embedding."""
    if seconds >= ENROLL_LENGTH:
        return MATCH_THRESHOLD
    shortfall = (ENROLL_LENGTH - max(seconds, 0.0)) / ENROLL_LENGTH
    return MATCH_THRESHOLD + SHORT_AUDIO_TOLERANCE * shortfall


def _match_length_aware(embedding, registry: list[dict], seconds: float) -> str | None:
    """Nearest registry voice within a length-adjusted threshold.

    Enrolling a NEW voice still requires MIN_ENROLL_SECONDS of audio --
    that bar is deliberately untouched, because inventing an identity
    from a fragment is exactly what produced the spurious speakers.
    """
    best_id, best_dist = None, float("inf")
    for entry in registry:
        dist = _cosine_distance(embedding, entry["embedding"])
        if dist < best_dist:
            best_dist, best_id = dist, entry

    if best_id is not None and best_dist < _threshold_for(seconds):
        if seconds >= MIN_ENROLL_SECONDS:
            n = best_id["count"]
            best_id["embedding"] = (best_id["embedding"] * n + embedding) / (n + 1)
            best_id["count"] += 1
        return best_id["id"]

    if seconds < MIN_ENROLL_SECONDS:
        return None  # too little audio to justify inventing a new identity

    new_id = f"VOICE_{len(registry):02d}"
    registry.append({"id": new_id, "embedding": embedding, "count": 1})
    return new_id


# Hard split in continuous speech beyond this length. This is the main
# control on attribution quality, not just on latency: an utterance is
# embedded as ONE voice, so anything it spans is blended together. The
# first attempt used 12s and a 0.55s pause gap, and on a real two-person
# recording whole chunks became one or two utterances -- both speakers
# averaged into a single embedding, collapsing the conversation to one
# voice.
#
# The window is bounded on both sides: below MIN_SEGMENT_SECONDS (1.0s)
# an embedding is unreliable, and the longer the span the more likely it
# straddles a speaker change. 4s sits in that band -- comfortably
# embeddable, short enough that a missed turn boundary costs a few words
# rather than a whole chunk.
MAX_UTTERANCE_SECONDS = 4.0


def group_words_into_utterances(
    words: list[dict],
    pause_gap: float = PAUSE_GAP_SECONDS,
    max_length: float = MAX_UTTERANCE_SECONDS,
) -> list[dict]:
    """Group timestamped words into utterances split on pauses.

    Returns [{"start", "end", "text"}], in order."""
    utterances: list[dict] = []
    current: list[dict] = []

    for word in words:
        if current:
            gap = word["start"] - current[-1]["end"]
            span = word["end"] - current[0]["start"]
            if gap > pause_gap or span > max_length:
                utterances.append(_finish(current))
                current = []
        current.append(word)

    if current:
        utterances.append(_finish(current))
    return utterances


def _finish(words: list[dict]) -> dict:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": "".join(w["word"] for w in words).strip(),
    }


def _embed_span(waveform: np.ndarray, sample_rate: int, start: float, end: float):
    """Delegates to voice_identity's own segment embedder rather than
    building the tensor here. Its waveform is (time, channels) and needs
    transposing and mixing down to mono before ECAPA will accept it --
    hand-rolling that produced a 4D tensor and a padding error. One
    implementation, already tested, is the right number.
    """
    return _embed_segment(waveform, sample_rate, start, end)


def identify_utterances(
    audio_path: str,
    utterances: list[dict],
    registry: list[dict] | None = None,
    unmatched_out: dict | None = None,
) -> list[dict]:
    """Attach a speaker to each utterance.

    Each utterance gains "speaker" (a VOICE_XX id, or None when we can't
    say) and "pending_key" (an index into unmatched_out when unresolved).

    registry: pass the same list across chunks to keep VOICE_XX stable.
    unmatched_out: filled with {key: (embedding, seconds)} for utterances
    that couldn't be placed, so callers can retry them against a warmer
    registry later -- the cold-start problem, same as the pyannote path.
    """
    if registry is None:
        registry = []
    if not utterances:
        return []

    waveform, sample_rate = _load_waveform(audio_path)

    last_speaker: str | None = None
    for index, utt in enumerate(utterances):
        seconds = utt["end"] - utt["start"]

        if seconds < CONTINUATION_SECONDS:
            # Too short for a trustworthy embedding. Continuing the
            # previous speaker is far more often right than inventing an
            # identity from a fragment -- short utterances are usually
            # the tail of someone's own sentence, and a wrong new
            # identity pollutes the registry permanently.
            utt["speaker"] = last_speaker
            utt["pending_key"] = None
            continue

        embedding = _embed_span(waveform, sample_rate, utt["start"], utt["end"])
        if embedding is None:
            utt["speaker"] = last_speaker
            utt["pending_key"] = None
            continue

        speaker = _match_length_aware(embedding, registry, seconds)
        utt["speaker"] = speaker
        utt["pending_key"] = None

        if speaker is None:
            # Unmatched and not long enough to enrol. If somebody was
            # already speaking, treat this as them continuing rather than
            # inventing a person -- a wrong new identity pollutes the
            # registry for the whole session, while a wrong continuation
            # costs one line.
            if last_speaker is not None:
                utt["speaker"] = last_speaker
            elif unmatched_out is not None:
                key = f"{id(utterances)}_{index}"
                unmatched_out[key] = (embedding, seconds)
                utt["pending_key"] = key
        else:
            last_speaker = speaker

    return utterances


def attribute_chunk(
    audio_path: str,
    transcript_result: dict,
    registry: list[dict] | None = None,
    unmatched_out: dict | None = None,
) -> list[dict]:
    """Whole chunk, end to end: transcript -> utterances -> speakers.

    Takes the dict transcribe_groq/transcribe returns and pulls the word
    list out of it, so callers don't have to know its shape."""
    words: list[dict] = []
    for segment in transcript_result.get("segments", []):
        words.extend(segment.get("words") or [])
    if not words:
        return []

    utterances = group_words_into_utterances(words)
    return identify_utterances(audio_path, utterances, registry, unmatched_out)
