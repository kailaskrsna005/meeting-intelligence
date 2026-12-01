"""Voice-identity registry -- mirrors vision/face_identity.py's exact
pattern (embed, then match-by-distance against a running registry or
register as new), but for voices instead of faces.

Why this exists: pyannote's raw SPEAKER_XX labels are only stable
*within* one diarize() call -- confirmed unstable across separate runs
even on the same file (see main.py's docstring: identical clip, local
CPU vs. Colab GPU, produced swapped SPEAKER_00/01 labels). The full
pipeline works around this with speaker_face_linking.py (voices -> faces
-> stable PERSON_XX), but the live "fast lane" (audio-only, ~10s chunks,
no video at all -- see the project's fast/slow-lane split) has no face
signal to re-anchor identity with. Without something like this, a real
person's name would scramble every ~10s in the live chat transcript.

speechbrain/spkrec-ecapa-voxceleb chosen over pyannote's own embedding
model specifically because pyannote/embedding is gated (requires manual
HF approval, confirmed by testing) while this one is openly accessible --
same "don't block on external approval when an open alternative works"
call as elsewhere in this project. Loading it needs
local_strategy=LocalStrategy.COPY -- the default (SYMLINK) failed on
this machine with "a required privilege is not held by the client",
since Windows needs Developer Mode or admin rights for symlinks; COPY
sidesteps that entirely, confirmed working.

speechbrain's import is deliberately deferred to inside _get_encoder(),
not done at module top level -- confirmed necessary on real data, not
theoretical: importing speechbrain.inference.speaker registers the same
lazy k2_fsa placeholder documented elsewhere in this project (see
diarize.py/PROGRESS.md's "Diarization: hit the documented fallback for
real"), and if that happens BEFORE pyannote.audio's own pipeline
loading runs (specifically pytorch_lightning's load_from_checkpoint,
which calls inspect.stack() internally for an unrelated torch.jit
check), that call walks into the poisoned placeholder and crashes
pyannote's model loading entirely -- reproduced directly: diarize()
alone always worked; diarize() after importing this module at the top
of a script crashed every time, at pyannote's model-loading step, not
anywhere in this module's own code. Deferring the import here means
diarize() (called first in every real call path -- turns are needed
before they can be linked to voices) has already fully loaded pyannote
before speechbrain's placeholder ever gets registered.
"""

import os
import tempfile

import numpy as np
import soundfile as sf
import torch

from extract_audio import extract_wav

MATCH_THRESHOLD = 0.45  # cosine distance below this = same voice.
                          # History, because this number has moved twice and the reason matters:
                          # 0.35 (guessed) -> too strict, split a real person across chunks.
                          # 0.5 (from one measured pair) -> too loose once embeddings improved,
                          #   collapsed two real people into one voice.
                          # 0.45 (current) comes from a fuller measurement on 10s chunks of the
                          #   known 2-person recording: pairs diarization says are DIFFERENT
                          #   people measured 0.460 and 0.606, while likely-same-person pairs
                          #   measured 0.234-0.379 (plus some at 0.52 that this will miss).
                          # IMPORTANT: those ranges genuinely OVERLAP -- no threshold separates
                          # them cleanly at this chunk size. 0.45 is chosen to fail SAFE: it
                          # prefers leaving a speaker unmapped (honest "unknown") over merging
                          # two real people, since a wrong merge corrupts the registry for the
                          # rest of the session. See PROGRESS.md for why this is a structural
                          # limit of short-chunk diarization, not a tuning problem.
MIN_SEGMENT_SECONDS = 1.0  # below this, an embedding is unreliable enough that it's safer not
                             # to attempt a match at all (confirmed: a 1.6s segment produced a
                             # noisy-but-still-mostly-right embedding; shorter would likely be
                             # worse) -- was 0.3, raised after the same real test above.
MIN_ENROLL_SECONDS = 3.0  # separate, stricter bar for CREATING a new identity or updating a
                            # stored profile, vs. merely matching against an existing one.
                            # Recognising a known voice from a short clip is fine; enrolling a
                            # new one from a short clip is what produced spurious extra voices
                            # in the live test. See _match_or_register for the full reasoning.
# TRIED AND REVERTED: an extra NEW_VOICE_MARGIN (0.55) requiring a new identity to be
# *clearly* distinct from all known voices, not merely past MATCH_THRESHOLD, with the gap
# as a "not sure, leave unmapped" band. Intent was to stop short clips spawning bogus
# voices. Real effect was worse: two genuinely different people measured as close as
# 0.460, so demanding 0.55 of separation blocked the *second real speaker* from ever
# enrolling -- they became a permanent "Unknown" who could never resolve, and a whole
# conversation collapsed onto one voice. Removed. This is the overlapping-distributions
# problem again: there is no band that excludes bad enrollments without also excluding
# good ones, because the two populations sit on top of each other.

_encoder = None  # type left unannotated -- the class itself is only imported lazily, see below


def _get_encoder():
    """Cached across calls -- same reasoning as every other model-caching
    fix in this project (transcribe.py, diarize.py, face_detect.py):
    live mode calls this every ~10s chunk, reloading would make it fall
    further behind with every chunk.

    Imports speechbrain lazily, on first call, not at module top level
    -- see this module's docstring for why (a real crash in pyannote's
    own model loading, reproduced directly, not theoretical)."""
    global _encoder
    if _encoder is None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        _encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="models/spkrec-ecapa-voxceleb",
            local_strategy=LocalStrategy.COPY,
        )
    return _encoder


def _load_waveform(audio_path: str) -> tuple[np.ndarray, int]:
    """Same ffmpeg-subprocess-then-soundfile approach as diarize.py's
    _load_waveform -- sidesteps the same Windows torchaudio/torchcodec
    DLL issue (confirmed hit directly: calling torchaudio.load() on this
    machine raised "Could not load libtorchcodec" for every FFmpeg
    version torchcodec tried)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        extract_wav(audio_path, wav_path)
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    finally:
        os.remove(wav_path)
    return data, sr


def _embed_segment(waveform: np.ndarray, sample_rate: int, start: float, end: float) -> np.ndarray | None:
    """Single-segment embedding. Kept for standalone/diagnostic use --
    the main path uses _embed_speaker_turns, which pools every turn."""
    return _embed_turns(waveform, sample_rate, [{"start": start, "end": end}])[0]


def _embed_turns(
    waveform: np.ndarray, sample_rate: int, turns: list[dict]
) -> tuple[np.ndarray | None, float]:
    """Concatenates ALL of one speaker's turns in this chunk into a
    single stretch of audio, then embeds that once. Returns
    (embedding, total_seconds_of_audio).

    Previously this embedded only each speaker's single LONGEST turn,
    which threw away most of their audio: in a 10s chunk a speaker might
    have three 2s turns, and using only one of them means embedding 2s
    instead of 6s. Confirmed to matter -- measured earlier, a 1.6s
    segment scored 0.454 against its own true identity while genuinely
    different people scored 0.572-0.599, i.e. short embeddings inflate
    the distance to their own match until it nearly collides with the
    different-people range. Pooling every turn buys back that margin.

    Concatenating non-contiguous speech does introduce small
    discontinuities at the joins, but speaker-embedding models tolerate
    that far better than they tolerate having almost no audio, and
    pooling segments this way is standard practice for speaker
    enrollment.
    """
    pieces = []
    total_seconds = 0.0
    for turn in turns:
        start_sample, end_sample = int(turn["start"] * sample_rate), int(turn["end"] * sample_rate)
        piece = waveform[start_sample:end_sample]
        if piece.shape[0] == 0:
            continue
        pieces.append(piece)
        total_seconds += turn["end"] - turn["start"]

    if not pieces or total_seconds < MIN_SEGMENT_SECONDS:
        return None, total_seconds

    combined = np.concatenate(pieces, axis=0)
    signal = torch.from_numpy(combined).T  # (channels, time)
    if signal.shape[0] > 1:
        signal = signal.mean(dim=0, keepdim=True)

    embedding = _get_encoder().encode_batch(signal)
    return embedding.squeeze().detach().numpy(), total_seconds


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def _match_or_register(embedding: np.ndarray, registry: list[dict], audio_seconds: float) -> str | None:
    """Returns the matched/new VOICE_XX id, or None meaning "not confident
    enough to say" -- callers leave those speakers unmapped, so they fall
    back to their raw SPEAKER_XX label rather than being guessed at.

    audio_seconds gates two things separately, because recognising a
    voice and enrolling a new one need different amounts of evidence:
    - Matching an existing voice is allowed at any length. If a short
      clip clearly matches a known profile, that's usable.
    - CREATING a new identity, or updating a stored profile, requires
      >= MIN_ENROLL_SECONDS. Enrolling from a noisy 2s clip was the
      confirmed cause of spurious extra voices in the live test (two
      brief lines from an already-registered speaker became a bogus
      third VOICE_XX). A wrong new identity is worse than an unmapped
      label: it persists in the registry for the rest of the session and
      can attract further mismatches, whereas an unmapped label is just
      one honestly-unattributed line.
    """
    best_entry, best_dist = None, float("inf")
    for entry in registry:
        dist = _cosine_distance(embedding, entry["embedding"])
        if dist < best_dist:
            best_dist, best_entry = dist, entry

    if best_entry is not None and best_dist < MATCH_THRESHOLD:
        # Running average, not frozen on the first snapshot -- same
        # reasoning as face_identity.py's identical pattern. But only
        # well-supported embeddings get to move the stored reference:
        # letting a noisy 1-2s clip average into a good profile degrades
        # the very thing future matches are compared against.
        if audio_seconds >= MIN_ENROLL_SECONDS:
            n = best_entry["count"]
            best_entry["embedding"] = (best_entry["embedding"] * n + embedding) / (n + 1)
            best_entry["count"] += 1
        return best_entry["id"]

    if audio_seconds < MIN_ENROLL_SECONDS:
        return None  # too little audio to justify inventing a new identity

    new_id = f"VOICE_{len(registry):02d}"
    registry.append({"id": new_id, "embedding": embedding, "count": 1})
    return new_id


def link_diarization_to_voices(
    audio_path: str,
    diarization_turns: list[dict],
    registry: list[dict] | None = None,
    unmatched_out: dict | None = None,
) -> dict[str, str]:
    """Returns {SPEAKER_XX: VOICE_YY} for this chunk's diarization turns.

    registry: pass the same list across chunks (live mode, one call per
    chunk) to keep VOICE_YY identity stable between them -- same
    persistent-registry mechanism as vision/face_identity.py's
    track_identities(). Defaults to a fresh list (no cross-call
    continuity, only useful for a single one-off call).

    unmatched_out: if given, is filled with {SPEAKER_XX: (embedding,
    audio_seconds)} for every speaker this call could NOT confidently
    place. Callers can retry those later against a warmer registry --
    which is the point: early in a session the registry is empty, so the
    first speakers are unplaceable through no fault of their own. Keeping
    their embeddings lets those lines be relabelled retroactively once
    their voice is actually known."""
    if registry is None:
        registry = []

    waveform, sample_rate = _load_waveform(audio_path)

    # Pool every turn per speaker, not just their longest one -- see
    # _embed_turns for why (using one turn threw away most of a
    # speaker's audio in a short chunk, and short audio is exactly what
    # made matching unreliable).
    turns_by_speaker: dict[str, list[dict]] = {}
    for turn in diarization_turns:
        turns_by_speaker.setdefault(turn["speaker"], []).append(turn)

    candidates = []
    for speaker, turns in turns_by_speaker.items():
        embedding, audio_seconds = _embed_turns(waveform, sample_rate, turns)
        if embedding is None:
            continue
        candidates.append((speaker, embedding, audio_seconds))

    # Assign greedily, best match first, and never let two speakers from
    # the SAME chunk claim the same voice. Diarization already decided
    # these are different people within this chunk -- that's real
    # information, and the previous version threw it away: both speakers
    # independently compared against the registry, so both could match
    # the same entry and collapse into one voice. Confirmed on real data
    # (an entire 2-person conversation collapsed to a single VOICE_00).
    # Longest-audio speakers are resolved first, since their embeddings
    # are the most trustworthy.
    scored = []
    for speaker, embedding, audio_seconds in candidates:
        for entry in registry:
            scored.append((_cosine_distance(embedding, entry["embedding"]), speaker, entry["id"]))
    scored.sort(key=lambda s: s[0])

    mapping: dict[str, str] = {}
    claimed_voices: set[str] = set()
    for distance, speaker, voice_id in scored:
        if distance >= MATCH_THRESHOLD or speaker in mapping or voice_id in claimed_voices:
            continue
        mapping[speaker] = voice_id
        claimed_voices.add(voice_id)

    # Anyone left unmatched either enrolls as a new voice (if they have
    # enough audio to justify one) or stays unmapped rather than guessed.
    for speaker, embedding, audio_seconds in sorted(candidates, key=lambda c: -c[2]):
        if speaker in mapping:
            # matched above -- still let a well-supported embedding refresh the profile
            if audio_seconds >= MIN_ENROLL_SECONDS:
                for entry in registry:
                    if entry["id"] == mapping[speaker]:
                        n = entry["count"]
                        entry["embedding"] = (entry["embedding"] * n + embedding) / (n + 1)
                        entry["count"] += 1
                        break
            continue
        if audio_seconds < MIN_ENROLL_SECONDS:
            continue  # too little audio to justify inventing a new identity

        new_id = f"VOICE_{len(registry):02d}"
        registry.append({"id": new_id, "embedding": embedding, "count": 1})
        mapping[speaker] = new_id
        claimed_voices.add(new_id)

    if unmatched_out is not None:
        for speaker, embedding, audio_seconds in candidates:
            if speaker not in mapping:
                unmatched_out[speaker] = (embedding, audio_seconds)

    return mapping


def rematch_pending(embedding: np.ndarray, registry: list[dict], exclude: set[str] | None = None) -> str | None:
    """Retry a previously-unplaceable embedding against a (now warmer)
    registry. Read-only -- never enrolls or updates profiles, since this
    runs on audio that was already judged too uncertain to enroll from.

    exclude: voice ids already claimed by another speaker from the SAME
    original chunk, so retroactive relabelling can't collapse two people
    that diarization had separated at the time."""
    exclude = exclude or set()
    best_id, best_dist = None, float("inf")
    for entry in registry:
        if entry["id"] in exclude:
            continue
        dist = _cosine_distance(embedding, entry["embedding"])
        if dist < best_dist:
            best_dist, best_id = dist, entry["id"]
    return best_id if best_id is not None and best_dist < MATCH_THRESHOLD else None


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")
    from diarize import diarize

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Diarizing '{path}'...")
    turns = diarize(path)
    print("Linking diarized speakers to stable voice identities...")
    mapping = link_diarization_to_voices(path, turns)
    print(f"\n--- Mapping: {mapping} ---")
