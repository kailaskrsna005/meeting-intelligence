"""Links audio speakers (SPEAKER_XX from diarization) to video faces
(PERSON_XX from face identity) -- the open problem from the aggregator.

The idea (this is the user's own reasoning, not just mine): we already
have a stable ID for every face (face_identity.py) and a stable ID for
every voice (diarize.py). Presence-in-frame alone can't link them, since
everyone is usually on screen the whole meeting regardless of who's
talking. What CAN link them: whether a specific face's mouth is moving
in sync with a specific voice's on/off talking pattern -- a simplified
version of "active speaker detection."

For each sampled frame: detect + identify each face (reusing
face_identity.py's logic), and separately get that face's "jawOpen"
score (a pre-trained MediaPipe blendshape -- how open the mouth is,
0-1 -- safer than us hand-picking landmark points and measuring
distances ourselves). That gives a per-person mouth-openness signal over
time. Compare it against each speaker's talking/silent pattern from
diarization; whichever person's mouth correlates best with a speaker's
talking pattern is the match.

UPDATE 2026-09-12: mouth correlation is no longer the primary method,
it's the fallback. Measured on a real recording it pointed the second
main speaker at the FIRST speaker's face (+0.034 to the wrong face,
saved only by MIN_CORRELATION), because one participant's jawOpen signal
was noise-flat -- range 0.068 against the other's 0.272. Crop resolution
was tested as the cause and ruled out. See vision/active_speaker.py,
which reads Meet's own active-speaker border instead.

The mouth method is kept, not deleted, because the border is
Meet-specific: it depends on a pale-blue highlight measured in one theme
at one resolution. When no highlight rings are found anywhere in a
video, that means "this method does not apply here" -- a Zoom recording,
a room camera, a different Meet theme -- and mouth correlation still
works there, imperfectly, which beats returning nothing.
"""

import cv2
import mediapipe as mp
import numpy as np
from identity_mapping import unique_face_links
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

from active_speaker import (
    _lit_person,
    find_highlight_rects,
    link_speakers_by_highlight,
)
from face_detect import SAMPLE_FPS, detect_faces_in_frame, get_detector, sample_frames
from layout_anchors import AnchorSet, face_center
from engagement import YAW_THRESHOLD, PITCH_THRESHOLD, _yaw_pitch_from_matrix
from face_identity import (
    MATCH_THRESHOLD,
    _cosine_distance,
    _crop,
    _embed,
    _pair,
    apply_remap,
    assign_faces_in_frame,
    merge_registry,
    pip_duplicate_indices,
)

LANDMARKER_MODEL_PATH = "vision/models/face_landmarker.task"
MAX_FACES = 10

# A real speaking match should show clear positive mouth-movement/talking
# correlation. Below this, treat it as "no confident face match" rather
# than forcing the speaker onto whichever face scored highest by chance.
# Confirmed necessary on real data, not theoretical: a video played during
# a live session added extra diarized "speakers" (the video's own audio)
# with no real face of their own -- without this threshold, they got
# force-matched onto real participants' faces (whichever correlated best,
# even weakly), corrupting those participants' stats and misattributing
# the video's fabricated "decisions"/"action items" to real people by
# name. Below-threshold speakers are left unmapped instead -- main.py
# falls back to the raw SPEAKER_XX label, which at least doesn't claim to
# be an identified real person.
MIN_CORRELATION = 0.15

# Frames per second for the identity/linking pass. Lower than the 1 fps
# used elsewhere because this is by far the most expensive stage: one
# DeepFace embedding per face per sampled frame, measured at roughly 3-4x
# slower than real time (a 5-minute clip took 16-20 minutes). Identity
# does not change between consecutive seconds, so sampling every other
# second costs almost nothing in accuracy and halves the dominant cost.
# Voting and correlation both aggregate over whole speaker turns, which
# are far longer than 2s, so neither loses meaningful resolution.
LINK_SAMPLE_FPS = 0.5

# A real participant accumulates presence over many frames; a spurious
# one-off detection (a reflection, a moment of foliage clearing the
# confidence gate -- see face_detect.MIN_CONFIDENCE) accumulates almost
# none, and isn't always close enough in embedding space for
# merge_registry to fold it back in. Measured TWICE on real meetings
# (2026-09-22): a raw per-frame pass found a spurious identity in
# exactly 1 of 181 frames; the real production pipeline (this file, WITH
# layout anchoring) found one at exactly 3 of 263 -- while every genuine
# participant, including a rare one only occasionally on screen,
# reached at least 15 (raw pass) / 25 (production pipeline). Set above
# both observed spurious counts and well below both observed genuine
# floors, deliberately biased toward under- rather than over-filtering:
# the only identities this can drop are ones with a handful of frames
# of evidence, which the pipeline already treats as too little to trust
# elsewhere (see EDGE_CASES.md A4, the audio equivalent -- "insufficient
# audio to identify" rather than a guess).
MIN_OBSERVATIONS_TO_COUNT = 5

_landmarker_cache: "FaceLandmarker | None" = None


def _get_landmarker() -> FaceLandmarker:
    """Cached across calls -- same reasoning as face_detect.py's
    get_detector() and engagement.py's _get_landmarker(). Not the same
    cached instance as engagement.py's -- different options
    (output_face_blendshapes vs output_facial_transformation_matrixes),
    so each needs its own."""
    global _landmarker_cache
    if _landmarker_cache is None:
        # BOTH outputs from one model. engagement.py runs a second
        # landmarker over the whole video purely to get head pose, which
        # means (a) the work is done twice and (b) that pass has no idea
        # who anyone is, so engagement could only ever be room-wide and
        # saw roughly half the participants. One landmarker over the
        # already-identified face crops fixes both.
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=LANDMARKER_MODEL_PATH),
            num_faces=MAX_FACES,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        _landmarker_cache = FaceLandmarker.create_from_options(options)
    return _landmarker_cache


def _analyse_crop(landmarker: FaceLandmarker, face_crop) -> dict | None:
    """One landmarker call per face, returning both signals we need:
    jawOpen (speaking proxy) and yaw/pitch (attention proxy).

    Previously these came from two separate passes over the whole video
    with two separately-configured landmarkers. Merging them halves the
    landmarker work and, more importantly, attaches head pose to an
    IDENTIFIED face -- which is what makes per-participant engagement
    possible at all."""
    if face_crop.size == 0:
        return None
    rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    out: dict = {"jaw_open": None, "yaw": None, "pitch": None}
    if result.face_blendshapes:
        for category in result.face_blendshapes[0]:
            if category.category_name == "jawOpen":
                out["jaw_open"] = category.score
                break
    if result.facial_transformation_matrixes:
        yaw, pitch = _yaw_pitch_from_matrix(result.facial_transformation_matrixes[0])
        out["yaw"], out["pitch"] = yaw, pitch
    return out


def _jaw_open_score(landmarker: FaceLandmarker, face_crop) -> float | None:
    """Kept for the standalone/diagnostic entry points that only want the
    mouth signal."""
    analysed = _analyse_crop(landmarker, face_crop)
    return analysed["jaw_open"] if analysed else None


def track_mouth_by_person(
    video_path: str, sample_fps: float = LINK_SAMPLE_FPS, registry: list[dict] | None = None
) -> dict:
    """Returns {"mouth": {person_id: [(timestamp, jaw_open_score), ...]},
    "presence": {person_id: {timestamp, ...}}, "sampled": [timestamp, ...],
    "lit": [(timestamp, person_id or None), ...], "frames_lit": int}.

    Both linking signals come out of this ONE pass. Face detection plus
    the DeepFace embedding is by far the most expensive thing in the
    pipeline (measured ~267s of an ~846s run), and running the
    active-speaker method as a separate pass would pay that cost twice
    to identify exactly the same faces in exactly the same frames. The
    highlight ring is nearly free on top: an HSV threshold and a
    connected-components call per frame, no model involved.

    `presence` and `sampled` exist to answer a different question than the
    mouth series does: not "was this person talking" but "could we see
    them at all". That distinction is what video_coverage_pct is built on
    -- see build_report.py.

    Presence is recorded as soon as a face is *identified*, before the
    jawOpen lookup -- a face we can see but can't read a blendshape from
    is still a face we can see, and counting it as absent would understate
    coverage for exactly the low-resolution tiles most at risk of it.

    registry: same persistent-identity mechanism as face_identity.py's
    track_identities -- pass a list across live-mode chunks to keep
    PERSON_XX stable between them. Defaults to a fresh list."""
    detector = get_detector()
    landmarker = _get_landmarker()

    if registry is None:
        registry = []
    mouth_by_person: dict[str, list[tuple[float, float]]] = {}
    engagement_by_person: dict[str, list[dict]] = {}
    # Mean on-screen position per person, kept so roster names (which
    # come back as coarse positions like "top right") can be matched onto
    # measured identities.
    position_sums: dict[str, list[float]] = {}
    presence: dict[str, set[float]] = {}
    sampled: list[float] = []
    lit: list[tuple[float, str | None]] = []
    frames_lit = 0
    # How often each pair of identities was visible in the SAME frame.
    # Two identities that co-occur are provably different people, which is
    # stronger evidence than any embedding distance -- see merge_registry.
    cooccurrence: dict[tuple[str, str], int] = {}

    anchors: AnchorSet | None = None
    epochs = 0
    embeddings_computed = 0

    for timestamp, frame in sample_frames(video_path, sample_fps=sample_fps):
        sampled.append(timestamp)
        faces = detect_faces_in_frame(detector, frame)
        faces_by_person: dict[str, dict] = {}

        if anchors is None:
            height, width = frame.shape[:2]
            anchors = AnchorSet(width, height)

        # Identity is established ONCE per layout epoch and then carried
        # by tile position. Re-identifying every face in every frame
        # re-answers a question whose answer cannot have changed between
        # consecutive seconds, and it was the dominant cost in the
        # pipeline (~2.9x slower than real time). See layout_anchors.py.
        reenroll = len(anchors) == 0 or anchors.layout_changed(faces)
        verify = not reenroll and anchors.needs_verification()

        if reenroll or verify:
            crops, embeddings, kept = [], [], []
            for face in faces:
                crop = _crop(frame, face)
                embedding = _embed(crop)
                embeddings_computed += 1
                if embedding is None:
                    continue
                crops.append(crop)
                embeddings.append(embedding)
                kept.append(face)

            # Collapse a picture-in-picture duplicate (one real person
            # rendered twice in this frame) before assignment -- see
            # pip_duplicate_indices for why this must happen here and
            # not after (it would otherwise poison merge_registry's
            # co-occurrence guard against ever fixing itself later).
            drop = pip_duplicate_indices(kept, embeddings)
            if drop:
                crops = [c for i, c in enumerate(crops) if i not in drop]
                embeddings = [e for i, e in enumerate(embeddings) if i not in drop]
                kept = [f for i, f in enumerate(kept) if i not in drop]

            if reenroll:
                person_ids = assign_faces_in_frame(embeddings, registry)
                anchors.enroll(kept, person_ids)
                epochs += 1
            else:
                # Verification: the embeddings are authoritative, so if
                # position and appearance disagree, re-anchor rather than
                # keep trusting stale positions. A missed layout change
                # would otherwise mislabel every later frame.
                #
                # Compare ONLY the faces anchoring actually placed. A
                # phantom detection has no anchor, so including it made
                # every verification frame containing one look like a
                # disagreement -- which re-enrolled on a schedule and
                # produced 10 layout epochs on a clip whose grid never
                # moved.
                # Ask the narrow question -- "is this still the person
                # this anchor holds?" -- not the global one, "who does the
                # registry think this is?". The global form re-ran full
                # registry matching, and with a partially fragmented
                # registry it often answered with a different fragment,
                # forcing a re-enrolment that fragmented it further. A
                # direct distance check against the anchor's OWN profile
                # has no such feedback loop.
                placed = anchors.assign(kept)
                profiles = {entry["id"]: entry["embedding"] for entry in registry}
                disagreed = False
                for anchor_id, embedding in zip(placed, embeddings):
                    if anchor_id is None or anchor_id not in profiles:
                        continue
                    if _cosine_distance(embedding, profiles[anchor_id]) > MATCH_THRESHOLD:
                        disagreed = True
                        break

                if disagreed:
                    person_ids = assign_faces_in_frame(embeddings, registry)
                    anchors.enroll(kept, person_ids)
                    epochs += 1
                else:
                    # Agreement: refresh anchor positions so slow drift
                    # (someone gradually shifting in their seat) doesn't
                    # eventually push them outside the match radius.
                    for anchor_id, face in zip(placed, kept):
                        anchor = anchors.anchor_for(anchor_id) if anchor_id else None
                        if anchor is not None:
                            anchor["cx"], anchor["cy"] = face_center(face)

            frame_faces = list(zip(person_ids, crops, kept))
        else:
            # The cheap path: no model call at all, just geometry.
            assigned = anchors.assign(faces)
            frame_faces = [
                (person_id, _crop(frame, face), face)
                for person_id, face in zip(assigned, faces)
                if person_id is not None
            ]

        for person_id, crop, face in frame_faces:
            presence.setdefault(person_id, set()).add(timestamp)
            faces_by_person[person_id] = face

            cx, cy = face_center(face)
            acc = position_sums.setdefault(person_id, [0.0, 0.0, 0.0])
            acc[0] += cx
            acc[1] += cy
            acc[2] += 1

            analysed = _analyse_crop(landmarker, crop)
            if analysed is None:
                continue

            if analysed["jaw_open"] is not None:
                mouth_by_person.setdefault(person_id, []).append((timestamp, analysed["jaw_open"]))

            if analysed["yaw"] is not None:
                engagement_by_person.setdefault(person_id, []).append({
                    "timestamp": timestamp,
                    "yaw": analysed["yaw"],
                    "pitch": analysed["pitch"],
                    "engaged": abs(analysed["yaw"]) < YAW_THRESHOLD
                    and abs(analysed["pitch"]) < PITCH_THRESHOLD,
                })

        present = sorted(faces_by_person)
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                key = _pair(present[a], present[b])
                cooccurrence[key] = cooccurrence.get(key, 0) + 1

        rects = find_highlight_rects(frame)
        who = _lit_person(rects, faces_by_person) if rects else None
        if who is not None:
            frames_lit += 1
        lit.append((timestamp, who))

    # Merge fragmented identities, then rewrite everything collected above
    # to the surviving ids. Done here rather than left to callers because
    # every downstream consumer (coverage, mouth series, highlight votes)
    # would otherwise each have to remember to apply the remap, and one
    # that forgot would silently report a person twice.
    remap = merge_registry(registry, cooccurrence=cooccurrence)
    if remap:
        merged: dict[str, list[tuple[float, float]]] = {}
        for pid, series in mouth_by_person.items():
            merged.setdefault(apply_remap(remap, pid), []).extend(series)
        for series in merged.values():
            series.sort(key=lambda ts: ts[0])
        mouth_by_person = merged

        merged_presence: dict[str, set[float]] = {}
        for pid, times in presence.items():
            merged_presence.setdefault(apply_remap(remap, pid), set()).update(times)
        presence = merged_presence

        lit = [(t, apply_remap(remap, who) if who is not None else None) for t, who in lit]

    if remap:
        merged_engagement: dict[str, list[dict]] = {}
        for pid, series in engagement_by_person.items():
            merged_engagement.setdefault(apply_remap(remap, pid), []).extend(series)
        for series in merged_engagement.values():
            series.sort(key=lambda e: e["timestamp"])
        engagement_by_person = merged_engagement

    # Drop identities too thin on evidence to be a real participant --
    # see MIN_OBSERVATIONS_TO_COUNT. Checked after merging, not before:
    # a fragment that DID get merged already inherited its parent's real
    # presence count, and must not be dropped for what was actually its
    # own thin slice of it.
    sparse = {pid for pid, times in presence.items() if len(times) < MIN_OBSERVATIONS_TO_COUNT}
    if sparse:
        presence = {pid: t for pid, t in presence.items() if pid not in sparse}
        mouth_by_person = {pid: s for pid, s in mouth_by_person.items() if pid not in sparse}
        engagement_by_person = {pid: s for pid, s in engagement_by_person.items() if pid not in sparse}
        lit = [(t, who if who not in sparse else None) for t, who in lit]

    positions = {
        apply_remap(remap, pid): (acc[0] / acc[2], acc[1] / acc[2])
        for pid, acc in position_sums.items()
        if acc[2] and apply_remap(remap, pid) not in sparse
    }
    frame_size = (anchors.frame_width, anchors.frame_height) if anchors else (0, 0)

    return {"positions": positions, "frame_size": frame_size,
            "mouth": mouth_by_person, "presence": presence, "sampled": sampled,
            "lit": lit, "frames_lit": frames_lit, "merged": remap,
            "engagement": engagement_by_person,
            "layout_epochs": epochs, "embeddings_computed": embeddings_computed}


def coverage_from_presence(presence: dict[str, set[float]], sampled: list[float]) -> dict[str, float]:
    """Fraction of sampled frames each person's face was visible in, as a
    percentage. 100 = on camera the whole time; a low number means their
    camera was off, they were off-screen (paginated out of the grid), or
    detection failed on their tile -- which the report deliberately does
    NOT try to tell apart, because we can't. See build_report.py for why
    that matters."""
    total = len(sampled)
    if not total:
        return {}
    return {person_id: round(100 * len(times) / total, 1) for person_id, times in presence.items()}


def _is_speaking_at(speaker: str, timestamp: float, turns: list[dict]) -> bool:
    return any(t["speaker"] == speaker and t["start"] <= timestamp <= t["end"] for t in turns)


def _correlation(mouth_series: list[tuple[float, float]], speaker: str, turns: list[dict]) -> float:
    if len(mouth_series) < 2:
        return 0.0
    mouth_values = np.array([m for _, m in mouth_series])
    talking_flags = np.array([1.0 if _is_speaking_at(speaker, t, turns) else 0.0 for t, _ in mouth_series])

    if talking_flags.std() == 0 or mouth_values.std() == 0:
        return 0.0  # no variation to correlate against
    return float(np.corrcoef(mouth_values, talking_flags)[0, 1])


def link_speakers_to_faces(
    video_path: str, diarization_turns: list[dict], sample_fps: float = LINK_SAMPLE_FPS,
    registry: list[dict] | None = None
) -> dict:
    """Returns {"mapping": {speaker_id: person_id},
    "scores": {(speaker_id, person_id): correlation},
    "coverage": {person_id: pct of sampled frames their face was visible},
    "frames_sampled": int, "method": "highlight" | "mouth",
    "highlight_coverage": float}.

    Tries the active-speaker highlight first and falls back to mouth
    correlation when the highlight isn't usable. `method` says which one
    actually produced the mapping, so a caller (and the report) can tell
    a strong answer from a weak one rather than treating both alike."""
    tracked = track_mouth_by_person(video_path, sample_fps=sample_fps, registry=registry)
    mouth_by_person = tracked["mouth"]
    speakers = sorted({t["speaker"] for t in diarization_turns})

    scores = {}
    for speaker in speakers:
        for person_id, mouth_series in mouth_by_person.items():
            scores[(speaker, person_id)] = _correlation(mouth_series, speaker, diarization_turns)

    mapping = {}
    for speaker in speakers:
        candidates = {p: s for (sp, p), s in scores.items() if sp == speaker}
        if candidates:
            best_person, best_score = max(candidates.items(), key=lambda kv: kv[1])
            if best_score >= MIN_CORRELATION:
                mapping[speaker] = best_person
            # else: no confident match -- leave unmapped rather than guess

    # Prefer the highlight when it produced anything at all. The two are
    # not blended: they disagree in ways that can't be averaged (one is a
    # direct observation of who Meet says is speaking, the other an
    # inference from mouth shape), and a blend would obscure which
    # evidence a given name actually rests on.
    highlight = link_speakers_by_highlight(
        diarization_turns,
        {"lit": tracked["lit"], "frames": len(tracked["sampled"]), "frames_lit": tracked["frames_lit"]},
    )
    if highlight["mapping"]:
        mapping = highlight["mapping"]
        method = "highlight"
    else:
        method = "mouth"

    mapping, rejected = unique_face_links(mapping)
    warnings = []
    if rejected:
        warnings.append(
            "Several voice labels matched the same face. These ambiguous face links "
            "were discarded and the separate audio speaker labels were preserved; "
            "their names and visual engagement cannot be linked reliably."
        )
    return {
        "mapping": mapping,
        "rejected_mapping": rejected,
        "warnings": warnings,
        "scores": scores,
        "coverage": coverage_from_presence(tracked["presence"], tracked["sampled"]),
        "frames_sampled": len(tracked["sampled"]),
        "engagement": tracked["engagement"],
        "positions": tracked["positions"],
        "frame_size": tracked["frame_size"],
        "method": method,
        "highlight_coverage": highlight["coverage"],
        "highlight_votes": highlight["votes"],
        "merged_identities": tracked.get("merged", {}),
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, "audio")
    from diarize import diarize

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Diarizing '{path}'...")
    turns = diarize(path)

    print("Tracking faces + mouth movement...")
    result = link_speakers_to_faces(path, turns)

    print("\n--- Correlation scores (higher = better match) ---\n")
    for (speaker, person), score in sorted(result["scores"].items()):
        print(f"{speaker} <-> {person}: {score:+.3f}")

    print("\n--- Best mapping ---\n")
    for speaker, person in result["mapping"].items():
        print(f"{speaker} -> {person}")

    print(f"\n--- Video coverage (of {result['frames_sampled']} sampled frames) ---\n")
    for person, pct in sorted(result["coverage"].items()):
        print(f"{person}: visible in {pct}% of frames")
