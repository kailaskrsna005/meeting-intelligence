"""Week 3: face identity -- "which face belongs to which person," across frames.

For each detected face, compute an embedding (a vector such that the same
person's faces land close together, different people land far apart --
the Siamese-verification idea). First time we see a face, register it as
a new person. Every later frame, match against registered embeddings by
distance; close enough = same person, otherwise register as a new one.

Not hardcoded to any number of people -- however many distinct faces show
up, that's how many get registered.
"""

import numpy as np
from deepface import DeepFace

from face_detect import detect_faces_in_frame, get_detector, sample_frames

EMBEDDING_MODEL = "Facenet"  # reasonable CPU speed/accuracy tradeoff
MATCH_THRESHOLD = 0.5  # cosine distance below this = same person (loosened after seeing
                        # real multi-person data cause false new-person registrations)

# Only fold a new observation into an identity's running average when the
# match is comfortably inside the threshold, not merely inside it. A
# borderline match still RESOLVES to that person -- it just doesn't get to
# move their reference embedding. Measured cause: on a 4-person call one
# identity absorbed observations of several different people, and because
# the reference is a running average it drifted to a blend sitting in the
# middle of face-space, which then attracted everyone else too. One
# identity was matched 607 times across 299 frames -- over twice per
# frame. Averaging is still right (see _match_or_register), but it must
# not be fed by uncertain matches.
UPDATE_THRESHOLD = MATCH_THRESHOLD * 0.7

# After a video has been processed, identities this close to each other
# are merged. Deliberately TIGHTER than MATCH_THRESHOLD: a merge is
# irreversible and collapses two people into one if it's wrong, so it
# should require better evidence than an ordinary frame-to-frame match,
# not the same evidence.
#
# Needed because per-frame assignment is greedy and online: when a face's
# best identity is already claimed in that frame, it has nowhere to go but
# a new identity, and nothing afterwards reconsiders that split. Measured
# on a real 4-person call: 10 identities registered for 4 people, with
# pairs sitting at 0.082 and 0.110 cosine distance -- unarguably the same
# face, split only because of assignment order.
MERGE_THRESHOLD = 0.30

# Two identities seen together in more than this many frames are never
# merged, regardless of how close their embeddings are. One person cannot
# occupy two tiles at once, so simultaneous presence is PROOF they are
# different people, where embedding distance is only evidence.
#
# Confirmed necessary on real data: two participants sitting side by side
# measured 0.082 apart -- well inside any sane merge threshold -- and were
# wrongly fused into one identity. They were each present in ~95%+ of
# frames, which is only possible if they are distinct people, since
# exclusive assignment forbids one identity from appearing twice in a
# frame. Distance alone cannot catch this; co-occurrence catches it
# immediately.
#
# Not zero, to tolerate a handful of spurious detections (a face inside
# shared screen content, a momentary mis-assignment) without permanently
# blocking a legitimate merge.
MAX_COOCCURRENCE_TO_MERGE = 2


def _crop(frame, bbox: dict, pad: float = 0.2):
    x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
    frame_h, frame_w = frame.shape[:2]
    pad_x, pad_y = int(w * pad), int(h * pad)
    x1, y1 = max(x - pad_x, 0), max(y - pad_y, 0)
    x2, y2 = min(x + w + pad_x, frame_w), min(y + h + pad_y, frame_h)
    return frame[y1:y2, x1:x2]


def _embed(face_crop: np.ndarray) -> np.ndarray | None:
    if face_crop.size == 0:
        return None
    try:
        # detector_backend="skip": we already detected + cropped the face
        # with MediaPipe -- don't let deepface run its own (broken, see
        # PROGRESS.md) internal detector on top of that.
        result = DeepFace.represent(
            face_crop, model_name=EMBEDDING_MODEL, detector_backend="skip"
        )
        return np.array(result[0]["embedding"])
    except Exception as e:
        print(f"  [embedding failed: {e}]")
        return None


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def _match_or_register(embedding: np.ndarray, registry: list[dict]) -> str:
    best_entry, best_dist = None, float("inf")
    for entry in registry:
        dist = _cosine_distance(embedding, entry["embedding"])
        if dist < best_dist:
            best_dist, best_entry = dist, entry

    if best_entry is not None and best_dist < MATCH_THRESHOLD:
        # Update the reference as a running average instead of freezing on
        # the first snapshot -- natural variation (lighting, slightly
        # different crop framing between detection passes) otherwise makes
        # a real person stop matching their own earlier embedding.
        n = best_entry["count"]
        best_entry["embedding"] = (best_entry["embedding"] * n + embedding) / (n + 1)
        best_entry["count"] += 1
        return best_entry["id"]

    new_id = f"PERSON_{len(registry):02d}"
    registry.append({"id": new_id, "embedding": embedding, "count": 1})
    return new_id


def assign_faces_in_frame(embeddings: list[np.ndarray], registry: list[dict]) -> list[str]:
    """Assign every face detected in ONE frame to an identity, allowing
    each identity to be used at most once.

    This exclusivity is the point. Matching each face independently lets
    two faces in the same frame both resolve to the same person, which is
    physically impossible -- they're different tiles, visible
    simultaneously. Measured on a real 4-person call: one identity was
    matched 607 times over 299 frames. That single bug also drove the
    fragmentation around it, because the greedy per-face matcher fed
    other people's faces into one identity's running average until it
    became a blend that attracted everyone.

    Greedy globally-best assignment: repeatedly take the closest
    (face, identity) pair still available, rather than letting whichever
    face happens to be processed first claim an identity another face
    matches better. Same approach voice_identity.py already uses for the
    equivalent problem on the audio side.
    """
    n = len(embeddings)
    assigned: list[str | None] = [None] * n

    pairs = []
    for i, emb in enumerate(embeddings):
        for entry in registry:
            d = _cosine_distance(emb, entry["embedding"])
            if d < MATCH_THRESHOLD:
                pairs.append((d, i, entry))
    pairs.sort(key=lambda t: t[0])

    used_faces: set[int] = set()
    used_ids: set[str] = set()
    for d, i, entry in pairs:
        if i in used_faces or entry["id"] in used_ids:
            continue
        used_faces.add(i)
        used_ids.add(entry["id"])
        assigned[i] = entry["id"]
        # Only confident matches move the reference -- see UPDATE_THRESHOLD.
        if d < UPDATE_THRESHOLD:
            k = entry["count"]
            entry["embedding"] = (entry["embedding"] * k + embeddings[i]) / (k + 1)
            entry["count"] = k + 1

    for i, emb in enumerate(embeddings):
        if assigned[i] is None:
            new_id = f"PERSON_{len(registry):02d}"
            registry.append({"id": new_id, "embedding": emb, "count": 1})
            assigned[i] = new_id
    return assigned


# Two faces in ONE frame this close in embedding space are the SAME
# real face rendered twice, not two similar-looking people -- tighter
# than MERGE_THRESHOLD because a same-frame duplicate has no lighting/
# pose difference at all (it's literally one video signal shown twice).
# Not yet measured against a real picture-in-picture recording; if a
# real duplicate is missed, this is the number to loosen first.
PIP_DUPLICATE_THRESHOLD = 0.20

# A picture-in-picture copy is drawn smaller than the tile it duplicates.
# Requiring a size difference, not just embedding closeness, keeps this
# from firing on two side-by-side same-size tiles that simply look alike.
PIP_AREA_RATIO = 0.6


def pip_duplicate_indices(faces: list[dict], embeddings: list[np.ndarray]) -> set[int]:
    """Indices of faces that are almost certainly one real person
    rendered twice in the SAME frame -- a Meet/Zoom picture-in-picture
    inset showing the same tiles as the main view (see roster.py's
    has_picture_in_picture, which reports the same problem from the
    vision-model side). Returns the SMALLER face of each such pair.

    Must be applied BEFORE assign_faces_in_frame. Exclusivity there
    treats any two faces present in one frame as proof they're different
    people -- correct for real side-by-side participants -- so an
    undetected PIP duplicate doesn't just register a phantom identity,
    it also poisons merge_registry's co-occurrence guard: the phantom
    "co-occurs" with the real person in every frame the PIP is on
    screen, which then permanently blocks merging it back in (see
    MAX_COOCCURRENCE_TO_MERGE -- the exact mechanism meant for two
    DIFFERENT people sitting side by side, tripped here by one person's
    own duplicate instead). Dropping the duplicate before assignment
    means that poisoned pair is never recorded.
    """
    n = len(faces)
    areas = [f["width"] * f["height"] for f in faces]
    drop: set[int] = set()
    for i in range(n):
        if i in drop:
            continue
        for j in range(i + 1, n):
            if j in drop:
                continue
            if _cosine_distance(embeddings[i], embeddings[j]) >= PIP_DUPLICATE_THRESHOLD:
                continue
            smaller, larger = (i, j) if areas[i] < areas[j] else (j, i)
            if areas[smaller] <= PIP_AREA_RATIO * areas[larger]:
                drop.add(smaller)
    return drop


def _dedupe_picture_in_picture(
    faces: list[dict], embeddings: list[np.ndarray]
) -> tuple[list[dict], list[np.ndarray]]:
    """Convenience wrapper for callers with just (faces, embeddings) to
    filter -- see pip_duplicate_indices. speaker_face_linking.py, which
    tracks a third parallel list (crops), uses pip_duplicate_indices
    directly instead so all three stay in sync."""
    drop = pip_duplicate_indices(faces, embeddings)
    keep = [k for k in range(len(faces)) if k not in drop]
    return [faces[k] for k in keep], [embeddings[k] for k in keep]


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def merge_registry(
    registry: list[dict],
    threshold: float = MERGE_THRESHOLD,
    cooccurrence: dict[tuple[str, str], int] | None = None,
) -> dict[str, str]:
    """Merge registry entries that are near-duplicates of each other,
    mutating `registry` in place. Returns {old_id: surviving_id} for every
    id that changed, so callers can remap whatever they collected.

    Why this is needed at all: per-frame assignment is greedy, online, and
    exclusive. Exclusivity is correct -- one person can't occupy two tiles
    -- but it means a face whose best identity is already taken in that
    frame must register as new, and nothing later revisits that decision.
    The result is fragmentation: measured at 10 identities for 4 real
    people, with the closest pair at 0.082 cosine distance.

    Merging repeatedly takes the single closest pair below `threshold` and
    combines them, largest-first by observation count so the surviving
    entry is the better-evidenced one, and its embedding is a
    count-weighted average rather than a plain mean -- an identity seen
    300 times shouldn't be dragged by one seen 12 times. Repeating until
    no pair qualifies lets a chain of fragments collapse onto one anchor.

    cooccurrence: {(id_a, id_b): frames_seen_together}. Any pair above
    MAX_COOCCURRENCE_TO_MERGE is never merged however close it looks --
    see that constant for the real case this prevents. Co-occurrence is
    inherited on merge: if X can't merge with A, it can't merge with
    anything A becomes part of either.
    """
    if len(registry) < 2:
        return {}

    co = dict(cooccurrence or {})
    remap: dict[str, str] = {}
    while True:
        best = None
        for i in range(len(registry)):
            for j in range(i + 1, len(registry)):
                a, b = registry[i]["id"], registry[j]["id"]
                if co.get(_pair(a, b), 0) > MAX_COOCCURRENCE_TO_MERGE:
                    continue  # seen together -- provably different people
                d = _cosine_distance(registry[i]["embedding"], registry[j]["embedding"])
                if d < threshold and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break

        _, i, j = best
        # Keep the better-evidenced entry; fold the other into it.
        keep, drop = (registry[i], registry[j]) if registry[i]["count"] >= registry[j]["count"] else (registry[j], registry[i])
        total = keep["count"] + drop["count"]
        keep["embedding"] = (keep["embedding"] * keep["count"] + drop["embedding"] * drop["count"]) / total
        keep["count"] = total
        registry.remove(drop)

        # The survivor inherits the dropped entry's co-occurrence history:
        # anything provably distinct from the fragment is provably distinct
        # from whatever absorbed it.
        for (a, b), n in list(co.items()):
            other = b if a == drop["id"] else (a if b == drop["id"] else None)
            if other is None or other == keep["id"]:
                continue
            key = _pair(keep["id"], other)
            co[key] = co.get(key, 0) + n

        # Anything already pointing at the dropped id follows it.
        remap[drop["id"]] = keep["id"]
        for old, new in list(remap.items()):
            if new == drop["id"]:
                remap[old] = keep["id"]

    return remap


def apply_remap(mapping: dict[str, str], person_id: str) -> str:
    """Resolve a person id through a merge remap (following chains)."""
    seen = set()
    while person_id in mapping and person_id not in seen:
        seen.add(person_id)
        person_id = mapping[person_id]
    return person_id


def track_identities(video_path: str, sample_fps: int = 1, registry: list[dict] | None = None) -> list[dict]:
    """registry: pass a list across multiple calls (e.g. one per live-mode
    chunk) to keep PERSON_XX identity stable across them -- matching is
    just embedding-distance against whatever's already in the list, so
    it doesn't care whether those entries came from this call or an
    earlier one. Defaults to a fresh list, i.e. today's single-file
    behavior, unchanged."""
    detector = get_detector()
    if registry is None:
        registry = []
    observations = []

    for timestamp, frame in sample_frames(video_path, sample_fps=sample_fps):
        faces = detect_faces_in_frame(detector, frame)

        kept_faces, embeddings = [], []
        for face in faces:
            embedding = _embed(_crop(frame, face))
            if embedding is not None:
                kept_faces.append(face)
                embeddings.append(embedding)
        kept_faces, embeddings = _dedupe_picture_in_picture(kept_faces, embeddings)
        for person_id in assign_faces_in_frame(embeddings, registry):
            observations.append({"timestamp": timestamp, "person_id": person_id})

    return observations


def summarize(observations: list[dict]) -> None:
    people = {}
    for obs in observations:
        p = people.setdefault(obs["person_id"], {"count": 0, "first": obs["timestamp"], "last": obs["timestamp"]})
        p["count"] += 1
        p["first"] = min(p["first"], obs["timestamp"])
        p["last"] = max(p["last"], obs["timestamp"])

    for person_id, info in sorted(people.items()):
        print(f"{person_id}: seen in {info['count']} frame(s), {info['first']:.1f}s -> {info['last']:.1f}s")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Tracking identities in '{path}'...")
    observations = track_identities(path)
    print(f"\n--- {len(set(o['person_id'] for o in observations))} distinct person(s) registered ---\n")
    summarize(observations)
