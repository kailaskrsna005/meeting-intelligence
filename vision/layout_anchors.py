"""Tile anchoring: establish who is where once, then let position carry
identity until the layout changes.

Two problems this solves at once, both measured on a real 4-person call.

COST. Identifying every face in every sampled frame means one DeepFace
embedding per face per frame -- 1,200 calls for a 5-minute clip, and the
dominant cost in the whole pipeline at ~2.9x slower than real time.
But a participant's tile does not move between one second and the next.
Recomputing identity every frame re-answers a question whose answer
cannot have changed.

CORRECTNESS. Per-frame matching fragmented one person into several
identities (measured: 8 identities for 4 people, after three rounds of
fixes). Under anchoring there is nothing to fragment: identity is
decided once, from good evidence, and then simply looked up.

A third benefit falls out, and it is arguably the most valuable:
ATTRIBUTABLE ABSENCE. Today a participant who turns their camera off
simply vanishes from the registry, indistinguishable from someone who
was never in the meeting. With an anchor we know tile 3 belongs to a
specific person, so an empty tile 3 means "that person's camera is off"
-- a statement we can actually put in a report, and exactly the case
video_coverage_pct exists to handle honestly.

WHY POSITION, NOT TILE RECTANGLES: the conferencing UI's tile borders
are not reliably detectable, and inferring an exact grid would break on
every layout it did not anticipate. Anchors are just remembered face
POSITIONS, and a face is matched to the anchor it is nearest. Within an
epoch that is sufficient, because tiles are static; across a layout
change it is meaningless, which is precisely why change detection is the
load-bearing part.

THE RISK, stated plainly: a MISSED layout change silently corrupts
everything after it, attributing one person's attention to another.
Per-frame identification is slow and fragile but self-correcting; this
is fast and confident and does not self-correct. That asymmetry is why
anchors are re-verified periodically rather than trusted indefinitely.
"""

import numpy as np

# How far a detected face may sit from an anchor and still be considered
# the same tile, as a fraction of frame width. Tiles in a grid are
# separated by roughly a tile width; a person shifting in their seat
# moves a small fraction of that. Generous enough for normal movement,
# far tighter than the gap between neighbouring tiles.
MATCH_RADIUS_FRACTION = 0.06

# A layout change is declared when the set of face positions stops
# matching the anchors this much. Deliberately sensitive: a missed change
# corrupts every subsequent frame, while a false alarm merely costs one
# re-enrolment (a few embeddings). The costs are wildly asymmetric, so
# this errs toward re-enrolling.
LAYOUT_CHANGE_TOLERANCE = 0.5

# Re-verify an anchor's identity every N frames by actually embedding its
# face again. Anchoring is fast because it trusts position, and this is
# the cost of not trusting it blindly -- it catches a layout change that
# slipped past position matching (two people swapping tiles, say, which
# leaves the POSITIONS identical and the identities wrong).
VERIFY_EVERY_N_FRAMES = 20

# A layout change must persist this many consecutive frames before it is
# acted on. A real reflow lasts for the rest of the meeting; a spurious
# detection lasts one frame. Measured cause: one participant's tile
# (moving foliage, reflective glasses) throws a phantom extra face in
# ~9% of frames, and treating each as a reflow produced 13 layout epochs
# on a clip whose grid never moved once -- re-enrolling constantly and
# re-introducing exactly the identity churn anchoring exists to prevent.
CHANGE_PERSISTENCE_FRAMES = 2

# Extra faces tolerated while every anchor is still matched. If all the
# known tiles are accounted for, an additional detection is far more
# likely to be a false positive than a new participant -- a real joiner
# changes the grid, which moves the other tiles and trips the check
# anyway.
MAX_SPURIOUS_FACES = 1


def face_center(face: dict) -> tuple[float, float]:
    return face["x"] + face["width"] / 2.0, face["y"] + face["height"] / 2.0


class AnchorSet:
    """The anchors for one layout epoch."""

    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.anchors: list[dict] = []  # {person_id, cx, cy, width, height}
        self.frames_seen = 0
        self._change_votes = 0

    # -- building -------------------------------------------------

    def enroll(self, faces: list[dict], person_ids: list[str]) -> None:
        """Record where each identified person's face sits. Called once
        per epoch, with identities established the expensive way."""
        self.anchors = []
        for face, person_id in zip(faces, person_ids):
            cx, cy = face_center(face)
            self.anchors.append({
                "person_id": person_id,
                "cx": cx,
                "cy": cy,
                "width": face["width"],
                "height": face["height"],
            })
        self.frames_seen = 0
        self._change_votes = 0

    # -- using ----------------------------------------------------

    def _radius(self) -> float:
        return self.frame_width * MATCH_RADIUS_FRACTION

    def assign(self, faces: list[dict]) -> list[str | None]:
        """Match this frame's faces to anchors by position.

        Exclusive, and globally-best-first: the closest (face, anchor)
        pair is taken first, so a face cannot steal an anchor that
        another face matches better. Same principle as
        face_identity.assign_faces_in_frame -- one person cannot be in
        two tiles, and one tile cannot hold two people.
        """
        assigned: list[str | None] = [None] * len(faces)
        if not self.anchors or not faces:
            return assigned

        radius = self._radius()
        pairs = []
        for i, face in enumerate(faces):
            cx, cy = face_center(face)
            for anchor in self.anchors:
                distance = np.hypot(cx - anchor["cx"], cy - anchor["cy"])
                if distance <= radius:
                    pairs.append((distance, i, anchor["person_id"]))
        pairs.sort(key=lambda p: p[0])

        used_faces: set[int] = set()
        used_anchors: set[str] = set()
        for _distance, i, person_id in pairs:
            if i in used_faces or person_id in used_anchors:
                continue
            used_faces.add(i)
            used_anchors.add(person_id)
            assigned[i] = person_id

        self.frames_seen += 1
        return assigned

    def missing(self, assigned: list[str | None]) -> list[str]:
        """Anchored people with no face in this frame -- i.e. present in
        the meeting but not currently visible. This is the signal that
        makes camera-off attributable rather than invisible."""
        seen = {p for p in assigned if p is not None}
        return [a["person_id"] for a in self.anchors if a["person_id"] not in seen]

    # -- knowing when to stop trusting it --------------------------

    def layout_changed(self, faces: list[dict]) -> bool:
        """True when this frame's faces no longer fit the anchors.

        Two independent triggers, because they catch different things:
        a change in how many faces sit on anchors (someone joined, left,
        or the grid reflowed), and faces appearing well away from every
        anchor (the grid moved).
        """
        if not self.anchors:
            return True

        assigned = self.assign(faces)
        self.frames_seen -= 1  # assign() counts a frame; this is a query, not a use

        matched = sum(1 for a in assigned if a is not None)
        unmatched_faces = len(faces) - matched

        suspect = False
        if unmatched_faces > MAX_SPURIOUS_FACES or (unmatched_faces > 0 and matched < len(self.anchors)):
            # Faces we cannot place AND anchors going unclaimed: the grid
            # has genuinely moved. A lone extra face while every anchor is
            # still matched is treated as a false detection instead.
            suspect = True
        elif matched < len(self.anchors) * LAYOUT_CHANGE_TOLERANCE:
            # Anchors going unmatched is NOT automatically a layout change:
            # that is exactly what a camera being switched off looks like,
            # and treating it as a reflow would throw away the identity we
            # need in order to report the absence. Only call it a change
            # when most anchors are unmatched at once.
            suspect = True

        # Require the suspicion to persist. A reflow lasts; a bad
        # detection does not.
        self._change_votes = self._change_votes + 1 if suspect else 0
        return self._change_votes >= CHANGE_PERSISTENCE_FRAMES

    def needs_verification(self) -> bool:
        return self.frames_seen > 0 and self.frames_seen % VERIFY_EVERY_N_FRAMES == 0

    def anchor_for(self, person_id: str) -> dict | None:
        for anchor in self.anchors:
            if anchor["person_id"] == person_id:
                return anchor
        return None

    def __len__(self) -> int:
        return len(self.anchors)
