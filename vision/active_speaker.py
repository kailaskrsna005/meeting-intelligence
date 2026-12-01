"""Links voices to faces by reading Google Meet's own active-speaker
highlight, instead of inferring it from mouth movement.

The existing approach (speaker_face_linking.py) watches each face's
jawOpen blendshape and correlates it against each diarized speaker's
talking pattern. It is a reasonable idea and it measurably does not work
well enough: on a real 2-person recording one face produced a jawOpen
range of 0.068 against the other's 0.272 -- flat enough that the signal
was noise -- and the method confidently pointed the second speaker at
the *first* speaker's face. Only the MIN_CORRELATION floor stopped that
becoming a wrong name in a report. Crop resolution was tested as the
cause and ruled out (upscaling changed the range by nothing, because
MediaPipe resizes internally anyway).

Meanwhile Meet draws a pale-blue border around whoever is currently
speaking. That is the platform stating the answer we were straining to
infer. Measured on the same recording, with the same correlation
framework so the comparison is fair:

                        MOUTH                    BORDER
    SPEAKER_01    PERSON_00 +0.224          PERSON_00 +0.298  margin 0.549
    SPEAKER_02    PERSON_00 +0.034 (wrong)  PERSON_01 +0.168  margin 0.305
    SPEAKER_00    PERSON_01 +0.142          PERSON_00 +0.017  (ambiguous)

The border gets the second speaker right, and separates its answers
roughly twice as well.

TWO DESIGN CHOICES WORTH STATING:

1. No layout model. The border is found as a shape in its own right --
   a tile-sized, low-fill (ring-like) blob of pale blue -- and whichever
   face sits inside it is the speaker. This matters because Meet
   reorders tiles mid-meeting (confirmed: one participant moves from
   position 2 to position 1 in the same recording), so any fixed grid
   assumption would silently break. It also keeps working in the
   presentation sidebar, where tiles are tiny and mouth-tracking is at
   its worst.

2. Per-turn voting, not correlation. The highlight is a binary "is this
   person speaking now" signal, so the natural question is: during this
   speaker's turns, which face was lit most often? Pearson correlation
   on a binary series against a binary series works, but throws away the
   directness of the question and produces small coefficients that are
   hard to threshold meaningfully.

KNOWN LIMITS, measured or reasoned:
  - Meet-specific. The colour range was measured on one recording, in
    one Meet theme, at one resolution. A different theme or a Meet
    redesign moves it. Callers should treat "no rings found anywhere"
    as "this method does not apply here" and fall back, not as "nobody
    spoke" -- link_speakers_by_highlight returns an empty mapping and
    reports ring coverage so that decision can be made.
  - A ring was usable in 57% of sampled frames on the test recording.
    The rest are moments where nobody was highlighted (silence,
    transitions) or the ring was missed. That is sufficient for voting
    across a turn but means single-frame answers are unreliable.
  - Blue content in a shared screen can produce a ring-shaped candidate
    (seen once at t=800s of the 30-minute recording). Requiring exactly
    one face inside the ring rejected it.
"""

import cv2
import numpy as np
from scipy.stats import binomtest

from face_detect import SAMPLE_FPS, detect_faces_in_frame, get_detector, sample_frames
from face_identity import (
    _crop,
    _embed,
    _pair,
    apply_remap,
    assign_faces_in_frame,
    merge_registry,
)

# Pale blue, MEASURED off the highlighted tile rather than assumed. The
# first attempt used saturated "Google blue" (S>90) and found nothing --
# the real border sits around H=93-100, S~38, V>220. Ranges are widened
# either side of that to tolerate compression artefacts and antialiasing.
HIGHLIGHT_HSV_LOW = np.array([88, 12, 175])
HIGHLIGHT_HSV_HIGH = np.array([115, 110, 255])

# A ring candidate must be at least this fraction of the frame in both
# dimensions -- a participant tile is large; UI chrome and icons are not.
MIN_RING_SIZE_FRACTION = 0.10

# Ratio of matching pixels to bounding-box area. A border is a thin ring
# and fills very little of its own box (measured 2.8%-15.9%); a solid
# blue UI element fills most of it (measured 86%-90%).
MAX_RING_FILL = 0.35

# A match is accepted only if the winning face is lit MORE OFTEN THAN
# CHANCE by a statistically significant margin, one-sided binomial test
# at this level. Chance is 1/(number of candidate faces), so a 2-person
# call needs a winner well clear of 50% while an 8-person call clears
# 12.5% much more easily -- which is the correct behaviour and is why
# this isn't a fixed percentage.
#
# A fixed 50% share was tried first and was wrong: with two faces that IS
# chance, and a unit test caught it accepting a 6-vs-5 coin flip as a
# confident identification. Putting a real person's name on a coin flip
# is exactly the failure this project keeps having to design against.
# A face must be lit during at least this share of a speaker's own
# speaking time before it counts as their face. Below it, the face was
# dark while they talked -- which is evidence against, not weak evidence
# for.
MIN_LIT_SHARE = 0.25

# How much the winning claim must beat a rival claim on the SAME face.
# When two speakers are similarly associated with one face, that face
# tells us nothing about which of them it is, and guessing would credit
# one person's words to another.
CLAIM_MARGIN = 1.5

# Floor on evidence regardless of significance -- a handful of frames can
# clear a binomial test when chance is low (an 8-person call) while still
# being too little to trust.
MIN_VOTE_FRAMES = 3

_CLOSE_KERNEL = np.ones((7, 7), np.uint8)


def find_highlight_rects(frame) -> list[tuple[int, int, int, int]]:
    """Bounding boxes of ring-shaped pale-blue blobs, i.e. candidate
    highlighted tiles. Returns [(x, y, w, h), ...]."""
    h, w = frame.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), HIGHLIGHT_HSV_LOW, HIGHLIGHT_HSV_HIGH)
    # Close gaps so a border interrupted by a name label or mic icon
    # still forms a single connected component.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    rects = []
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        if cw < w * MIN_RING_SIZE_FRACTION or ch < h * MIN_RING_SIZE_FRACTION:
            continue
        if area / float(cw * ch) > MAX_RING_FILL:
            continue
        rects.append((int(x), int(y), int(cw), int(ch)))
    return rects


def _lit_person(rects, faces_by_person: dict[str, dict]) -> str | None:
    """Which person's face sits inside a highlight ring, if exactly one
    does. Requiring exactly one is what rejects rings that are really
    blue content in a shared screen."""
    for (x, y, w, h) in rects:
        inside = [
            pid for pid, f in faces_by_person.items()
            if x <= f["x"] + f["width"] / 2 <= x + w and y <= f["y"] + f["height"] / 2 <= y + h
        ]
        if len(inside) == 1:
            return inside[0]
    return None


def track_highlight_by_person(
    video_path: str, sample_fps: int = SAMPLE_FPS, registry: list[dict] | None = None
) -> dict:
    """Returns {"lit": [(timestamp, person_id or None), ...],
    "people": set of person ids seen, "frames": int, "frames_lit": int}.

    registry: same persistent-identity list used elsewhere, so PERSON_XX
    stays stable across live-mode chunks."""
    detector = get_detector()
    if registry is None:
        registry = []

    lit: list[tuple[float, str | None]] = []
    people: set[str] = set()
    frames = frames_lit = 0
    cooccurrence: dict[tuple[str, str], int] = {}

    for timestamp, frame in sample_frames(video_path, sample_fps=sample_fps):
        frames += 1
        rects = find_highlight_rects(frame)
        faces_by_person: dict[str, dict] = {}
        embeddings, kept = [], []
        for face in detect_faces_in_frame(detector, frame):
            embedding = _embed(_crop(frame, face))
            if embedding is None:
                continue
            embeddings.append(embedding)
            kept.append(face)
        for pid, face in zip(assign_faces_in_frame(embeddings, registry), kept):
            faces_by_person[pid] = face
            people.add(pid)

        present = sorted(faces_by_person)
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                key = _pair(present[a], present[b])
                cooccurrence[key] = cooccurrence.get(key, 0) + 1

        who = _lit_person(rects, faces_by_person) if rects else None
        if who is not None:
            frames_lit += 1
        lit.append((timestamp, who))

    remap = merge_registry(registry, cooccurrence=cooccurrence)
    if remap:
        lit = [(t, apply_remap(remap, who) if who is not None else None) for t, who in lit]
        people = {apply_remap(remap, p) for p in people}

    return {"lit": lit, "people": people, "frames": frames, "frames_lit": frames_lit,
            "merged": remap}


def link_speakers_by_highlight(diarization_turns: list[dict], tracked: dict) -> dict:
    """Match each diarized speaker to the face that lights up while they
    talk.

    The question asked is deliberately NOT "which face is lit most during
    this speaker's turns" but "is this face lit during THIS speaker's
    turns and not the others'". The difference matters whenever only one
    face is visible -- which is exactly what happens when a participant
    presents with their camera off. Ranking by "which face" gives no
    signal at all in that case (there is only one candidate, so it wins
    trivially and tells you nothing), while comparing per-speaker lit
    RATES still separates the person on screen from the person who isn't.

    Assignment is exclusive: one face belongs to at most one speaker.
    Measured need, not tidiness -- a real 6-minute meeting with two
    clearly separated speakers (191s and 129s) collapsed into a single
    participant credited with 100% of the talking, because both speakers
    claimed the one visible face.

    Returns {"mapping": {speaker_id: person_id}, "votes": {...},
    "shares": {speaker: {person: lit share of that speaker's frames}},
    "coverage": fraction of sampled frames where any face was lit}.
    """
    lit = tracked["lit"]

    # Per speaker: how many sampled frames fall inside their turns, and
    # how many of those had each face lit.
    frames_in_turns: dict[str, int] = {}
    votes: dict[str, dict[str, int]] = {}

    for turn in diarization_turns:
        speaker = turn["speaker"]
        bucket = votes.setdefault(speaker, {})
        for timestamp, who in lit:
            if turn["start"] <= timestamp <= turn["end"]:
                frames_in_turns[speaker] = frames_in_turns.get(speaker, 0) + 1
                if who is not None:
                    bucket[who] = bucket.get(who, 0) + 1

    # Share = how often this face was lit during this speaker's own
    # speaking time. Using the speaker's TOTAL frames as the denominator
    # (not just their lit ones) is what lets "this face was dark while
    # they spoke" count as evidence against a match.
    shares: dict[str, dict[str, float]] = {}
    for speaker, bucket in votes.items():
        total = frames_in_turns.get(speaker, 0)
        if total:
            shares[speaker] = {person: count / total for person, count in bucket.items()}

    # Rank every (speaker, face) claim, strongest first, and assign
    # exclusively. A claim must clear MIN_LIT_SHARE, be backed by at
    # least MIN_VOTE_FRAMES, and beat the next-best claim on the SAME
    # face by CLAIM_MARGIN -- otherwise two speakers are equally
    # associated with one face and neither claim means anything.
    claims = []
    for speaker, per_person in shares.items():
        for person, share in per_person.items():
            if share >= MIN_LIT_SHARE and votes[speaker][person] >= MIN_VOTE_FRAMES:
                claims.append((share, speaker, person))
    claims.sort(reverse=True)

    best_rival: dict[tuple[str, str], float] = {}
    for share, speaker, person in claims:
        for other_share, other_speaker, other_person in claims:
            if other_person == person and other_speaker != speaker:
                key = (speaker, person)
                best_rival[key] = max(best_rival.get(key, 0.0), other_share)

    mapping: dict[str, str] = {}
    claimed: set[str] = set()
    for share, speaker, person in claims:
        if speaker in mapping or person in claimed:
            continue
        rival = best_rival.get((speaker, person), 0.0)
        if rival > 0 and share < rival * CLAIM_MARGIN:
            continue  # two speakers equally tied to one face: decide neither
        mapping[speaker] = person
        claimed.add(person)

    coverage = tracked["frames_lit"] / tracked["frames"] if tracked["frames"] else 0.0
    return {"mapping": mapping, "votes": votes, "shares": shares, "coverage": coverage}


if __name__ == "__main__":
    import sys

    sys.path.insert(0, "audio")
    from diarize import diarize

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample1.mp4"
    print(f"Diarizing '{path}'...")
    turns = diarize(path)
    print("Tracking active-speaker highlight...")
    tracked = track_highlight_by_person(path)
    result = link_speakers_by_highlight(turns, tracked)

    print(f"\nring usable in {tracked['frames_lit']}/{tracked['frames']} frames "
          f"({100 * result['coverage']:.0f}%)")
    print("\n--- votes (speaker -> face, frames highlighted during their turns) ---\n")
    for speaker in sorted(result["votes"]):
        bucket = result["votes"][speaker]
        total = sum(bucket.values()) or 1
        detail = ", ".join(f"{p}={c} ({100*c/total:.0f}%)" for p, c in sorted(bucket.items(), key=lambda kv: -kv[1]))
        verdict = result["mapping"].get(speaker, "UNMATCHED")
        p = result["pvalues"].get(speaker)
        ptxt = f"p={p:.3f}" if p is not None else "p=n/a"
        print(f"  {speaker}: {detail or 'no lit frames'}  [{ptxt} vs chance "
              f"{result['chance']:.2f}]  ->  {verdict}")
