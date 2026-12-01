"""Detects when someone is screen-sharing, so engagement isn't reported
for periods where it can't be measured.

Why this matters more than it sounds: when a share starts, the video
tiles shrink to a sidebar strip. Faces get small, head-pose gets noisy,
and detection drops. The engagement number for that stretch doesn't
become *missing* -- it becomes *wrong*, and wrong in a consistent
direction, because people looking at shared content are looking at a
different part of their screen than the camera. A 10-minute
presentation inside a 30-minute meeting would drag the whole meeting's
engagement figure down and read as a room full of distracted people.

How it works: no attempt to recognise "a slide deck" or "an IDE" --
that's the hard, brittle version of the problem. The layout change is
what's actually being detected. In a grid, faces spread across the full
width of the frame and each tile is reasonably large. During a share,
the tiles are confined to a narrow strip and shrink. Two geometric
features capture that, and neither depends on what's being shared.

Measured on a real 30-minute Google Meet recording (sample1.mp4, 368
samples at one per 5s, containing a single ~10-minute screen-share),
against ground truth read off a contact sheet and corrected by
inspecting frames at the disputed boundaries:

    rule                            raw acc   smoothed acc
    spread<0.5                        0.972      0.978
    area<0.055                        0.944      0.975
    spread<0.5 AND biggest<0.025      0.989      0.994
    spread<0.5 AND area<0.055         0.992      1.000

The chosen rule recovered the window as 565-1155s against a true
565-1150s -- one sample out.

HONEST LIMITS, because that 1.000 is a single recording and reads
better than it deserves:
  - One presentation event, one meeting, one platform (Google Meet),
    one screen resolution. The thresholds are Meet's grid geometry as
    much as anything general.
  - The rule was chosen on this data and the ground truth was corrected
    on this data. Not a held-out result. n=1 for the thing being
    detected.
  - Both features need at least one detected face. With every camera
    off there is nothing to measure and this reports "not presenting",
    which is the safe default (it means engagement isn't suppressed;
    coverage reporting already handles the cameras-off case).
  - A genuine full-screen single-speaker view would look like a share
    by these features. Not seen in our footage; would need a different
    signal to separate.
Treat it as validated on Meet, unvalidated elsewhere, until the
friends-session footage says otherwise.
"""

import cv2

from face_detect import detect_faces_in_frame, get_detector

# Fraction of frame width spanned by the leftmost-to-rightmost detected
# face. A grid spreads faces across the frame (measured median 0.836);
# a share confines them to a strip (measured median 0.253).
MAX_SPREAD_WHEN_PRESENTING = 0.50

# Total detected face area as a fraction of the frame. Grid median 0.106,
# presenting median 0.039; the quartiles don't overlap.
MAX_FACE_AREA_WHEN_PRESENTING = 0.055

# One sample every 5s. Layout changes are events lasting minutes, so this
# is about detecting a state, not reacting quickly, and sampling this
# sparsely keeps the whole pass cheap next to the rest of the pipeline.
SAMPLE_INTERVAL_SECONDS = 5.0

# Median-filter width, in samples, applied to the per-frame decision. A
# single sample disagreeing with its neighbours is noise (someone leans
# forward, a tile reflows), not a layout switch. This is what took the
# chosen rule from 0.992 to 1.000 -- it fixed two isolated blips in the
# middle of a correctly-detected presentation.
SMOOTH_WINDOW = 5

# Presentations shorter than this are dropped. Below about half a minute
# it's far more likely to be a detection wobble than a real share, and
# suppressing engagement for a few seconds gains nothing.
MIN_WINDOW_SECONDS = 30.0

# How many seconds at the START of the meeting to sample for THIS
# meeting's own non-presenting grid area/spread, instead of trusting
# MAX_FACE_AREA_WHEN_PRESENTING / MAX_SPREAD_WHEN_PRESENTING outright --
# those were measured on one 4-person grid, and a call with 2 or 9
# participants has a different grid area/spread even when nobody is
# sharing (PROGRESS.md, "next session": "presentation threshold does
# not scale with participant count -- tuned on a 4-person grid; fewer
# tiles means bigger tiles"). Assumes the meeting does not open already
# mid-share; MIN_CALIBRATION_SAMPLES existing to fall back to the fixed
# thresholds is the guard for when that assumption (or an all-cameras-
# off opening) doesn't hold.
CALIBRATION_WINDOW_SECONDS = 45.0
MIN_CALIBRATION_SAMPLES = 3

# The fixed area threshold sits at roughly this fraction of the
# 4-person grid median it was measured against (0.055/0.106 from this
# file's docstring) -- reused here as the margin below THIS meeting's
# own calibrated baseline, rather than a fresh guess.
#
# SPREAD gets no such calibration, deliberately, after measuring why
# it's needed for area but not for spread. AREA mechanically shrinks
# with fewer visible faces even in a normal, non-presenting grid (fewer/
# smaller tiles have less total face pixel area) -- confirmed on a real
# 2026-09-22 recording where the fixed 0.055 misclassified an entire
# 2-visible-face meeting as "presenting" throughout, despite no share.
# SPREAD does not shrink the same way: two tiles can still sit far
# apart horizontally in a normal grid, so the original fixed cap
# (already loose enough to be safe with FEWER faces, since it was tuned
# on four) stays valid. Calibrating it anyway was tried and measured
# broken on a DIFFERENT real recording: a genuine ~280s screen-share
# never dropped spread below a calibrated 0.085 even though area
# correctly dropped by half, because spread's own dynamic range with
# only 2 visible faces is much smaller than with four -- the AND
# condition below then never fired for the whole meeting.
AREA_FRACTION_OF_BASELINE = 0.52


def _calibrate_baseline(video_path: str, detector, fps: float, total: int) -> dict | None:
    """Measure this meeting's own opening-seconds grid area/spread, so
    the presenting threshold reflects its actual participant count and
    layout. Returns None (callers fall back to the fixed, 4-person-
    measured thresholds) when too few frames have a detectable face --
    e.g. everyone's camera is off at the very start."""
    cap = cv2.VideoCapture(video_path)
    areas, spreads = [], []
    t = 0.0
    while t < CALIBRATION_WINDOW_SECONDS and t * fps < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if ok:
            feat = _frame_features(frame, detector)
            if feat["n_faces"] > 0:
                areas.append(feat["area"])
                spreads.append(feat["spread"])
        t += SAMPLE_INTERVAL_SECONDS
    cap.release()

    if len(areas) < MIN_CALIBRATION_SAMPLES:
        return None
    areas.sort()
    spreads.sort()
    return {"area_median": areas[len(areas) // 2], "spread_median": spreads[len(spreads) // 2]}


def _frame_features(frame, detector) -> dict:
    """Geometry of the detected faces in one frame. Face detection only --
    no identity, no landmarks. That's what keeps this pass cheap enough
    to run alongside everything else."""
    h, w = frame.shape[:2]
    faces = detect_faces_in_frame(detector, frame)
    if not faces:
        return {"n_faces": 0, "spread": 0.0, "area": 0.0}

    left = min(f["x"] for f in faces)
    right = max(f["x"] + f["width"] for f in faces)
    area = sum(f["width"] * f["height"] for f in faces) / float(w * h)
    return {"n_faces": len(faces), "spread": (right - left) / float(w), "area": area}


def _looks_like_presentation(
    feat: dict, max_spread: float = MAX_SPREAD_WHEN_PRESENTING, max_area: float = MAX_FACE_AREA_WHEN_PRESENTING
) -> bool:
    if feat["n_faces"] == 0:
        # Nothing to measure. Reporting "not presenting" is the safe
        # direction: it leaves engagement un-suppressed, and the
        # cameras-off case is already covered by video_coverage_pct.
        return False
    return feat["spread"] < max_spread and feat["area"] < max_area


def _smooth(flags: list[bool], window: int = SMOOTH_WINDOW) -> list[bool]:
    out = []
    half = window // 2
    for i in range(len(flags)):
        w = flags[max(0, i - half): i + half + 1]
        out.append(sum(w) * 2 > len(w))
    return out


def _flags_to_windows(times: list[float], flags: list[bool], step: float) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    start = None
    for t, f in zip(times, flags):
        if f and start is None:
            start = t
        elif not f and start is not None:
            windows.append((start, t))
            start = None
    if start is not None:
        windows.append((start, times[-1] + step))
    return [(a, b) for a, b in windows if b - a >= MIN_WINDOW_SECONDS]


def detect_presentation_windows(
    video_path: str, sample_interval_seconds: float = SAMPLE_INTERVAL_SECONDS
) -> list[tuple[float, float]]:
    """Returns [(start_seconds, end_seconds), ...] for periods where
    someone appears to be screen-sharing. Empty list means no share
    detected, which is also what an unreadable video yields."""
    detector = get_detector()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not fps or not total:
        cap.release()
        return []
    cap.release()

    baseline = _calibrate_baseline(video_path, detector, fps, total)
    max_spread = MAX_SPREAD_WHEN_PRESENTING  # not calibrated -- see AREA_FRACTION_OF_BASELINE's comment
    if baseline is None:
        max_area = MAX_FACE_AREA_WHEN_PRESENTING
    else:
        max_area = baseline["area_median"] * AREA_FRACTION_OF_BASELINE
        print(f"  [presentation: area threshold calibrated to this meeting -- "
              f"area<{max_area:.4f} (baseline {baseline['area_median']:.4f}), "
              f"spread<{max_spread:.3f} (fixed)]")

    cap = cv2.VideoCapture(video_path)
    times: list[float] = []
    flags: list[bool] = []
    t = 0.0
    while t * fps < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            break
        times.append(t)
        flags.append(_looks_like_presentation(_frame_features(frame, detector), max_spread, max_area))
        t += sample_interval_seconds
    cap.release()

    if not times:
        return []
    return _flags_to_windows(times, _smooth(flags), sample_interval_seconds)


def in_any_window(timestamp: float, windows: list[tuple[float, float]]) -> bool:
    return any(a <= timestamp <= b for a, b in windows)


def total_seconds(windows: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in windows)


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample1.mp4"
    print(f"Detecting screen-share periods in '{path}'...")
    windows = detect_presentation_windows(path)
    if not windows:
        print("No screen-sharing detected.")
    else:
        for a, b in windows:
            print(f"  presenting {a:7.0f}s -> {b:7.0f}s  ({(b - a) / 60:.1f} min)")
        print(f"total: {total_seconds(windows) / 60:.1f} min")
