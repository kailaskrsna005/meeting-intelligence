"""Week 2: face detection.

Samples the video at ~1 frame/sec (not every frame -- 30x less work for a
30fps video) and runs MediaPipe's face detector on each sampled frame.

Runs detection twice per frame: once on the full frame (catches normal
sized faces), and once more on a grid of overlapping zoomed-in crops
(catches small faces -- e.g. someone in a small video-call tile while
another person is screen-sharing or has a bigger tile). Results from both
passes get merged and de-duplicated. See PROGRESS.md ("multi-scale
detection") for why this was needed.

Output per frame: how many faces, and their bounding boxes. No identity
or tracking yet -- that's face_identity.py, next.
"""

import os

import cv2
from vision_runtime import load_mediapipe
mp = load_mediapipe()
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "blaze_face_short_range.tflite")
SAMPLE_FPS = 1

# Multi-scale tiling occasionally catches non-face regions (a hand, a hair
# patch) at moderate confidence. Real faces observed so far: 0.77-0.98.
# False positives observed so far: 0.51-0.84. Not a perfectly clean split,
# but this cutoff removes the clear majority of false positives without
# touching any real detection we've actually seen.
MIN_CONFIDENCE = 0.7

# Multi-scale detection: a fixed grid of overlapping crops, each upscaled
# before detection, so small faces get more effective resolution.
TILE_GRID = (3, 3)  # (rows, cols)
TILE_OVERLAP = 0.3  # fraction of extra size so adjacent tiles overlap
TILE_UPSCALE = 3.0
DEDUPE_IOU_THRESHOLD = 0.3


def sample_frames(video_path: str, sample_fps: int = SAMPLE_FPS):
    """Yields (timestamp_seconds, frame) at roughly `sample_fps` frames per second."""
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(int(round(video_fps / sample_fps)), 1)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / video_fps
            yield timestamp, frame
        frame_idx += 1
    cap.release()


def _tile_regions(frame_w: int, frame_h: int, grid=TILE_GRID, overlap: float = TILE_OVERLAP):
    """A grid of overlapping (x1, y1, x2, y2) regions covering the whole frame."""
    rows, cols = grid
    step_x, step_y = frame_w / cols, frame_h / rows
    tile_w, tile_h = step_x * (1 + overlap), step_y * (1 + overlap)

    regions = []
    for r in range(rows):
        for c in range(cols):
            cx, cy = c * step_x + step_x / 2, r * step_y + step_y / 2
            x1 = max(int(cx - tile_w / 2), 0)
            y1 = max(int(cy - tile_h / 2), 0)
            x2 = min(int(cx + tile_w / 2), frame_w)
            y2 = min(int(cy + tile_h / 2), frame_h)
            regions.append((x1, y1, x2, y2))
    return regions


def _run_detector(detector: FaceDetector, image_bgr) -> list[dict]:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    return [
        {
            "x": d.bounding_box.origin_x,
            "y": d.bounding_box.origin_y,
            "width": d.bounding_box.width,
            "height": d.bounding_box.height,
            "confidence": d.categories[0].score,
        }
        for d in result.detections
    ]


def _detect_in_tile(detector: FaceDetector, frame, region, upscale: float = TILE_UPSCALE) -> list[dict]:
    x1, y1, x2, y2 = region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return []

    h, w = crop.shape[:2]
    resized = cv2.resize(crop, (int(w * upscale), int(h * upscale)))
    faces = _run_detector(detector, resized)

    # map coordinates back from (upscaled crop) to (original frame)
    for f in faces:
        f["x"] = int(f["x"] / upscale) + x1
        f["y"] = int(f["y"] / upscale) + y1
        f["width"] = int(f["width"] / upscale)
        f["height"] = int(f["height"] / upscale)
    return faces


def _iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["width"], a["y"] + a["height"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)

    area_a = a["width"] * a["height"]
    area_b = b["width"] * b["height"]
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _deduplicate(faces: list[dict], iou_threshold: float = DEDUPE_IOU_THRESHOLD) -> list[dict]:
    """Same face often gets caught by more than one pass (full-frame + a
    tile, or two overlapping tiles). Keep the highest-confidence box among
    any group of boxes that overlap heavily."""
    kept = []
    for face in sorted(faces, key=lambda f: -f["confidence"]):
        if all(_iou(face, k) < iou_threshold for k in kept):
            kept.append(face)
    return kept


def detect_faces_in_frame(detector: FaceDetector, frame) -> list[dict]:
    faces = _run_detector(detector, frame)  # full-frame pass, catches normal-sized faces

    frame_h, frame_w = frame.shape[:2]
    for region in _tile_regions(frame_w, frame_h):  # zoomed-in passes, catch small faces
        faces.extend(_detect_in_tile(detector, frame, region))

    deduped = _deduplicate(faces)
    return [f for f in deduped if f["confidence"] >= MIN_CONFIDENCE]


_detector_cache: "FaceDetector | None" = None


def get_detector() -> FaceDetector:
    """Cached across calls -- face_identity.py and speaker_face_linking.py
    use this identical detector configuration too, so they share the one
    cached instance instead of each creating (and in live mode,
    re-creating every ~45s chunk) their own. See transcribe.py/diarize.py
    for the same reasoning."""
    global _detector_cache
    if _detector_cache is None:
        options = FaceDetectorOptions(base_options=BaseOptions(model_asset_path=MODEL_PATH))
        _detector_cache = FaceDetector.create_from_options(options)
    return _detector_cache


def detect_faces(video_path: str) -> list[dict]:
    detector = get_detector()
    results = []
    for timestamp, frame in sample_frames(video_path):
        faces = detect_faces_in_frame(detector, frame)
        results.append({"timestamp": timestamp, "faces": faces})
    return results


def print_results(results: list[dict]) -> None:
    for r in results:
        print(f"[{r['timestamp']:6.1f}s] {len(r['faces'])} face(s)", end="")
        if r["faces"]:
            boxes = ", ".join(f"({f['width']}x{f['height']} @{f['confidence']:.2f})" for f in r["faces"])
            print(f" -- {boxes}")
        else:
            print()


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Sampling '{path}' at {SAMPLE_FPS} frame/sec (multi-scale detection)...")
    results = detect_faces(path)
    print("\n--- Face detections per sampled frame ---\n")
    print_results(results)
