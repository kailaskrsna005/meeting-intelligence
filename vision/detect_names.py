"""Reads on-screen participant name labels via OCR (Tesseract) -- works
for screen-recorded video calls (Zoom/Meet overlay each participant's
real name under their tile, which is exactly what every real test
recording so far has actually been). Does NOT work for a genuine
single-camera room recording -- there's no on-screen text to read there
at all, nothing this script can do about that.

Confirmed by inspecting actual cropped frames directly (see PROGRESS.md):
the name label sits in a narrow band around 80-88% down the frame (not
right below the face -- a face can be centered well above its tile's
bottom edge), and it's anchored to the LEFT edge of that person's
tile-column, not centered under their face. This module assumes a
side-by-side/grid layout of N equal-width columns (N = number of faces
detected in frame) -- true for what we've actually tested, not
guaranteed for every possible call layout.

A name overlay is static for the whole call, so checking a handful of
frames is enough -- no need to scan the whole video.

This is a semi-automated helper, not a silent auto-fill: review the
candidates before trusting them and building names.json from them.
"""

import os

import cv2
import pytesseract
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions

from face_detect import MODEL_PATH, detect_faces_in_frame, sample_frames
from face_identity import _crop, _embed, _match_or_register

MAX_FRAMES_TO_CHECK = 8  # name overlays are static -- a handful of frames is enough

# Vertical band, measured directly from an actual saved frame -- label
# sits ~84-86% down, toolbar starts ~88% down. Padded a bit either side.
LABEL_Y_START_RATIO = 0.79
LABEL_Y_END_RATIO = 0.885

# Horizontal: search the left ~60% of the face's own tile-column, since
# the label anchors to the tile's left edge, not the face's position.
TILE_LEFT_PORTION_RATIO = 0.6


def _name_region(frame, face: dict, num_columns: int):
    frame_h, frame_w = frame.shape[:2]
    face_center_x = face["x"] + face["width"] / 2

    tile_w = frame_w / num_columns
    col = int(face_center_x // tile_w)
    tile_x1 = col * tile_w
    tile_x2 = tile_x1 + tile_w * TILE_LEFT_PORTION_RATIO

    y1 = int(frame_h * LABEL_Y_START_RATIO)
    y2 = int(frame_h * LABEL_Y_END_RATIO)

    return frame[y1:y2, int(tile_x1):int(tile_x2)]


def _preprocess_for_ocr(region):
    """Upscale before OCR -- these labels are small, and Tesseract reads
    them noticeably better at 2-3x size. Deliberately NOT using global
    histogram equalization: tried it, made things worse -- these crops
    have a lot of busy background clutter (furniture, patterned walls)
    that equalizing across the *whole* image washes out the light
    text-on-dark-strip contrast rather than helping it."""
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)


def _looks_like_a_name(text: str) -> bool:
    text = text.strip()
    if not (2 <= len(text) <= 30):
        return False
    letters = sum(c.isalpha() for c in text)
    if letters == 0:
        return False
    return letters / len(text) > 0.6  # reject mostly-symbols/numbers UI noise


def detect_name_candidates(video_path: str, debug_dir: str | None = None) -> dict[str, dict[str, int]]:
    """Returns {person_id: {candidate_text: how_many_frames_it_showed_up_in}}.

    If debug_dir is given, saves every cropped name-region image there
    (e.g. debug/PERSON_00_t3.0.png) -- open these directly if OCR still
    comes back empty/garbage, to see exactly what's being read instead
    of guessing at the crop region blindly again.
    """
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    options = FaceDetectorOptions(base_options=BaseOptions(model_asset_path=MODEL_PATH))
    registry: list[dict] = []
    candidates: dict[str, dict[str, int]] = {}

    checked = 0
    with FaceDetector.create_from_options(options) as detector:
        for timestamp, frame in sample_frames(video_path, sample_fps=1):
            if checked >= MAX_FRAMES_TO_CHECK:
                break
            checked += 1

            faces = detect_faces_in_frame(detector, frame)
            num_columns = max(len(faces), 1)
            for face in faces:
                crop = _crop(frame, face)
                embedding = _embed(crop)
                person_id = _match_or_register(embedding, registry) if embedding is not None else "?"

                region = _name_region(frame, face, num_columns)
                if region.size == 0:
                    continue

                processed = _preprocess_for_ocr(region)

                if debug_dir:
                    cv2.imwrite(os.path.join(debug_dir, f"{person_id}_t{timestamp:.1f}.png"), processed)

                text = pytesseract.image_to_string(processed).strip()
                for line in text.splitlines():
                    if _looks_like_a_name(line):
                        bucket = candidates.setdefault(person_id, {})
                        bucket[line] = bucket.get(line, 0) + 1

    return candidates


def print_candidates(candidates: dict[str, dict[str, int]]) -> None:
    print("\n--- Name candidates found via OCR (review before trusting!) ---\n")
    if not candidates:
        print("Nothing found -- likely not a screen-recorded call with visible name labels.")
        return
    for person_id, texts in candidates.items():
        ranked = sorted(texts.items(), key=lambda kv: -kv[1])
        print(f"{person_id}:")
        for text, count in ranked:
            print(f'    "{text}"  (seen in {count} frame(s))')


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Scanning up to {MAX_FRAMES_TO_CHECK} frames of '{path}' for name labels...")
    candidates = detect_name_candidates(path, debug_dir="debug_name_regions")
    print_candidates(candidates)
    print("\nSaved every cropped region to debug_name_regions/ -- open a few of those "
          "images directly if the results above still look wrong.")
