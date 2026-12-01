"""Week 4: engagement / head-pose -- the novel signal (audio-only tools can't do this).

MediaPipe's Face Landmarker gives 468 facial landmarks AND, when asked,
a 4x4 head transformation matrix per face -- it's already solved the
"where is this head pointed in 3D" problem internally (this is the same
math used for AR filters), so we don't need to hand-roll the classic
solvePnP-against-3D-landmarks approach ourselves.

From that transform, we pull yaw (left/right turn) and pitch (up/down
tilt). Small yaw/pitch = facing the camera. Large yaw/pitch = looking
away.

Sustained smoothing: a single stray frame past the threshold (a quick
glance, a natural fidget) shouldn't count as "disengaged" the same way a
real, sustained look-away does -- that was always the intent ("small,
SUSTAINED yaw/pitch"), just not actually implemented until now. Faces
are tracked across consecutive samples by position continuity (nobody
teleports between 1-second samples), and a run of disengaged frames only
gets confirmed if it lasts at least MIN_CONSECUTIVE_AWAY samples in a
row -- shorter blips get smoothed back to engaged.
"""

import os

import cv2
from vision_runtime import load_mediapipe
mp = load_mediapipe()
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from scipy.spatial.transform import Rotation

from face_detect import SAMPLE_FPS, sample_frames

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")
MAX_FACES = 10

# "Facing the camera" tolerance, in degrees. Tune after seeing real data.
YAW_THRESHOLD = 25
PITCH_THRESHOLD = 20

# Temporal smoothing, both tuned for 1 sample/sec (SAMPLE_FPS default):
MAX_TRACK_DISTANCE = 0.15  # max normalized position jump to still count as the same face
MIN_CONSECUTIVE_AWAY = 2  # samples in a row required to confirm real disengagement


def _yaw_pitch_from_matrix(matrix: np.ndarray) -> tuple[float, float]:
    rotation = matrix[:3, :3]
    pitch, yaw, _roll = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
    return yaw, pitch


def _track_by_position(frames: list[list[dict]], max_distance: float = MAX_TRACK_DISTANCE) -> list[list[dict]]:
    """Groups per-frame observations into per-person tracks using simple
    nearest-position matching between consecutive frames. Lightweight,
    position-only substitute for full face-identity matching -- good
    enough just to tell "same face as last second" apart from "a
    different face," which is all smoothing needs.
    """
    tracks: list[list[dict]] = []
    active: list[tuple[tuple[float, float], list[dict]]] = []  # (last_position, track)

    for frame_obs in frames:
        used = set()
        next_active = []
        for obs in frame_obs:
            best_i, best_dist = None, max_distance
            for i, (last_pos, track) in enumerate(active):
                if i in used:
                    continue
                dist = ((obs["position"][0] - last_pos[0]) ** 2 + (obs["position"][1] - last_pos[1]) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist, best_i = dist, i

            if best_i is not None:
                track = active[best_i][1]
                track.append(obs)
                used.add(best_i)
            else:
                track = [obs]
                tracks.append(track)
            next_active.append((obs["position"], track))
        active = next_active

    return tracks


def _smooth_track(track: list[dict], min_consecutive: int = MIN_CONSECUTIVE_AWAY) -> None:
    """Mutates track in place: a run of `engaged=False` shorter than
    `min_consecutive` gets flipped back to True -- too brief to count as
    real disengagement, most likely noise (a quick glance, a fidget)."""
    n = len(track)
    i = 0
    while i < n:
        if track[i]["engaged"] is False:
            j = i
            while j < n and track[j]["engaged"] is False:
                j += 1
            if j - i < min_consecutive:
                for k in range(i, j):
                    track[k]["engaged"] = True
            i = j
        else:
            i += 1


_landmarker_cache: "FaceLandmarker | None" = None


def _get_landmarker() -> FaceLandmarker:
    """Cached across calls -- live mode calls analyze_engagement() once
    per chunk (every ~45s); recreating this every time would make live
    mode fall further behind with every chunk. See transcribe.py/
    diarize.py for the same reasoning. Not the same cached instance as
    face_detect.py's/speaker_face_linking.py's -- different options
    (output_facial_transformation_matrixes vs output_face_blendshapes),
    so each needs its own."""
    global _landmarker_cache
    if _landmarker_cache is None:
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            num_faces=MAX_FACES,
            output_facial_transformation_matrixes=True,
        )
        _landmarker_cache = FaceLandmarker.create_from_options(options)
    return _landmarker_cache


def analyze_engagement(video_path: str, sample_fps: int = SAMPLE_FPS) -> list[dict]:
    landmarker = _get_landmarker()
    frames: list[list[dict]] = []

    for timestamp, frame in sample_frames(video_path, sample_fps=sample_fps):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        frame_obs = []
        for face_landmarks, matrix in zip(result.face_landmarks, result.facial_transformation_matrixes):
            yaw, pitch = _yaw_pitch_from_matrix(matrix)
            raw_engaged = abs(yaw) < YAW_THRESHOLD and abs(pitch) < PITCH_THRESHOLD
            # rough on-screen position (nose tip, landmark 1) -- used
            # for position-based tracking above
            nose = face_landmarks[1]
            frame_obs.append(
                {
                    "timestamp": timestamp,
                    "yaw": yaw,
                    "pitch": pitch,
                    "engaged": raw_engaged,
                    "position": (nose.x, nose.y),  # normalized 0-1
                }
            )
        frames.append(frame_obs)

    tracks = _track_by_position(frames)
    for track in tracks:
        _smooth_track(track)

    observations = [obs for track in tracks for obs in track]
    observations.sort(key=lambda o: o["timestamp"])
    return observations


def summarize(observations: list[dict]) -> None:
    if not observations:
        print("No faces found.")
        return
    engaged_count = sum(1 for o in observations if o["engaged"])
    print(f"{len(observations)} face-observations total, {engaged_count} engaged "
          f"({100 * engaged_count / len(observations):.0f}%)")


def print_observations(observations: list[dict]) -> None:
    for o in observations:
        state = "ENGAGED" if o["engaged"] else "looking away"
        yaw_str = f"{o['yaw']:6.1f}"
        pitch_str = f"{o['pitch']:6.1f}"
        print(f"[{o['timestamp']:6.1f}s] yaw={yaw_str} pitch={pitch_str}  {state}")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Analyzing engagement in '{path}'...")
    observations = analyze_engagement(path)
    print("\n--- Per-frame engagement (smoothed) ---\n")
    print_observations(observations)
    print()
    summarize(observations)
