"""Debug tool: play the video back with live face boxes, each detected
person's currently-spoken transcript text, and their facing
direction/engagement -- and log all of it to a file, not just the video
overlay, so odd frames (false-positive boxes, mislinked speakers, etc.)
can be diagnosed after the fact by reading the log instead of re-watching.

Plays back at the pipeline's actual sample rate (1 frame/sec), not every
raw frame.
"""

import logging
import sys
import textwrap
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

from face_detect import MODEL_PATH as DETECTOR_MODEL_PATH
from face_detect import SAMPLE_FPS, detect_faces_in_frame, sample_frames
from face_identity import _crop, _embed, _match_or_register
from engagement import MODEL_PATH as LANDMARKER_MODEL_PATH
from engagement import PITCH_THRESHOLD, YAW_THRESHOLD, _yaw_pitch_from_matrix
from speaker_face_linking import link_speakers_to_faces

_project_root = Path(__file__).parent.parent
sys.path.insert(0, str(_project_root / "audio"))
sys.path.insert(0, str(_project_root / "aggregator"))

TARGET_DISPLAY_WIDTH = 960
FRAME_DISPLAY_MS = 900
WINDOW_NAME = "Face detection + transcript (press q to quit)"

LOG_DIR = _project_root / "logs"
LOG_DIR.mkdir(exist_ok=True)


def _setup_logger(video_path: str) -> logging.Logger:
    log_file = LOG_DIR / f"{Path(video_path).stem}_diagnostic.log"
    logger = logging.getLogger("visualize")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # avoid duplicate handlers if run twice in one process

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    print(f"Logging to {log_file}")
    return logger


def _active_text(segments: list[dict], speaker: str | None, timestamp: float) -> str:
    if speaker is None:
        return ""
    for seg in segments:
        if seg["speaker"] == speaker and seg["start"] <= timestamp <= seg["end"]:
            return seg["text"]
    return ""


def _facing_direction(landmarker: FaceLandmarker, face_crop) -> tuple[float, float, bool] | None:
    if face_crop.size == 0:
        return None
    rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.facial_transformation_matrixes:
        return None
    yaw, pitch = _yaw_pitch_from_matrix(result.facial_transformation_matrixes[0])
    engaged = abs(yaw) < YAW_THRESHOLD and abs(pitch) < PITCH_THRESHOLD
    return yaw, pitch, engaged


def _draw_wrapped_text(frame, text: str, x: int, y: int, color, max_chars: int = 34) -> None:
    for i, line in enumerate(textwrap.wrap(text, max_chars) or [""]):
        cv2.putText(
            frame, line, (x, y + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )


def visualize(video_path: str) -> None:
    from diarize import diarize
    from transcribe import transcribe
    from align_transcript import assign_speakers_to_segments

    logger = _setup_logger(video_path)

    logger.info("Transcribing...")
    transcript_result = transcribe(video_path)
    logger.info("Diarizing...")
    diarization_turns = diarize(video_path)
    segments = assign_speakers_to_segments(transcript_result, diarization_turns)

    logger.info("Linking speakers to faces (mouth-movement correlation)...")
    link_result = link_speakers_to_faces(video_path, diarization_turns)
    speaker_to_person = link_result["mapping"]
    person_to_speaker = {p: s for s, p in speaker_to_person.items()}
    logger.info(f"Speaker -> face mapping: {speaker_to_person}")

    detector_options = FaceDetectorOptions(base_options=BaseOptions(model_asset_path=DETECTOR_MODEL_PATH))
    landmarker_options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARKER_MODEL_PATH),
        output_facial_transformation_matrixes=True,
    )
    registry: list[dict] = []

    logger.info("Starting playback -- each frame takes real processing time, this is normal.")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, TARGET_DISPLAY_WIDTH, 600)

    with FaceDetector.create_from_options(detector_options) as detector, \
         FaceLandmarker.create_from_options(landmarker_options) as landmarker:

        for frame_num, (timestamp, frame) in enumerate(sample_frames(video_path, sample_fps=SAMPLE_FPS)):
            faces = detect_faces_in_frame(detector, frame)
            logger.info(f"[t={timestamp:6.1f}s] {len(faces)} face(s) found")

            for f in faces:
                x, y, w, h = f["x"], f["y"], f["width"], f["height"]

                crop = _crop(frame, f)
                embedding = _embed(crop)
                person_id = _match_or_register(embedding, registry) if embedding is not None else "?"

                speaker = person_to_speaker.get(person_id)
                text = _active_text(segments, speaker, timestamp)

                direction = _facing_direction(landmarker, crop)
                yaw, pitch, engaged = direction if direction else (None, None, None)

                yaw_str = "N/A" if yaw is None else f"{yaw:.1f}"
                pitch_str = "N/A" if pitch is None else f"{pitch:.1f}"
                logger.info(
                    f"    {person_id:<10} conf={f['confidence']:.2f}  "
                    f"yaw={yaw_str:>6}  "
                    f"pitch={pitch_str:>6}  "
                    f"engaged={engaged}  speaker={speaker}  text=\"{text}\""
                )

                box_color = (0, 255, 0) if engaged or engaged is None else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                label = f"{person_id} ({f['confidence']:.2f})"
                if yaw is not None:
                    label += f"  yaw={yaw:.0f} pitch={pitch:.0f} {'ENGAGED' if engaged else 'AWAY'}"
                cv2.putText(
                    frame, label, (x, max(y - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2, cv2.LINE_AA,
                )
                if text:
                    _draw_wrapped_text(frame, text, x, y + h + 24, box_color)

            cv2.putText(
                frame, f"t={timestamp:.1f}s", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
            )

            scale = TARGET_DISPLAY_WIDTH / frame.shape[1]
            display = cv2.resize(frame, None, fx=scale, fy=scale)
            cv2.imshow(WINDOW_NAME, display)

            if frame_num == 0:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
                cv2.waitKey(1)
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 0)

            if cv2.waitKey(FRAME_DISPLAY_MS) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    visualize(path)
