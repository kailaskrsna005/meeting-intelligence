"""Colab-friendly version of visualize_detections.py.

cv2.imshow needs a local display -- doesn't exist in Colab's headless
runtime, so instead of a live popup window, this renders every annotated
frame into an actual output video file, then the notebook plays that
back inline (IPython.display.Video). Also prints a clean chat-style
transcript (one line per person, in order) before the video, separate
from the per-frame overlay text.

Everything else (detection, identity, engagement, speaker-linking,
logging) is identical to visualize_detections.py.
"""

import logging
import subprocess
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
OUTPUT_FPS = 2  # each unique sampled frame held for ~0.5s in the output video

LOG_DIR = _project_root / "logs"
LOG_DIR.mkdir(exist_ok=True)


def _setup_logger(video_path: str) -> logging.Logger:
    log_file = LOG_DIR / f"{Path(video_path).stem}_diagnostic.log"
    logger = logging.getLogger("visualize_colab")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    logger.addHandler(ch)
    print(f"Logging to {log_file}")
    return logger


def _active_text(segments: list[dict], speaker: str | None, timestamp: float) -> str:
    if speaker is None:
        return ""
    for seg in segments:
        if seg["speaker"] == speaker and seg["start"] <= timestamp <= seg["end"]:
            return seg["text"]
    return ""


def _print_chat_transcript(segments: list[dict], speaker_to_person: dict) -> None:
    print("\n--- Conversation ---\n")
    for seg in segments:
        if not seg["text"] or seg["speaker"] is None:
            continue
        person = speaker_to_person.get(seg["speaker"], seg["speaker"])
        print(f"[{seg['start']:6.1f}s] {person}: {seg['text']}")
    print()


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


def render(video_path: str, output_path: str = "/content/annotated_output.mp4") -> str:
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

    _print_chat_transcript(segments, speaker_to_person)

    detector_options = FaceDetectorOptions(base_options=BaseOptions(model_asset_path=DETECTOR_MODEL_PATH))
    landmarker_options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARKER_MODEL_PATH),
        output_facial_transformation_matrixes=True,
    )
    registry: list[dict] = []
    writer = None

    logger.info("Rendering annotated frames...")
    with FaceDetector.create_from_options(detector_options) as detector, \
         FaceLandmarker.create_from_options(landmarker_options) as landmarker:

        for timestamp, frame in sample_frames(video_path, sample_fps=SAMPLE_FPS):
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
                    f"yaw={yaw_str:>6}  pitch={pitch_str:>6}  "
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

            if writer is None:
                h, w = display.shape[:2]
                writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), OUTPUT_FPS, (w, h))
            writer.write(display)

    if writer is not None:
        writer.release()
    logger.info(f"Annotated video written to {output_path}")

    # cv2.VideoWriter's mp4v codec produces a valid file that browsers
    # (and IPython.display.Video, which just embeds an HTML5 <video> tag)
    # generally refuse to actually play -- re-encode to H.264 so it works
    # inline in a notebook without a separate manual step.
    playable_path = str(Path(output_path).with_stem(Path(output_path).stem + "_h264"))
    subprocess.run(
        ["ffmpeg", "-y", "-i", output_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p", playable_path],
        check=True, capture_output=True,
    )
    logger.info(f"Browser-playable version written to {playable_path}")
    return playable_path


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    render(path)
