"""Owns the app's state: what is recording, what is analysing, what is done.

Kept separate from the web layer on purpose. Recording and analysis are
long-running background work with real failure modes (a crashed capture
thread, a network timeout mid-analysis), and tangling that with request
handling makes both harder to reason about. The server asks this object
questions and gives it commands; it never touches threads itself.

One session at a time, deliberately. Two concurrent captures would fight
over the same audio device, and two analyses would contend for a CPU
that is already the bottleneck. Refusing a second start is clearer than
degrading both.
"""

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "live"))

SESSIONS_DIR = Path("live/session_recordings")
REPORTS_DIR = Path("reports")

IDLE = "idle"
RECORDING = "recording"
ANALYSING = "analysing"
DONE = "done"
FAILED = "failed"


class SessionManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.state = IDLE
        self.error: str | None = None

        self.session_id: str | None = None
        self.recording_path: str | None = None
        self.started_at: float | None = None

        self.stage: str = ""
        self.stage_index: int = 0
        self.stage_total: int = 1
        self.analysis_started_at: float | None = None
        self.report_dir: str | None = None
        self.capture_mode: str | None = None  # "window: <title>" or "monitor <n>", for the UI

        self._stop_event: threading.Event | None = None
        self._capture_thread: threading.Thread | None = None
        self._screen_thread: threading.Thread | None = None
        self._tracks: dict[str, str] = {}

    # ---------------------------------------------------------------
    # status

    def status(self) -> dict:
        with self._lock:
            payload = {
                "state": self.state,
                "error": self.error,
                "session_id": self.session_id,
                "recording_path": self.recording_path,
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stage_total": self.stage_total,
                "report_dir": self.report_dir,
                "capture_mode": self.capture_mode,
                "elapsed": None,
            }
            if self.state == RECORDING and self.started_at:
                payload["elapsed"] = time.time() - self.started_at
            elif self.state == ANALYSING and self.analysis_started_at:
                payload["elapsed"] = time.time() - self.analysis_started_at
            return payload

    # ---------------------------------------------------------------
    # recording

    def start_recording(self, monitor_index: int = 1, fps: int = 1) -> dict:
        from capture import (
            find_meeting_window_title,
            run_continuous_audio_capture,
            run_continuous_screen_capture,
            run_continuous_window_capture,
        )

        with self._lock:
            if self.state in (RECORDING, ANALYSING):
                return {"ok": False, "error": f"already {self.state}"}

            SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
            self.session_id = str(int(time.time()))
            self.error = None
            self.report_dir = None
            self._stop_event = threading.Event()

            base = SESSIONS_DIR / f"_session_{self.session_id}"
            self._tracks = {
                "video": f"{base}_video.mp4",
                "loopback": f"{base}_loopback.wav",
                "mic": f"{base}_mic.wav",
            }

            # The chunk queue is unused here -- the app does not show a live
            # transcript -- but run_continuous_audio_capture writes the
            # session tracks as a side effect of its chunk loop, which is
            # what the analysis actually needs.
            import queue

            self._chunk_queue: "queue.Queue[str]" = queue.Queue()

            # Prefer capturing the meeting's own window (see EDGE_CASES.md
            # C6 -- monitor capture records whatever else shares that
            # screen, including this app's own window). Falls back to the
            # user's chosen monitor when no meeting window is found; title
            # matching is inherently fragile (a renamed tab, a non-Chrome
            # client), so this must never be the only path.
            window_title = None
            try:
                window_title = find_meeting_window_title()
            except Exception:
                pass  # best-effort; monitor capture below is the real fallback

            if window_title:
                self.capture_mode = f"window: {window_title}"
                self._screen_thread = threading.Thread(
                    target=run_continuous_window_capture,
                    args=(self._tracks["video"], self._stop_event, fps, window_title),
                    daemon=True,
                )
            else:
                self.capture_mode = f"monitor {monitor_index} (no meeting window detected)"
                self._screen_thread = threading.Thread(
                    target=run_continuous_screen_capture,
                    args=(self._tracks["video"], self._stop_event, fps, monitor_index),
                    daemon=True,
                )
            self._capture_thread = threading.Thread(
                target=run_continuous_audio_capture,
                args=(15.0, "live/app_chunks", self._chunk_queue, self._stop_event),
                kwargs={
                    "session_loopback_wav": self._tracks["loopback"],
                    "session_mic_wav": self._tracks["mic"],
                },
                daemon=True,
            )
            self._screen_thread.start()
            self._capture_thread.start()

            self.started_at = time.time()
            self.state = RECORDING
            return {"ok": True, "session_id": self.session_id}

    def stop_recording(self) -> dict:
        from capture import finalize_session_recording

        with self._lock:
            if self.state != RECORDING:
                return {"ok": False, "error": f"not recording (state: {self.state})"}
            self._stop_event.set()
            session_id = self.session_id
            tracks = dict(self._tracks)

        # Joining outside the lock: status polling must keep working while
        # the capture threads wind down and ffmpeg muxes the recording.
        if self._capture_thread:
            self._capture_thread.join(timeout=25)
        if self._screen_thread:
            self._screen_thread.join(timeout=15)

        output = SESSIONS_DIR / f"session_{session_id}.mp4"
        try:
            finalize_session_recording(
                tracks["loopback"], tracks["mic"], tracks["video"], str(output)
            )
            for tmp in tracks.values():
                if os.path.exists(tmp):
                    os.remove(tmp)
        except Exception as e:
            with self._lock:
                self.state = FAILED
                self.error = f"Could not save the recording: {e}"
            # Raw tracks are deliberately NOT deleted on failure -- they are
            # the only copy of the meeting and can be muxed by hand.
            return {"ok": False, "error": str(e)}

        with self._lock:
            self.recording_path = str(output)
            self.state = IDLE
        return {"ok": True, "recording_path": str(output)}

    # ---------------------------------------------------------------
    # analysis

    def start_analysis(self, recording_path: str, names: dict | None = None) -> dict:
        with self._lock:
            if self.state in (RECORDING, ANALYSING):
                return {"ok": False, "error": f"already {self.state}"}
            if not os.path.exists(recording_path):
                return {"ok": False, "error": f"file not found: {recording_path}"}

            self.state = ANALYSING
            self.error = None
            # Named to match the UI's stage list. Importing main pulls in
            # TensorFlow, MediaPipe and DeepFace, which takes 30-60s on a
            # cold start -- long enough that a progress view with nothing
            # highlighted reads as hung rather than working.
            self.stage = "Loading models"
            self.stage_index = 0
            self.analysis_started_at = time.time()
            self.recording_path = recording_path
            self.report_dir = str(REPORTS_DIR / Path(recording_path).stem)

        thread = threading.Thread(
            target=self._run_analysis, args=(recording_path, names), daemon=True
        )
        thread.start()
        return {"ok": True, "report_dir": self.report_dir}

    def _run_analysis(self, recording_path: str, names: dict | None) -> None:
        def progress(label, index, total):
            with self._lock:
                self.stage = label
                self.stage_index = index
                self.stage_total = total

        try:
            from main import run  # heavy: TF + MediaPipe + DeepFace

            report = run(
                recording_path,
                participant_names=names,
                output_dir=self.report_dir,
                progress=progress,
            )
            with self._lock:
                self.stage = "Finished"
                self.stage_index = self.stage_total
                self.state = DONE

            # Summary next to the report, so the sessions list can show
            # something useful without re-reading the whole pipeline output.
            try:
                summary = {
                    "recording": recording_path,
                    "duration_seconds": report.duration_seconds,
                    "participants": [p.name for p in report.participants],
                    "decisions": len(report.decisions),
                    "action_items": len(report.action_items),
                    "finished_at": time.time(),
                }
                Path(self.report_dir).mkdir(parents=True, exist_ok=True)
                with open(Path(self.report_dir) / "summary.json", "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
            except Exception:
                pass  # a missing summary is cosmetic; the report itself is written
        except Exception as e:
            with self._lock:
                self.state = FAILED
                self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()

    def reset(self) -> None:
        with self._lock:
            if self.state in (RECORDING, ANALYSING):
                return
            self.state = IDLE
            self.error = None
            self.stage = ""

    # ---------------------------------------------------------------
    # history

    def list_sessions(self) -> list[dict]:
        sessions = []
        if SESSIONS_DIR.exists():
            for path in sorted(SESSIONS_DIR.glob("session_*.mp4"), reverse=True):
                report_dir = REPORTS_DIR / path.stem
                summary = None
                summary_path = report_dir / "summary.json"
                if summary_path.exists():
                    try:
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    except Exception:
                        summary = None
                sessions.append({
                    "name": path.stem,
                    "path": str(path),
                    "size_mb": round(path.stat().st_size / 1e6, 1),
                    "recorded_at": path.stat().st_mtime,
                    "has_report": (report_dir / "report.html").exists(),
                    "report_dir": str(report_dir),
                    "summary": summary,
                })
        return sessions
