"""Live capture, Windows-only: records the screen (mss) and the
system's output audio via WASAPI loopback (PyAudioWPatch) concurrently
for a fixed duration, then muxes them into one .mp4 -- a file
indistinguishable from an uploaded recording, so it can go straight
into main.run() unchanged.

Deliberately chunk-based, not true frame-by-frame streaming: Whisper/
pyannote/DeepFace aren't built for sub-second streaming inference, so
"live mode" means recording short chunks (e.g. 30-60s) and running the
existing batch pipeline on each one as it completes -- see the
project's phased-plan memory notes for why.

WASAPI loopback captures whatever your system is *playing* (everyone's
mixed voice through Meet/Zoom, since that's what your speakers output)
-- but NOT your own microphone, since conferencing apps deliberately
don't play your own voice back to you (no self-echo). Confirmed on
real hardware: a loopback-only recording captured the other
participant's voice but not the local user's. Fix: record the
microphone as a second, separate stream and mix it with the loopback
track -- see _mix_two_audio_tracks -- rather than relying on loopback
alone. Screen capture similarly sees whatever's rendered on your
screen, which for a tiled meeting view is everyone's visible tiles --
see the known coverage limitations already discussed (camera-off/
off-screen participants aren't visible to this approach, by nature of
capturing what a screen renders).
"""

import argparse
import os
import queue
import subprocess
import threading
import time
import wave

import cv2
import mss
import numpy as np
import pyaudiowpatch as pyaudio

AUDIO_SAMPLE_WIDTH_BYTES = 2  # paInt16


def _write_wav(path: str, frames: list[bytes], channels: int, sample_rate: int) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))


# Below this RMS (16-bit samples, so full scale is 32768) a chunk is treated as
# silence and skipped entirely. Two reasons, both observed: transcribing dead air
# wastes a whole analysis cycle for nothing, and Whisper does not reliably return
# empty text for silence -- a run captured after the test recording had already
# finished produced a fully-formed sentence that appears nowhere in the audio.
# Skipping silence is cheaper and safer than trying to filter such output later.
SILENCE_RMS_THRESHOLD = 60.0


def _is_silent(frames: list[bytes]) -> bool:
    if not frames:
        return True
    samples = np.frombuffer(b"".join(frames), dtype=np.int16)
    if samples.size == 0:
        return True
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return rms < SILENCE_RMS_THRESHOLD


def _get_default_loopback_device(p: "pyaudio.PyAudio") -> dict:
    """Standard PyAudioWPatch pattern: WASAPI exposes a loopback
    "input" device that mirrors the default output device -- find it
    by name-matching against the default speakers, since Windows
    doesn't always mark the default output itself as a loopback device.
    """
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

    if default_speakers.get("isLoopbackDevice"):
        return default_speakers

    for loopback in p.get_loopback_device_info_generator():
        if default_speakers["name"] in loopback["name"]:
            return loopback

    raise RuntimeError(
        "No WASAPI loopback device found matching the default output device "
        f"({default_speakers['name']!r}). Is a playback device active?"
    )


def record_loopback_audio(duration_seconds: float, output_wav_path: str) -> None:
    """Records system output audio (what you hear -- everyone's mixed
    voice in the meeting) for duration_seconds, writes a WAV file."""
    import wave

    with pyaudio.PyAudio() as p:
        device = _get_default_loopback_device(p)
        sample_rate = int(device["defaultSampleRate"])
        channels = device["maxInputChannels"]

        frames: list[bytes] = []

        def callback(in_data, frame_count, time_info, status):
            frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        stream = p.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            frames_per_buffer=1024,
            input=True,
            input_device_index=device["index"],
            stream_callback=callback,
        )
        stream.start_stream()
        time.sleep(duration_seconds)
        stream.stop_stream()
        stream.close()

    with wave.open(output_wav_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))


def record_audio_both(duration_seconds: float, loopback_wav_path: str, mic_wav_path: str) -> None:
    """Records loopback (everyone else) and microphone (the local user)
    audio simultaneously from ONE shared PyAudio instance.

    Deliberately NOT two separate pyaudio.PyAudio() instances opened
    concurrently from two different Python threads -- that crashed the
    process outright on real hardware (silent, no Python traceback --
    a native-level crash, since WASAPI's underlying COM threading model
    doesn't reliably tolerate two independent host-API inits from two
    threads at once). One instance, two streams; both are already
    callback-driven (PortAudio runs them on its own internal threads),
    so no extra Python threading is needed for the audio side at all --
    only time.sleep() to let both accumulate frames for the duration.
    """
    import wave

    with pyaudio.PyAudio() as p:
        loopback_device = _get_default_loopback_device(p)
        mic_device = p.get_device_info_by_index(p.get_default_input_device_info()["index"])

        loopback_rate = int(loopback_device["defaultSampleRate"])
        loopback_channels = loopback_device["maxInputChannels"]
        mic_rate = int(mic_device["defaultSampleRate"])
        mic_channels = min(int(mic_device["maxInputChannels"]), 2) or 1

        loopback_frames: list[bytes] = []
        mic_frames: list[bytes] = []

        def loopback_callback(in_data, frame_count, time_info, status):
            loopback_frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        def mic_callback(in_data, frame_count, time_info, status):
            mic_frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        loopback_stream = p.open(
            format=pyaudio.paInt16,
            channels=loopback_channels,
            rate=loopback_rate,
            frames_per_buffer=1024,
            input=True,
            input_device_index=loopback_device["index"],
            stream_callback=loopback_callback,
        )
        mic_stream = p.open(
            format=pyaudio.paInt16,
            channels=mic_channels,
            rate=mic_rate,
            frames_per_buffer=1024,
            input=True,
            input_device_index=mic_device["index"],
            stream_callback=mic_callback,
        )

        loopback_stream.start_stream()
        mic_stream.start_stream()
        time.sleep(duration_seconds)
        loopback_stream.stop_stream()
        mic_stream.stop_stream()
        loopback_stream.close()
        mic_stream.close()

    with wave.open(loopback_wav_path, "wb") as wf:
        wf.setnchannels(loopback_channels)
        wf.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
        wf.setframerate(loopback_rate)
        wf.writeframes(b"".join(loopback_frames))

    with wave.open(mic_wav_path, "wb") as wf:
        wf.setnchannels(mic_channels)
        wf.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
        wf.setframerate(mic_rate)
        wf.writeframes(b"".join(mic_frames))


def _mix_two_audio_tracks(track_a: str, track_b: str, output_path: str) -> None:
    """Resamples both tracks to plain mono 16kHz (matching
    audio/extract_audio.py's convention, and sidestepping mismatched
    sample rates/channel counts between the loopback and mic devices)
    then mixes them into one track via ffmpeg's amix filter."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", track_a,
            "-i", track_b,
            "-filter_complex",
            "[0:a]aresample=16000,pan=mono|c0=c0[a0];"
            "[1:a]aresample=16000,pan=mono|c0=c0[a1];"
            "[a0][a1]amix=inputs=2:duration=longest[aout]",
            "-map", "[aout]",
            output_path,
        ],
        check=True,
        capture_output=True,
    )


def record_audio_chunk(duration_seconds: float, output_dir: str) -> str:
    """Audio-only version of record_live_chunk, for the fast lane (text
    only, no vision -- see PROGRESS.md's "Fast/slow lane split"). No
    screen capture, no video mux -- just the mixed loopback+mic WAV.
    Chunks are short and frequent here (~10s vs. the 45s full-pipeline
    chunks), so filenames use millisecond resolution to avoid collisions."""
    os.makedirs(output_dir, exist_ok=True)
    loopback_tmp = os.path.join(output_dir, "_chunk_loopback.wav")
    mic_tmp = os.path.join(output_dir, "_chunk_mic.wav")
    output_path = os.path.join(output_dir, f"audio_chunk_{int(time.time() * 1000)}.wav")

    record_audio_both(duration_seconds, loopback_tmp, mic_tmp)
    _mix_two_audio_tracks(loopback_tmp, mic_tmp, output_path)
    os.remove(loopback_tmp)
    os.remove(mic_tmp)
    return output_path


def find_meeting_window_title(extra_hints: list[str] | None = None) -> str | None:
    """Best-effort: find an open top-level window that looks like a video
    call, so recording can capture just that window instead of the whole
    monitor (see run_continuous_window_capture and EDGE_CASES.md C6 --
    "the app records itself" happens because monitor capture records
    whatever else shares that screen, including our own window).

    Deliberately conservative: a false match means recording the wrong
    window for an entire meeting, so this only matches well-known
    conferencing markers (Chrome's window title is the active tab's
    title, so a Meet tab reads like "Meet - abc-defg-hij - Google
    Chrome") rather than guessing at arbitrary window titles. Returns
    the EXACT title string (gdigrab's title= match needs it precisely,
    not a substring) of the largest matching window, or None if nothing
    looks like a call -- callers must fall back to monitor capture.
    """
    import win32gui

    hints = ["meet -", "zoom meeting", "microsoft teams", "google meet"] + [
        h.lower() for h in (extra_hints or [])
    ]
    matches: list[tuple[int, str]] = []  # (area, exact title) -- prefer the biggest match

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return
        if any(h in title.lower() for h in hints):
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            area = max(0, right - left) * max(0, bottom - top)
            if area > 10000:  # skip zero-size/off-screen windows that report "visible"
                matches.append((area, title))

    win32gui.EnumWindows(callback, None)
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][1]


def run_continuous_window_capture(
    output_path: str, stop_event: threading.Event, fps: int, window_title: str
) -> None:
    """Records ONE window's own surface via ffmpeg's gdigrab, instead of a
    whole monitor -- the real fix for EDGE_CASES.md C6, not just a
    workaround: gdigrab in title mode reads the target window's own
    surface, so other windows (including this app's) simply aren't part
    of what's captured, regardless of what's on top of it on screen.
    Bonus: the meeting fills the whole frame instead of sharing it with
    desktop clutter, which means bigger faces for the vision pipeline.

    Riskier than monitor capture, which is why callers keep it as a
    fallback (see find_meeting_window_title): title matching can find
    the wrong or a stale window, and gdigrab stops producing frames if
    the window is minimized. This raises if ffmpeg exits before
    stop_event is set, rather than silently leaving an empty/short
    video -- the caller's audio capture is independent and unaffected,
    so a failure here costs the session's video, not the whole session.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "gdigrab",
            "-framerate", str(fps),
            "-i", f"title={window_title}",
            # libx264+yuv420p requires even width/height; an arbitrary
            # window (not a fixed monitor resolution) has no such
            # guarantee -- confirmed failing outright ("Invalid argument")
            # against a real odd-width window before this filter was added.
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-vcodec", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            output_path,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        while not stop_event.is_set():
            if proc.poll() is not None:
                stderr = proc.stderr.read().decode(errors="replace")[-500:]
                raise RuntimeError(f"ffmpeg window capture exited early: {stderr}")
            stop_event.wait(0.5)
    finally:
        if proc.poll() is None:
            try:
                # 'q' is ffmpeg's own graceful-stop key -- it finalizes the
                # mp4 container (writes the moov atom) before exiting.
                # Killing the process instead leaves an unplayable file.
                proc.communicate(input=b"q", timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def run_continuous_screen_capture(
    output_path: str, stop_event: threading.Event, fps: int = 1, monitor_index: int = 1
) -> None:
    """Records the screen to one continuous video file until stop_event is
    set -- the video half of the slow lane's session recording.

    Separate from the audio capture thread on purpose: screen capture
    touches neither COM nor the audio host API, so it's safe in its own
    thread (same precedent as record_live_chunk). It must NOT be folded
    into the audio thread, which is busy sleeping between snapshots.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with mss.MSS() as sct:
        monitor = sct.monitors[monitor_index]
        writer = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (monitor["width"], monitor["height"])
        )
        interval = 1.0 / fps
        try:
            while not stop_event.is_set():
                frame_start = time.time()
                raw = np.array(sct.grab(monitor))  # BGRA
                writer.write(cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR))
                elapsed = time.time() - frame_start
                stop_event.wait(max(0.0, interval - elapsed))
        finally:
            writer.release()


def grab_monitor_frame(monitor_index: int = 1, max_width: int | None = None):
    """One frame of a monitor as a BGR array, optionally downscaled.

    Split out from save_monitor_preview so callers that only want the
    pixels (the app serves previews straight from memory) don't have to
    go via the filesystem -- two concurrent requests writing one temp
    path served a half-written image, which the browser reported as
    ERR_CONTENT_LENGTH_MISMATCH.
    """
    with mss.MSS() as sct:
        raw = np.array(sct.grab(sct.monitors[monitor_index]))
    frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    # A preview is looked at, not analysed. Encoding full resolution every
    # refresh costs far more than the thumbnail is worth.
    if max_width and frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(frame, (max_width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return frame


def save_monitor_preview(output_path: str, monitor_index: int = 1, max_width: int | None = None) -> str:
    """Grabs one frame of the monitor we're about to record and saves it,
    so the user can confirm they're capturing the right screen BEFORE the
    meeting starts rather than discovering it afterwards.

    Written because that failure already cost a whole test run: the first
    live test recorded the laptop screen while the meeting was on the
    external monitor, and nothing in the output said so until the video
    was played back. --list-monitors tells you the resolutions, which
    still leaves you guessing which physical screen is which; a picture
    doesn't. Cheap enough (one frame) to do unconditionally at startup.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, grab_monitor_frame(monitor_index, max_width))
    return output_path


def check_preflight_audio(seconds: float = 1.5) -> dict:
    """Listens to the loopback device for a moment before the session
    starts and reports whether anything is already playing.

    Loopback captures ALL system audio, so any other source -- a video in
    another tab, music, a notification chime -- is indistinguishable from
    a meeting participant and gets transcribed and diarized as one. That
    has already contaminated a real test run and sent a whole debugging
    session chasing a "Whisper hallucination" that was actually a video
    playing in the background.

    Nothing here can tell meeting audio from other audio -- that's the
    same audio path, which is exactly why the problem exists. What it CAN
    do is notice that sound is coming out of the machine at a moment when
    the meeting hasn't begun, which is when the user is best placed to
    fix it. Returns {"rms": float, "audio_detected": bool} rather than
    printing or raising, so the caller decides how loudly to complain.
    """
    with pyaudio.PyAudio() as p:
        device = _get_default_loopback_device(p)
        frames: list[bytes] = []

        def callback(in_data, frame_count, time_info, status):
            frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        stream = p.open(
            format=pyaudio.paInt16,
            channels=device["maxInputChannels"],
            rate=int(device["defaultSampleRate"]),
            frames_per_buffer=1024,
            input=True,
            input_device_index=device["index"],
            stream_callback=callback,
        )
        stream.start_stream()
        time.sleep(seconds)
        stream.stop_stream()
        stream.close()

    if not frames:
        return {"rms": 0.0, "audio_detected": False}
    samples = np.frombuffer(b"".join(frames), dtype=np.int16)
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
    return {"rms": rms, "audio_detected": rms >= SILENCE_RMS_THRESHOLD}


def finalize_session_recording(
    loopback_wav: str, mic_wav: str, video_path: str, output_path: str
) -> str:
    """Mixes the session's two continuous audio tracks and muxes them with
    the session video into one .mp4 that main.run() can consume unchanged
    -- i.e. the live session becomes an ordinary recording, and the whole
    existing upload-mode pipeline (vision included) works on it as-is."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    mixed = output_path + "_mixed.wav"
    try:
        _mix_two_audio_tracks(loopback_wav, mic_wav, mixed)
        _mux_audio_video(video_path, mixed, output_path)
    finally:
        if os.path.exists(mixed):
            os.remove(mixed)
    return output_path


def run_continuous_audio_capture(
    chunk_seconds: float,
    output_dir: str,
    chunk_queue: "queue.Queue[str]",
    stop_event: threading.Event,
    session_loopback_wav: str | None = None,
    session_mic_wav: str | None = None,
) -> None:
    """Runs until stop_event is set, pushing a new mixed-audio chunk WAV
    path onto chunk_queue roughly every chunk_seconds.

    Deliberately different from record_audio_chunk()/record_audio_both():
    those STOP the audio streams between each chunk, then start fresh
    ones for the next -- confirmed on real data that this loses audio
    during the gap, not just delays it. A 5-chunk fast-lane test lost
    roughly a third of the real conversation this way (entire sentences
    missing from the transcript, not just late).

    Fix: never stop the streams for the whole session. PyAudio's
    callbacks already run on PortAudio's own background thread
    (confirmed elsewhere in this file -- that's why record_audio_both
    needs no extra Python threading for the audio side), so they keep
    accumulating frames continuously regardless of how busy the
    Python-side analysis loop is. This function just periodically
    "snapshots" (atomically grabs-and-clears) whatever has accumulated
    since the last snapshot and packages it as one chunk -- capture
    itself never pauses, so nothing is lost even if a consumer takes
    longer than chunk_seconds to process a chunk (it'll just fall behind
    in wall-clock terms, which is fine; losing audio silently is not).
    """
    os.makedirs(output_dir, exist_ok=True)

    with pyaudio.PyAudio() as p:
        loopback_device = _get_default_loopback_device(p)
        mic_device = p.get_device_info_by_index(p.get_default_input_device_info()["index"])

        loopback_rate = int(loopback_device["defaultSampleRate"])
        loopback_channels = loopback_device["maxInputChannels"]
        mic_rate = int(mic_device["defaultSampleRate"])
        mic_channels = min(int(mic_device["maxInputChannels"]), 2) or 1

        loopback_frames: list[bytes] = []
        mic_frames: list[bytes] = []
        lock = threading.Lock()  # guards the two frame lists between the audio callback thread and this one

        def loopback_callback(in_data, frame_count, time_info, status):
            with lock:
                loopback_frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        def mic_callback(in_data, frame_count, time_info, status):
            with lock:
                mic_frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        loopback_stream = p.open(
            format=pyaudio.paInt16,
            channels=loopback_channels,
            rate=loopback_rate,
            frames_per_buffer=1024,
            input=True,
            input_device_index=loopback_device["index"],
            stream_callback=loopback_callback,
        )
        mic_stream = p.open(
            format=pyaudio.paInt16,
            channels=mic_channels,
            rate=mic_rate,
            frames_per_buffer=1024,
            input=True,
            input_device_index=mic_device["index"],
            stream_callback=mic_callback,
        )
        loopback_stream.start_stream()
        mic_stream.start_stream()

        # Continuous session tracks for the slow lane, written independently of
        # the fast lane's chunking. They must be continuous specifically because
        # the silence gate below SKIPS quiet chunks -- stitching the fast lane's
        # chunk files back together would yield audio shorter than the session
        # video and drift out of sync with it, which would wreck the vision
        # analysis that depends on A/V alignment.
        session_loopback = session_mic = None
        if session_loopback_wav and session_mic_wav:
            os.makedirs(os.path.dirname(session_loopback_wav) or ".", exist_ok=True)
            session_loopback = wave.open(session_loopback_wav, "wb")
            session_loopback.setnchannels(loopback_channels)
            session_loopback.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
            session_loopback.setframerate(loopback_rate)
            session_mic = wave.open(session_mic_wav, "wb")
            session_mic.setnchannels(mic_channels)
            session_mic.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
            session_mic.setframerate(mic_rate)

        try:
            while not stop_event.is_set():
                stop_event.wait(chunk_seconds)  # sleeps, but wakes immediately if stop is requested

                with lock:
                    loopback_snapshot, loopback_frames[:] = loopback_frames[:], []
                    mic_snapshot, mic_frames[:] = mic_frames[:], []

                if not loopback_snapshot and not mic_snapshot:
                    continue  # nothing accumulated yet (e.g. the very first tick)

                # Session tracks get EVERYTHING, including silence -- written
                # before the silence gate precisely so they stay aligned with
                # the session video.
                if session_loopback is not None:
                    session_loopback.writeframes(b"".join(loopback_snapshot))
                    session_mic.writeframes(b"".join(mic_snapshot))

                # Skip dead air rather than spending an analysis cycle on it --
                # see SILENCE_RMS_THRESHOLD. Both sources must be quiet: someone
                # talking on the mic while nothing plays through the speakers
                # (or vice versa) is a real chunk, not silence.
                if _is_silent(loopback_snapshot) and _is_silent(mic_snapshot):
                    continue

                ts = int(time.time() * 1000)
                loopback_wav = os.path.join(output_dir, f"_loopback_{ts}.wav")
                mic_wav = os.path.join(output_dir, f"_mic_{ts}.wav")
                _write_wav(loopback_wav, loopback_snapshot, loopback_channels, loopback_rate)
                _write_wav(mic_wav, mic_snapshot, mic_channels, mic_rate)

                output_path = os.path.join(output_dir, f"audio_chunk_{ts}.wav")
                _mix_two_audio_tracks(loopback_wav, mic_wav, output_path)
                os.remove(loopback_wav)
                os.remove(mic_wav)

                chunk_queue.put(output_path)
        finally:
            loopback_stream.stop_stream()
            mic_stream.stop_stream()
            loopback_stream.close()
            mic_stream.close()
            if session_loopback is not None:
                session_loopback.close()
                session_mic.close()


def capture_screen_video(
    duration_seconds: float, output_path: str, fps: int = 1, monitor_index: int = 1
) -> None:
    """Records the screen at a low sample rate (default 1fps, matching
    the existing batch pipeline's SAMPLE_FPS) for duration_seconds.

    monitor_index: mss's monitors[0] is the bounding box of ALL
    monitors combined; [1] is the first physical monitor, [2] the
    second, etc. Defaults to the primary monitor -- override if your
    meeting window lives on a different display.
    """
    with mss.MSS() as sct:
        monitor = sct.monitors[monitor_index]
        width, height = monitor["width"], monitor["height"]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        interval = 1.0 / fps
        n_frames = int(duration_seconds * fps)
        for _ in range(n_frames):
            frame_start = time.time()
            raw = np.array(sct.grab(monitor))  # BGRA
            writer.write(cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR))
            elapsed = time.time() - frame_start
            time.sleep(max(0.0, interval - elapsed))

        writer.release()


def _mux_audio_video(video_path: str, audio_path: str, output_path: str) -> None:
    """ffmpeg subprocess, not a Python audio/video library -- same
    approach as audio/extract_audio.py, for the same reason (sidesteps
    Python-side decoder/codec fragility)."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ],
        check=True,
        capture_output=True,
    )


def record_live_chunk(
    duration_seconds: float, output_dir: str, fps: int = 1, monitor_index: int = 1
) -> str:
    """Records screen + loopback audio (everyone else) + microphone
    audio (the local user) concurrently for duration_seconds, mixes the
    two audio tracks into one, and muxes that with the video into one
    .mp4 in output_dir. The result is a normal recording -- main.run()
    can consume it unchanged."""
    os.makedirs(output_dir, exist_ok=True)
    video_tmp = os.path.join(output_dir, "_chunk_video.mp4")
    loopback_tmp = os.path.join(output_dir, "_chunk_loopback.wav")
    mic_tmp = os.path.join(output_dir, "_chunk_mic.wav")
    mixed_tmp = os.path.join(output_dir, "_chunk_mixed.wav")
    output_path = os.path.join(output_dir, f"chunk_{int(time.time())}.mp4")

    video_thread = threading.Thread(
        target=capture_screen_video, args=(duration_seconds, video_tmp, fps, monitor_index)
    )
    audio_thread = threading.Thread(
        target=record_audio_both, args=(duration_seconds, loopback_tmp, mic_tmp)
    )

    video_thread.start()
    audio_thread.start()
    video_thread.join()
    audio_thread.join()

    _mix_two_audio_tracks(loopback_tmp, mic_tmp, mixed_tmp)
    _mux_audio_video(video_tmp, mixed_tmp, output_path)
    for tmp in (video_tmp, loopback_tmp, mic_tmp, mixed_tmp):
        os.remove(tmp)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Record a single live screen+system-audio chunk, for manually testing capture "
        "before it's wired into the analysis pipeline. Play the output file and confirm both video "
        "and audio look/sound right and are in sync."
    )
    parser.add_argument("--duration", type=float, default=10.0, help="Chunk length in seconds.")
    parser.add_argument("--output-dir", default="live/test_chunks", help="Where to save the chunk.")
    parser.add_argument("--fps", type=int, default=1, help="Screen-capture sample rate.")
    parser.add_argument(
        "--monitor", type=int, default=1, help="mss monitor index (1 = primary; 0 = all monitors combined)."
    )
    parser.add_argument(
        "--list-monitors",
        action="store_true",
        help="Print each monitor's index and resolution/position, then exit -- use this to find the "
        "right --monitor value on a multi-monitor setup instead of guessing.",
    )
    args = parser.parse_args()

    if args.list_monitors:
        with mss.MSS() as sct:
            for i, m in enumerate(sct.monitors):
                label = "ALL MONITORS COMBINED" if i == 0 else f"monitor {i}"
                print(f"  index {i} ({label}): {m['width']}x{m['height']} at ({m['left']}, {m['top']})")
        raise SystemExit(0)

    print(f"Recording {args.duration}s of screen + system audio... (make sure something is playing audio!)")
    path = record_live_chunk(args.duration, args.output_dir, fps=args.fps, monitor_index=args.monitor)
    print(f"Wrote {path} -- play it back and confirm video + audio are both present and in sync.")
