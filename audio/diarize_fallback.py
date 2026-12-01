"""Diarization fallback: energy + pitch heuristic.

Used because pyannote.audio's default pipeline (4.x) hard-depends on a
gated model repo we don't have approved access to (see PROGRESS.md,
"Diarization" section, for the full story). This is the documented
tradeoff from the original project plan: a simpler, cruder heuristic
instead of blocking on a real diarization model.

How it works:
  1. Voice activity detection: split audio into small frames, measure
     energy (RMS) per frame, mark frames above a silence threshold as
     "speech". Merge consecutive speech frames into segments (turns),
     separated by pauses.
  2. Speaker assignment: for each turn, estimate its average pitch
     (fundamental frequency). Cluster turns by pitch into `num_speakers`
     groups with k-means. Different people's voices sit at different
     average pitches -- that's the signal we're exploiting.

Known limitation: speakers with similar vocal pitch (e.g. same gender,
similar register) will get confused. This is a real tradeoff, not a bug.
"""

import librosa
import numpy as np
from sklearn.cluster import KMeans

FRAME_LENGTH = 2048
HOP_LENGTH = 512
SILENCE_PERCENTILE = 40  # frames below this energy percentile count as silence
MIN_TURN_DURATION = 0.3  # seconds -- drop turns shorter than this (noise)
MIN_GAP_TO_SPLIT = 0.3  # seconds -- pause length that counts as a turn boundary


def _voice_activity_segments(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    energy = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=HOP_LENGTH)

    threshold = np.percentile(energy, SILENCE_PERCENTILE)
    is_speech = energy > threshold

    segments = []
    seg_start = None
    for i, speaking in enumerate(is_speech):
        if speaking and seg_start is None:
            seg_start = times[i]
        elif not speaking and seg_start is not None:
            segments.append((seg_start, times[i]))
            seg_start = None
    if seg_start is not None:
        segments.append((seg_start, times[-1]))

    # merge segments separated by a very short gap (avoid choppy micro-turns)
    merged = []
    for start, end in segments:
        if merged and start - merged[-1][1] < MIN_GAP_TO_SPLIT:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    return [(s, e) for s, e in merged if e - s >= MIN_TURN_DURATION]


def _average_pitch(y: np.ndarray, sr: int, start: float, end: float) -> float:
    clip = y[int(start * sr):int(end * sr)]
    if len(clip) < FRAME_LENGTH:
        return 0.0
    f0, voiced_flag, _ = librosa.pyin(
        clip, sr=sr, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")
    )
    voiced = f0[voiced_flag]
    return float(np.nanmean(voiced)) if len(voiced) else 0.0


def diarize_fallback(audio_path: str, num_speakers: int = 2) -> list[dict]:
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    turns = _voice_activity_segments(y, sr)

    pitches = np.array([[_average_pitch(y, sr, s, e)] for s, e in turns])
    labels = KMeans(n_clusters=num_speakers, n_init=10, random_state=0).fit_predict(pitches)

    return [
        {"speaker": f"SPEAKER_{label:02d}", "start": start, "end": end}
        for (start, end), label in zip(turns, labels)
    ]


def print_turns(turns: list[dict]) -> None:
    for t in turns:
        print(f"[{t['start']:6.1f}s -> {t['end']:6.1f}s] {t['speaker']}")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    n_speakers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    print(f"Running fallback diarization (assuming {n_speakers} speakers)...")
    turns = diarize_fallback(path, num_speakers=n_speakers)
    print("\n--- Speaker turns (fallback heuristic) ---\n")
    print_turns(turns)
