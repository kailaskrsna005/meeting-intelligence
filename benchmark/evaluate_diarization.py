"""Measures our diarization pipeline's real accuracy against the AMI
Corpus's human-annotated ground truth (see ami_ground_truth.py), using
Diarization Error Rate (DER) -- the standard metric reported in
diarization research, via pyannote.metrics (already a dependency of
pyannote.audio, no new install needed).

DER = (false alarm + missed speech + speaker confusion) / total ground-
truth speech time. Lower is better; 0% is perfect. This is the first
actual accuracy number this project has computed against real ground
truth -- everything before this was "ran it and it looked right on 2-3
recordings," not measured.

Deliberately scored on the first3min slice, not the full ~21min
meeting: our diarize() measured at roughly 2.4x real time (see
PROGRESS.md's timing breakdown), so the full meeting would take ~50
minutes to diarize for one data point. The 3-minute slice validates the
method and gives a real preliminary number fast; scoring the full
meeting is a mechanical extension of this same script (drop max_end,
point at the full .wav) once a longer run is worth the wait.
"""

import sys
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from ami_ground_truth import load_ground_truth

sys.path.insert(0, str(Path(__file__).parent.parent / "audio"))
from diarize import diarize  # noqa: E402

MEETING_ID = "ES2002a"
ANNOTATIONS_DIR = "data/benchmarks/ES2002a/annotations"
AUDIO_PATH = "data/benchmarks/ES2002a/ES2002a.Mix-Headset.first3min.wav"
SLICE_SECONDS = 180.0


def _to_annotation(segments: list[dict], speaker_key: str = "speaker") -> Annotation:
    annotation = Annotation()
    for seg in segments:
        if seg["end"] <= seg["start"]:
            continue
        annotation[Segment(seg["start"], seg["end"])] = seg[speaker_key]
    return annotation


if __name__ == "__main__":
    print(f"Loading ground truth for {MEETING_ID} (first {SLICE_SECONDS:.0f}s)...")
    reference_segments = load_ground_truth(ANNOTATIONS_DIR, MEETING_ID, max_end=SLICE_SECONDS)
    reference = _to_annotation(reference_segments)

    print(f"Running our diarization pipeline on '{AUDIO_PATH}'...")
    hypothesis_turns = diarize(AUDIO_PATH)
    hypothesis = _to_annotation(hypothesis_turns)

    print(f"\nGround truth: {len(reference_segments)} segments, {len(reference.labels())} speakers")
    print(f"Our output:   {len(hypothesis_turns)} segments, {len(hypothesis.labels())} speakers")

    metric = DiarizationErrorRate()
    der = metric(reference, hypothesis, detailed=True)

    # pyannote.metrics' detailed dict reports missed/false_alarm/confusion/
    # correct/total as raw SECONDS, not fractions -- only 'diarization
    # error rate' itself is the normalized ratio. Confirmed by testing
    # against synthetic data before trusting it on the real run: each
    # sub-component divided by 'total' reproduces the reported DER.
    total = der["total"]
    print("\n--- Diarization Error Rate (first 3 minutes of ES2002a) ---\n")
    print(f"Total DER: {der['diarization error rate'] * 100:.1f}%")
    print(f"  Missed speech (false negative): {der['missed detection'] / total * 100:.1f}%  ({der['missed detection']:.1f}s)")
    print(f"  False alarm (false positive):   {der['false alarm'] / total * 100:.1f}%  ({der['false alarm']:.1f}s)")
    print(f"  Speaker confusion:              {der['confusion'] / total * 100:.1f}%  ({der['confusion']:.1f}s)")
    print(f"  (reference total speech time: {total:.1f}s)")
