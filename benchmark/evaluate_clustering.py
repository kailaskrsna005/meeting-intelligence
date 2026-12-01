"""Score the offline clustering attribution against AMI ground truth,
head to head with pyannote.

This is the decision point for whether the free path is good enough or
whether diarization should be bought in. pyannote measured 36.6% DER on
this same slice, at roughly 2.4-3.2x slower than real time. If clustering
lands anywhere near that at a fraction of the cost, it wins on the only
axis that matters for a 5-minute meeting: total time to a good report.

Same slice, same ground truth, same metric, so the comparison is fair.
"""

import sys
import time
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from ami_ground_truth import load_ground_truth

sys.path.insert(0, str(Path(__file__).parent.parent / "audio"))
from speaker_clustering import CLUSTER_DISTANCE_THRESHOLD, attribute_recording, to_turns  # noqa: E402
from transcribe_groq import transcribe_groq  # noqa: E402

MEETING_ID = "ES2002a"
ANNOTATIONS_DIR = "data/benchmarks/ES2002a/annotations"
AUDIO_PATH = "data/benchmarks/ES2002a/ES2002a.Mix-Headset.first3min.wav"
SLICE_SECONDS = 180.0


def _to_annotation(segments: list[dict]) -> Annotation:
    annotation = Annotation()
    for seg in segments:
        if seg["end"] <= seg["start"]:
            continue
        annotation[Segment(seg["start"], seg["end"])] = seg["speaker"]
    return annotation


if __name__ == "__main__":
    thresholds = [float(t) for t in sys.argv[1:]] or [CLUSTER_DISTANCE_THRESHOLD]

    print(f"Ground truth: {MEETING_ID}, first {SLICE_SECONDS:.0f}s")
    reference_segments = load_ground_truth(ANNOTATIONS_DIR, MEETING_ID, max_end=SLICE_SECONDS)
    reference = _to_annotation(reference_segments)
    print(f"  {len(reference_segments)} segments, {len(reference.labels())} speakers\n")

    print("Transcribing once (reused for every threshold)...")
    t0 = time.time()
    transcript = transcribe_groq(AUDIO_PATH)
    transcribe_seconds = time.time() - t0
    print(f"  transcription: {transcribe_seconds:.1f}s for {SLICE_SECONDS:.0f}s of audio "
          f"({SLICE_SECONDS / transcribe_seconds:.1f}x real time)\n")

    print(f"{'threshold':>10} {'speakers':>9} {'DER':>8}   {'seconds':>8}")
    for threshold in thresholds:
        t0 = time.time()
        utterances = attribute_recording(AUDIO_PATH, transcript, threshold=threshold)
        turns = to_turns(utterances)
        elapsed = time.time() - t0

        hypothesis = _to_annotation(turns)
        der = DiarizationErrorRate()(reference, hypothesis)
        print(f"{threshold:>10.2f} {len(hypothesis.labels()):>9} {100 * der:>7.1f}% {elapsed:>8.1f}s")

    print(f"\npyannote baseline on this slice: 36.6% DER, ~2.4-3.2x slower than real time.")
    print("Clustering cost above EXCLUDES transcription, which is shared by both paths.")
