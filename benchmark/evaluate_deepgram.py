"""Score Deepgram's diarization against AMI ground truth.

Same slice, same metric, same harness that measured pyannote at 36.6%
DER and utterance clustering at 54.4%. Deepgram is faster than both by a
wide margin; this answers whether it is also ACCURATE, which speed says
nothing about.

Prompted by a real result: on a 4-person meeting where all four spoke,
Deepgram returned 2 speakers. That could be the audio (one mixed
loopback stream of already-compressed conference audio) or the model.
AMI's Mix-Headset is a comparable mixed stream, so this isolates it.
"""

import sys
import time
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from ami_ground_truth import load_ground_truth

sys.path.insert(0, str(Path(__file__).parent.parent / "audio"))
from transcribe_deepgram import is_available, transcribe_and_diarize  # noqa: E402

MEETING_ID = "ES2002a"
ANNOTATIONS_DIR = "data/benchmarks/ES2002a/annotations"
AUDIO_PATH = "data/benchmarks/ES2002a/ES2002a.Mix-Headset.first3min.wav"
SLICE_SECONDS = 180.0


def _to_annotation(segments: list[dict]) -> Annotation:
    annotation = Annotation()
    for seg in segments:
        if seg["end"] > seg["start"]:
            annotation[Segment(seg["start"], seg["end"])] = seg["speaker"]
    return annotation


if __name__ == "__main__":
    if not is_available():
        raise SystemExit("DEEPGRAM_API_KEY not set")

    reference_segments = load_ground_truth(ANNOTATIONS_DIR, MEETING_ID, max_end=SLICE_SECONDS)
    reference = _to_annotation(reference_segments)
    print(f"Ground truth: {len(reference_segments)} segments, {len(reference.labels())} speakers")

    started = time.time()
    result = transcribe_and_diarize(AUDIO_PATH)
    elapsed = time.time() - started

    hypothesis = _to_annotation(result["turns"])
    der = DiarizationErrorRate()(reference, hypothesis)

    print(f"Deepgram:     {len(result['turns'])} turns, {len(hypothesis.labels())} speakers")
    print(f"              {elapsed:.1f}s for {SLICE_SECONDS:.0f}s audio "
          f"({SLICE_SECONDS/elapsed:.1f}x real time)")
    print(f"\nDER: {100*der:.1f}%")
    print("\nfor comparison, same slice, same metric:")
    print("  pyannote              36.6%   (~2.4-3.2x SLOWER than real time)")
    print("  utterance clustering  54.4%   (~7x faster than real time)")
