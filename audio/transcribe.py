"""Week 1: Whisper speech-to-text.

Loads a Whisper model once, runs it on an audio/video file, and returns a
timestamped transcript (a list of segments, each with a start time, end
time, and the text spoken in that window).
"""

import whisper

MODEL_SIZE = "medium.en"  # bumped from base.en -- real transcription errors observed
                           # (e.g. "Wednesday" garbled to "when it's there") losing
                           # real content before it ever reaches the LLM step.
                           # Noticeably slower than base.en/small.en on CPU but a
                           # good accuracy/speed middle ground; large-v3 remains an
                           # option (via Colab GPU) if medium still isn't enough.


_model_cache: dict[str, "whisper.Whisper"] = {}


def _get_model(model_size: str) -> "whisper.Whisper":
    """Cached across calls -- loading medium.en takes real time, and live
    mode calls transcribe() once per chunk (every ~45s); reloading it
    fresh each time would make live mode fall further behind with every
    chunk instead of catching up."""
    if model_size not in _model_cache:
        _model_cache[model_size] = whisper.load_model(model_size)
    return _model_cache[model_size]


def transcribe(audio_path: str, model_size: str = MODEL_SIZE) -> dict:
    model = _get_model(model_size)
    # word_timestamps=True: needed so speaker labels can be assigned per-word
    # (aggregator/align_transcript.py) instead of per whole segment -- a
    # segment can span a speaker change if there's no real pause between them.
    result = model.transcribe(audio_path, verbose=False, word_timestamps=True)
    return result


def print_transcript(result: dict) -> None:
    for segment in result["segments"]:
        start, end, text = segment["start"], segment["end"], segment["text"]
        print(f"[{start:6.1f}s -> {end:6.1f}s] {text.strip()}")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Loading Whisper model '{MODEL_SIZE}'...")
    result = transcribe(path)
    print("\n--- Transcript ---\n")
    print_transcript(result)
