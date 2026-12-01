"""Week 1/2: speaker diarization -- "who spoke when".

Uses pyannote.audio's pretrained pipeline to cluster the audio into
per-speaker turns. Output is a list of (speaker_label, start, end) turns,
not tied to real names -- that mapping happens later.
"""

import os
import tempfile

import soundfile as sf
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline

from extract_audio import extract_wav

load_dotenv()

PIPELINE_NAME = "pyannote/speaker-diarization-3.1"


def _load_waveform(audio_path: str) -> dict:
    # Convert to WAV via ffmpeg and read with soundfile, instead of letting
    # pyannote/librosa decode the original file themselves -- both routes
    # hit Windows-specific breakage (torchcodec needs FFmpeg's shared DLL
    # build; librosa's lazy audioread path crashes on an unrelated
    # speechbrain/k2 import quirk). See PROGRESS.md for the full story.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        extract_wav(audio_path, wav_path)
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)  # (time, channels)
    finally:
        os.remove(wav_path)

    waveform = torch.from_numpy(data).float().T  # -> (channels, time)
    return {"waveform": waveform, "sample_rate": sr}


_pipeline_cache: "Pipeline | None" = None


def _get_pipeline() -> Pipeline:
    """Cached across calls -- same reasoning as transcribe.py's model
    cache: live mode calls diarize() once per chunk, and reloading this
    pipeline fresh every ~45s would make live mode fall further behind
    with every chunk instead of catching up."""
    global _pipeline_cache
    if _pipeline_cache is None:
        # .strip(): guards against a stray trailing newline from copy-pasting
        # the token somewhere (e.g. Colab's Secrets manager) -- a raw \r\n in
        # an HTTP header value makes the request fail with a cryptic
        # "Illegal header value" error instead of an auth error.
        token = os.environ["HF_TOKEN"].strip()
        _pipeline_cache = Pipeline.from_pretrained(PIPELINE_NAME, token=token)
    return _pipeline_cache


def diarize(audio_path: str) -> list[dict]:
    pipeline = _get_pipeline()
    output = pipeline(_load_waveform(audio_path))
    # pyannote.audio 4.x returns a DiarizeOutput bundling diarization +
    # exclusive diarization + speaker embeddings; the plain turn-by-turn
    # annotation (what older docs assume `pipeline(...)` returns directly)
    # is at .speaker_diarization.
    diarization = output.speaker_diarization

    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append({"speaker": speaker, "start": turn.start, "end": turn.end})
    return turns


def print_turns(turns: list[dict]) -> None:
    for t in turns:
        print(f"[{t['start']:6.1f}s -> {t['end']:6.1f}s] {t['speaker']}")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print("Loading diarization pipeline (first run downloads the model)...")
    turns = diarize(path)
    print("\n--- Speaker turns ---\n")
    print_turns(turns)
