"""Deepgram: transcription AND speaker diarization in one call.

Why this exists, with the measurement that justified it. On a 6-minute
meeting the pipeline spent roughly:

    local Whisper transcription   ~24 min   (~4x slower than real time)
    pyannote diarization          ~19 min   (~3.2x slower than real time)

Groq already fixed the first line (a 3-minute slice transcribed in 4.4s,
~40x real time). That left diarization as the entire remaining problem --
one stage consuming more than the whole stated report budget.

Deepgram returns both, faster than real time, from a single request. It
is the one place in this project where money buys something the free path
cannot reach on a CPU-only machine: pyannote is a neural model that
simply needs hardware we do not have.

WHAT THIS REPLACES: both transcribe*() and diarize(). The returned shape
deliberately matches what transcribe.py/transcribe_groq.py already
produce -- {"segments": [{"start", "end", "text", "words": [...]}]} --
so aggregator/align_transcript.py and main.py work unchanged. Diarization
turns come back alongside, in the same {"speaker", "start", "end"} shape
pyannote's wrapper yields, so build_report needs no changes either.

Uses plain HTTP rather than Deepgram's SDK: one fewer dependency to
install, and the REST call is a single POST. `requests` is already a
transitive dependency here.

Validated on saved calls and AMI on 2026-10-14. The English full-speech
configuration found only two of four AMI voices and scored worse than
the current AssemblyAI desktop default. Keep it as an explicit alternative,
not an automatic accuracy upgrade. See SPEECH_ACCURACY_2026-10-14.md.
"""

import os

import requests
from dotenv import load_dotenv

from extract_audio import extract_wav

load_dotenv()

DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"

# nova-3 is Deepgram's current general model. Pinned explicitly rather
# than left to their default, so a silent server-side model change can't
# alter our results without us noticing.
DEEPGRAM_MODEL = "nova-3"

# Generous: this uploads a whole meeting's audio. A 5-minute meeting is a
# few MB, but a slow connection plus server-side processing can still take
# a while, and failing here means no transcript at all.
REQUEST_TIMEOUT_SECONDS = 180


def _api_key() -> str | None:
    key = os.environ.get("DEEPGRAM_API_KEY")
    return key.strip() if key else None


def is_available() -> bool:
    return _api_key() is not None


def _words_to_segments(words: list[dict]) -> list[dict]:
    """Group Deepgram's word list into segments at speaker changes.

    One segment per contiguous run of one speaker, which is what
    align_transcript expects and what makes the transcript readable.
    """
    segments: list[dict] = []
    current: list[dict] = []
    current_speaker = None

    def flush():
        if not current:
            return
        segments.append({
            "start": current[0]["start"],
            "end": current[-1]["end"],
            "text": " ".join(w.get("punctuated_word", w["word"]) for w in current),
            "speaker": current_speaker,
            "words": [
                # Leading space matches what Whisper's word tokens carry;
                # without it the transcript runs together with no spaces.
                # (Same fix that transcribe_groq.py needed.)
                {"word": " " + w.get("punctuated_word", w["word"]), "start": w["start"], "end": w["end"],
                 "confidence": w.get("confidence"), "speaker_confidence": w.get("speaker_confidence")}
                for w in current
            ],
        })

    for word in words:
        speaker = word.get("speaker")
        if current and (speaker != current_speaker or word['start'] - current[-1]['end'] >= .8):
            flush()
            current = []
        current_speaker = speaker
        current.append(word)
    flush()
    return segments


def _segments_to_turns(segments: list[dict]) -> list[dict]:
    """Diarization turns in the shape the rest of the pipeline expects.

    Deepgram numbers speakers 0, 1, 2...; they become SPEAKER_00 etc. so
    downstream code cannot tell this apart from pyannote's output.
    """
    turns: list[dict] = []
    for segment in segments:
        if segment.get("speaker") is None:
            continue
        label = f"SPEAKER_{int(segment['speaker']):02d}"
        if turns and turns[-1]["speaker"] == label and segment["start"] - turns[-1]["end"] < 1.0:
            turns[-1]["end"] = segment["end"]
        else:
            turns.append({"speaker": label, "start": segment["start"], "end": segment["end"]})
    return turns


def transcribe_and_diarize(audio_path: str, model: str = DEEPGRAM_MODEL, *, language='en', filler_words=False) -> dict:
    """Returns {"segments": [...], "turns": [...]}.

    Raises on failure rather than returning empty: the caller decides
    whether to fall back to the local path, and a silent empty transcript
    would look like a meeting where nobody spoke.
    """
    key = _api_key()
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY is not set")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        extract_wav(audio_path, wav_path)
        with open(wav_path, "rb") as f:
            response = requests.post(
                DEEPGRAM_URL,
                params={
                    "model": model,
                    "language": language,
                    "filler_words": 'true' if filler_words else 'false',
                    "diarize": "true",
                    "punctuate": "true",
                    "smart_format": "true",
                },
                headers={"Authorization": f"Token {key}", "Content-Type": "audio/wav"},
                data=f,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
    finally:
        os.remove(wav_path)

    if response.status_code != 200:
        raise RuntimeError(f"Deepgram returned HTTP {response.status_code}; check account access or provider status")

    payload = response.json()
    try:
        alternative = payload["results"]["channels"][0]["alternatives"][0]
        words = alternative.get("words") or []
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Unexpected Deepgram response shape: {e}") from e

    segments = _words_to_segments(words)
    return {"segments": segments, "turns": _segments_to_turns(segments), 'backend': 'deepgram',
            'model_requested': model, 'language_requested': language, 'filler_words':filler_words,
            'input_format':'16 kHz mono PCM WAV (resampled from source)', 'metadata': payload.get('metadata', {})}


def transcribe_deepgram(audio_path: str) -> dict:
    """Transcription-only entry point, matching the signature of
    transcribe()/transcribe_groq() so it can be dropped in as a
    `transcriber` anywhere those are used."""
    return {"segments": transcribe_and_diarize(audio_path)["segments"]}


if __name__ == "__main__":
    import sys

    if not is_available():
        raise SystemExit("DEEPGRAM_API_KEY is not set -- add it to .env")

    path = sys.argv[1]
    print(f"Sending '{path}' to Deepgram ({DEEPGRAM_MODEL}, diarize=true)...")
    import time

    started = time.time()
    result = transcribe_and_diarize(path)
    elapsed = time.time() - started

    speakers = sorted({t["speaker"] for t in result["turns"]})
    total = max((t["end"] for t in result["turns"]), default=0.0)
    print(f"\n{elapsed:.1f}s for {total:.0f}s of audio "
          f"({total / elapsed:.1f}x real time)" if elapsed else "")
    print(f"{len(result['segments'])} segments, {len(speakers)} speaker(s): {speakers}\n")
    for segment in result["segments"][:25]:
        mins, secs = divmod(int(segment["start"]), 60)
        who = f"SPEAKER_{int(segment['speaker']):02d}" if segment.get("speaker") is not None else "?"
        print(f"  [{mins:02d}:{secs:02d}] {who:11} {segment['text'][:70]}")
