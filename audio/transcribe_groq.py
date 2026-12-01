"""Groq's hosted Whisper -- used for live mode's transcription step
instead of local Whisper (transcribe.py).

Confirmed by direct measurement (see PROGRESS.md): local medium.en took
~3 minutes to transcribe a 44s clip -- roughly 4x SLOWER than real time
on this CPU-only machine. Model caching (see transcribe.py) removes
reload overhead between chunks, but does nothing for inference time
itself -- live mode would still fall further behind meeting time with
every chunk. Groq runs Whisper on their own hardware, well faster than
real-time, which is what live mode actually needs; local Whisper stays
the default for upload mode, where a few minutes of processing on a
pre-recorded file is a non-issue (see PROGRESS.md's "quality over
purity" framing for cloud vs. local generally).

Returns the exact same shape transcribe.py's transcribe() does --
{"segments": [{"start", "end", "text", "words": [...]}]} -- so
aggregator/align_transcript.py and main.py's _build_chat_transcript()
work completely unchanged regardless of which backend produced the
transcript. Only one synthetic segment wrapping all words, rather than
trying to reconstruct Whisper's own segment boundaries -- align_transcript.py
only ever flattens segments back into a word list anyway, so real
segment boundaries aren't needed downstream.
"""

import os
import tempfile

from dotenv import load_dotenv
from groq import Groq

from extract_audio import extract_wav

load_dotenv()

GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        # Explicit timeout and retries. A real session died to a single
        # SSL handshake timeout: the default client gave up and the
        # exception propagated all the way out, ending the meeting
        # capture. Transcription is a network call in the middle of a
        # live recording, so it must expect to fail sometimes.
        _client = Groq(
            api_key=os.environ["GROQ_API_KEY"].strip(),
            timeout=45.0,
            max_retries=3,
        )
    return _client


def transcribe_groq(audio_path: str, model: str = GROQ_WHISPER_MODEL) -> dict:
    client = _get_client()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        extract_wav(audio_path, wav_path)
        with open(wav_path, "rb") as f:
            response = client.audio.transcriptions.create(
                file=(os.path.basename(wav_path), f.read()),
                model=model,
                response_format="verbose_json",
                timestamp_granularities=["word"],
            )
    finally:
        os.remove(wav_path)

    # response.words is a list of plain dicts (confirmed against the real
    # API -- not nested objects like the top-level response fields are),
    # but handle both shapes defensively in case the SDK changes this.
    def _word_dict(w):
        if isinstance(w, dict):
            return {"word": w["word"], "start": w["start"], "end": w["end"]}
        return {"word": w.word, "start": w.start, "end": w.end}

    words = [_word_dict(w) for w in (response.words or [])]
    # Local Whisper's word tokens come with a leading space baked in
    # (openai-whisper's own convention); Groq's don't. aggregator/
    # align_transcript.py concatenates consecutive same-speaker words
    # directly (chunks[-1]["text"] += text), relying on that convention --
    # without it, Groq-sourced transcripts run every word together with no
    # spaces. Confirmed on real output (chunked replay test) before this
    # fix. Add the leading space here so both backends produce the same
    # shape downstream, rather than making align_transcript.py backend-aware.
    for w in words:
        w["word"] = " " + w["word"].strip()
    text = (response.text or "").strip()
    end = words[-1]["end"] if words else 0.0

    return {
        "text": text,
        "segments": [{"start": 0.0, "end": end, "text": text, "words": words}],
    }


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    print(f"Transcribing '{path}' via Groq ({GROQ_WHISPER_MODEL})...")
    result = transcribe_groq(path)
    print(f"\n--- Transcript ({len(result['segments'][0]['words'])} words) ---\n")
    print(result["text"])
