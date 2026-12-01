"""Attaches a speaker label to transcribed text, by finding which
diarization turn overlaps each *word* -- not each whole Whisper segment.

Whisper segments text by pauses, not by speaker; if two people talk with
no real gap between them, Whisper can merge both of their lines into one
block. Assigning a speaker to the whole block then forces it onto
whichever speaker happens to have the most overlap, silently
misattributing the other person's words. Word-level assignment, then
regrouping consecutive same-speaker words, avoids that.
"""


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _best_speaker_for(start: float, end: float, diarization_turns: list[dict]) -> str | None:
    best_speaker, best_overlap = None, 0.0
    for turn in diarization_turns:
        overlap = _overlap(start, end, turn["start"], turn["end"])
        if overlap > best_overlap:
            best_overlap, best_speaker = overlap, turn["speaker"]
    return best_speaker


def assign_speakers_to_segments(transcript_result: dict, diarization_turns: list[dict]) -> list[dict]:
    """Returns [{"start", "end", "text", "speaker"}, ...], one entry per
    contiguous same-speaker stretch of words (not one entry per Whisper
    segment -- a single Whisper segment can split into several of these
    if it turns out to span a real speaker change).
    """
    words = []
    for seg in transcript_result["segments"]:
        seg_words = seg.get("words")
        if seg_words:
            words.extend(seg_words)
        else:
            # no word-level timestamps available -- fall back to treating
            # the whole segment as one "word" (old, coarser behavior)
            words.append({"word": seg["text"], "start": seg["start"], "end": seg["end"]})

    chunks: list[dict] = []
    for w in words:
        speaker = _best_speaker_for(w["start"], w["end"], diarization_turns)
        text = w["word"]

        if chunks and chunks[-1]["speaker"] == speaker:
            chunks[-1]["end"] = w["end"]
            chunks[-1]["text"] += text
        else:
            chunks.append({"start": w["start"], "end": w["end"], "text": text, "speaker": speaker})

    for c in chunks:
        c["text"] = c["text"].strip()
    return chunks
