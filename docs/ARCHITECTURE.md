# Architecture

Current bot path (2026-09-26): `bot/track_capture.py` injects capture before
navigation, writes timestamped PCM plus metadata/video samples, then
`bot/analyze_capture.py` transcribes, attributes words by time-specific source
metadata, analyzes named video samples, and generates all report formats.
`--analyze` enables automatic reporting. See `FIXES_2026-09-26.md` for tests and
the required live Meet validation. The recording path below remains available.

One recording goes in. One report comes out. Everything below is how.

```
  session_*.mp4  (screen video + mixed audio, from app/ or live/)
        |
        +---------------------------+---------------------------+
        |                           |                           |
    AUDIO PATH                  VISION PATH                 SCREEN PATH
    who said what              who is visible              what is on screen
        |                           |                           |
        +---------------------------+---------------------------+
                                    |
                            aggregator/build_report.py
                                    |
                            output/report_generator.py
                                    |
                          report.md  +  report.html
```

---

## The three paths

### Audio — "who said what"

| Step | Module | Notes |
|---|---|---|
| Transcribe + diarize | `audio/transcribe_deepgram.py` | **Preferred.** One call returns text *and* speaker labels |
| Transcribe only | `audio/transcribe_groq.py` | Fallback. Hosted Whisper, ~40x real time |
| Transcribe only | `audio/transcribe.py` | Last resort. Local Whisper, ~4x SLOWER than real time |
| Diarize | `audio/diarize.py` | pyannote. Only runs if Deepgram didn't already |
| Interruptions | `audio/interruptions.py` | Overlapping turns |

Selection is automatic in `main.run()`: Deepgram if its key is present,
else Groq, else local. Falls back rather than failing — a missing key
means slower, never no report.

**Observed failure:** on one mixed loopback recording, both diarizers returned
about two speakers from a four-person call. This is not a universal capture
limit; mono diarization can identify more than two people. Use a labeled test
to distinguish capture degradation from attribution/model errors.

### Vision — "who is visible, and are they attending"

| Step | Module | Notes |
|---|---|---|
| Detect faces | `vision/face_detect.py` | BlazeFace, multi-scale tiling |
| Identify faces | `vision/face_identity.py` | DeepFace embeddings, exclusive per-frame assignment |
| Hold identity cheaply | `vision/layout_anchors.py` | Identity resolved once per layout epoch, then carried by tile position |
| Link voices to faces | `vision/speaker_face_linking.py` | The main pass. Also produces mouth, presence, head pose |
| Who is speaking | `vision/active_speaker.py` | Reads Meet's active-speaker border |
| Attention | head pose, computed in the linking pass | Yaw/pitch from the same landmarker call |

All of it runs in **one pass** over the video. Face detection plus
embedding is the most expensive thing in the project, so everything that
needs a face crop shares that work.

### Screen — "what is happening on screen"

| Step | Module | Notes |
|---|---|---|
| Screen shares | `vision/presentation.py` | Detects the layout change, not the content |
| Who is present | `vision/roster.py` | **Vision LLM.** Names, camera on/off, who presented |

---

## What the roster is

`vision/roster.py` asks a vision model to look at a frame and report who
is in the call:

```json
{
  "participants": [
    {"name": "Anupam Bagchi", "camera_on": false, "is_presenting": true},
    {"name": "Jordan Lee", "camera_on": true},
    {"name": "Alex",  "camera_on": true}
  ],
  "screen_is_shared": true,
  "has_picture_in_picture": false
}
```

It exists because neither other path could answer the question.
Diarization found 2 speakers where 4 people spoke. The camera-off
presenter had no face, so CV could not see him at all. Both are
questions about *what the screen means* rather than where pixels are,
which is what a vision model is good at.

Used for two things:
1. The **"Who was in the meeting"** section, including the honest note
   when more people were present than voices could be separated.
2. Putting **real names** on measured rows, via
   `match_roster_to_people()` — which refuses when the pairing is
   ambiguous, because a wrong name on attention statistics is worse than
   no name.

**Cached** as `session_*.roster.json` beside the recording. A finished
meeting's roster cannot change, so it is read once, ever.

---

## Provider allocation, and why

| Provider | Used for | Why |
|---|---|---|
| **Deepgram** | Transcription + diarization | One call, ~15-30x real time |
| **Groq** | All text LLM work (`llm/`) | Generous limits |
| **Gemini** | **Vision only** (the roster) | The only provider here with vision |

Gemini's free tier is **20 requests per day**. Since it is the only
source of vision, it is reserved for the roster; Groq handles text.
Spending that quota on text extraction is what exhausted it and left the
roster unreadable.

---

## The LLM layer

`llm/combined.py` extracts decisions, action items and pending topics in
**one** schema-constrained call. `decisions.py` / `action_items.py` /
`summary.py` remain as the per-question fallback and as the way each is
tested in isolation.

`llm/client.py` handles provider order and retries. Only returns None
when everything failed, which the caller reports as "manual review
needed" rather than crashing.

---

## Entry points

| You run | It does |
|---|---|
| `start_app.bat` | The app: record -> stop -> report (`app/server.py`) |
| `main.py <file>` | Analyse an existing recording |
| `start_live.bat` | Live capture with a transcript popup (`live/fast_lane.py`) |
| `live/replay.py <file>` | Replay a recording through the live pipeline |
| `benchmark/evaluate_*.py` | Score diarization against AMI ground truth |

`app/session_manager.py` owns recording/analysis state; `app/server.py`
is only HTTP. One session at a time — two captures would fight over the
audio device.

---

## Honest limits, all measured

- **Two speakers detected in one four-person recording by Deepgram and pyannote.** This is an observed failure, not a universal two-speaker limit. AssemblyAI diarization is being evaluated separately.
- **Face identity over-segments**: 6 ids for 4 people on the test clip.
- **Attention accuracy is unvalidated** — no ground truth exists for it.
  Coverage and abstention are the mitigation, not a solution.
- **Screen-share detection** validated on one recording, one platform.
- **Roster is non-deterministic** and needs network; everything
  downstream works without it.
- **The app records its own window** if left on the captured screen.
