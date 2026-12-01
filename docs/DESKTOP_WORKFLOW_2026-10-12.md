# Desktop workflow and deadline readiness — 12 October 2026

Target: a stable, explainable course demonstration by Tuesday 13 October, evening (India time). The app defaults to desktop recording at `/`. The existing Meet bot remains at `/bot`; the original mixed-file screen recorder remains at `/legacy`.

## Delivered

- Start/stop desktop recording with a duration cap and selected monitor. No new Meet participant. Uses Windows default microphone and output loopback; headphones are recommended. Whole-monitor screenshots every two seconds, capped to 1600 pixels wide.
- Separate original `mic.wav` and `remote.wav`, first-sample offsets, frame timestamps and a capture manifest. Original audio is never deleted during report generation.
- Capture and report workers run separately from Flask, below normal priority, with numerical-library thread limits. No speech or vision model runs during capture. Audio queues are bounded; overflows or stalled devices fail explicitly.
- Hosted AssemblyAI diarization/transcription on each channel. Whole-file processing avoids cross-chunk identity drift. Both channels retain anonymous voice clusters because a shared microphone can contain multiple people. No automatic local heavyweight ASR fallback.
- Four-minute per-track transcription limit with saved resumable provider jobs; overall transcription and report worker deadlines. Windows timeout cleanup targets the owned worker tree, including venv launcher children. Graceful app exit requests recording stop and retains the session.
- Review UI: seek into source audio, name an entire cluster, correct individual names and text, remove echo by clearing duplicated text. Timings are preserved. The report is built from reviewed rows; review and extraction results are saved for retry.
- Optional visual review: inspect sampled frames, select a person's tile, and confirm the interval where that identity and layout stayed fixed. Local MediaPipe head pose accepts exactly one face per crop. No automatic facial identity is claimed. Coverage and unavailable measurements are explicit.
- HTML, JSON, Markdown and text outputs, with downloads and evidence. Summary task extraction now consolidates a proposed task followed by acceptance instead of emitting duplicate ownerless tasks.
- Plain-language, offline viva guide at `/static/viva-guide.html`: architecture, PCM/audio, diarization/identification, timestamping, face landmarks/pose, coverage, LLM/schema limits, process supervision, evaluation metrics, privacy, contribution, limitations and a demo script.

## Evidence and what it establishes

1. Regression suite: 51 tests passed before final polishing; final run recorded in the completion notes. Tests include channel separation, initial offset alignment, cache reuse, review validation, report generation, path confinement, origin protection and mode switching.
2. Real local hardware capture: `desktop_sessions/hardware_smoke_1791751288/validation.json`. About 10 seconds captured; two WAVs and five screen images; worker exited successfully. Full worker-tree peak working set 85.4 MB, observed CPU time 2.28 seconds over 11.89 seconds wall time. This is a short local measurement, not a long-meeting stress benchmark. The earlier 6.9 MB reading measured only a venv launcher and is explicitly marked invalid.
3. Real AssemblyAI and Groq/Gemini integration on fictional synthesized speech: `desktop_sessions/synthetic_validation/validation.json`. Checks summary, release-on-Friday decision, exactly two distinct tasks, Bob/testing/Thursday, Alice/slides/Friday, pending topic and unavailable visual data. This verifies integration, not accuracy on real mixed meetings. Cached replays make this a repeatable demo fallback.
4. Saved real-frame local inference: `reports/desktop_visual_validation.json`. 14 sampled frames yielded 14 single-face pose observations; no identity verified. Skipping MediaPipe's optional TensorFlow documentation import reduced observed processing/import time from 68.34 seconds to 4.66 seconds on the same sample. TFLite inference still runs; the full TensorFlow module was not loaded. This does not validate attention or face identity.
5. Browser: desktop home opens; bot-mode switch and return work; saved synthetic review loads; Build reviewed report completes through the live Flask API; no browser console errors observed.

## Remaining acceptance gate

Face-association follow-up: the report now explicitly includes a speech-to-face
association table, `face_association.json` (turn IDs, names, time bounds, frame
paths and provenance), and `engagement.json`. Conflicting overlapping tile
assignments are rejected. With screen frames available, the review UI enables
Include face association by default and requires a confirmed tile for every
reviewed name. Users can explicitly choose an audio-only report instead. This is
still manual name-and-tile identity confirmation, not automatic biometric
recognition. Sparse two-second frames may miss short speech turns; those are
marked separately from observed links. Three-person report integration and
abstention cases are covered by tests; the expanded suite has 54 passing tests.

One new 3-person call is required to verify end-to-end capture quality and labels with actual meeting audio. Use the viva guide's three-minute script. Confirm every person's test sentence appears once, no speech is missing, reviewed names and tasks are correct, and tile identity stays fixed during any scored visual interval. Observe the laptop while recording and measure actual report latency. An old four-person recording still produced only two diarization clusters with AssemblyAI; we have not erased that failure or claimed automatic diarization solved it.

Automatic Meet-UI name attribution, automatic echo removal, dynamic tile identity tracking, and a complete silent-attendee roster are not implemented in this desktop release. Manual review is the practical deadline workflow. Hardware clock drift over long recordings remains unvalidated. The app should not be presented as unattended, fully automatic identity recognition or mental-attention measurement.

## Reproduction

Use the project virtual environment. Run `python -m unittest discover -s tests -p 'test_*.py'` for offline regression tests; `python benchmark/validate_desktop.py --allow-cloud` for synthetic cloud integration; `python benchmark/validate_desktop_visual.py` for local saved-frame pose inference. `python benchmark/validate_desktop_hardware.py` records microphone, output audio and screen locally for ten seconds; it performs no cloud uploads.

Launch with `start_app.bat`. Leave its server running during recording. If another mode is busy, finish it before switching. On service failure, select the saved session and retry transcription or report generation. Use the saved synthetic report only as a clearly identified generated-speech demonstration.
