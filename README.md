# Meeting Intelligence

A Windows course-project app that captures Google Meet audio, produces timestamped transcripts, and drafts meeting summaries, decisions and tasks. When identity-linked video is available, it reports visible head orientation and coverage. It does not measure mental attention.

## About this repository

Course project for Fundamentals of Computer Vision: evidence-aware multimodal meeting intelligence. A Google Meet bot (Playwright + Chrome) records per-participant audio and camera tiles. Deepgram nova-3 transcribes, names are attached only from time-scoped evidence, MediaPipe measures head orientation locally, Jev gives a separate image-model opinion, and gpt-oss-120b (Groq, Gemini fallback) extracts cited decisions and tasks with a commitment audit.

**Kept local, not in this repository:** recordings and audio/video files, generated reports and validation outputs, browser profile, captures, desktop sessions, benchmark data, model files, logs, participant names (`names.json`) and `.env`. The `.gitignore` excludes them. To reproduce results you need your own recordings and API keys.

**Setup**

1. Python 3.11, Google Chrome and FFmpeg on PATH.
2. `py -3.11 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and add your own keys (Deepgram, Groq, Gemini, AssemblyAI; OpenRouter for Jev).
4. Download the MediaPipe Face Landmarker model to `vision/models/face_landmarker.task`.

## Running

Double-click `start_app.bat`, or run:

```powershell
.\.venv\Scripts\python.exe project.py doctor
.\.venv\Scripts\python.exe project.py serve
```

Open http://127.0.0.1:5055/. The server binds to localhost only. Keep it running until capture and analysis finish.

- **Primary — Meet bot `/` (also `/bot`):** paste the Meet link, choose a provider and duration, admit the bot, and wait for Recording. The recording timer starts after admission. The bot captures separate transport tracks and time-scoped identity evidence; tracks can change owners, so track numbers are never treated as permanent people.
- **Fallback — desktop diarization `/desktop`:** if the bot cannot join or you need to record without it, select Mixed-audio fallback. Join Meet yourself, use headphones, select the correct microphone and speaker output, and wait for Recording. The app saves your mic separately from mixed remote audio, then uses AssemblyAI diarization to separate the remote speakers. Review names and optional face-tile intervals, build the report, then confirm it before exporting.

Fallback is an explicit workflow switch before recording, not an automatic recovery of a failed bot capture. Both modes retain their saved recordings. Separate bot tracks reduce reliance on acoustic diarization; they do not guarantee correct transcription or participant names. Conflicting identity evidence remains unknown for review.

The two modes cannot record or analyze concurrently. Use the app for the supported supervised workflow. `start_bot.bat`, `main.py`, `streamlit_app.py` and `/legacy` are diagnostic or historical paths, not the presentation entry point.

## Installation and dependencies

Use Python 3.11 on Windows. `requirements.txt` records direct runtime versions from the tested environment; `requirements-legacy.txt` adds optional local Whisper, pyannote, DeepFace, TensorFlow and Streamlit experiments. The supported hosted-transcription workflow does not require those heavy models.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Enter your keys in `.env`. Desktop transcription needs AssemblyAI. Bot transcription uses the selected configured provider. Text extraction uses Groq with Gemini fallback. Do not commit `.env`, recordings, browser profiles or private reports. `.gitignore` excludes these files but is not a substitute for checking a distribution archive.

Bot mode uses installed Google Chrome and the existing signed-in profile at `bot/_bot_profile`. Never launch two bots with that profile. Local face analysis requires `vision/models/face_landmarker.task`. Groq/local audio conversion also requires the FFmpeg executable on PATH. `project.py doctor` checks local configuration without transmitting audio or testing account quota.
## Pipeline and code ownership

| Stage | Main modules | Responsibility |
|---|---|---|
| Web interface | `app/server.py`, `app/static/desktop.js`, `app/static/meet.js` | Validate requests, serialize mutations, expose progress and saved results |
| Job control | `app/desktop_manager.py`, `app/bot_manager.py`, `app/worker_runtime.py` | Enforce one job, supervise analysis processes, retain failures and caches |
| Bot capture | `bot/track_capture.py`, `capture_hook.js`, `capture_store.py` | Capture audio/video and identity evidence with timestamps |
| Desktop capture | `app/desktop_pipeline.py`, `app/audio_devices.py` | Record mic/output separately and sample the selected display |
| Transcription | `audio/transcribe_assemblyai.py`, `transcribe_deepgram.py`, `transcribe_groq.py` | Normalize provider output into timestamped words/segments |
| Identity | `bot/meet_metadata.py`, `speaker_timeline.py`, `caption_identity.py` | Resolve names from time-scoped evidence, abstain on conflicts |
| Local vision | `vision/engagement.py`, `vision/vision_runtime.py` | Detect a face and estimate yaw/pitch without cloud frame uploads |
| Findings | `llm/combined.py`, `llm/claim_evidence.py` | Extract candidates, check citations, audit commitments and withhold unsupported claims |
| Reports | `aggregator/build_report.py`, `output/report_generator.py`, `app/report_review.py` | Build consistent outputs and preserve review provenance |

Capture writes WAV files, a manifest, and local image samples. ASR timestamps are shifted by each track's recording offset before association. Bot identity joins use participant IDs and time; desktop face identity uses reviewed tile intervals. Missing evidence stays unknown or unavailable.

Transcription, diarization and name mapping are different tasks: transcription determines words; diarization groups similar voices into anonymous labels; mapping connects those labels or timed tracks to a participant. Neither an anonymous speaker label nor a detected face is automatically a person's name.

Reports begin as drafts. Exact transcript citations establish where wording came from, not that the audio was transcribed correctly. A separate model pass checks explicit decisions and accepted tasks. Missing citations, ambiguous agreement or failed verification withhold candidate commitments. Human review records approval, not independent factual verification. The desktop export revision changes when report or speaker-review data changes.

## Resource and failure behavior

- Recording avoids running speech/vision models. Desktop analysis and bot analysis run in separate low-priority processes with numerical libraries limited to one thread.
- Desktop transcription has a 550-second worker limit; desktop report generation has a 600-second limit. Bot analysis has a 900-second total limit. Timeouts stop the owned worker tree and retain recording/caches for retry.
- Text SDK requests use 45-second network timeouts and no hidden SDK retries. The application permits two attempts per provider. Network timeouts bound I/O operations; the process deadline bounds the full job.
- Extraction divides long transcripts into 18,000-character chunks. Reconciliation and commitment verification have larger bounded inputs. If full evidence exceeds the verification limit, commitments are withheld rather than silently truncating later reversals.
- Audio hashing, silence checks and bot cropping stream fixed-size blocks. Local face analysis samples frames rather than processing every video frame.
- Rendering finishes before existing report files are opened for writing. Filesystem write failures still require a retry; the multi-file report is not a database transaction.

## Tests and maintenance

```powershell
.\.venv\Scripts\python.exe -B project.py check
.\.venv\Scripts\python.exe -B project.py cleanup
.\.venv\Scripts\python.exe -B project.py cleanup --apply
```

`check` parses source files, runs Python regressions and the Node UI-controller tests, and saves logs under `reports/engineering_validation_2026-10-15/`. Node is needed for JavaScript tests, not to run the app. Tests use fixtures/mocks and do not contact cloud providers.
`cleanup` previews disposable Python bytecode; `--apply` removes only that bytecode within source folders. It excludes recordings, browser profiles, reports, models and historical experiments. Historical documents and benchmark scripts are retained as evidence, not presented as current instructions.

The saved recording replay is `benchmark/validate_identity_claims.py`. Without `--cloud` it uses saved extraction artifacts and local vision only. `--cloud` sends transcript text to the configured text providers. Saved audio/cloud comparisons are separate opt-in benchmark scripts.

## What is verified and what remains external

The test suite covers request validation, capture timing, conflicting identity evidence, reviewed names, local face-link joins, provider adapters, caches, claim guards, review/export invalidation and UI state handling. These tests verify software behavior, not real-world ASR or diarization accuracy.

Saved-call validation is available at `/static/identity-validation.html`, with a five-minute final bot script. The old bot recording has no usable automatic name/face metadata: correctly abstaining on it is not proof that a new live call will map names. Live acceptance must demonstrate correct names through turn changes, camera/layout changes, explicit tasks and a deliberately unaccepted proposal.

External limitations remain speech-recognition errors, diarization merges/splits, provider availability/quota and changing Meet interfaces. Application-side guards prevent those failures from silently becoming verified facts, but do not make model output perfect. Head pose remains a visible-orientation proxy.

For presentation and viva preparation, open `/static/viva-guide.html`. Historical comparisons and dated design notes remain in `docs/`, `reports/` and `benchmark/`.

## Jev per-person CV (2026-10-16)

Bot report generation now runs local face/head-pose analysis first, followed by experimental Jev 1.14 image classification through OpenRouter. Only identity-linked, nonblack frames with a single locally detected face are eligible. One eligible frame per person per two seconds is sampled. `OPENROUTER_API_KEY` is required; absent quota or provider errors leave classification unavailable. This uploads sampled camera images, not just text. Desktop mode is unchanged.

Results are separate from MediaPipe head pose and appear in the report as camera-facing percentages, never mental attention. Classifications below 0.8 confidence or marked uncertain/unavailable are excluded. A percentage requires at least five confident samples and 20% sampled-time coverage. Coverage estimates two-second bins and is not proof of continuous observation. Raw classifications, timestamps, and frame paths are in analysis_evidence.json. Responses are cached per image hash under analysis_cache/jev_v1. Runs stop after 120 requests, three failures, or a 120-second processing budget (plus the current bounded HTTP request).

Capture now attempts tiled layout, closes notice chat, checks named-frame pixels, and tries compositor screenshots of visible participant-owned video elements when canvas frames are black. Recovery is bounded to two additional layout attempts. The dashboard reports unavailable/black camera frames. No layout selector or screenshot fallback can recover video that Meet does not deliver; a live screen-share test remains necessary.
