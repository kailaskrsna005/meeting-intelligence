# Course demonstration notes

**Updated 2026-10-12:** The home screen now uses desktop capture without a bot.
The description below is the preserved bot fallback. For the current demo,
read `DESKTOP_WORKFLOW_2026-10-12.md` and open `/static/viva-guide.html` in the app.
The desktop path uses manual speaker/turn review and confirmed stable tile
intervals; automatic meeting-UI speaker naming is not implemented there.

## What to demonstrate

The app joins a Google Meet, records received audio and sampled camera frames, then produces a timestamped transcript, summary, decisions, assigned tasks, unresolved topics, speaking statistics and per-person visual engagement when adequate named observations exist. Show the saved evidence and quality notes alongside the report.

## How it works

1. Playwright joins through a dedicated Chrome profile with the bot's microphone/camera muted. Browser hooks observe Meet's decoded playback outputs. PCM chunks retain timestamps and silence; missing samples are padded and their coverage is reported.
2. Audio output slots are transport channels, not people. ASR runs separately on their recordings. Names come from time-scoped source metadata or conservative caption-text matching. Ambiguous speech stays unknown. Optional human listening labels apply only to that recording.
3. Camera frames are associated with known Meet participant IDs through stream metadata or participant-owned video elements. Conflicting identity abstains. MediaPipe runs locally to detect a single face and estimate yaw/pitch. Sustained head orientation and observation coverage produce the visual signal.
4. Structured LLM extraction produces summary, decisions, tasks with optional owner/due date, and pending topics. Long transcripts are processed in bounded chunks and their findings reconciled. The default app uses a combined schema-constrained extraction; separate legacy extraction modules also exist. Do not describe the default as three independent agents.
5. The aggregator renders HTML, Markdown and JSON plus the transcript and evidence files. Unavailable vision, unknown identities and incomplete transcription are explicit.

## Course mapping

| Area | Implemented work | Evidence to present |
| --- | --- | --- |
| Computer vision | Face landmarks, transformation matrix, yaw/pitch, temporal smoothing and coverage | Named frame observations and engagement time series from an accepted camera-on test |
| Language models | Timestamped ASR, schema-constrained extraction, transcript chunking and reconciliation | Transcript, structured decisions/tasks, unresolved topics and generated-speech integration |
| Integration | Browser capture, synchronized timestamps, identity evidence and report aggregation | Saved capture manifest, analysis evidence, validation checks and regression results |

## Honest limitations

Head orientation measures visible behavior, not mental attention. Looking away can be part of participating. Missing faces are unavailable, not inattentive. Speaking time uses ASR spans and is approximate; overlap is only an interruption candidate. Meet's private browser/protocol behavior can change. Two-person test success does not establish performance for large meetings. Hosted speech and text providers are optional/configured dependencies, and the report should be reviewed for recognition errors.

The contribution is combining evidence from audio, visual observations and structured text extraction in one auditable local workflow. Avoid unsupported claims that all other meeting products are audio-only or that face orientation proves attention.
