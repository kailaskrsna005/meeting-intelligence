# Bot-free evaluation — 2026-10-12

The user requested a simpler Wispr-style recorder and is open to paid diarization.

## Findings from the project

- Deepgram and pyannote each detected two speakers in a reported four-person call, `live/session_recordings/session_1790071550.mp4`. The historical claim that mono loopback has a two-speaker ceiling is incorrect. That interpretation has been flagged in the old notes.
- The existing recorder already records mic and system audio separately, but `SessionManager.stop_recording()` mixes them into an MP4 and deletes the separate source tracks on success. A revised bot-free pipeline should retain and analyze them separately.
- Earlier AssemblyAI comparisons transcribed isolated bot tracks with `speaker_labels=False`; they did not test AssemblyAI diarization.
- Full-recording processing avoids the old short-chunk speaker-label continuity problem. It does not guarantee accurate overlap handling or names.

## Implemented experiment

`audio/transcribe_assemblyai.py` now accepts `diarize=True`, preserves anonymous per-word labels, and splits segments on speaker changes. Missing labels remain UNKNOWN. Bot calls retain their original default behavior. Diarization has a separate resumable-job identity.

`benchmark/try_botfree.py RECORDING --allow-cloud` extracts a full mono recording, submits it to AssemblyAI Universal-3.5 Pro with automatic speaker count, and caches a readable timestamped transcript in `reports/botfree_evaluation`. No asserted participant count is supplied to manufacture four clusters. Review turns by listening before claiming accuracy.

## Proposed simple application flow

## Actual test result

With explicit user approval, AssemblyAI processed the original recording on 2026-10-12. It returned **2 anonymous speaker clusters, 755 words and 98 segments**, so this trial does not resolve the reported four-person separation failure. Output: `reports/botfree_evaluation/e62c51f6bf207ec8/transcript.md`. There is no manually labeled turn reference for a DER calculation. Do not call two clusters a successful four-speaker result.

The provider returned 14 zero-duration word timestamps. The experimental diarization mode preserves these words and marks their timing uncertain instead of inventing durations; the original bot adapter remains strict. Seven mocked adapter tests pass, including speaker switches, unknown labels and cache/job mode isolation. No live desktop capture has been validated in this trial.

This result favors combining separate mic/system capture with time-aligned meeting UI evidence; changing ASR provider alone has not solved the problem. The next capture implementation must preserve both original tracks instead of deleting them after muxing, and validate clock alignment and echo handling.

### Proposed user flow

Join Google Meet yourself → Start recording → Stop → confirm speaker names → report.

1. Preserve local microphone and system audio separately. Headphones reduce remote speech leaking into the local mic; shared-room microphones cannot be assumed to contain only the owner.
2. Transcribe the local microphone separately; diarize the full remote recording after stopping. Retain capture timing for merging both timelines.
3. Use time-aligned Meet UI evidence for names when reliable; otherwise offer one short playback per anonymous speaker for manual naming. A roster alone cannot identify a voice.
4. Capture visible meeting tiles for the CV deliverable. Camera-off or hidden participants get unavailable visual evidence, never a zero attention score. Head orientation measures visible behavior, not mental attention.
5. Keep the bot path available until a real multi-person desktop recording passes review. This experiment does not switch the app default or claim desktop acceptance.

## Sources

- [Wispr transcript and naming](https://docs.wisprflow.ai/articles/4091106439-The-live-transcript-in-Notetaker): microphone/system-audio separation in live labels, supported meeting UI requirements, manual renaming and ambiguity limits. Its exact diarization model is not disclosed here.
- [AssemblyAI speaker diarization](https://www.assemblyai.com/docs/pre-recorded-audio/label-speakers): optional speaker labels for prerecorded audio.
