# AssemblyAI evaluation — 30 September 2026

AssemblyAI is available in the Meet app's transcription selector as an English test option. The hosted comparison below is complete. Deepgram remains the default pending listening review; no measured accuracy advantage is claimed.

## Hosted comparison completed

The user supplied a key; its unambiguous setting-name mismatch was corrected without displaying its value. Universal-3.5 Pro successfully transcribed all four tracks across the 30-second conversation and three-minute presentation. Deepgram results were reused from caches matching the exact same WAV checksums. No vocabulary hints or text corrections were used.

| Recording | Track | AssemblyAI upload + processing |
| --- | --- | --- |
| Three-minute presentation | TRACK_01 | 139.17 seconds |
| Three-minute presentation | TRACK_02 | 104.14 seconds |
| Thirty-second conversation | TRACK_00 | 25.95 seconds |
| Thirty-second conversation | TRACK_01 | 23.61 seconds |

The outputs read more coherently in several places: AssemblyAI returns “go-to-market” versus Deepgram's “go through market”, and “running a business” versus “random business”. Both misrecognize the product name, and AssemblyAI still has questionable wording in the short prompts. Fluency alone is not evidence of correctness. The camera request and “that's cute / that's very nice” remarks are consistent with the user's earlier listening confirmation, but no full corrected reference or word-error rate is available. Cached Deepgram timings cannot be compared with fresh AssemblyAI timings.

Listen and compare at http://127.0.0.1:5055/report/assemblyai_comparison_2026-09-30. Raw comparison files are in each recording's `assemblyai_comparison/` directory. `benchmark/render_asr_comparison.py` regenerates the local page.

A separate complete report was generated from AssemblyAI's three-minute transcript and the existing scoped human speaker labels: http://127.0.0.1:5055/report/assemblyai_validation_2026-09-30. It contains both named participants and a summary; decisions/tasks remain empty for this presentation, and named visual engagement remains unavailable. The original report is unchanged. Recommendation: try AssemblyAI in the next live test, subject to listening review of these outputs. Automatic Meet identity is a separate acceptance gate.

## Integration

The adapter uses the prerecorded upload/submit/poll API with explicit model `universal-3-5-pro` and English. It converts word timestamps from milliseconds to seconds, retains punctuation and gaps, and fits the existing report pipeline. It requests no diarization or other add-ons: separate bot tracks already exist, and provider speaker letters are not verified Meet identities. No changes were made to face analysis or Meet name evidence.

Completed transcription caches include the provider/model configuration and audio checksum. A saved job ID allows polling to resume after a timeout without uploading/submitting again. Provider failures remain explicit; selecting AssemblyAI never silently switches to another transcription service. Six new mocked HTTP/normalization tests pass; all 38 project regressions pass. These are integration tests, not a live AssemblyAI quality comparison.

## Run the comparison

Add `ASSEMBLYAI_API_KEY` to the project's local `.env` without sharing it in chat. The adapter reads this file when called. Obtain a key from the [AssemblyAI dashboard](https://www.assemblyai.com/dashboard/).

```powershell
& "$env:USERPROFILE\venvs\meeting-analyzer\Scripts\python.exe" benchmark/compare_assemblyai.py bot/_captures/1790512123_1f2e83 --dry-run
& "$env:USERPROFILE\venvs\meeting-analyzer\Scripts\python.exe" benchmark/compare_assemblyai.py bot/_captures/1790512123_1f2e83 --allow-cloud
```

The comparison uploads the timed recording to AssemblyAI; it reuses Deepgram's checksum-matched cache when present. Otherwise Deepgram also receives the same WAV. Results go into that capture's `assemblyai_comparison/comparison.md` and `.json`. The accepted report and speaker review are not overwritten. Compare omissions, invented/repeated speech, names, punctuation and overlap; elapsed times for cached results are not provider latency measurements. A corrected reference is needed for word-error-rate scoring.

After choosing a provider, select it in the app and rebuild the saved meeting to apply it to the primary report. The hosted test above uses a separate report to preserve the original.

Before the key was supplied, the restarted app was verified in Chrome: AssemblyAI was selectable, its setup check correctly reported missing transcription configuration, and no JavaScript errors were reported. Screenshot: `reports/assemblyai_setup.png`. The initial comparison dry run identified TRACK_01/02 from the 181.909-second saved call and uploaded nothing. The subsequent authorized hosted runs are documented above.

## Sources checked

- [Prerecorded API parameters](https://www.assemblyai.com/docs/pre-recorded-audio/api-reference/transcripts/submit): current model identifier and timestamped output.
- [Speaker diarization](https://www.assemblyai.com/docs/pre-recorded-audio/label-speakers): generic speaker labels require separate identity evidence.
- [Pricing](https://www.assemblyai.com/pricing/): Universal-3.5 Pro prerecorded transcription listed at $0.21 per audio hour; optional diarization adds $0.02/hour. Transcribing multiple separate tracks bills their combined audio duration, not just meeting duration. Check current account pricing/credits before a larger run.
