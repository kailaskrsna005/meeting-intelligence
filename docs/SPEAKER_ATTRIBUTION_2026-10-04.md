# Automatic speaker attribution — 4 October 2026

Implemented and locally verified. Live Google Meet automatic naming and named
camera observations still require a camera-on acceptance call.

## Fixes

- Receiver identity monitoring now runs independently of audio recording. Meet's
  decoded `neteq-processor` output can replace silent native receiver audio
  without losing receiver source/activity observations.
- Capture samples fresh RTP contributing/synchronization sources every 250 ms.
  Source IDs are resolved against the roster/source map **at observation time**,
  so a final source-map update cannot rename earlier speech.
- An optional DOM adapter reads explicit `data-is-speaking="true"` markers under
  participant-ID elements. This selector is experimental until observed on the
  next live call. It never interprets tile order, colored borders or face likeness.
  Unsupported layouts supply no DOM evidence. Unknown sources, excluded bot or
  presentation identities, multiple participants and conflicting signals abstain.
- Every stored audio chunk now includes its RMS level. The offline matcher uses
  adjacent agreeing activity samples no more than 600 ms apart, at least 90%
  chunk coverage, and exactly one audible captured track (RMS >= .005).
  It does not propagate a name across an entire playback slot or into silence.
- Existing explicit stream metadata remains the first choice. Captions can
  resolve remaining unknown utterances; disagreement with automatic audio names
  now produces UNKNOWN. Scoped human listening labels retain explicit provenance.
- Utterances record their track and identity source. Analysis evidence contains
  timeline acceptance/rejection counts and speech-to-face links using the same
  participant ID and only face samples inside each utterance's time interval.
  Camera-off/missing samples remain unavailable. Frame paths identify the evidence.
- The app shows named speaker-signal counts during capture. Quality checks mark
  inferred timeline/caption identity for listening review, even at 100% coverage.
- Timestamp indexes bound per-word lookups instead of rescanning the whole call.

This associates speech with a **meeting participant/device**. Multiple people at
one microphone are not individually identified. Camera observations measure
visible head orientation; they do not prove internal attention or comprehension.

## Validation

- 46 unit regressions passed, including transport reassignment, stale/missing
  observations, overlapping audio, duplicate samples, metadata changes,
  caption disagreement, automatic report naming, and face/time mismatch.
- Real Chrome generated-audio test passed with simulated RTP participants. The
  receiver is deliberately registered after neteq playback starts. One playback
  slot maps first to Fixture A, then Fixture B, with silence retained. Eight
  chunks obtained timeline names in the successful run.
  Evidence: `bot/_captures/playback_smoke_1791126321364546100/smoke_validation.json`.
  The initial test exposed a fixture startup-timing assumption; tone/silence is
  now triggered explicitly after browser setup. No Google account was used.
- Local replay of saved captures `1790512123_1f2e83` and `1790449529` used exact
  SHA-256-matched ASR inputs and cached extraction, with **zero cloud calls**.
  Human labels still name 13/13 and 7/7 utterances respectively. Automatic-only
  replay names zero because those historical captures lack this new telemetry;
  no names were fabricated or inferred from the user's earlier track labels.
  Replay summaries are reused from the old report, explicitly marked as such.
  Results: `reports/speaker_attribution_validation/`.
- App browser verification passed on localhost:5055: meeting controls and saved
  recordings loaded, no browser errors were reported, and a browser-only status
  simulation rendered `8 named speaker signals`. Screenshot:
  `reports/speaker_attribution_validation/app.png`. No meeting was joined.

Reproduce locally using the project's Python environment:

```powershell
python -m unittest discover -s tests -p 'test_*.py'
python tests/smoke_playback_capture.py
python benchmark/validate_speaker_attribution.py bot/_captures/1790512123_1f2e83 --output-dir reports/speaker_attribution_validation/three_minute
```

## Remaining live acceptance

Use the app's three-minute test with two people on separate devices, both cameras
on. Take turns, briefly overlap, pause, toggle one camera, and rejoin if practical.
Inspect named speaker signals, received captions and named video samples while
recording. Verify the resulting utterance identities by listening, particularly
at speaker changes and after rejoining. Check speech-face evidence against the
correct camera tile. Missing telemetry means further Meet adapter diagnosis is
needed; local fixture success is not a claim that live attribution is validated.

Architecture references: [Granola speaker tags](https://docs.granola.ai/help-center/taking-notes/speaker-attribution)
and [Recall's diarization modes](https://docs.recall.ai/docs/diarization).
