# Independent-use audit — 18 October 2026

Status: offline preparation and saved-data checks completed; final live acceptance pending.

## Evidence obtained

- Simplified primary dashboard supports 3/5/10 minutes. Browser inspection verified
  saved report embedding, transcript and full report links. Completion polling is
  covered by a controller test; this does not simulate Google Meet admission.
- Production BotManager._analyze replay completed using a copied real bot capture
  and saved transcription/extraction responses, with network connections disabled.
  Evidence: reports/independent_use_validation_2026-10-18/replay.json.
- All 569 original capture files remained byte-identical after that replay.
  Source hashes are saved beside the result. Source recordings were not modified.
- Replay exports and transcript timing checks pass. The old recording still has
  89% minimum received-sample coverage and insufficient usable camera frames;
  replay cannot recover audio/video never captured.
- New-frame CV classifier evaluation: 23/24 AI-reference agreement, 16/17 accepted
  predictions agree. Same people/call; not independent human ground truth.
- Added automatic local setup preflight including Jev/OpenRouter configuration.
  This checks presence/dependencies, not remote credit balances or valid sign-in.
- Added prominent stale-report notice after changing speaker labels.
- Exposed guarded summary/decision/task/deadline editing in the bot dashboard.
  Browser inspection confirms fields populated from a saved real report. A temporary
  fixture API test verifies save, original preservation, busy/stale rejection and
  approval invalidation after speaker-review changes; no real report was approved.
- Restarted verified idle server and inspected new UI. All recording modes were
  idle before restart. Current server process runs from the project virtualenv.

## Recovery, exports and final checks

- Production API exercised on the isolated saved copy: injected rebuild failure,
  previous report preservation, successful retry, review save, stale edit rejection,
  six downloads, two audio playback routes, review persistence after manager restart.
  Evidence: owner_api_checks.json. The worker boundary was substituted for this
  offline API replay; worker timeout termination is separately unit-tested.
- Rebuild now archives the previous export under each capture's report_history.
  Failure preservation and archive contents are tested. Dashboard displays missing
  deliverables and stale-name warnings prominently and bounds requests to 15 seconds.
- Final offline regression run: 96 Python tests and 12 JavaScript tests pass;
  134 Python source files parsed. These tests do not measure ASR accuracy or prove
  Google Meet's current live behavior.
- Running app restarted with current backend; local readiness checks all pass.
  Browser inspection verified saved report and editable fields; no actual meeting
  report was manually approved or altered during validation.
- Consolidated evidence is saved in reports/independent_use_validation_2026-10-18.

## Final live meeting acceptance gate

1. Owner launches app without assistant, pastes a new active Meet link, chooses
   three minutes, clicks Join & record. Bot opens its dedicated profile, requests
   admission automatically, posts recording notice and starts timer after admission.
2. Owner participates in normal browser on same laptop with headphones; another
   person joins from another device. Verify no echo/duplicate playback and audible
   recording of both people. Do not use the bot profile as the human participant.
3. Each speaks separately, then briefly overlaps. Verify transport tracks and named
   transcript against the speakers; names must not be guessed where ambiguous.
4. Both cameras stay on. Each deliberately turns sideways/downward briefly, then
   faces forward. Verify nonblack named camera samples and report image gallery;
   compare timestamps and people. These cues do not establish mental attention.
5. Say an explicit decision and task with owner/deadline, plus a tentative idea.
   Verify summary, task/deadline and decision are supported; tentative idea must not
   become a confirmed commitment.
6. Let timer expire. Verify automatic leave, bounded processing, report appearance,
   download and return to dashboard; inspect live CPU/memory and responsiveness.
   Confirm recordings survive app restart. If name mapping fails, record that as
   unresolved rather than treating manual assignment as automatic success.

This gate validates external Meet behavior, fresh provider responses and current
devices. Saved replays cannot prove it. The app must expose useful failure messages
and preserve data when any dependency fails.
