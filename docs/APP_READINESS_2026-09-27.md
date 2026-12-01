# App readiness and offline build — 2026-09-27

## Implemented

- Local Flask app now opens the Meet workflow: link, timed recording, provider choice, join/stop, live capture health, saved sessions, audio listening, verified speaker review, report rebuild and exports. The older screen recorder remains at `/legacy`.
- Recording jobs run independently of HTTP requests and reject concurrent jobs. Stopping flushes capture and closes the bot; admission waits can be cancelled. The recording timer starts after admission, and bounded recording auto-stops and builds a report.
- Transcription and extraction caching avoids repeated calls for unchanged input. Existing recordings and manual evidence are retained. Speaker-review changes archive the prior sidecar and require a report rebuild.
- Video identity additionally observes the actual video track under Meet's `data-participant-id` element, requiring a matching roster ID. Ownership is checked every sample and expires when absent; self/screen-share entries are excluded.
- Caption v1/v2 packets are captured and revised by ID/version. Unknown utterances may acquire a name only through strong, timely, uniquely matching caption text. Short/ambiguous/stale matches abstain. This never assigns a permanent person to a playback slot.
- Long transcripts are split into bounded requests, then reconciled so later decisions can resolve earlier pending topics. Failed chunks do not masquerade as complete extraction.
- Fixed timestamps after duplicate PCM trimming, preserved Deepgram punctuation, kept millisecond recording duration, and added machine-generated content notes. Reports continue to mark unavailable vision and unresolved speakers honestly.
- Report downloads are allowlisted, paths are confined, and cross-origin writes/foreign Host headers are rejected. The app binds only to loopback.

## Verification

- All **24 unit regressions pass**, covering timing, clipping, capture integrity, identity ambiguity, review scope/history, HTTP contracts, cached analysis, caption-to-report wiring and long-text reconciliation.
- Actual local Chrome/WebRTC generated-tone test passed, including silence and DOM video ownership A → B → unknown. These are fixture IDs, not live Meet identities.
- The decoded-worklet test with 50 ms bridge delay passed after the identity additions (artifact `playback_smoke_1790505630545503600`).
- Saved real video: 53 frames in the timed interval, 30 single-face observations produced by local MediaPipe. This is inference verification only; no names were inferred or added to the real report. Evidence: `reports/vision_validation_1790449529.json`.
- Browser verification via the agent-browser skill loaded the app and selected the real saved call. The app's Build report action completed using Deepgram and the configured LLM, preserving verified speaker names. It produced `bot/_captures/1790449529/report/`.
- Audio range requests returned HTTP 206; all four public report formats returned HTTP 200. At a 390px viewport the page had no horizontal overflow, and both audio controls/report links were present. No JavaScript errors were reported. Browser CLI pointer clicks below the initial viewport did not activate the session button; the rendered button's DOM click handler was used to exercise the real UI action, so this is not a claim that every physical pointer interaction was tested.
- The prior scripted cloud integration verifies the positive Friday decision, named tasks/deadlines and unresolved topic. The actual saved call has no corresponding business tasks; its empty lists are expected.

## Run and final test

Double-click `start_app.bat`, or run the project Python with `app/server.py --no-browser --port 5055` and open `http://127.0.0.1:5055`. Do not run two bot browsers using the same dedicated profile. Keep the app process open through recording and report generation.

Use `data/test_scripts/final_meet_test.md` for the final three-minute call. No live meeting was joined during this offline build. Caption delivery, matching accuracy and current Meet video DOM ownership require that final live test. Manual review is an available fallback, not proof of automatic identity. This remains a local college-project app, not a public hosted service.

## Protocol reference

The DOM attribute and caption protobuf field observations were checked against [Attendee's Google Meet adapter](https://github.com/attendee-labs/attendee/blob/main/bots/google_meet_bot_adapter/google_meet_chromedriver_payload.js). The bounded Python decoder and matching rules here are independently implemented. These internal Meet interfaces can change; fixture passes do not establish live compatibility.
