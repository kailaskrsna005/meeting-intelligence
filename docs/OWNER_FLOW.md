# Operating the app

Open start_app.bat, then http://127.0.0.1:5055/. The server must stay running.
Paste the Google Meet link, choose 3, 5 or 10 minutes, and click Join & record.
The bot opens its dedicated signed-in browser and automatically clicks Ask to join
or Join now. The host still controls admission. The recording timer starts after
admission. Wait for Recording before speaking. The bot posts its recording notice.
At the chosen duration it saves, leaves and builds the report automatically.
The report appears inside the dashboard; Open full report opens the full page.
Keep the app running while processing. If processing fails, the saved meeting can
be selected and rebuilt. Provider credentials and bot sign-in must remain valid.
The app checks local setup before joining; this does not check provider balances.
If the app is already running, open its URL instead of launching another server.

Expand Edit summary, decisions and tasks to correct findings, then check the review
confirmation and Save reviewed report. No provider call is needed. To change names,
use Review speaker names, save, then Rebuild report before reviewing findings.
Rebuild regenerates findings; earlier exports are retained in the capture's
report_history folder under bot/_captures/<recording ID>/. This is a local backup,
not an off-device backup. Missing data stays unavailable rather than inferred.

If a provider fails, open Recording details, correct its key/credit issue and use
Rebuild report. A stalled dashboard request times out after 15 seconds; check the
status before retrying because the background job may still be running. Analysis
has a 15-minute limit. Never close the server during recording or report generation.

## Same laptop

You can participate using your own account in your regular browser while the bot
uses its separate profile. Use headphones. Keep the bot browser on Meet, with its
camera tiles visible; do not use its window for chatting/browsing. Avoid duplicate
playback from both browsers; silence bot playback through the Windows volume mixer
if needed, not by disabling the incoming media tracks. This exact same-device
configuration still needs a live check. Do not open a second bot profile instance.

## What the saved three-person test actually contained

desktop_sessions/three_person_1791913130 (and subsequent segments) used desktop
capture: a mono local microphone file plus a stereo meeting-output file containing
both remote participants, with periodically saved screenshots. Stereo does not mean
one participant per channel. Jordan and Taylor required diarization; Alex was on the
local mic. Names/tile regions in those old test reports were assistant-reviewed.
Those tests do not prove automatic name association.

## Report interpretation and remaining checks

Reports contain transcript, summary, decisions, tasks and stated deadlines, plus
available visual evidence. Unstated deadlines and unresolved identities must remain
unknown. Looking away is an observable cue, not proof of mental inattention. Camera
evidence is conditional on usable, identity-linked frames being captured. Claims
remain generated/unreviewed until reviewed; citations are evidence, not certainty.

The latest fixed-code new-frame test agreed with AI visual references on 23/24
frames (16/17 above confidence threshold); the disagreement was a blurred frame.
This is a small same-call test, not human-labeled population accuracy.
Still needed: a live run validating admission, separate tracks, automatic names,
camera samples and the final report together. No assistant is required to operate
the UI, but unresolved speaker identities can still require user review.

## UI changes

Three duration choices; automatic admission request retained; simple state messages;
report shown inline when processing ends; advanced provider/fallback controls under
Settings; speaker review and diagnostics collapsed. Removed guide/benchmark/raw-data
links from the main app. Original evidence and guide files remain saved separately.
