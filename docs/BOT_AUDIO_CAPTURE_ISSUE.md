# Blocked: Google Meet bot captures silent audio instead of real speech

**This is a "need to complete the project" situation** — this is a graded capstone
project with a near-term deadline, and this specific bug is currently blocking
progress on a core feature. Any help narrowing down or fixing the actual cause
is genuinely appreciated.

## Instructions for the AI agent reviewing this

This document is being handed to you specifically because two prior fix
attempts (detailed below) were plausible-sounding, individually reasoned, and
both wrong — neither was grounded in confirmed evidence about how Chrome/Meet
actually handles this case, just "this should work" logic. Don't repeat that
pattern.

**Before proposing a fix, please actually research it**: search for real
prior art — existing open-source Google Meet recording/transcription bots
(there are several on GitHub), Chromium/WebRTC source or bug tracker entries
about remote-track decoding requirements, MDN/W3C spec details on
`MediaStreamTrack` / `MediaRecorder` / insertable streams behavior, and
anything documenting Meet's own audio-processing pipeline (echo
cancellation, noise suppression, or encoded-transform usage) that could be
relevant to "real audio confirmed arriving via `getStats()`, but the
recorded file is silent." A specific, plausible-but-unverified theory is not
enough on its own at this point — cite what you found (a repo, an issue, a
spec section, a changelog entry) and explain how it applies here, rather than
proposing another "try this, it should work" fix. If the honest answer after
real research is "rebuild this part a different way," say so — see the
section on that below.

## What the project is

A meeting-intelligence tool: record/join a meeting, transcribe it, identify who
said what, and produce a report (decisions, action items, engagement stats,
etc.). Working end-to-end already for **uploaded recordings** and for
**screen+loopback-audio capture of a live meeting the user is in**.

## Why we're building a bot that joins the meeting

**Correction (2026-10-12):** The original rationale below overstated the
evidence. Mono mixed audio can be diarized into more than two speakers;
the observed two-speaker result does not prove irreversible loss of all
speaker identity. Separate tracks help, but output slots can change speakers
and require time-scoped attribution. See `SPEAKER_ATTRIBUTION_2026-10-04.md`.
The following paragraphs are retained as historical hypotheses, not conclusions.

The existing capture method (record the screen + record system audio via
Windows loopback) has a hard structural ceiling: **loopback audio mixes every
remote participant into one combined signal** before any diarizer ever sees
it, while the local user's own mic arrives separately. Measured on a real
4-person call: both pyannote and Deepgram (two independent diarizers)
independently topped out at exactly 2 separable voices, for this reason. No
diarizer can fix this — the information needed (who's speaking) was already
discarded before the audio reached the diarizer.

The fix: a **bot that joins the meeting as its own participant**, and pulls
each remote participant's audio as a **separate WebRTC track**, before
anything mixes them. Track identity *is* speaker identity — no diarization
needed at all for a bot-joined session.

## How the bot works (this part is solid, verified on a real call)

- [`bot/meet_join.py`](../bot/meet_join.py) — a Playwright-driven Chromium
  joins a real Google Meet URL as a **real, signed-in Google account** (a
  dedicated account made for this bot), waits to be admitted, and posts a
  chat message disclosing it's an automated notetaker.
- Verified multiple times on real live calls: the bot joins, is visible as a
  named participant tile, sends the disclosure message, and leaves cleanly.
- Deliberately does **not** try to evade Google's bot detection (no
  `navigator.webdriver` masking, no fake-media-stream flags) — joining as a
  real distinct account instead of an anonymous guest was enough to get past
  an earlier "You can't join this video call" wall, and is how legitimate
  commercial meeting bots (Otter.ai, Fireflies, Fathom) work.

## The actual blocker: captured audio is valid but completely silent

[`bot/track_capture.py`](../bot/track_capture.py) hooks `window.RTCPeerConnection`
(installed via a Playwright `add_init_script`, so it's active before Meet's
own JS creates any peer connection). Every time a remote `track` event fires,
it attaches a `MediaRecorder` to that one track and streams the output
(base64-encoded over `page.expose_function`) into its own `.webm` file on
disk. Mechanism summary:

```js
// simplified from the real hook -- full version in bot/track_capture.py
window.RTCPeerConnection = function (...args) {
  const pc = new OriginalRTCPeerConnection(...args);
  pc.addEventListener('track', (event) => attachRecorder(event.track, pc));
  return pc;
};

function attachRecorder(track, pc) {
  const stream = new MediaStream([track]);

  // "pull" the track so Chromium actually decodes it (see below)
  const puller = document.createElement('audio');
  puller.srcObject = stream;
  puller.muted = true;
  document.body.appendChild(puller);
  puller.play();

  // also tried: route through a Web Audio API graph instead of the raw stream
  const audioCtx = new AudioContext();
  const source = audioCtx.createMediaStreamSource(stream);
  const dest = audioCtx.createMediaStreamDestination();
  source.connect(dest);

  const recorder = new MediaRecorder(dest.stream, { mimeType: 'audio/webm;codecs=opus' });
  recorder.ondataavailable = (e) => { /* base64-encode e.data, send to Python */ };
  recorder.start(1000);
}
```

### Bug #1 (found and fixed): a remote track needs to be "pulled" to decode at all

First version attached `MediaRecorder` directly to the incoming remote track.
It called `.start()` successfully, reported `state: "recording"`, threw no
errors — and then **never fired `ondataavailable` at all**. Confirmed by
direct comparison in an isolated local test: identical code against a
`getUserMedia()` track (a real local mic) worked immediately; only the
RTCPeerConnection-received remote track produced nothing.

**Fix (verified working, once, in a local synthetic test):** attach the
stream to a real (hidden, muted) `<audio>` element first — Chromium doesn't
run the decode pipeline for a remote track that nothing is consuming, and
`MediaRecorder` alone doesn't count as a consumer.

### Bug #2 (current, unresolved): fix #1 doesn't hold up on a real Meet call

The local synthetic test (two `RTCPeerConnection`s looping back to each other
within one browser tab, standing in for a real call) confirmed the fix once —
real audio data flowed through, byte-identical in size/pattern to a direct
mic recording. But on a **real Meet call**, with two real people (confirmed
actually talking, not silent), the exact same code produces structurally
valid `.webm` files (correct Opus codec, 48kHz mono, chunked normally) that
are **completely silent**:

```
ffmpeg -i TRACK_00.webm -af volumedetect -f null -
  mean_volume: -91.0 dB
  max_volume: -91.0 dB
```

Measured identically (same -91.0 dB, same rough file size ~13-14KB for a
90-second recording) across **two different fix attempts**:
1. Detached, muted `<audio>` element (worked in the local synthetic test)
2. Detached element + attached to DOM + routed through a Web Audio API graph
   (`AudioContext` → `MediaStreamAudioSourceNode` → `MediaStreamAudioDestinationNode`)
   — theoretically more robust since it doesn't depend on DOM visibility/
   element lifecycle at all, but made no difference

Also unexplained: **3 remote audio tracks get detected, for 2 real
participants** (the bot + 2 humans should mean 2 remote tracks from the
bot's perspective). Not yet investigated why.

### What's consistent across both failed attempts (a real clue, not yet chased down)

- File sizes are nearly identical both times (~13-14KB for 90s)
- `ondataavailable` clearly IS firing regularly (this isn't the "recorder
  never produces anything" bug from before — chunks arrive on schedule)
- The *content* of every chunk is silence, not corrupted/garbage data
- This is NOT reproducible in the local synthetic test, which only ever
  showed the "zero bytes, never fires at all" failure mode, never "fires
  normally but silent" — meaning whatever's wrong is specific to real Meet
  calls, not a generic bug in the recorder/bridge code

### Diagnostics just added, not yet re-tested against a real call

To stop guessing, the hook now also:
- Logs every track's `muted` / `enabled` / `readyState` at detection time,
  and listens for the track's own `mute`/`unmute` events (a
  `MediaStreamTrack.muted` going `true` means *the source itself* stopped
  providing data — WebRTC-level, distinct from any UI mute button)
- Polls `RTCPeerConnection.getStats(track)` every 3s for the real
  `inbound-rtp` stats: `bytesReceived`, `packetsReceived`, and Chrome's own
  `audioLevel` reading — ground truth on whether real RTP audio is even
  arriving on the wire, independent of what our own recording code does
  with it

Next real Meet call test will show, for the first time, whether the problem
is **upstream** (no real audio ever arriving — e.g. Meet's tracks are muted
at the WebRTC level, or something about how the bot's own mic/camera being
off affects what it receives) or **downstream** (real audio arriving fine per
`getStats()`, lost somewhere between the track and the recorded file).

## Environment

- Windows 11, Playwright driving the system's real installed Chrome
  (`channel="chrome"`, not Playwright's bundled build — that one hit an
  unrelated Windows side-by-side/manifest crash)
- Personal Gmail accounts on both sides (not Google Workspace)
- Bot joins via a dedicated, separate Google account, with a one-time manual
  (human) login into its persistent browser profile — automation never
  touches Google's own login form

## What would help

- Anyone with direct experience building a Google Meet (or Zoom/Teams)
  recording bot via WebRTC interception, who's hit "real audio arrives
  according to stats but the recorded file is silent" before
- A theory for what's actually different between a trivial local test page
  and Meet's own (much heavier) page context, specifically for **remote
  track decode**, beyond DOM attachment / Web Audio graph (both tried)
- Whether Meet's own audio processing (echo cancellation / noise suppression
  pipeline, or some insertable-streams-based processing) could be replacing
  the track's actual content with a "processed but currently silent" version
  we're recording instead of the original

## Open to rebuilding this part, if that's genuinely the right call

The preference is to fix the current approach rather than start over — it's
close (join works, admission works, disclosure works, the recording pipeline
runs without errors, it's specifically the audio *content* that's wrong) and
a full rewrite risks losing that progress for no guaranteed gain.

That said: if someone with real experience here believes the
browser-automation + `RTCPeerConnection`-interception approach is fundamentally
the wrong shape for this problem, or that a different library/technique
(e.g. a purpose-built meeting-bot framework, a different browser-automation
tool, an approach that doesn't rely on intercepting a web page's internals at
all) would be materially more reliable — that suggestion is genuinely welcome,
not just a fallback if nothing else works. Given there's a real deadline
behind this, the right call is whichever path actually gets to working
per-participant audio capture, not whichever path preserves the existing
code. Please don't hold back a "start over" recommendation out of politeness
if that's the honest advice.
