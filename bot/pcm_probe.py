"""Diagnostic ONLY -- not a replacement for track_capture.py. Answers one
question with ground truth instead of another guess: does real, non-silent
decoded audio ever reach this page at all, for a real remote participant?

WHY THIS EXISTS: track_capture.py's MediaRecorder-based capture produced
two silent results in a row (a muted <audio> puller, then a Web Audio API
graph) -- both individually reasoned, both wrong, neither grounded in a
direct measurement of decoded samples. `getStats()` (also already tried)
only proves packets arrived on the wire, not that they decoded to audible
speech. This probe uses `MediaStreamTrackProcessor` instead, which hands
back actual decoded `AudioData` frames -- real per-frame peak/RMS values,
the most direct evidence available short of listening to the output.

See docs/BOT_AUDIO_CAPTURE_ISSUE.md for the full problem writeup and
docs/Google-Meet-Silent-Audio-Solution.md (external research, 2026-09-24)
for where this approach and its citations came from -- this file adapts
that research's probe script into this project's existing join/hook
plumbing rather than replacing it.

BOUNDED ON PURPOSE: runs for PROBE_DURATION_SECONDS per track and stops.
This is diagnostic scaffolding, meant to answer a yes/no question, not to
become the new recording pipeline.
"""

import argparse
import sys
import time
from pathlib import Path

from meet_join import join_meeting, leave_meeting

PROBE_DURATION_MS = 12000

# Adapted from the external research doc's probeMeetAudio(), with two
# changes: (1) results bridge to Python via expose_function instead of a
# page-global the caller would have to pull out separately, so results are
# visible as they land, not just at the end; (2) per-frame planes are
# summarized (peak/rms) rather than shipped whole -- the raw samples
# aren't needed to answer "is there real signal here," and shipping them
# would multiply the JS<->Python bridge cost for no diagnostic benefit.
_PROBE_SCRIPT = r"""
(() => {
  if (window.__meetIntelProbeHooked__) return;
  window.__meetIntelProbeHooked__ = true;

  const OriginalRTCPeerConnection = window.RTCPeerConnection;
  const seenTracks = new Set();
  let pcCount = 0;

  async function probeTrack(event) {
    const track = event.track;
    window.__onProbeDiag__(
      track.id,
      'track seen: kind=' + track.kind + ' label=' + track.label
      + ' muted=' + track.muted + ' enabled=' + track.enabled + ' readyState=' + track.readyState
    );
    if (track.kind !== 'audio' || seenTracks.has(track.id)) return;
    seenTracks.add(track.id);

    const trackId = track.id;
    window.__onProbeStart__(trackId);

    if (typeof MediaStreamTrackProcessor !== 'function') {
      window.__onProbeDiag__(trackId, 'MediaStreamTrackProcessor unavailable in this page context');
      return;
    }

    // Clone so this diagnostic can never stop/alter Meet's own receiver
    // track -- cleanup here must not affect the real call.
    const probeTrack = track.clone();
    probeTrack.enabled = true;

    let reader;
    let frameCount = 0;
    let nonzeroFrameCount = 0;
    let peakOverall = 0;
    let statsTimer;
    let lastBytes = null;

    const sampleStats = async () => {
      try {
        const report = await event.receiver.getStats();
        report.forEach((s) => {
          if (s.type === 'inbound-rtp' && (s.kind === 'audio' || s.mediaType === 'audio')) {
            const delta = lastBytes !== null ? s.bytesReceived - lastBytes : 'n/a';
            lastBytes = s.bytesReceived;
            window.__onProbeDiag__(trackId,
              'getStats: bytesReceived=' + s.bytesReceived + ' (+' + delta + ')'
              + ' audioLevel=' + (s.audioLevel !== undefined ? s.audioLevel.toFixed(4) : 'n/a')
              + ' totalAudioEnergy=' + s.totalAudioEnergy
              + ' concealedSamples=' + s.concealedSamples
              + ' silentConcealedSamples=' + s.silentConcealedSamples);
          }
        });
      } catch (e) { /* transient, not worth surfacing every tick */ }
    };

    try {
      reader = new MediaStreamTrackProcessor({ track: probeTrack }).readable.getReader();
      statsTimer = setInterval(sampleStats, 2000);
      sampleStats();

      const deadline = performance.now() + %(duration_ms)s;
      while (performance.now() < deadline) {
        const { value: frame, done } = await reader.read();
        if (done) break;
        try {
          frameCount++;
          let peak = 0, sumSquares = 0, sampleCount = 0;
          for (let c = 0; c < frame.numberOfChannels; c++) {
            const samples = new Float32Array(frame.numberOfFrames);
            frame.copyTo(samples, { planeIndex: c, format: 'f32-planar' });
            for (const x of samples) {
              sumSquares += x * x;
              peak = Math.max(peak, Math.abs(x));
            }
            sampleCount += frame.numberOfFrames;
          }
          if (peak > 0) nonzeroFrameCount++;
          peakOverall = Math.max(peakOverall, peak);
          if (frameCount % 50 === 0) {
            const rms = Math.sqrt(sumSquares / Math.max(sampleCount, 1));
            window.__onProbeDiag__(trackId,
              'frame #' + frameCount + ': peak=' + peak.toFixed(5) + ' rms=' + rms.toFixed(5)
              + ' sampleRate=' + frame.sampleRate + ' channels=' + frame.numberOfChannels);
          }
        } finally {
          frame.close();
        }
      }
    } catch (e) {
      window.__onProbeDiag__(trackId, 'PROBE ERROR: ' + e);
    } finally {
      clearInterval(statsTimer);
      if (reader) {
        try { await reader.cancel(); } catch (_) {}
        reader.releaseLock();
      }
      probeTrack.stop();
      window.__onProbeDone__(trackId, frameCount, nonzeroFrameCount, peakOverall);
    }
  }

  window.RTCPeerConnection = function (...args) {
    const pc = new OriginalRTCPeerConnection(...args);
    pcCount++;
    pc.addEventListener('track', (event) => { void probeTrack(event); });
    return pc;
  };
  window.RTCPeerConnection.prototype = OriginalRTCPeerConnection.prototype;
})();
""".replace("%(duration_ms)s", str(PROBE_DURATION_MS))


class ProbeResults:
    def __init__(self):
        self.results: dict[str, dict] = {}

    def diag(self, track_id: str, message: str) -> None:
        print(f"      [pcm_probe] {track_id}: {message}")

    def start(self, track_id: str) -> None:
        print(f"      [pcm_probe] >>> starting {PROBE_DURATION_MS/1000:.0f}s probe on track {track_id}")
        self.results[track_id] = {}

    def done(self, track_id: str, frame_count: int, nonzero_frame_count: int, peak_overall: float) -> None:
        self.results[track_id] = {
            "frames": frame_count,
            "nonzero_frames": nonzero_frame_count,
            "peak": peak_overall,
        }
        verdict = "REAL SIGNAL DETECTED" if nonzero_frame_count > 0 else "SILENT -- zero nonzero frames"
        print(f"      [pcm_probe] <<< {track_id}: {frame_count} frames, "
              f"{nonzero_frame_count} nonzero, peak={peak_overall:.5f} -- {verdict}")

    def summary(self) -> None:
        print("\n=== PCM PROBE SUMMARY ===")
        if not self.results:
            print("No audio tracks were probed at all -- see diagnostics above for why.")
            return
        for track_id, r in self.results.items():
            if not r:
                print(f"{track_id}: probe never completed (see errors above)")
                continue
            verdict = "REAL SIGNAL" if r["nonzero_frames"] > 0 else "SILENT"
            print(f"{track_id}: {r['frames']} frames, {r['nonzero_frames']} nonzero, "
                  f"peak={r['peak']:.5f} -- {verdict}")


def install_probe_hook():
    results = ProbeResults()

    def pre_navigate_hook(page) -> None:
        page.expose_function("__onProbeDiag__", results.diag)
        page.expose_function("__onProbeStart__", results.start)
        page.expose_function("__onProbeDone__", results.done)
        page.add_init_script(_PROBE_SCRIPT)
        print("      [pcm_probe] MediaStreamTrackProcessor probe hook installed (pre-navigation)")

    return pre_navigate_hook, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Diagnostic: join a Meet call and probe whether real decoded audio "
        "(not just packets) is reaching the page for each remote track. Answers the "
        "silent-recording question directly instead of guessing at another recorder fix."
    )
    parser.add_argument("meet_url")
    parser.add_argument("--name", default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--wait", type=float, default=20.0,
        help="Seconds to stay in the call after all probes finish, before leaving.",
    )
    args = parser.parse_args()

    kwargs = {}
    if args.name:
        kwargs["display_name"] = args.name

    pre_navigate_hook, results = install_probe_hook()
    playwright, context, page = join_meeting(
        args.meet_url, headless=args.headless, pre_navigate_hook=pre_navigate_hook, **kwargs
    )

    total_wait = PROBE_DURATION_MS / 1000 + 5 + args.wait
    print(f"\nProbing for up to {total_wait:.0f}s total (make sure people are talking now)...")
    try:
        time.sleep(total_wait)
    except KeyboardInterrupt:
        print("\nStopping early.")
    finally:
        results.summary()
        leave_meeting(playwright, context)
        sys.exit(0)
