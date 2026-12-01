"""Real Chrome/WebRTC regression with generated tone; no mic, account or network.

Two separate pages negotiate a local peer connection. The receiver runs the
production capture hook. Verifies decoded sound, a silent interval and flushing.
This proves local capture mechanics, not Google Meet's routing or identity.
"""
import json
import sys
import time
import wave
import array
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from track_capture import install_capture_hook, stop_capture

output = ROOT / 'bot' / '_captures' / f'smoke_{time.time_ns()}'
hook, capture = install_capture_hook(output)
capture.metadata.users.update({pid: {'participant_id': pid, 'name': name, 'is_self': False}
                               for pid, name in [('fixtureA', 'Fixture A'), ('fixtureB', 'Fixture B')]})
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True, args=['--autoplay-policy=no-user-gesture-required'])
    try:
        context = browser.new_context()
        sender = context.new_page()
        receiver = context.new_page()
        hook(receiver)
        receiver.goto('about:blank')
        receiver.evaluate('''() => {
          window.pc = new RTCPeerConnection();
          pc.addEventListener('track', event => {
            if (event.track.kind !== 'video') return;
            const tile = document.createElement('div'); tile.id = 'fixture-tile';
            tile.setAttribute('data-participant-id', 'fixtureA');
            const video = document.createElement('video'); video.autoplay = true; video.muted = true;
            // The rendered clone intentionally has a different track ID. Direct
            // tile capture must still use its owner without guessing receiver IDs.
            video.srcObject = new MediaStream([event.track.clone()]); tile.append(video); document.body.append(tile);
            video.play();
          });
        }''')
        offer = sender.evaluate('''async () => {
          window.pc = new RTCPeerConnection();
          window.ac = new AudioContext({sampleRate: 48000});
          await ac.resume();
          const oscillator = ac.createOscillator(); oscillator.frequency.value = 440;
          window.gain = ac.createGain(); gain.gain.value = .25;
          const destination = ac.createMediaStreamDestination();
          oscillator.connect(gain).connect(destination); oscillator.start();
          pc.addTrack(destination.stream.getAudioTracks()[0], destination.stream);
          const canvas = document.createElement('canvas'); canvas.width = 320; canvas.height = 240;
          const ctx = canvas.getContext('2d'); let phase = 0;
          setInterval(() => { ctx.fillStyle = phase++ % 2 ? 'red' : 'blue'; ctx.fillRect(0, 0, 320, 240); }, 200);
          const videoStream = canvas.captureStream(2);
          pc.addTrack(videoStream.getVideoTracks()[0], videoStream);
          await pc.setLocalDescription(await pc.createOffer());
          await new Promise(resolve => {
            if (pc.iceGatheringState === 'complete') return resolve();
            pc.addEventListener('icegatheringstatechange', () => {
              if (pc.iceGatheringState === 'complete') resolve();
            });
          });
          return pc.localDescription.toJSON();
        }''')
        answer = receiver.evaluate('''async offer => {
          await pc.setRemoteDescription(offer);
          await pc.setLocalDescription(await pc.createAnswer());
          await new Promise(resolve => {
            if (pc.iceGatheringState === 'complete') return resolve();
            pc.addEventListener('icegatheringstatechange', () => {
              if (pc.iceGatheringState === 'complete') resolve();
            });
          });
          return pc.localDescription.toJSON();
        }''', offer)
        sender.evaluate('answer => pc.setRemoteDescription(answer)', answer)
        receiver.wait_for_function("pc.connectionState === 'connected'", timeout=15000)
        print('Sender state:', sender.evaluate('async () => ({audioContext: ac.state, stats: [...(await pc.getStats()).values()].filter(r => r.type === "media-source" || r.type === "outbound-rtp")})'), flush=True)
        until = time.monotonic() + 20
        while not any(f['participant_id'] == 'fixtureA' for f in capture.video_frames):
            if time.monotonic() >= until: raise AssertionError('No initial camera frame arrived')
            receiver.wait_for_timeout(250)
        until = time.monotonic() + 20
        while not any(t['nonzero_samples'] for t in capture.tracks.values()):
            if time.monotonic() >= until: raise AssertionError('Initial tone never arrived')
            receiver.wait_for_timeout(250)
        receiver.wait_for_timeout(1000)
        mute_at = receiver.evaluate('Date.now()')
        sender.evaluate('gain.gain.value = 0')
        receiver.evaluate("document.querySelector('#fixture-tile').setAttribute('data-participant-id', 'fixtureB')")
        until = time.monotonic() + 20
        while not any(f['participant_id'] == 'fixtureB' for f in capture.video_frames):
            if time.monotonic() >= until: raise AssertionError('No reassigned camera frame arrived')
            receiver.wait_for_timeout(250)
        receiver.wait_for_timeout(1500)
        unmute_at = receiver.evaluate('Date.now()')
        sender.evaluate('gain.gain.value = .25')
        receiver.evaluate("document.querySelector('#fixture-tile').removeAttribute('data-participant-id')")
        removed_at = receiver.evaluate('Date.now()')
        receiver.wait_for_timeout(3000)
        stop_capture(receiver, capture)
    finally:
        capture.close()
        browser.close()

manifest = json.loads((output / 'manifest.json').read_text())
assert not manifest['errors'], manifest['errors']
assert manifest['usable_audio'], 'No decoded sound captured'
assert len(manifest['video_frames']) >= 2, 'Video sampling failed'
assert {'fixtureA', 'fixtureB'} <= {f['participant_id'] for f in manifest['video_frames']}, 'DOM ownership changes or expiry failed'
assert any(f['track_id'].startswith('ui-video-') and f['participant_id'] == 'fixtureA' for f in manifest['video_frames']), 'Cloned video tile was not captured with roster identity'
assert not any(f['timestamp_ms'] > removed_at + 500 for f in manifest['video_frames']), 'Removed tile retained stale identity'
track = manifest['tracks'][0]
assert track['duration_seconds'] >= 4.5, track
with wave.open(str(output / track['path'])) as f:
    rate = f.getframerate()
    data = array.array('h', f.readframes(f.getnframes()))
windows = [data[i:i + rate // 4] for i in range(0, len(data), rate // 4)]
peaks = [max(map(abs, w), default=0) for w in windows]
assert sum(p < 50 for p in peaks[4:-4]) >= 2, f'Silence was not retained: {peaks}'
def phase_peak(start_ms, end_ms):
    a=max(0, int((start_ms-track['start_ms'])*rate/1000))
    b=min(len(data), int((end_ms-track['start_ms'])*rate/1000))
    return max(map(abs,data[a:b]), default=0)
assert phase_peak(track['start_ms'],mute_at)>1000, 'Initial tone absent'
assert phase_peak(unmute_at,manifest['ended_at_ms'])>1000, 'Resumed tone absent'
print(json.dumps({'result': 'PASS', 'output': str(output), 'seconds': track['duration_seconds'], 'quarter_second_peaks': peaks}, indent=2))
