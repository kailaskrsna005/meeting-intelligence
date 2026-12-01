"""Generated Web Audio decoder-output capture; no meeting or cloud calls."""
import array
import json
import sys
import time
import wave
import threading
import psutil
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bot'))
from track_capture import install_capture_hook, stop_capture

resource_samples = []
monitor_stop = threading.Event()
def monitor():
    root = psutil.Process()
    known = {}
    while not monitor_stop.wait(1):
        cpu = rss = 0
        for proc in [root] + root.children(recursive=True):
            try:
                handle = known.setdefault(proc.pid, proc)
                cpu += handle.cpu_percent()
                rss += handle.memory_info().rss
            except psutil.Error:
                pass
        resource_samples.append({'cpu_percent_one_core':cpu, 'rss_mb':round(rss/1048576,2)})
threading.Thread(target=monitor, daemon=True).start()
output = ROOT / 'bot/_captures' / f'playback_smoke_{time.time_ns()}'
hook, capture = install_capture_hook(output)
capture.metadata.users.update({pid: {'participant_id': pid, 'name': name}
    for pid, name in [('fixtureA', 'Fixture A'), ('fixtureB', 'Fixture B')]})
capture.metadata.outputs.update({'101': {'participant_id': 'fixtureA'}, '202': {'participant_id': 'fixtureB'}})
if '--slow-bridge' in sys.argv:
    original_chunk = capture.audio_chunk
    def delayed_chunk(*args):
        time.sleep(.05)  # Simulate callback latency without stalling the browser's audio reader.
        return original_chunk(*args)
    capture.audio_chunk = delayed_chunk
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True, args=['--autoplay-policy=no-user-gesture-required'])
    try:
        page = browser.new_page()
        hook(page)
        # AudioWorklet is available on a secure origin; serve all content locally
        # through Playwright interception, without making a network request.
        page.route('https://playback.test/**', lambda route: route.fulfill(body='<html></html>', content_type='text/html'))
        page.goto('https://playback.test/')
        capture.started_at_ms = page.evaluate('Date.now()')
        page.evaluate('''async () => {
          const code = `class Decoder extends AudioWorkletProcessor {
            constructor() { super(); this.n = 0; this.enabled = false;
              this.port.onmessage = e => { this.enabled = e.data; }; }
            process(inputs, outputs) {
              for (let slot = 0; slot < outputs.length; slot++) for (const channel of outputs[slot]) {
                for (let i = 0; i < channel.length; i++) {
                  const t = (this.n + i) / sampleRate;
                  channel[i] = slot === 0 && this.enabled ? .2 * Math.sin(2 * Math.PI * 440 * t) : 0;
                }
              }
              this.n += 128; return true;
            }
          } registerProcessor('neteq-processor', Decoder);`;
          window.ac = new AudioContext(); await ac.resume();
          await ac.audioWorklet.addModule(URL.createObjectURL(new Blob([code], {type: 'text/javascript'})));
          const node = new AudioWorkletNode(ac, 'neteq-processor', {numberOfInputs: 0, numberOfOutputs: 3, outputChannelCount: [1,1,1]});
          window.fixtureDecoder = node; window.fixtureSource = null;
          for (let slot = 0; slot < 3; slot++) {
            const dest = ac.createMediaStreamDestination();
            node.connect(dest, slot);
            node.connect(dest, slot); // Duplicate graph calls must not duplicate recordings.
            const gain = ac.createGain(); node.connect(gain, slot); gain.connect(ac.destination);
          }
          // Simulated RTP metadata, real production hook and generated playback.
          // The receiver arrives AFTER neteq exists: identity observation must
          // still run even though native receiver audio capture is skipped.
          const pc = new RTCPeerConnection();
          const track = ac.createMediaStreamDestination().stream.getAudioTracks()[0];
          const receiver = {track, getSynchronizationSources: () => [],
            getContributingSources: () => window.fixtureSource === null ? [] :
              [{source: window.fixtureSource, audioLevel: .2, timestamp: performance.now()}]};
          const event = new Event('track');
          Object.defineProperties(event, {track: {value: track}, receiver: {value: receiver}, streams: {value: []}});
          pc.dispatchEvent(event);
        }''')
        page.wait_for_timeout(500)
        page.evaluate('fixtureSource = 101; fixtureDecoder.port.postMessage(true)')
        page.wait_for_timeout(1500)
        page.evaluate('fixtureSource = null; fixtureDecoder.port.postMessage(false)')
        page.wait_for_timeout(1500)
        page.evaluate('fixtureSource = 202; fixtureDecoder.port.postMessage(true)')
        page.wait_for_timeout(1500)
        if '--stall-main' in sys.argv:
            # Audio thread continues while UI work blocks page JavaScript.
            page.evaluate("() => {const until=performance.now()+2500; while(performance.now()<until) { Math.sqrt(Math.random()); }}")
            page.wait_for_timeout(500)
        if '--long' in sys.argv:
            for _ in range(6):
                page.wait_for_timeout(4500)
                page.evaluate('() => {const end=performance.now()+500; while(performance.now()<end) Math.sqrt(Math.random());}')
        stop_capture(page, capture)
    finally:
        capture.close()
        browser.close()

manifest = json.loads((output / 'manifest.json').read_text())
assert not manifest['errors'], manifest['errors']
assert len(manifest['tracks']) == 3, manifest['tracks']
assert all(t['capture_source'] == 'meet_playback' for t in manifest['tracks'])
assert [t['output_slot'] for t in manifest['tracks']] == [0, 1, 2]
assert [t['health'] for t in manifest['tracks']] == ['nonzero_audio', 'silent', 'silent']
with wave.open(str(output / 'TRACK_00.wav')) as f:
    rate = f.getframerate()
    samples = array.array('h', f.readframes(f.getnframes()))
peaks = [max(map(abs, samples[i:i + rate // 4]), default=0) for i in range(0, len(samples), rate // 4)]
assert max(peaks) > 1000 and sum(p == 0 for p in peaks[6:-4]) >= 3, peaks
assert not manifest['identity_verified']
assert manifest['named_activity_samples'] > 4, 'Receiver identity lost after playback switch'
assert all(t['received_sample_pct'] >= 98 for t in manifest['tracks']), manifest['tracks']
assert all(t['duration_seconds'] < (50 if '--long' in sys.argv else 13 if '--stall-main' in sys.argv else 9) for t in manifest['tracks']), 'Bridge backlog delayed recording stop'
from speaker_timeline import attribute_windows
events = [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()]
epoch = manifest['started_at_ms']
windows = {}
for event in events:
    if event['event'] == 'chunk':
        start = (event['start_ms'] - epoch) / 1000
        windows.setdefault(event['track_id'], []).append(dict(start=start,
            end=start + event['sample_count'] / event['sample_rate'], rms=event['rms'], participant_id=event['participant_id']))
attributed, audit = attribute_windows(windows, events, epoch, capture.metadata.users)
named = {c.get('participant_id') for chunks in attributed.values() for c in chunks}
assert {'fixtureA', 'fixtureB'} <= named, f'Playback attribution failed: {audit}'
monitor_stop.set()
result = {'resource_samples':resource_samples, 'result': 'PASS', 'output': str(output), 'peaks': peaks, 'identity_audit': audit,
          'limitation': 'Generated tone and simulated RTP identities; not live Meet validation.'}
(output / 'smoke_validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
