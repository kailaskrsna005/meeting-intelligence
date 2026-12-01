"""Bounded control: receive normally with NO audio/video recording consumer."""
import json
import time
from pathlib import Path
from meet_join import join_meeting, leave_meeting


def main(url, duration=30, trace_audio=False):
    folder = Path('bot/_captures') / f'receive_control_{int(time.time())}'
    folder.mkdir(parents=True)
    def hook(page):
        if trace_audio:
            page.add_init_script(Path(__file__).with_name('audio_graph_probe.js').read_text(encoding='utf-8'))
        page.add_init_script('''(() => {
          window.__controlPeers = [];
          const Original = window.RTCPeerConnection;
          window.RTCPeerConnection = new Proxy(Original, {
            construct(target, args) {
              const pc = Reflect.construct(target, args);
              window.__controlPeers.push(pc);
              return pc;
            }
          });
        })();''')
    session = join_meeting(url, pre_navigate_hook=hook,
                           disclosure_message="I'm the automated meetintel bot, checking audio playback. This check is not recording audio or video.")
    try:
        page = session[2]
        print(f'CONTROL STARTED: receiving normally for up to {duration}s; no recording consumers. Diagnostics: {folder}', flush=True)
        rows = []
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not (folder / 'stop').exists():
            page.wait_for_timeout(5000)
            sample = page.evaluate('''async () => {
              const rows = [];
              for (const pc of window.__controlPeers) {
                const stats = await pc.getStats();
                for (const r of stats.values()) if (r.type === 'inbound-rtp' && r.kind === 'audio') {
                  const receiver = pc.getReceivers().find(x => x.track?.id === r.trackIdentifier);
                  rows.push({bytes: r.bytesReceived, packets: r.packetsReceived,
                    samples: r.totalSamplesReceived, emitted: r.jitterBufferEmittedCount,
                    energy: r.totalAudioEnergy, codec: stats.get(r.codecId)?.mimeType,
                    transform: Boolean(receiver?.transform), connection: pc.connectionState});
                }
              }
              return rows;
            }''')
            rows.append(sample)
            print(json.dumps(sample), flush=True)
        (folder / 'receiver_stats.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        if trace_audio:
            graph = page.evaluate('window.__inspectAudioGraph()')
            (folder / 'audio_graph.json').write_text(json.dumps(graph, indent=2), encoding='utf-8')
            print('AUDIO GRAPH ' + json.dumps(graph), flush=True)
        page.screenshot(path=str(folder / 'control.png'))
        print(f'Control diagnostics: {folder}', flush=True)
    finally:
        leave_meeting(session[0], session[1])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('meet_url')
    parser.add_argument('--duration', type=int, default=30)
    parser.add_argument('--trace-audio', action='store_true')
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error('--duration must be positive')
    main(args.meet_url, args.duration, args.trace_audio)
