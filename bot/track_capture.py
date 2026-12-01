"""Timestamped Meet capture with explicit health and unresolved transport identity."""
import argparse
import json
import time
import base64
from pathlib import Path

try:
    from .capture_store import TrackCapture
    from .meet_join import join_meeting, leave_meeting
except ImportError:
    from capture_store import TrackCapture
    from meet_join import join_meeting, leave_meeting

_HOOK_SCRIPT = Path(__file__).with_name('capture_hook.js').read_text(encoding='utf-8')


def prepare_camera_layout(page, capture):
    """Best-effort accessible UI controls; never guess tile order or identities."""
    try:
        page.set_viewport_size({'width':1920,'height':1080})
        if page.get_by_text('In-call messages', exact=True).is_visible():
            page.get_by_role('button', name='Chat with everyone', exact=True).click(timeout=1500)
        menu = page.get_by_role('button', name='More options', exact=True)
        menu.click(timeout=1500)
        layout = page.get_by_role('menuitem', name='Change layout', exact=False)
        if layout.count() and layout.first.is_visible():
            layout.first.click(timeout=1500)
            tiled = page.get_by_role('radio', name='Tiled', exact=False)
            if tiled.count():
                tiled.first.check(timeout=1500)
            page.keyboard.press('Escape')
        page.keyboard.press('Escape')
        capture.diag('video_layout','Camera layout recovery attempted; pixel health must confirm success')
    except Exception as exc:
        page.keyboard.press('Escape')
        capture.diag('video_layout',type(exc).__name__)


def sample_rendered_cameras(page, capture):
    """Compositor screenshot fallback when canvas copies of remote video are black."""
    for index, video in enumerate(page.locator('[data-participant-id] video').all()[:12]):
        try:
            pid = video.evaluate("v => v.closest('[data-participant-id]').getAttribute('data-participant-id')")
            user = capture.metadata.users.get(pid, {})
            if not user.get('name') or user.get('is_self') or user.get('parent_id') or not video.is_visible():
                continue
            if not video.evaluate('v => v.readyState >= 2 && v.videoWidth > 0'):
                continue
            data = video.screenshot(type='jpeg', quality=80, timeout=1000)
            timestamp = page.evaluate('Date.now()')
            tid = f'rendered-camera-{index}'
            capture.ui_video_identity(tid,pid,timestamp)
            capture.video_frame(tid,'',timestamp,base64.b64encode(data).decode('ascii'))
        except Exception as exc:
            capture.diag('rendered_camera',type(exc).__name__)


def enable_captions(page, capture):
    """Verify the UI state; a click completing is not proof captions turned on."""
    off = page.get_by_role('button', name='Turn off captions', exact=True)
    on = page.get_by_role('button', name='Turn on captions', exact=True)
    if off.is_visible():
        return True
    for attempt in range(2):
        try:
            if not on.is_visible():
                break
            if attempt == 0:
                on.click(timeout=5000)
            else:
                # Accessible control is present but pointer action timed out;
                # activate that same button, without guessing a screen coordinate.
                on.evaluate('(button) => button.click()')
            off.wait_for(state='visible', timeout=3000)
            capture.diag('captions', 'Caption control verified enabled')
            return True
        except Exception as exc:
            capture.diag('captions', f'Caption attempt {attempt + 1} failed: {exc}')
    capture.diag('captions', 'Caption control not enabled; automatic caption identity unavailable')
    return False


def save_ui_diagnostic(page, output_dir, label):
    """Keep local Meet-only UI evidence for decoding/permission failures."""
    try:
        folder = Path(output_dir)
        page.screenshot(path=str(folder / f'{label}.png'), timeout=3000)
        buttons = page.get_by_role('button').evaluate_all(
            "elements => elements.map(e => ({label: e.getAttribute('aria-label'), text: e.innerText})).filter(e => e.label || e.text)"
        )
        (folder / f'{label}_controls.json').write_text(json.dumps(buttons, indent=2), encoding='utf-8')
        structure = page.evaluate('''() => [...document.querySelectorAll('video')].map(v => ({
            track_ids: v.srcObject?.getVideoTracks?.().map(t=>t.id) || [],
            width:v.videoWidth, height:v.videoHeight,
            ancestors:(() => {let e=v;const a=[];for(let i=0;e&&i<6;i++,e=e.parentElement)
                a.push({tag:e.tagName, attributes:[...e.attributes].filter(x=>x.name.startsWith('data-'))
                .map(x=>[x.name,x.value])});return a;})()
        }))''')
        (folder / f'{label}_video_structure.json').write_text(json.dumps(structure, indent=2), encoding='utf-8')
    except Exception as exc:
        print(f'Could not save local UI diagnostic: {exc}', flush=True)


def install_capture_hook(output_dir):
    capture = TrackCapture(output_dir)

    def pre_navigate_hook(page):
        page.expose_function('__onNewTrack__', capture.new_track)
        page.expose_function('__onAudioChunk__', capture.audio_chunk)
        page.expose_function('__onTrackError__', capture.track_error)
        page.expose_function('__onDiag__', capture.diag)
        page.expose_function('__onMetadata__', capture.metadata_message)
        page.expose_function('__onVideoFrame__', capture.video_frame)
        page.expose_function('__onUiVideoIdentity__', capture.ui_video_identity)
        page.expose_function('__onSpeakerActivity__', capture.speaker_activity)
        page.add_init_script(_HOOK_SCRIPT)

    return pre_navigate_hook, capture


def stop_capture(page, capture):
    try:
        if not page.is_closed():
            capture.ended_at_ms = page.evaluate('Date.now()')
            page.evaluate('''async () => {
                if (window.__meetIntelStop__) await Promise.race([
                    window.__meetIntelStop__(),
                    new Promise((_, reject) => setTimeout(() => reject(new Error('Capture flush timed out')), 10000))
                ]);
            }''')
    except Exception as exc:
        capture.track_error('session', f'Capture interrupted before clean flush: {exc}')
    finally:
        capture.close()


def record_call(meet_url, output_dir, duration=None, headless=False, display_name=None,
                stop_requested=None, progress=None):
    hook, capture = install_capture_hook(output_dir)
    browser = None
    try:
        kwargs = {'display_name': display_name} if display_name else {}
        browser = join_meeting(meet_url, headless=headless, pre_navigate_hook=hook,
                               stop_requested=stop_requested, **kwargs)
        playwright, context, page = browser
        # The recording notice leaves chat open. In a presentation this can
        # collapse camera tiles into "others", stopping usable video delivery.
        try:
            page.set_viewport_size({'width': 1920, 'height': 1080})
            if page.get_by_text('In-call messages', exact=True).is_visible():
                page.get_by_role('button', name='Chat with everyone', exact=True).click(timeout=3000)
            capture.diag('video_layout', 'Expanded viewport and closed recording-notice chat when visible')
        except Exception as exc:
            capture.diag('video_layout', f'Camera layout preparation failed: {type(exc).__name__}')
        capture.captions_enabled = enable_captions(page, capture)
        prepare_camera_layout(page, capture)
        capture.started_at_ms = page.evaluate('Date.now()')
        started = time.monotonic()
        save_ui_diagnostic(page, capture.output_dir, 'admitted')
        silence_warned = False
        next_visual_check, recoveries = 0, 0
        visual_warning = ''
        print(f'Capturing to {output_dir}. Press Ctrl+C to finish.', flush=True)
        while not page.is_closed() and (duration is None or time.monotonic() - started < duration):
            if stop_requested and stop_requested():
                break
            # Recording interval: pump the sync dispatcher so callbacks run.
            page.wait_for_timeout(250)
            if time.monotonic() >= next_visual_check:
                next_visual_check = time.monotonic() + 2
                recent = [f for f in capture.video_frames[-80:] if f.get('participant_id')
                          and f['timestamp_ms'] >= time.time()*1000-6000]
                visual_warning = ''
                named = {f['participant_id'] for f in recent}
                usable = {f['participant_id'] for f in recent if f.get('pixel_status') == 'nonblack'}
                if not usable or named - usable:
                    sample_rendered_cameras(page, capture)
                    visual_warning = 'Camera frames unavailable or black. Keep participant tiles visible in the bot window.'
                    if time.monotonic()-started >= 15 and recoveries < 2:
                        prepare_camera_layout(page,capture)
                        recoveries += 1
            if progress:
                coverage = [100 * t['received_samples'] / t['samples']
                            for t in capture.tracks.values() if t['samples'] and t['nonzero_samples']]
                progress({'state': 'recording', 'elapsed': time.monotonic() - started,
                          'audio_coverage_pct': round(min(coverage), 1) if coverage else None,
                          'audio_tracks': len(capture.tracks),
                          'audible_tracks': sum(bool(t['nonzero_samples']) for t in capture.tracks.values()),
                          'participants': [p['name'] for p in capture.metadata.users.values() if p.get('name') and not p.get('is_self') and not p.get('parent_id')],
                          'video_frames': len(capture.video_frames),
                          'visual_warning': visual_warning,
                          'usable_video_frames': sum(f.get('pixel_status') == 'nonblack' and bool(f.get('participant_id')) for f in capture.video_frames),
                          'caption_updates': len(capture.captions),
                          'captions_enabled': capture.captions_enabled,
                          'metadata_errors': capture.metadata_error_count,
                          'named_activity_samples': capture.named_activity_samples,
                          'named_video_frames': sum(bool(f['participant_id']) for f in capture.video_frames)})
            if not silence_warned and time.monotonic() - started >= 15:
                silence_warned = True
                if not any(t['nonzero_samples'] for t in capture.tracks.values()):
                    print('WARNING: No audible signal in the first 15 seconds. Recording is not yet a successful audio capture.', flush=True)
                    save_ui_diagnostic(page, capture.output_dir, 'silent_audio')
            if not page.get_by_role('button', name='Leave call', exact=False).count():
                break
    except KeyboardInterrupt:
        print('Stopping capture.', flush=True)
    finally:
        if browser:
            stop_capture(browser[2], capture)
            save_ui_diagnostic(browser[2], capture.output_dir, 'finished')
            leave_meeting(browser[0], browser[1])
        else:
            capture.close()
    return capture


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('meet_url')
    parser.add_argument('--name')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--duration', type=float)
    parser.add_argument('--analyze', action='store_true', help='Generate the report automatically after capture')
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error('--duration must be positive')
    capture = record_call(args.meet_url, args.output_dir or f'bot/_captures/{int(time.time())}',
                          args.duration, args.headless, args.name)
    if args.analyze and any(t['nonzero_samples'] for t in capture.tracks.values()):
        from analyze_capture import analyze_capture
        analyze_capture(capture.output_dir)
    raise SystemExit(1 if capture.errors or not any(t['nonzero_samples'] for t in capture.tracks.values()) else 0)
