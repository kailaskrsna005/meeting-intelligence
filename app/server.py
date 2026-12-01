"""The app: record a meeting, wait, read the report.

A local Flask server rather than a native desktop toolkit. The report is
already HTML and so is the transcript view, so a web UI reuses both; a
native toolkit would mean maintaining a second copy of views that must
never disagree with the first. It also keeps upload mode hostable later
without a rewrite.

Binds to 127.0.0.1 only. This serves recordings and transcripts of
private meetings and must not be reachable from the network.
"""

import os
import sys
import threading
import webbrowser
from io import BytesIO
from pathlib import Path

from flask import Flask, g, jsonify, request, send_file, send_from_directory

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "live"))

from session_manager import SessionManager  # noqa: E402
from bot_manager import BotManager
from desktop_manager import DesktopManager, BUSY as DESKTOP_BUSY

PROJECT_ROOT = Path(__file__).parent.parent
app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"))
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
manager = SessionManager()
bot_manager = BotManager()
desktop_manager = DesktopManager()
mutation_lock = threading.RLock()


@app.route("/")
@app.route('/bot')
def index():
    return send_from_directory(app.static_folder, "meet.html")


@app.route('/desktop')
def desktop_page():
    return send_from_directory(app.static_folder, "desktop.html")


@app.get('/api/desktop/status')
def desktop_status():
    return jsonify(desktop_manager.status())


@app.get('/api/desktop/audio-devices')
def desktop_audio_devices():
    import subprocess
    import json
    check_other_modes()
    if desktop_manager.status()['state'] in DESKTOP_BUSY:
        raise ValueError('Finish recording before refreshing audio devices')
    result = subprocess.run([sys.executable, str(PROJECT_ROOT/'app/audio_devices.py')],
        capture_output=True, text=True, timeout=15, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:
        raise ValueError('Could not read audio devices. Connect your headphones or speakers, then refresh.')
    return jsonify(json.loads(result.stdout))


@app.get('/api/desktop/sessions')
def desktop_history():
    return jsonify(desktop_manager.history())


@app.get('/api/desktop/sessions/<key>')
def desktop_detail(key):
    return jsonify(desktop_manager.detail(key))


def check_other_modes():
    if bot_manager.status()['state'] in ('joining', 'recording', 'stopping', 'analysing') or manager.status()['state'] in ('recording', 'analysing'):
        raise ValueError('Another recording or analysis is running. Finish it before switching modes.')


@app.post('/api/desktop/start')
def desktop_start():
    check_other_modes()
    return jsonify(desktop_manager.start(request.get_json(silent=True) or {}))


@app.post('/api/desktop/stop')
def desktop_stop():
    return jsonify(desktop_manager.stop())


@app.post('/api/desktop/sessions/<key>/analyse')
def desktop_analyse(key):
    check_other_modes()
    return jsonify(desktop_manager.analyze(key, request.get_json(silent=True) or {}))


@app.get('/api/desktop/sessions/<key>/media/<filename>')
def desktop_media(key, filename):
    import re
    if filename not in ('mic.wav', 'remote.wav') and not re.fullmatch(r'frame_\d{5}\.jpg', filename):
        raise ValueError('Unknown recording file')
    return send_file(desktop_manager.folder(key) / filename, conditional=True)


@app.post('/api/desktop/sessions/<key>/report-review')
def desktop_report_review(key):
    check_other_modes()
    return jsonify(desktop_manager.save_report_review(key, request.get_json(silent=True) or {}))


@app.get('/api/desktop/sessions/<key>/download/<filename>')
def desktop_download(key, filename):
    desktop_manager.folder(key)
    if filename not in ('report.html', 'report.md', 'report.json', 'transcript.txt', 'review_evidence.json', 'face_association.json', 'engagement.json'):
        raise ValueError('Unknown report format')
    folder = desktop_manager.export_folder(key)
    return send_from_directory(folder, filename, as_attachment=True)


@app.route('/legacy')
def legacy():
    return send_from_directory(app.static_folder, 'index.html')


@app.before_request
def local_write_requests():
    if request.host.split(':', 1)[0] not in {'127.0.0.1', 'localhost'}:
        return jsonify({'error': 'Local host required'}), 403
    # A random website must not start recording through the loopback server.
    if request.method == 'POST' and request.headers.get('Origin'):
        if request.headers['Origin'] != request.host_url.rstrip('/'):
            return jsonify({'error': 'Cross-origin request refused'}), 403
    if request.method == 'POST':
        if request.is_json and not isinstance(request.get_json(silent=True), dict):
            return jsonify({'ok': False, 'error': 'Request body must be a JSON object'}), 400
        mutation_lock.acquire()
        g.mutation_locked = True


@app.teardown_request
def unlock_mutation(_error):
    if g.pop('mutation_locked', False):
        mutation_lock.release()


@app.get('/favicon.ico')
def favicon():
    return '', 204


@app.errorhandler(ValueError)
def invalid_request(error):
    return jsonify({'ok': False, 'error': str(error)}), 400


@app.get('/api/bot/status')
def bot_status():
    return jsonify(bot_manager.status())


@app.get('/api/bot/preflight')
def bot_preflight():
    from readiness import check_readiness
    provider = request.args.get('provider', 'deepgram')
    bot_manager._check_provider(provider)
    return jsonify(check_readiness(PROJECT_ROOT, provider))


@app.get('/api/bot/captures')
def bot_history():
    return jsonify(bot_manager.history())


@app.get('/api/bot/captures/<capture_id>')
def bot_detail(capture_id):
    return jsonify(bot_manager.detail(capture_id))


@app.post('/api/bot/start')
def bot_start():
    if desktop_manager.status()['state'] in DESKTOP_BUSY:
        raise ValueError('Finish the desktop job before switching modes')
    body = request.get_json(silent=True) or {}
    if manager.status()['state'] in ('recording', 'analysing'):
        raise ValueError('Stop the screen-recording job first')
    return jsonify(bot_manager.start(body.get('url'), body.get('duration', 180), body.get('provider', 'deepgram')))


@app.post('/api/bot/stop')
def bot_stop():
    return jsonify(bot_manager.stop())


@app.post('/api/bot/captures/<capture_id>/analyse')
def bot_analyze(capture_id):
    if desktop_manager.status()['state'] in DESKTOP_BUSY:
        raise ValueError('Finish the desktop job before switching modes')
    if manager.status()['state'] in ('recording', 'analysing'):
        raise ValueError('Stop the screen-recording job first')
    return jsonify(bot_manager.analyze(capture_id, (request.get_json(silent=True) or {}).get('provider', 'deepgram')))


@app.post('/api/bot/captures/<capture_id>/speakers')
def bot_review(capture_id):
    return jsonify(bot_manager.save_review(capture_id, (request.get_json(silent=True) or {}).get('assignments')))


@app.post('/api/bot/captures/<capture_id>/report-review')
def bot_report_review(capture_id):
    return jsonify(bot_manager.save_report_review(capture_id, request.get_json(silent=True) or {}))


@app.get('/api/bot/captures/<capture_id>/audio/<label>')
def bot_audio(capture_id, label):
    return send_file(bot_manager.audio_path(capture_id, label), mimetype='audio/wav', conditional=True)


@app.get('/api/bot/captures/<capture_id>/download/<filename>')
def bot_download(capture_id, filename):
    allowed = {'report.html', 'report.md', 'report.json', 'transcript.txt', 'utterances.json', 'analysis_evidence.json', 'engagement.json', 'validation.json'}
    if filename not in allowed:
        raise ValueError('Unknown report format')
    if filename == 'validation.json':
        response = jsonify(bot_manager.detail(capture_id)['quality'])
        if request.args.get('attachment') == '1':
            response.headers['Content-Disposition'] = 'attachment; filename=validation.json'
        return response
    folder = bot_manager.capture_dir(capture_id)
    path = bot_manager.report_dir(folder) / filename
    if not path.is_file():
        return jsonify({'error': 'Report has not been generated yet'}), 404
    response = send_file(path, as_attachment=request.args.get('attachment') == '1', download_name=filename, max_age=0)
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.route("/api/status")
def status():
    return jsonify(manager.status())


@app.route("/api/monitors")
def monitors():
    """Monitor list plus a preview of each, so the user confirms they are
    recording the right screen BEFORE the meeting rather than discovering
    it afterwards -- a mistake that has already cost a real recording."""
    import mss

    result = []
    with mss.MSS() as sct:
        for i, m in enumerate(sct.monitors):
            if i == 0:
                continue  # index 0 is the union of all monitors, not a screen
            result.append({"index": i, "width": m["width"], "height": m["height"]})
    return jsonify(result)


@app.route("/api/monitor-preview/<int:index>")
def monitor_preview(index: int):
    import cv2

    from capture import grab_monitor_frame

    # Encoded in memory, never written to disk. The previous version
    # wrote one temp file per monitor, and two overlapping refreshes
    # raced on it -- the browser received a truncated image
    # (ERR_CONTENT_LENGTH_MISMATCH). JPEG, not PNG: this refreshes on a
    # timer and a screenshot compresses far better as JPEG with no
    # meaningful loss for a preview.
    width = min(int(request.args.get("w", 800)), 1920)
    try:
        frame = grab_monitor_frame(index, max_width=width)
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            raise RuntimeError("could not encode the preview")
        return send_file(BytesIO(buffer.tobytes()), mimetype="image/jpeg", max_age=0)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/preflight")
def preflight():
    """Warn about audio already playing. Loopback captures everything the
    machine outputs, so a video in another tab becomes a participant."""
    try:
        from capture import check_preflight_audio

        return jsonify(check_preflight_audio())
    except Exception as e:
        return jsonify({"rms": 0.0, "audio_detected": False, "error": str(e)})


@app.route("/api/start", methods=["POST"])
def start():
    if desktop_manager.status()['state'] in DESKTOP_BUSY:
        raise ValueError('Finish the desktop job before switching modes')
    if bot_manager.status()['state'] in ('joining', 'recording', 'stopping', 'analysing'):
        raise ValueError('A Meet bot job is running')
    body = request.get_json(silent=True) or {}
    return jsonify(manager.start_recording(
        monitor_index=int(body.get("monitor", 1)),
        fps=int(body.get("fps", 1)),
    ))


@app.route("/api/stop", methods=["POST"])
def stop():
    result = manager.stop_recording()
    # Analysis starts automatically -- stopping the meeting IS the request
    # for a report, and making the user press a second button adds nothing.
    if result.get("ok") and (request.get_json(silent=True) or {}).get("analyse", True):
        manager.start_analysis(result["recording_path"])
    return jsonify(result)


@app.route("/api/analyse", methods=["POST"])
def analyse():
    if desktop_manager.status()['state'] in DESKTOP_BUSY:
        raise ValueError('Finish the desktop job before switching modes')
    if bot_manager.status()['state'] in ('joining', 'recording', 'stopping', 'analysing'):
        raise ValueError('A Meet bot job is running')
    body = request.get_json(silent=True) or {}
    path = body.get("path")
    if not path:
        return jsonify({"ok": False, "error": "no path given"}), 400
    return jsonify(manager.start_analysis(path, names=body.get("names")))


@app.route("/api/sessions")
def sessions():
    return jsonify(manager.list_sessions())


@app.route("/api/reset", methods=["POST"])
def reset():
    manager.reset()
    return jsonify({"ok": True})


@app.route("/report/<path:session_name>")
def report(session_name: str):
    base = (PROJECT_ROOT / 'reports').resolve()
    report_path = (base / session_name / 'report.html').resolve()
    if not report_path.is_relative_to(base):
        raise ValueError('Invalid report path')
    if not report_path.exists():
        return f"No report yet for {session_name}", 404
    return send_file(str(report_path))


def _warm_imports():
    """Load the heavy analysis stack in the background at startup.

    Importing TensorFlow, MediaPipe and DeepFace costs 30-60s. Paying it
    when the app launches -- while the user is still choosing a screen --
    means the first report doesn't spend its first minute apparently
    doing nothing. Failures here are ignored: this is a head start, and
    the real import inside the analysis will surface any genuine problem.
    """
    try:
        import main  # noqa: F401

        print("Analysis modules loaded.")
    except Exception as e:
        print(f"(Could not pre-load analysis modules: {e})")


def main(port: int = 5055, open_browser: bool = True):
    url = f"http://127.0.0.1:{port}"
    print(f"Meeting Intelligence -- {url}")
    # Bot mode does not need the mixed-file diarizer/DeepFace stack at startup.
    if open_browser:
        try:
            from popup import open_transcript_window

            open_transcript_window(url, width=1100, height=820, position="left")
        except Exception:
            webbrowser.open(url)
    # threaded: status polling must keep working while a long analysis runs.
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the Meeting Intelligence app.")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    main(port=args.port, open_browser=not args.no_browser)
