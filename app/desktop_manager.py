"""Supervise one low-priority desktop worker; bounded waits, persistent results."""
import atexit
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from desktop_pipeline import ROOT, read, write, stage, validate_review
from worker_runtime import terminate_worker, worker_environment

BUSY = {'starting', 'recording', 'stopping', 'transcribing', 'analysing'}


class DesktopManager:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.base = self.root / 'desktop_sessions'
        self.lock = threading.RLock()
        self.process = None
        self.current = None
        self.closing = False
        atexit.register(self.shutdown)

    def shutdown(self):
        with self.lock:
            self.closing = True
            process = self.process
            if process and process.poll() is None:
                if self.current:
                    (self.current / 'stop').touch()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._terminate(process)

    @staticmethod
    def _terminate(process):
        # Windows venv launchers can have a child Python process. Kill the owned
        # process tree, not only its small launcher, on a bounded-job timeout.
        terminate_worker(process)

    def folder(self, key):
        if not isinstance(key, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', key):
            raise ValueError('Invalid desktop session')
        path = (self.base / key).resolve()
        if path.parent != self.base.resolve() or not (path / 'config.json').exists():
            raise ValueError('Desktop session not found')
        return path

    def status(self):
        with self.lock:
            if not self.current:
                return {'state': 'idle', 'stage': 'Ready'}
            result = self._saved_status(self.current)
            if result['state'] in ('recording', 'starting') and (self.current / 'stop').exists():
                result.update(state='stopping', stage='Saving recording')
            return {**result, 'id': self.current.name}

    def _saved_status(self, folder):
        try:
            status = read(folder / 'status.json')
            if not isinstance(status, dict) or not isinstance(status.get('state'), str):
                raise ValueError('Invalid saved status')
        except (OSError, ValueError):
            return {'state':'failed','stage':'Saved session status unreadable; recording files retained'}
        if folder != self.current and status['state'] in BUSY:
            return {**status,'state':'failed','stage':'Previous job interrupted; saved files retained',
                    'error':'Retry transcription or rebuild the saved report.'}
        return status

    def _launch(self, folder, operation, state, label, timeout):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('Desktop job already running')
            stage(folder, state, label)
            self.current = folder
            env = worker_environment()
            flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            if operation != 'record':
                flags |= getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
            log = (folder / 'worker.log').open('ab')
            try:
                self.process = subprocess.Popen([sys.executable, str(ROOT / 'app/desktop_pipeline.py'), operation, str(folder)],
                    cwd=str(self.root), env=env, stdout=log, stderr=log, creationflags=flags)
            except Exception as exc:
                stage(folder, 'failed', 'Could not start worker', error=type(exc).__name__)
                raise
            finally:
                log.close()
            process = self.process

        def watch():
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._terminate(process)
                process.wait(timeout=10)
                stage(folder, 'failed', 'Time limit reached; saved files retained', error='Retry the saved session; no local model fallback was started.')
                return
            with self.lock:
                if self.process is not process:
                    return
                status = self._saved_status(folder)
                if code != 0 and status['state'] != 'failed':
                    stage(folder, 'failed', 'Worker exited unexpectedly; saved files retained', error=f'Worker exit {code}')
                elif status['state'] in BUSY:
                    stage(folder, 'failed', 'Worker stopped before completing; saved files retained', error='Retry the saved session.')
                elif operation == 'record' and status['state'] == 'saved' and not self.closing:
                    self._launch(folder, 'transcribe', 'transcribing', 'Preparing transcript', 550)
        threading.Thread(target=watch, daemon=True).start()

    def start(self, body):
        from transcribe_assemblyai import is_available
        from asr_options import validate_options
        options = validate_options(body.get('transcription'))
        if not is_available():
            raise ValueError('AssemblyAI key is missing; configure it before recording')
        monitor, duration = int(body.get('monitor', 1)), int(body.get('duration', 180))
        if monitor < 1 or not 10 <= duration <= 3600:
            raise ValueError('Choose a monitor and a duration between 10 seconds and one hour')
        endpoints = {key:body.get(key, '') for key in ('output_device','microphone_device')}
        if any(not isinstance(v,str) or len(v)>250 for v in endpoints.values()):
            raise ValueError('Invalid audio device selection')
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('Desktop job already running')
            key = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
            folder = self.base / key
            folder.mkdir(parents=True)
            write(folder / 'config.json', {'monitor': monitor, 'duration': duration, **endpoints, 'transcription':options})
            self._launch(folder, 'record', 'starting', 'Opening audio devices', duration + 40)
            return {'ok': True, 'id': key}

    def stop(self):
        with self.lock:
            if self.status()['state'] not in ('starting', 'recording', 'stopping'):
                raise ValueError('No desktop recording is running')
            (self.current / 'stop').touch()
            return {'ok': True}

    def detail(self, key):
        folder = self.folder(key)
        from report_review import detail
        return {'id': key, 'status': self._saved_status(folder),
                'transcription_options':read(folder/'config.json').get('transcription',{}),
                'report_review': detail(folder, self.root / 'reports' / ('desktop_' + key)),
                'manifest': read(folder / 'manifest.json') if (folder / 'manifest.json').exists() else None,
                'transcript': read(folder / 'review.json') if (folder / 'review.json').exists() else
                    read(folder / 'transcript.json') if (folder / 'transcript.json').exists() else None}

    def save_report_review(self, key, body):
        from report_review import save
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('Wait for the active job to finish before exporting')
            folder = self.folder(key)
            return save(folder, self.root / 'reports' / ('desktop_' + key), body)

    def export_folder(self, key):
        from report_review import detail
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('Wait for the active job to finish before exporting')
            folder = self.folder(key)
            output = self.root / 'reports' / ('desktop_' + key)
            review = detail(folder, output)
            if not review or not review['approved']:
                raise ValueError('Review and confirm this report before exporting')
            return output

    def history(self):
        rows = []
        for folder in sorted(self.base.glob('*'), reverse=True):
            if folder.name.startswith('hardware_smoke_') or not (folder / 'config.json').is_file():
                continue
            rows.append({**self._saved_status(folder), 'id': folder.name})
        return rows

    def analyze(self, key, body):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('Desktop job already running')
            folder = self.folder(key)
            if body.get('retry_transcription'):
                if 'transcription' in body:
                    from asr_options import validate_options
                    config=read(folder/'config.json')
                    config['transcription']=validate_options(body['transcription'])
                    write(folder/'config.json',config)
                self._launch(folder, 'transcribe', 'transcribing', 'Retrying saved audio', 550)
            else:
                review = validate_review(read(folder / 'transcript.json'), body, read(folder / 'manifest.json')['duration'])
                write(folder / 'review.json', review)
                self._launch(folder, 'report', 'analysing', 'Building reviewed report', 600)
            return {'ok': True}
