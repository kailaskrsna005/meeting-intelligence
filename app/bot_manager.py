"""Local Meet capture jobs and repeatable analysis of saved captures."""
import hashlib
import json
import re
import sys
import threading
import time
import uuid
import subprocess
import shutil
import atexit
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in ('bot', 'audio', 'llm'):
    sys.path.insert(0, str(ROOT / directory))

BUSY = {'joining', 'recording', 'stopping', 'analysing'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


class BotManager:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.captures = self.root / 'bot/_captures'
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.current = {'state': 'idle', 'stage': 'Ready'}
        self.analysis_process = None
        atexit.register(self.shutdown)

    def shutdown(self):
        self.cancel.set()
        if self.analysis_process and self.analysis_process.poll() is None:
            from worker_runtime import terminate_worker
            terminate_worker(self.analysis_process)

    def status(self):
        with self.lock:
            return dict(self.current)

    def update(self, **values):
        with self.lock:
            self.current.update(values)

    def capture_dir(self, capture_id):
        if not isinstance(capture_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', capture_id):
            raise ValueError('Invalid recording ID')
        folder = (self.captures / capture_id).resolve()
        if folder.parent != self.captures.resolve() or not (folder / 'manifest.json').is_file():
            raise ValueError('Recording not found')
        return folder

    def report_dir(self, folder):
        for name in ('report', 'validation_deepgram'):
            if (folder / name / 'report.json').is_file():
                return folder / name
        return folder / 'report'

    def detail(self, capture_id):
        from quality_checks import capture_quality
        from report_review import detail as review_detail
        folder = self.capture_dir(capture_id)
        manifest = read_json(folder / 'manifest.json')
        report_dir = self.report_dir(folder)
        review = folder / 'local_review/speaker_verification.json'
        return {'id': capture_id, 'manifest': manifest, 'quality': capture_quality(folder, report_dir),
                'report_review': review_detail(folder, report_dir),
                'review': read_json(review) if review.exists() else None,
                'report': read_json(report_dir / 'report.json') if (report_dir / 'report.json').exists() else None}

    def history(self):
        rows = []
        if not self.captures.exists():
            return rows
        for path in sorted(self.captures.glob('*/manifest.json'), key=lambda p: p.stat().st_mtime, reverse=True):
            # Generated diagnostic fixtures stay in the test artifacts, not the user's meeting list.
            if not re.fullmatch(r'\d+(?:_[a-f0-9]+)?', path.parent.name):
                continue
            try:
                data = read_json(path)
                # Failed pre-join attempts have no recording epoch or analyzable meeting.
                if data.get('started_at_ms') is None:
                    continue
                rows.append({'id': path.parent.name, 'started_at_ms': data.get('started_at_ms'),
                             'usable_audio': data.get('usable_audio', False),
                             'duration_seconds': max(0, ((data.get('ended_at_ms') or 0) - (data.get('started_at_ms') or 0)) / 1000),
                             'participants': [p['name'] for p in data.get('participants', []) if p.get('name') and not p.get('is_self') and not p.get('parent_id')],
                             'has_report': (self.report_dir(path.parent) / 'report.html').exists()})
            except (OSError, ValueError, TypeError):
                continue
        return rows[:50]

    def start(self, url, duration=180, provider='deepgram'):
        if not isinstance(url, str) or not re.fullmatch(r'https://meet\.google\.com/[a-z]{3}-[a-z]{4}-[a-z]{3}', url.strip()):
            raise ValueError('Enter a Google Meet link such as https://meet.google.com/abc-defg-hij')
        duration = float(duration)
        if not 15 <= duration <= 10800:
            raise ValueError('Recording duration must be between 15 seconds and 3 hours')
        self._check_provider(provider)
        with self.lock:
            if self.current['state'] in BUSY:
                raise ValueError('Another meeting job is running')
            capture_id = f'{int(time.time())}_{uuid.uuid4().hex[:6]}'
            self.cancel.clear()
            self.current = {'state': 'joining', 'stage': 'Click Ask to join in the bot browser, then admit it',
                            'capture_id': capture_id, 'duration_limit': duration, 'provider': provider}
            threading.Thread(target=self._record, args=(url.strip(), duration, capture_id, provider), daemon=True).start()
        return {'ok': True, 'capture_id': capture_id}

    def stop(self):
        with self.lock:
            if self.current['state'] not in {'joining', 'recording', 'stopping'}:
                raise ValueError('No active recording to stop')
            self.cancel.set()
            self.current.update(state='stopping', stage='Saving audio and leaving the meeting')
        return {'ok': True}

    def _record(self, url, duration, capture_id, provider):
        folder = self.captures / capture_id
        try:
            from track_capture import record_call
            def progress(values):
                if self.cancel.is_set():
                    values['state'] = 'stopping'
                values['stage'] = 'Recording — you can speak now' if not self.cancel.is_set() else 'Saving recording'
                self.update(**values)
            record_call(url, folder, duration=duration, stop_requested=self.cancel.is_set, progress=progress)
            if not read_json(folder / 'manifest.json').get('usable_audio'):
                raise RuntimeError('No usable audio captured. Check remote microphones and recording health before retrying.')
            self.update(state='analysing', stage='Building report')
            self._analyze_supervised(folder, provider)
        except Exception as exc:
            self.update(state='failed', stage='Recording stopped', error=f'{type(exc).__name__}: {exc}')

    @staticmethod
    def _check_provider(provider):
        if provider not in {'deepgram', 'groq', 'local', 'assemblyai'}:
            raise ValueError('Unknown transcription provider')

    def analyze(self, capture_id, provider='deepgram'):
        self._check_provider(provider)
        folder = self.capture_dir(capture_id)
        manifest = read_json(folder / 'manifest.json')
        if manifest.get('started_at_ms') is None or not manifest.get('ended_at_ms') or manifest['ended_at_ms'] <= manifest['started_at_ms']:
            raise ValueError('The bot did not finish joining, so no meeting was recorded. Use Join & record to retry.')
        if not manifest.get('usable_audio'):
            raise ValueError('This recording has no usable audio')
        with self.lock:
            if self.current['state'] in BUSY:
                raise ValueError('Another meeting job is running')
            self.current = {'state': 'analysing', 'capture_id': capture_id, 'provider': provider,
                            'stage': 'Preparing recording'}
            threading.Thread(target=self._analyze_supervised, args=(folder, provider), daemon=True).start()
        return {'ok': True}

    def _analyze_supervised(self, folder, provider, timeout=900):
        """Keep heavy inference out of Flask and bound the entire analysis job."""
        from worker_runtime import worker_environment, terminate_worker
        status_path = folder / ('analysis_job_' + uuid.uuid4().hex + '.json')
        process = None
        try:
            with (folder / 'analysis_worker.log').open('ab') as log:
                process = subprocess.Popen([sys.executable,str(ROOT/'app/bot_worker.py'),
                    str(folder),provider,str(status_path)],cwd=self.root,env=worker_environment(),
                    stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)
                    | getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
            self.analysis_process = process
            deadline = time.monotonic() + timeout
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    terminate_worker(process)
                    raise TimeoutError('Analysis time limit reached; recording and caches are saved. Retry analysis.')
                if status_path.exists():
                    status = read_json(status_path)
                    if status.get('state') not in ('done','failed'):
                        self.update(**status)
                time.sleep(.5)
            status = read_json(status_path) if status_path.exists() else {}
            if status.get('state') not in ('done','failed') or (process.returncode and status.get('state') != 'failed'):
                raise RuntimeError('Analysis worker stopped before completion; saved recording retained')
            self.update(**status)
        except Exception as exc:
            self.update(state='failed',stage='Analysis stopped; recording is saved',error=str(exc))
        finally:
            if process and process.poll() is None:
                terminate_worker(process)
            if self.analysis_process is process:
                self.analysis_process = None

    def _analyze(self, folder, provider):
        try:
            # Rebuilding can replace reviewed findings or yield a partial report.
            # Retain the complete previous export before doing any analysis work.
            previous = self.report_dir(folder)
            if (previous / 'report.json').is_file():
                backup = folder / 'report_history' / str(time.time_ns())
                shutil.copytree(previous, backup)
            from analyze_capture import analyze_capture
            from combined import CombinedResult, extract_all
            cache = folder / 'analysis_cache'
            cache.mkdir(exist_ok=True)
            def transcribe(path):
                with Path(path).open('rb') as source:
                    digest = hashlib.file_digest(source, 'sha256').hexdigest()
                namespace = provider
                if provider == 'assemblyai':
                    from transcribe_assemblyai import CACHE_NAMESPACE
                    namespace = CACHE_NAMESPACE
                cached = cache / f'{namespace}_{digest}.json'
                if cached.exists():
                    self.update(stage=f'Using saved transcript for {Path(path).stem}')
                    return read_json(cached)
                self.update(stage=f'Transcribing {Path(path).stem} with {provider}')
                if provider == 'deepgram':
                    from transcribe_deepgram import transcribe_deepgram
                    result = transcribe_deepgram(str(path))
                elif provider == 'groq':
                    from transcribe_groq import transcribe_groq
                    result = transcribe_groq(str(path))
                elif provider == 'assemblyai':
                    from transcribe_assemblyai import transcribe_assemblyai
                    result = transcribe_assemblyai(str(path), job_path=cache / f'{namespace}_{digest}.job.json')
                else:
                    import torch
                    torch.set_num_threads(4)
                    from transcribe import transcribe
                    result = transcribe(str(path))
                result['backend'] = provider
                write_json(cached, result)
                return result
            def extract(transcript):
                self.update(stage='Extracting summary, decisions and tasks')
                from combined import PROMPT_TEMPLATE
                digest = hashlib.sha256(('chunked-v1' + PROMPT_TEMPLATE + transcript).encode()).hexdigest()
                cached = cache / f'extraction_{digest}.json'
                if cached.exists():
                    return CombinedResult.model_validate(read_json(cached))
                result = extract_all(transcript)
                if result:
                    write_json(cached, result.model_dump())
                return result
            review = folder / 'local_review/speaker_verification.json'
            analyze_capture(folder, transcriber=transcribe, extractor=extract,
                            speaker_verification=review if review.exists() else None, use_jev=True)
            from quality_checks import capture_quality
            quality = capture_quality(folder, folder / 'report')
            write_json(folder / 'report/validation.json', quality)
            self.update(state='done', stage='Report ready — review quality checks' if quality['status'] == 'needs_review' else 'Report ready', capture_id=folder.name, error=None)
        except Exception as exc:
            self.update(state='failed', stage='Analysis failed; recording is saved', error=f'{type(exc).__name__}: {exc}')

    def save_report_review(self, capture_id, body):
        from report_review import save
        from quality_checks import capture_quality
        with self.lock:
            if self.current['state'] in BUSY:
                raise ValueError('Wait for the current meeting job before editing its report')
            folder = self.capture_dir(capture_id)
            output = self.report_dir(folder)
            if capture_quality(folder, output)['report_stale']:
                raise ValueError('Rebuild the report with the saved speaker names before reviewing findings')
            return save(folder, output, body)

    def save_review(self, capture_id, assignments):
        from analysis_inputs import load_speaker_verification
        folder = self.capture_dir(capture_id)
        with self.lock:
            if self.current['state'] in BUSY:
                raise ValueError('Wait for the current job to finish before editing speaker labels')
            manifest = read_json(folder / 'manifest.json')
            tracks = {t['label']: t for t in manifest['tracks']}
            users = {p['participant_id']: p for p in manifest['participants']}
            rows = []
            if not isinstance(assignments, dict):
                raise ValueError('Speaker assignments must be an object')
            for label, pid in assignments.items():
                if not pid:
                    continue
                if label not in tracks or pid not in users or users[pid].get('is_self') or users[pid].get('parent_id'):
                    raise ValueError('Unknown track or participant')
                rows.append({'track': label, 'output_slot': tracks[label].get('output_slot'),
                             'participant_id': pid,
                             'participant_name': users[pid]['name'], 'human_identity_verified': True})
            evidence = {'capture_id': capture_id, 'started_at_ms': manifest['started_at_ms'],
                        'ended_at_ms': manifest['ended_at_ms'], 'automatic_identity_verified': False,
                        'verification_method': 'User listening review in local app; entire timed clip', 'tracks': rows}
            path = folder / 'local_review/speaker_verification.json'
            candidate = folder / 'local_review/review_candidate.json'
            write_json(candidate, evidence)
            try:
                load_speaker_verification(candidate, folder, manifest)
                if path.exists():
                    write_json(path.with_name(f'speaker_verification_{time.time_ns()}.json'), read_json(path))
                candidate.replace(path)
            finally:
                candidate.unlink(missing_ok=True)
        return {'ok': True, 'rebuild_required': True}

    def audio_path(self, capture_id, label):
        from analysis_inputs import crop_recording
        folder = self.capture_dir(capture_id)
        manifest = read_json(folder / 'manifest.json')
        track = next((t for t in manifest['tracks'] if t['label'] == label), None)
        if not track or track['health'] != 'nonzero_audio':
            raise ValueError('Audio track unavailable')
        destination = folder / 'listening' / f'{label}.wav'
        with self.lock:
            if not destination.exists():
                if crop_recording(folder / track['path'], destination, track['start_ms'],
                                  manifest['started_at_ms'], manifest['ended_at_ms']) is None:
                    raise ValueError('No audio in recording interval')
        return destination
