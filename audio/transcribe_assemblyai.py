"""AssemblyAI prerecorded REST adapter for the bot's separate audio tracks.

Provider speaker labels default off for separate bot tracks. Opt-in diarization
supports mixed-recording experiments with a distinct resumable-job identity.
"""
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
API_URL = 'https://api.assemblyai.com/v2'
ASSEMBLYAI_MODEL = 'universal-3-5-pro'
CACHE_NAMESPACE = 'assemblyai_universal-3-5-pro_en_v1'


def _api_key():
    load_dotenv(ROOT / '.env')
    return (os.environ.get('ASSEMBLYAI_API_KEY') or '').strip()


def is_available():
    return bool(_api_key())


def _response(response, operation):
    if not 200 <= response.status_code < 300:
        # Do not include provider bodies: they can contain audio URLs or input text.
        hint = {401: 'check ASSEMBLYAI_API_KEY', 403: 'check account access',
                429: 'quota or rate limit reached'}.get(response.status_code, 'check provider status and request configuration')
        raise RuntimeError(f'AssemblyAI {operation}: HTTP {response.status_code}; {hint}')
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError('AssemblyAI returned an invalid response')
    return payload


def normalize_transcript(payload, *, diarize=False):
    """Milliseconds become seconds, preserving silence, punctuation and confidence."""
    segments, current = [], []

    def flush():
        if current:
            segments.append({'start': current[0]['start'], 'end': current[-1]['end'],
                             'text': ' '.join(w['word'].strip() for w in current), 'words': list(current)})
            if diarize:
                segments[-1]['speaker'] = current[0]['speaker']

    for item in payload.get('words') or []:
        start, end = item['start'] / 1000, item['end'] / 1000
        text = item.get('text', '').strip()
        if (not all(math.isfinite(t) for t in (start, end)) or start < 0 or end < start
                or (end == start and not diarize)):
            raise RuntimeError('AssemblyAI returned invalid word timestamps')
        if not text:
            continue
        if current and (start < current[-1]['start']):
            raise RuntimeError('AssemblyAI word timestamps are out of order')
        speaker = str(item['speaker']) if item.get('speaker') is not None else 'UNKNOWN'
        if current and (start - current[-1]['end'] >= .8 or
                        (diarize and speaker != current[-1]['speaker'])):
            flush()
            current = []
        current.append({'word': ' ' + text, 'start': start, 'end': end,
                        'confidence': item.get('confidence')})
        if diarize:
            current[-1]['speaker'] = speaker
            if end == start:
                # Preserve provider text without fabricating a positive duration.
                current[-1]['timing_uncertain'] = True
    flush()
    if not segments and (payload.get('text') or '').strip():
        raise RuntimeError('AssemblyAI returned text without word timing; cannot align it to meeting identities')
    return {'segments': segments, 'backend': 'assemblyai', 'model_requested': ASSEMBLYAI_MODEL,
            'model_used': payload.get('speech_model_used'), 'transcript_id': payload.get('id'),
            'language': payload.get('language_code'), 'audio_duration': payload.get('audio_duration')}


def transcribe_assemblyai(audio_path, *, job_path=None, timeout_seconds=900, diarize=False,
                          language='en', model=ASSEMBLYAI_MODEL, speakers_expected=None, keyterms=None,
                          disfluencies=False):
    """Upload a WAV, submit once, then poll. A saved job can resume after a timeout.

    language='auto' enables native code switching. Optional diarization returns anonymous speaker labels;
    no name inference, summary or identification add-ons. Failures never switch ASR.
    """
    key = _api_key()
    if not key:
        raise RuntimeError('ASSEMBLYAI_API_KEY is not set; add it to the project .env')
    if timeout_seconds <= 0:
        raise ValueError('Transcription timeout must be positive')
    if language not in ('en', 'auto', 'en-hi'):
        raise ValueError('Language must be en, auto or en-hi')
    if language == 'en-hi' and model != ASSEMBLYAI_MODEL:
        raise ValueError('Constrained code switching requires Universal-3.5 Pro')
    if model not in (ASSEMBLYAI_MODEL, 'universal-2'):
        raise ValueError('Unsupported AssemblyAI model')
    if speakers_expected is not None and (not diarize or type(speakers_expected) is not int or not 1 <= speakers_expected <= 20):
        raise ValueError('Expected speakers must be an integer from 1 to 20 with diarization enabled')
    if keyterms is not None and (not isinstance(keyterms,list) or len(keyterms)>50 or
            any(not isinstance(t,str) or not t.strip() or len(t)>100 or len(t.split())>6 for t in keyterms)):
        raise ValueError('Use up to 50 short vocabulary terms')
    path = Path(audio_path)
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    identity = f'{CACHE_NAMESPACE}{"_diarize_v1" if diarize else ""}:{digest}'
    if language != 'en':
        identity += ':' + language
    if model != ASSEMBLYAI_MODEL:
        identity += ':' + model
    if speakers_expected is not None:
        identity += ':speakers=' + str(speakers_expected)
    if keyterms:
        identity += ':terms=' + hashlib.sha256(json.dumps(keyterms,ensure_ascii=False).encode()).hexdigest()
    if disfluencies:
        identity += ':verbatim'
    state_path = Path(job_path) if job_path else None
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path and state_path.exists() else {}
    if state.get('identity') != identity or state.get('status') == 'error':
        state = {}

    def save():
        if state_path:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = state_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
            temporary.replace(state_path)

    deadline = time.monotonic() + timeout_seconds

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('AssemblyAI transcription timed out; a saved job can be resumed by rebuilding')
        return min(180, seconds)

    with requests.Session() as session:
        session.headers['authorization'] = key
        if not state.get('id'):
            with path.open('rb') as audio:
                upload = _response(session.post(API_URL + '/upload', data=audio,
                    headers={'Content-Type': 'application/octet-stream'}, timeout=remaining()), 'upload')
            if not isinstance(upload.get('upload_url'), str) or not upload['upload_url'].startswith('https://'):
                raise RuntimeError('AssemblyAI upload did not return an audio URL')
            job = _response(session.post(API_URL + '/transcript', json={
                'audio_url': upload['upload_url'], 'speech_models': [model],
                **({'language_codes': ['en', 'hi']} if language == 'en-hi' else
                   {'language_detection': True} if language == 'auto' else {'language_code': 'en'}),
                **({'language_detection_options': {'code_switching': True}}
                   if language == 'auto' and model == 'universal-2' else {}),
                'speaker_labels': diarize, 'punctuate': True, 'format_text': True,
                **({'speakers_expected': speakers_expected} if speakers_expected is not None else {}),
                **({'keyterms_prompt': keyterms} if keyterms else {}),
                **({'disfluencies': True} if disfluencies else {}),
            }, timeout=remaining()), 'submit')
            state = {'identity': identity, 'id': job.get('id'), 'status': job.get('status')}
            if not isinstance(state['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', state['id']):
                raise RuntimeError('AssemblyAI did not return a valid transcript ID')
            save()
        if not isinstance(state['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', state['id']):
            raise ValueError('Invalid saved AssemblyAI transcript ID')
        while True:
            payload = _response(session.get(API_URL + '/transcript/' + state['id'], timeout=remaining()), 'poll')
            status = payload.get('status')
            if status == 'completed':
                result = normalize_transcript(payload, diarize=diarize)
                result['language_requested'] = language
                result['model_requested'] = model
                result['request_options'] = {'language':language,'model':model,'diarize':diarize,
                    'speakers_expected':speakers_expected,'keyterms':keyterms or [],'disfluencies':bool(disfluencies)}
                state['status'] = status
                save()
                return result
            if status == 'error':
                state['status'] = status
                save()
                raise RuntimeError(f'AssemblyAI transcription failed (job {state["id"]}); check the provider dashboard')
            if status not in ('queued', 'processing'):
                raise RuntimeError('AssemblyAI returned an unexpected job status')
            time.sleep(min(3, remaining()))
