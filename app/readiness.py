"""Local configuration checks. Never returns credential values or makes API calls."""
import importlib.util
import os
import shutil
from pathlib import Path
from dotenv import dotenv_values


def check_readiness(root, provider):
    root = Path(root)
    settings = {**dotenv_values(root / '.env'), **os.environ}
    rows = []

    def add(label, okay, detail):
        rows.append({'label': label, 'state': 'pass' if okay else 'missing', 'detail': detail})

    browser = Path(os.environ.get('PROGRAMFILES', 'C:/Program Files')) / 'Google/Chrome/Application/chrome.exe'
    add('Chrome and capture runtime', browser.is_file() and importlib.util.find_spec('playwright') is not None,
        'Local installation check; bot sign-in is checked when joining.')
    add('Local vision model', (root / 'vision/models/face_landmarker.task').is_file() and importlib.util.find_spec('mediapipe') is not None,
        'Face orientation runs locally. Keep participant cameras on during the test.')
    key = {'deepgram': 'DEEPGRAM_API_KEY', 'groq': 'GROQ_API_KEY', 'assemblyai': 'ASSEMBLYAI_API_KEY'}.get(provider)
    add('Transcription configuration', bool(str(settings.get(key) or '').strip()) if key else importlib.util.find_spec('whisper') is not None,
        f'{provider} selected. Configuration presence does not verify quota or credentials.' if key else 'Local Whisper installed; first use may need a model download.')
    add('Summary configuration', any(str(settings.get(k) or '').strip() for k in ('GROQ_API_KEY', 'GEMINI_API_KEY')),
        'Configured Groq/Gemini text processing; quota is checked when generating a report.')
    add('Visual classification configuration', bool(str(settings.get('OPENROUTER_API_KEY') or '').strip()),
        'Jev uses OpenRouter. Configuration presence does not verify quota or image availability.')
    free_mb = shutil.disk_usage(root).free // (1024 * 1024)
    add('Recording storage', free_mb >= 512, f'{free_mb} MB free; long recordings need additional space.')
    return {'ready': all(r['state'] == 'pass' for r in rows), 'checks': rows,
            'note': 'Local checks only; provider access, Meet sign-in and live identity must be verified during the test.'}
