"""Bounded OpenRouter structured extraction; callers validate the response schema."""
import os
from pathlib import Path
import requests
from dotenv import load_dotenv


def call_with_schema(prompt, response_model, model='google/gemini-2.5-flash'):
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    key = os.environ['OPENROUTER_API_KEY'].strip()
    response = requests.post('https://openrouter.ai/api/v1/chat/completions',
        headers={'Authorization': 'Bearer ' + key},
        json={'model': model, 'messages': [{'role': 'user', 'content': prompt}],
              'temperature': .1, 'max_tokens': 6000,
              'provider': {'require_parameters': True},
              'response_format': {'type': 'json_schema', 'json_schema': {
                  'name': response_model.__name__, 'schema': response_model.model_json_schema()}}},
        timeout=(10, 45))
    if not response.ok:
        raise RuntimeError(f'OpenRouter HTTP {response.status_code}')
    data = response.json()
    return response_model.model_validate_json(data['choices'][0]['message']['content'])
