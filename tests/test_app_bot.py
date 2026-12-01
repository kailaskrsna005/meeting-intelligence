import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from bot_manager import BotManager, write_json
import server


class BotAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.manager = BotManager(self.temp.name)
        self.folder = self.manager.captures / '12345'
        self.manifest = {'usable_audio': True, 'started_at_ms': 1000, 'ended_at_ms': 3000,
                         'participants': [{'participant_id': 'alice', 'name': 'Alice'}],
                         'tracks': [{'label': 'TRACK_00', 'output_slot': 0, 'health': 'nonzero_audio'}]}
        write_json(self.folder / 'manifest.json', self.manifest)

    def test_invalid_urls_ids_durations_and_double_start(self):
        for url in ['http://meet.google.com/abc-defg-hij', 'https://example.com', 'https://meet.google.com.evil/abc-defg-hij']:
            with self.assertRaises(ValueError):
                self.manager.start(url)
        for duration in [-1, 0, 10801, float('nan')]:
            with self.assertRaises(ValueError):
                self.manager.start('https://meet.google.com/abc-defg-hij', duration)
        with self.assertRaises(ValueError):
            self.manager.capture_dir('../12345')
        self.manager.current['state'] = 'recording'
        with self.assertRaises(ValueError):
            self.manager.start('https://meet.google.com/abc-defg-hij')
        self.assertTrue(self.manager.stop()['ok'])
        self.assertTrue(self.manager.cancel.is_set())

    def test_review_is_scoped_archived_and_does_not_alter_capture(self):
        self.manager.save_review('12345', {'TRACK_00': 'alice'})
        self.manager.save_review('12345', {'TRACK_00': ''})
        detail = self.manager.detail('12345')
        self.assertEqual(detail['review']['tracks'], [])
        self.assertEqual(detail['manifest'], self.manifest)
        self.assertEqual(len(list((self.folder / 'local_review').glob('speaker_verification_*.json'))), 1)
        with self.assertRaises(ValueError):
            self.manager.save_review('12345', {'TRACK_00': 'stranger'})
        self.assertEqual(self.manager.history()[0]['id'], '12345')

    def test_http_contracts_and_cross_origin_rejection(self):
        with patch.object(server, 'bot_manager', self.manager):
            client = server.app.test_client()
            with client.get('/') as response:
                self.assertEqual(response.status_code, 200)
            self.assertEqual(client.get('/api/bot/captures/12345').status_code, 200)
            self.assertIn('quality', client.get('/api/bot/captures/12345').get_json())
            self.assertEqual(client.get('/api/bot/preflight?provider=unknown').status_code, 400)
            self.assertEqual(client.post('/api/bot/start', json={'url': 'invalid'}).status_code, 400)
            self.assertEqual(client.post('/api/bot/stop', json={}, headers={'Origin': 'https://evil.example'}).status_code, 403)
            self.assertEqual(client.get('/api/bot/captures/12345/download/.env').status_code, 400)
            self.assertEqual(client.get('/api/bot/captures/12345/download/report.html').status_code, 404)
            self.assertEqual(client.post('/api/bot/captures/12345/speakers', json={'assignments': {'TRACK_00': 'alice'}}).status_code, 200)

    def test_history_excludes_presentation_devices_and_analysis_rejects_legacy_job(self):
        self.manifest['participants'].append({'participant_id': 'share', 'parent_id': 'alice', 'name': 'Alice'})
        write_json(self.folder / 'manifest.json', self.manifest)
        self.assertEqual(self.manager.history()[0]['participants'], ['Alice'])
        with patch.object(server, 'bot_manager', self.manager), patch.object(server.manager, 'status', return_value={'state': 'recording'}):
            response = server.app.test_client().post('/api/bot/captures/12345/analyse', json={})
            self.assertEqual(response.status_code, 400)

    def test_cached_analysis_avoids_provider_calls(self):
        # Verify successful replay through the real report builder, without ASR/LLM/network.
        import hashlib
        import wave
        from combined import CombinedResult, PROMPT_TEMPLATE
        self.manifest['tracks'][0].update(track_id='a', path='TRACK_00.wav', start_ms=1000)
        write_json(self.folder / 'manifest.json', self.manifest)
        with wave.open(str(self.folder / 'TRACK_00.wav'), 'wb') as wav:
            wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x01\x00' * 16000)
        (self.folder / 'events.jsonl').write_text(json.dumps({'event': 'chunk', 'track_id': 'a', 'start_ms': 1000,
            'sample_count': 16000, 'sample_rate': 8000, 'participant_id': 'alice', 'participant_name': 'Alice'}))
        digest = hashlib.sha256((self.folder / 'TRACK_00.wav').read_bytes()).hexdigest()
        write_json(self.folder / 'analysis_cache' / f'deepgram_{digest}.json',
                   {'segments': [{'words': [{'start': .1, 'end': .8, 'word': 'Approved.'}]}]})
        transcript = '[0.10–0.80s] Alice: Approved.'
        key = hashlib.sha256(('chunked-v1' + PROMPT_TEMPLATE + transcript).encode()).hexdigest()
        write_json(self.folder / 'analysis_cache' / f'extraction_{key}.json',
                   CombinedResult(summary='Approved.', decisions=[], action_items=[], pending_topics=[]).model_dump())
        with patch('combined.extract_all', side_effect=AssertionError('Unexpected network request')):
            self.manager._analyze(self.folder, 'deepgram')
        self.assertEqual(self.manager.status()['state'], 'done', self.manager.status())


if __name__ == '__main__':
    unittest.main()
