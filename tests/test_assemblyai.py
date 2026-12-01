import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'audio'))
import transcribe_assemblyai as aa


def response(payload, status=200):
    return MagicMock(status_code=status, json=MagicMock(return_value=payload))


class AssemblyAITests(unittest.TestCase):
    def test_diarization_splits_adjacent_speakers_and_preserves_unknown(self):
        result = aa.normalize_transcript({'words': [
            {'start': 0, 'end': 100, 'text': 'Hello', 'speaker': 'A'},
            {'start': 110, 'end': 200, 'text': 'Hi', 'speaker': 'B'},
            {'start': 210, 'end': 300, 'text': 'Unclear'}]}, diarize=True)
        self.assertEqual([s['speaker'] for s in result['segments']], ['A', 'B', 'UNKNOWN'])
        self.assertEqual(result['segments'][1]['words'][0]['speaker'], 'B')
        point = aa.normalize_transcript({'words': [
            {'start': 100, 'end': 100, 'text': 'Point', 'speaker': 'A'}]}, diarize=True)
        self.assertTrue(point['segments'][0]['words'][0]['timing_uncertain'])
        self.assertEqual(point['segments'][0]['start'], point['segments'][0]['end'])

    def test_words_preserve_timing_punctuation_and_silence_without_names(self):
        result = aa.normalize_transcript({'words': [
            {'start': 250, 'end': 500, 'text': 'Hello,', 'speaker': 'A'},
            {'start': 600, 'end': 900, 'text': 'Sam.'},
            {'start': 2500, 'end': 3000, 'text': 'Friday.'}]})
        self.assertEqual(len(result['segments']), 2)
        self.assertEqual(result['segments'][0]['start'], .25)
        self.assertEqual(result['segments'][0]['text'], 'Hello, Sam.')
        self.assertEqual(result['segments'][1]['start'], 2.5)
        self.assertNotIn('speaker', result['segments'][0])
        self.assertEqual(aa.normalize_transcript({'words': [], 'text': ''})['segments'], [])

    def test_invalid_or_missing_word_timing_does_not_fabricate_alignment(self):
        for payload in [{'text': 'Speech without timing'}, {'words': [{'start': -1, 'end': 20, 'text': 'Bad'}]},
                        {'words': [{'start': 3, 'end': 2, 'text': 'Bad'}]}]:
            with self.assertRaises(RuntimeError):
                aa.normalize_transcript(payload)

    def test_missing_key_fails_before_upload(self):
        with patch.object(aa, '_api_key', return_value=''), patch.object(aa.requests, 'Session') as session:
            with self.assertRaisesRegex(RuntimeError, 'ASSEMBLYAI_API_KEY'):
                aa.transcribe_assemblyai('unused.wav')
            session.assert_not_called()

    def test_submit_poll_and_resume_do_not_upload_twice(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(aa, '_api_key', return_value='test-key'), patch.object(aa.requests, 'Session') as factory, patch.object(aa.time, 'sleep'):
            audio, job = Path(temp) / 'audio.wav', Path(temp) / 'job.json'
            audio.write_bytes(b'fixture audio')
            session = factory.return_value.__enter__.return_value
            session.post.side_effect = [response({'upload_url': 'https://cdn.assemblyai.com/upload/fixture'}), response({'id': 'job-1', 'status': 'queued'})]
            session.get.side_effect = [response({'status': 'processing'}), response({'id': 'job-1', 'status': 'completed', 'words': [{'start': 10, 'end': 40, 'text': 'Test.'}]})]
            aa.transcribe_assemblyai(audio, job_path=job)
            body = session.post.call_args_list[1].kwargs['json']
            self.assertEqual(body['speech_models'], ['universal-3-5-pro'])
            self.assertFalse(body['speaker_labels'])
            self.assertEqual(body['language_code'], 'en')
            session.post.reset_mock()
            session.get.side_effect = [response({'id': 'job-1', 'status': 'completed', 'words': []})]
            aa.transcribe_assemblyai(audio, job_path=job)
            session.post.assert_not_called()
            self.assertEqual(json.loads(job.read_text())['status'], 'completed')
            # Switching modes must create a new job, never reuse non-diarized output.
            session.post.side_effect = [response({'upload_url': 'https://cdn.assemblyai.com/fixture'}),
                                       response({'id': 'diarized-job', 'status': 'queued'})]
            session.get.side_effect = [response({'status': 'completed', 'words': [
                {'start': 0, 'end': 100, 'text': 'Test', 'speaker': 'A'}]})]
            result = aa.transcribe_assemblyai(audio, job_path=job, diarize=True)
            self.assertEqual(session.post.call_count, 2)
            self.assertTrue(session.post.call_args.kwargs['json']['speaker_labels'])
            self.assertEqual(result['segments'][0]['speaker'], 'A')

    def test_timeout_retains_job_for_retry_and_error_is_not_empty_success(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(aa, '_api_key', return_value='test-key'), patch.object(aa.requests, 'Session') as factory:
            audio, job = Path(temp) / 'audio.wav', Path(temp) / 'job.json'
            audio.write_bytes(b'fixture')
            session = factory.return_value.__enter__.return_value
            session.post.side_effect = [response({'upload_url': 'https://cdn.assemblyai.com/fixture'}), response({'id': 'job-2', 'status': 'queued'})]
            session.get.return_value = response({'status': 'processing'})
            with patch.object(aa.time, 'monotonic', side_effect=[0, 0, 0, 0, 2]):
                with self.assertRaises(TimeoutError):
                    aa.transcribe_assemblyai(audio, job_path=job, timeout_seconds=1)
            self.assertEqual(json.loads(job.read_text())['id'], 'job-2')
            session.post.reset_mock()
            session.get.return_value = response({'status': 'error', 'error': 'private provider detail'})
            with self.assertRaisesRegex(RuntimeError, 'transcription failed'):
                aa.transcribe_assemblyai(audio, job_path=job)
            session.post.assert_not_called()

    def test_http_errors_do_not_expose_provider_body(self):
        with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as error:
            aa._response(response({'error': 'secret'}, 401), 'submit')
        self.assertNotIn('secret', str(error.exception))

    def test_auto_language_invalidates_english_job_and_omits_english_lock(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(aa, '_api_key', return_value='test'), patch.object(aa.requests, 'Session') as factory:
            audio, job = Path(temp)/'audio.wav', Path(temp)/'job.json'
            audio.write_bytes(b'fixture')
            session = factory.return_value.__enter__.return_value
            session.post.side_effect = [response({'upload_url':'https://example.com/a'}), response({'id':'en-job'}),
                                       response({'upload_url':'https://example.com/b'}), response({'id':'auto-job'})]
            session.get.return_value = response({'status':'completed','words':[]})
            aa.transcribe_assemblyai(audio, job_path=job, diarize=True)
            aa.transcribe_assemblyai(audio, job_path=job, diarize=True, language='auto')
            self.assertEqual(session.post.call_count,4)
            body=session.post.call_args.kwargs['json']
            self.assertTrue(body['language_detection'])
            self.assertNotIn('language_code',body)
            aa.transcribe_assemblyai(audio, job_path=job, diarize=True, language='auto')
            self.assertEqual(session.post.call_count,4)


if __name__ == '__main__':
    unittest.main()
