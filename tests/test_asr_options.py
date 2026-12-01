import sys
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audio'))
from asr_options import validate_options
from transcribe_deepgram import _words_to_segments
import transcribe_deepgram as dg

class SpeechSettingsTests(unittest.TestCase):
    def test_full_speech_request_and_empty_result_keep_configuration(self):
        response=MagicMock(status_code=200)
        response.json.return_value={'results':{'channels':[{'alternatives':[{'words':[]}]}]},'metadata':{'request_id':'fixture'}}
        with patch.object(dg,'_api_key',return_value='test'),patch.object(dg,'extract_wav'),patch.object(dg.requests,'post',return_value=response) as post:
            result=dg.transcribe_and_diarize('unused.wav',language='multi',filler_words=True)
        self.assertEqual(post.call_args.kwargs['params']['filler_words'],'true')
        self.assertEqual(post.call_args.kwargs['params']['language'],'multi')
        self.assertEqual(result['segments'],[])
        self.assertTrue(result['filler_words'])
        self.assertEqual(result['model_requested'],'nova-3')

    def test_rejects_bad_counts_and_unbounded_context(self):
        for value in [True,0,21,2.5,'2']:
            with self.assertRaises(ValueError):validate_options({'remote_speakers':value})
        for value in [{'language':'auto'},{'keyterms':'not a list'},{'keyterms':['one two three four five six seven']},[]]:
            with self.assertRaises(ValueError):validate_options(value)
        self.assertEqual(validate_options({'keyterms':[' ICP ','ICP']})['keyterms'],['ICP'])

    def test_deepgram_silence_does_not_count_as_continuous_speech(self):
        rows=_words_to_segments([{'word':'Hello','start':0,'end':1,'speaker':0,'confidence':.9},
                                 {'word':'Again','start':9,'end':10,'speaker':0,'speaker_confidence':.8}])
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['end'],1)
        self.assertEqual(rows[1]['words'][0]['speaker_confidence'],.8)
