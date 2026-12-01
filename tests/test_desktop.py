import copy
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import desktop_pipeline as dp
from desktop_manager import DesktopManager
import server


class DesktopTests(unittest.TestCase):
    def test_atomic_json_retries_transient_windows_destination_lock(self):
        original_replace=Path.replace
        attempts=[]
        def replace(path, destination):
            attempts.append(path)
            if len(attempts)==1:
                raise PermissionError('Windows reader holds destination')
            return original_replace(path,destination)
        with patch.object(Path,'replace',replace), patch.object(dp.time,'sleep'):
            dp.write(self.folder/'retry.json',{'saved':True})
        self.assertEqual(dp.read(self.folder/'retry.json'),{'saved':True})
        self.assertEqual(len(attempts),2)
        self.assertFalse(list(self.folder.glob('retry.json.*.tmp')))

    def test_audio_pause_preserves_timing_without_padding_callback_jitter(self):
        from io import BytesIO
        stream = BytesIO()
        with wave.open(stream, 'wb') as writer:
            writer.setparams((1,2,8000,0,'NONE','not compressed'))
            info = {'offset':2,'samples':8000,'rate':8000,'channels':1}
            self.assertEqual(dp.pad_audio_gap(writer, info, 3.02), 0)
            self.assertEqual(dp.pad_audio_gap(writer, info, 5), 16000)
            self.assertEqual(info['samples'], 24000)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / 'desktop_sessions' / 'fixture'
        self.folder.mkdir(parents=True)
        dp.write(self.folder / 'config.json', {'duration': 12, 'monitor': 1})
        self.manifest = {'duration': 12, 'tracks': {}, 'frames': [], 'warnings': []}
        for label in ('mic', 'remote'):
            path = self.folder / (label + '.wav')
            with wave.open(str(path), 'wb') as w:
                w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
                w.writeframes(b'\xff\x0f' * 8000)
            self.manifest['tracks'][label] = {'path': path.name, 'offset': 2 if label == 'remote' else 0}
        dp.write(self.folder / 'manifest.json', self.manifest)
        dp.stage(self.folder, 'saved', 'Saved')

    def fake_asr(self, path, **kwargs):
        label = Path(path).stem
        return {'segments': [{'start': .1, 'end': .8, 'speaker': 'A', 'text': label + ' hello'}]}

    def test_separate_channels_offset_cache_and_no_source_deletion(self):
        dp.transcribe(self.folder, self.fake_asr)
        value = dp.read(self.folder / 'transcript.json')
        self.assertEqual([r['speaker'] for r in value['rows']], ['MIC_A','REMOTE_A'])
        self.assertEqual(value['rows'][1]['start'], 2.1)
        dp.transcribe(self.folder, lambda *a, **kw: self.fail('Should use cache'))
        self.assertTrue((self.folder / 'mic.wav').exists())

    def test_transcription_context_is_track_specific_and_invalidates_cache(self):
        calls=[]
        def asr(path,**kwargs):
            calls.append((Path(path).stem,kwargs))
            return self.fake_asr(path,**kwargs)
        dp.transcribe(self.folder,asr)
        self.assertTrue(all(k['disfluencies'] for _,k in calls))
        config=dp.read(self.folder/'config.json')
        config['transcription']={'language':'en-hi','remote_speakers':2,'keyterms':['Acme']}
        dp.write(self.folder/'config.json',config)
        dp.transcribe(self.folder,asr)
        # The fixture channels have identical bytes: the initial result is reused.
        self.assertEqual(len(calls),3)
        self.assertEqual(calls[-1][1]['speakers_expected'],2)
        self.assertNotIn('speakers_expected',calls[-2][1])
        self.assertEqual(calls[-1][1]['language'],'en-hi')
        self.assertEqual(calls[-1][1]['keyterms'],['Acme'])
        dp.transcribe(self.folder,lambda *a,**k:self.fail('Configured cache was not reused'))

    def test_mixed_language_does_not_warn_about_expected_hindi(self):
        config=dp.read(self.folder/'config.json');config['transcription']={'language':'en-hi'}
        dp.write(self.folder/'config.json',config)
        dp.transcribe(self.folder,lambda *a,**k:{'segments':[{'start':0,'end':1,'speaker':'A','text':'नमस्ते'}]})
        self.assertFalse(any('Devanagari' in w for w in dp.read(self.folder/'transcript.json')['warnings']))

    def test_unexpected_script_is_preserved_and_flagged_for_review(self):
        dp.transcribe(self.folder, lambda *a, **k: {'segments':[{'start':0,'end':1,'speaker':'A','text':'नमस्ते'}]})
        result=dp.read(self.folder/'transcript.json')
        self.assertEqual(result['rows'][0]['text'],'नमस्ते')
        self.assertTrue(any('Devanagari' in w for w in result['warnings']))

    def test_short_acknowledgement_with_long_asr_span_is_flagged_not_retimed(self):
        dp.transcribe(self.folder, lambda *a, **k: {'segments':[
            {'start':0,'end':6,'speaker':'A','text':'Yeah.'}]})
        result=dp.read(self.folder/'transcript.json')
        self.assertEqual(result['rows'][0]['end']-result['rows'][0]['start'],6)
        self.assertEqual(sum('unusually long' in w for w in result['warnings']),1)

    def test_turn_review_does_not_rewrite_times_or_accept_bad_regions(self):
        dp.transcribe(self.folder, self.fake_asr)
        original = dp.read(self.folder / 'transcript.json')
        submitted = copy.deepcopy(original)
        submitted['rows'][0].update(name='Alice', start=500)
        clean = dp.validate_review(original, submitted, 12)
        self.assertEqual(clean['rows'][0]['start'], .1)
        submitted['regions'] = [{'name':'Alice','box':[.8,0,.5,.5], 'start':0,'end':12,'confirmed':True}]
        with self.assertRaises(ValueError):
            dp.validate_review(original, submitted, 12)

    def test_retry_preserves_matching_review_but_archives_changed_transcript(self):
        dp.transcribe(self.folder, self.fake_asr)
        review = dp.read(self.folder / 'transcript.json')
        review['rows'][0]['name'] = 'Alice'
        dp.write(self.folder / 'review.json', review)
        dp.transcribe(self.folder, self.fake_asr)
        self.assertEqual(dp.read(self.folder / 'review.json')['rows'][0]['name'], 'Alice')
        manifest = dp.read(self.folder / 'manifest.json')
        manifest['tracks']['remote']['offset'] = 4
        dp.write(self.folder / 'manifest.json', manifest)
        dp.transcribe(self.folder, self.fake_asr)
        self.assertFalse((self.folder / 'review.json').exists())
        self.assertEqual(len(list(self.folder.glob('review_before_retry_*.json'))), 1)

    def test_malformed_review_values_are_validation_errors(self):
        dp.transcribe(self.folder, self.fake_asr)
        original = dp.read(self.folder / 'transcript.json')
        for bad in (None, [], 42):
            review = copy.deepcopy(original)
            review['rows'][0] = bad
            with self.assertRaises(ValueError):
                dp.validate_review(original, review, 12)
        for bad in (None, [], {'name':[]}, {'name':'Alice','confirmed':True,'box':None},
                    {'name':'Alice','confirmed':True,'box':[0,0,1,1],'start':None,'end':12}):
            review = copy.deepcopy(original)
            review['rows'][0]['name'] = 'Alice'
            review['regions'] = [bad]
            with self.assertRaises(ValueError):
                dp.validate_review(original, review, 12)

    def test_cleared_speech_does_not_require_a_face(self):
        dp.transcribe(self.folder, self.fake_asr)
        original = dp.read(self.folder / 'transcript.json')
        review = copy.deepcopy(original)
        review['rows'][0].update(name='Alice', text='')
        review['rows'][1]['name'] = 'Bob'
        review.update(require_faces=True, regions=[{'name':'Bob','confirmed':True,'box':[0,0,1,1],'start':0,'end':12}])
        self.assertTrue(dp.validate_review(original, review, 12)['require_faces'])

    def test_report_keeps_unknowns_and_outputs_honest_visual_unavailability(self):
        from combined import CombinedResult
        dp.transcribe(self.folder, self.fake_asr)
        review = dp.read(self.folder / 'transcript.json')
        review['rows'][0]['name'] = 'Alice'
        dp.write(self.folder / 'review.json', review)
        with patch.object(dp, 'ROOT', self.root):
            report = dp.report(self.folder, lambda text: CombinedResult(summary='Fixture conversation.', decisions=[], action_items=[], pending_topics=[]))
        self.assertIn('UNKNOWN_REMOTE_A', report.transcript)
        self.assertTrue(all(p.engagement_unavailable for p in report.participants))
        self.assertTrue((self.root / 'reports/desktop_fixture/report.html').exists())
        self.assertEqual(dp.read(self.folder / 'status.json')['state'], 'done')

    def test_report_review_gates_exports_and_preserves_sources(self):
        from combined import CombinedResult
        from report_review import detail, save
        dp.transcribe(self.folder, self.fake_asr)
        dp.write(self.folder/'review.json',dp.read(self.folder/'transcript.json'))
        with patch.object(dp,'ROOT',self.root):
            dp.report(self.folder,lambda _:CombinedResult(summary='Draft',decisions=['Proposal'],action_items=[],pending_topics=[]))
        output=self.root/'reports/desktop_fixture'
        manager=DesktopManager(self.root)
        with self.assertRaises(ValueError):manager.export_folder('fixture')
        before=(self.folder/'transcript.json').read_bytes()
        edits=detail(self.folder,output)
        edits.update(confirmed=True,summary='Reviewed summary',decisions=[],
                     action_items=[{'task':'Send slides','owner':'Alice','due':'tomorrow'}])
        approved=save(self.folder,output,edits)
        self.assertTrue(approved['approved'])
        self.assertEqual(manager.export_folder('fixture'),output)
        self.assertEqual((self.folder/'transcript.json').read_bytes(),before)
        self.assertIn('Send slides',(output/'report.html').read_text(encoding='utf-8'))
        self.assertEqual(dp.read(output/'report_before_review.json')['decisions'],['Proposal'])
        with self.assertRaises(ValueError):save(self.folder,output,edits)
        review=dp.read(self.folder/'review.json');review['rows'][0]['name']='Bob'
        dp.write(self.folder/'review.json',review)
        with self.assertRaises(ValueError):manager.export_folder('fixture')

    def test_report_review_rejects_unconfirmed_or_malformed_edits(self):
        from combined import CombinedResult
        from report_review import detail, save
        dp.transcribe(self.folder,self.fake_asr)
        dp.write(self.folder/'review.json',dp.read(self.folder/'transcript.json'))
        with patch.object(dp,'ROOT',self.root):
            dp.report(self.folder,lambda _:CombinedResult(summary='Draft',decisions=[],action_items=[],pending_topics=[]))
        output=self.root/'reports/desktop_fixture'
        edits=detail(self.folder,output)
        with self.assertRaises(ValueError):save(self.folder,output,edits)
        edits.update(confirmed=True,action_items=[{'task':'','owner':None,'due':None}])
        with self.assertRaises(ValueError):save(self.folder,output,edits)
        self.assertFalse(detail(self.folder,output)['approved'])

    def test_routes_modes_cross_origin_and_path_confinement(self):
        manager = DesktopManager(self.root)
        with patch.object(server, 'desktop_manager', manager):
            client = server.app.test_client()
            with client.get('/') as response:
                self.assertIn(b'Join &amp; record', response.data)
                self.assertIn(b'href="/desktop"', response.data)
            with client.get('/desktop') as response:
                self.assertIn(b'without an extra guest', response.data)
                self.assertIn(b'Back to Meet bot', response.data)
            with client.get('/bot') as response:
                self.assertIn(b'Join &amp; record', response.data)
            self.assertEqual(client.get('/api/desktop/sessions/fixture/media/.env').status_code, 400)
            self.assertEqual(client.post('/api/desktop/start', json={}, headers={'Origin':'https://evil.example'}).status_code, 403)
            manager.current = self.folder
            dp.stage(self.folder, 'recording', 'Recording')
            self.assertEqual(client.post('/api/bot/start', json={'url':'https://meet.google.com/abc-defg-hij'}).status_code, 400)
        with self.assertRaises(ValueError):
            manager.folder('../secrets')

    def test_face_links_require_identity_and_time_and_abstain_between_samples(self):
        rows = [{'id':0,'name':'Alice','start':1,'end':3},
                {'id':1,'name':'Bob','start':1,'end':3},
                {'id':2,'name':'Alice','start':4.1,'end':4.5},
                {'id':3,'name':'','start':1,'end':3},
                {'id':4,'name':'Alice','start':9,'end':11}]
        observations = {'Alice':[{'timestamp':2,'frame_path':'frame.jpg'}]}
        regions = [{'name':'Alice','start':0,'end':8}]
        links = dp.face_links(rows, observations, regions)
        self.assertEqual([x['status'] for x in links], ['linked','unavailable','confirmed_tile_no_sample_in_turn','unavailable','unavailable'])
        self.assertEqual(links[0]['frame_paths'], ['frame.jpg'])
        self.assertEqual(links[1]['face_sample_count'], 0)

    def test_conflicting_tiles_and_missing_required_associations_are_rejected(self):
        dp.transcribe(self.folder, self.fake_asr)
        original = dp.read(self.folder / 'transcript.json')
        review = copy.deepcopy(original)
        review['rows'][0]['name'] = 'Alice'
        review['rows'][1]['name'] = 'Bob'
        review['require_faces'] = True
        review['regions'] = [{'name':'Alice','box':[0,0,.5,1],'start':0,'end':12,'confirmed':True}]
        with self.assertRaisesRegex(ValueError, 'Bob'):
            dp.validate_review(original, review, 12)
        review['regions'].append({'name':'Bob','box':[0,0,.5,1],'start':0,'end':12,'confirmed':True})
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            dp.validate_review(original, review, 12)
        review['regions'][1]['box'] = [.5,0,.5,1]
        self.assertTrue(dp.validate_review(original, review, 12)['require_faces'])

    def test_three_person_association_reaches_report_and_evidence(self):
        from combined import CombinedResult
        names = ['Alice','Bob','Carol']
        rows = [{'id':i,'speaker':'REMOTE_A','name':name,'text':'A fixture statement.',
                 'track':'remote','start':i*3,'end':i*3+2} for i,name in enumerate(names)]
        regions = [{'name':name,'box':[i/3,0,1/3,1],'start':0,'end':12,'confirmed':True} for i,name in enumerate(names)]
        original = {'rows':rows,'warnings':[]}
        dp.write(self.folder / 'transcript.json', original)
        dp.write(self.folder / 'review.json', {**original,'regions':regions,'require_faces':True})
        observations = {name:[{'timestamp':i*3+1,'engaged':True,'frame_path':'fixture.jpg'}] for i,name in enumerate(names)}
        with patch.object(dp,'ROOT',self.root), patch.object(dp,'visual',return_value=(observations,{name:25 for name in names})):
            report = dp.report(self.folder, lambda text: CombinedResult(summary='Three-person fixture.',decisions=[],action_items=[],pending_topics=[]))
        self.assertEqual(len(report.face_associations),3)
        self.assertTrue(all(p.engagement_pct == 100 for p in report.participants))
        evidence = dp.read(self.root / 'reports/desktop_fixture/face_association.json')
        self.assertEqual([x['name'] for x in evidence['links']], names)
        self.assertTrue(all(x['status']=='linked' for x in evidence['links']))
        self.assertIn('Speech-to-face association',(self.root / 'reports/desktop_fixture/report.html').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
