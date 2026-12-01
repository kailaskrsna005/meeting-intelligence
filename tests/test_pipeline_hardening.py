import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
for name in ('app','bot','llm','aggregator','output'):
    sys.path.insert(0,str(ROOT/name))
import server
import client
from desktop_manager import DesktopManager
from bot_manager import BotManager, write_json
from analysis_inputs import load_speaker_verification
from build_report import MeetingReport
from combined import CombinedResult, verify_commitments
from report_generator import generate_report


class PipelineHardeningTests(unittest.TestCase):
    def test_json_nonobjects_fail_cleanly(self):
        test_client=server.app.test_client()
        for value in ([],['unexpected'],'text',True,3):
            response=test_client.post('/api/desktop/start',json=value)
            self.assertEqual(response.status_code,400)
            self.assertIn('JSON object',response.get_json()['error'])

    def test_corrupt_history_does_not_hide_good_sessions(self):
        with tempfile.TemporaryDirectory() as temp:
            manager=DesktopManager(temp)
            self.addCleanup(manager.shutdown)
            for name in ('good','bad'):
                folder=Path(temp)/'desktop_sessions'/name
                folder.mkdir(parents=True)
                (folder/'config.json').write_text('{}')
                (folder/'status.json').write_text('{invalid' if name=='bad' else '{"state":"done"}')
            rows={r['id']:r for r in manager.history()}
            self.assertEqual(rows['good']['state'],'done')
            self.assertEqual(rows['bad']['state'],'failed')

    def test_duplicate_names_use_explicit_participant_id(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            manifest=dict(started_at_ms=0,ended_at_ms=1000,tracks=[dict(label='TRACK_00',output_slot=0)],
                participants=[dict(participant_id=p,name='Alex') for p in ('a','b')])
            evidence=dict(capture_id=folder.name,started_at_ms=0,ended_at_ms=1000,
                tracks=[dict(track='TRACK_00',output_slot=0,participant_id='b',participant_name='Alex',human_identity_verified=True)])
            path=folder/'review.json';write_json(path,evidence)
            labels,_=load_speaker_verification(path,folder,manifest)
            self.assertEqual(labels['TRACK_00']['participant_id'],'b')
            del evidence['tracks'][0]['participant_id'];write_json(path,evidence)
            with self.assertRaises(ValueError): load_speaker_verification(path,folder,manifest)

    def test_restarted_manager_does_not_show_dead_job_as_recording(self):
        with tempfile.TemporaryDirectory() as temp:
            manager=DesktopManager(temp)
            self.addCleanup(manager.shutdown)
            folder=Path(temp)/'desktop_sessions'/'old'
            folder.mkdir(parents=True)
            write_json(folder/'status.json',{'state':'recording','stage':'Recording'})
            self.assertEqual(manager._saved_status(folder)['state'],'failed')
            self.assertEqual(json.loads((folder/'status.json').read_text())['state'],'recording')
            manager.current=folder
            self.assertEqual(manager._saved_status(folder)['state'],'recording')

    def test_model_failure_logs_no_provider_body(self):
        with patch.object(client,'_call_groq',side_effect=RuntimeError('secret transcript')), \
             patch.object(client,'_call_gemini',side_effect=RuntimeError('secret credential')), \
             contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertIsNone(client.call_with_schema('text',CombinedResult))
        self.assertNotIn('secret',log.getvalue())

    def test_sdk_network_timeouts_and_no_hidden_retries(self):
        with patch.dict('os.environ',{'GROQ_API_KEY':'fixture','GEMINI_API_KEY':'fixture'}), \
             patch.object(client,'_groq_client',None),patch.object(client,'_gemini_client',None), \
             patch.object(client,'Groq') as groq,patch.object(client.genai,'Client') as gemini:
            client._get_groq_client();client._get_gemini_client()
            self.assertEqual(groq.call_args.kwargs['timeout'],45)
            self.assertEqual(groq.call_args.kwargs['max_retries'],0)
            self.assertEqual(gemini.call_args.kwargs['http_options'].timeout,45000)

    def test_oversized_commitment_audit_never_sends_unbounded_request(self):
        result=CombinedResult(summary='Draft',decisions=['Do it'],action_items=[],pending_topics=[])
        with patch('combined.call_with_schema',side_effect=AssertionError('Oversized cloud call')):
            output=verify_commitments('x'*60000,result)
        self.assertEqual(output.decisions,[])
        self.assertEqual(len(output.withheld_claims),1)

    def test_render_failure_keeps_previous_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'report.md';path.write_text('Previous report')
            report=MeetingReport(duration_seconds=1,participants=[],transcript='')
            with patch('report_generator.generate_html',side_effect=RuntimeError('render failure')):
                with self.assertRaises(RuntimeError):generate_report(report,{},temp)
            self.assertEqual(path.read_text(),'Previous report')

    def test_worker_timeout_terminates_only_owned_process_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            manager=BotManager(temp);process=Mock();process.poll.return_value=None
            def terminate(_):process.poll.return_value=-1
            with patch('bot_manager.subprocess.Popen',return_value=process), \
                 patch('worker_runtime.terminate_worker',side_effect=terminate) as stop:
                manager._analyze_supervised(Path(temp),'deepgram',timeout=0)
            stop.assert_called_once_with(process)
            self.assertEqual(manager.status()['state'],'failed')
            self.assertIn('time limit',manager.status()['error'])
            self.assertIsNone(manager.analysis_process)


if __name__=='__main__':unittest.main()
