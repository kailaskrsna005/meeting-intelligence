import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
for name in ('app','aggregator','output'): sys.path.insert(0,str(ROOT/name))
import server
from bot_manager import BotManager, write_json
from build_report import MeetingReport
from report_generator import generate_report

class BotReportReviewTests(unittest.TestCase):
    def test_review_route_preserves_transcript_and_invalidates_on_name_change(self):
        with tempfile.TemporaryDirectory() as temp:
            manager=BotManager(temp);self.addCleanup(manager.shutdown)
            folder=manager.captures/'12345';output=folder/'report'
            write_json(folder/'manifest.json',dict(started_at_ms=0,ended_at_ms=1000,usable_audio=True,tracks=[],participants=[]))
            generate_report(MeetingReport(duration_seconds=1,participants=[],transcript='Original transcript',summary='Draft'),{},output)
            write_json(output/'engagement.json',{})
            original=(output/'report.json').read_bytes()
            with patch.object(server,'bot_manager',manager):
                client=server.app.test_client()
                detail=client.get('/api/bot/captures/12345').get_json()['report_review']
                body=dict(revision=detail['revision'],confirmed=True,summary='Reviewed summary',decisions=['Proceed'],action_items=[dict(task='Test',owner='Alex',due='Friday')],pending_topics=[])
                manager.current['state']='recording'
                self.assertEqual(client.post('/api/bot/captures/12345/report-review',json=body).status_code,400)
                with patch('analyze_capture.analyze_capture',side_effect=RuntimeError('Injected rebuild failure')):
                    manager._analyze(folder,'deepgram')
                archives=list((folder/'report_history').glob('*/report.json'))
                self.assertEqual(len(archives),1)
                self.assertEqual(archives[0].read_bytes(),(output/'report.json').read_bytes())
                manager.current['state']='idle'
                result=client.post('/api/bot/captures/12345/report-review',json=body)
                self.assertEqual(result.status_code,200)
                self.assertTrue(result.get_json()['approved'])
                self.assertEqual(json.loads((output/'report_before_review.json').read_text()),json.loads(original))
                self.assertEqual(json.loads((output/'report.json').read_text())['transcript'],'Original transcript')
                self.assertEqual(client.post('/api/bot/captures/12345/report-review',json=body).status_code,400)
                write_json(folder/'local_review/speaker_verification.json',{'tracks':[]})
                detail=client.get('/api/bot/captures/12345').get_json()
                self.assertFalse(detail['report_review']['approved'])
                self.assertTrue(detail['quality']['report_stale'])
                body['revision']=detail['report_review']['revision']
                self.assertEqual(client.post('/api/bot/captures/12345/report-review',json=body).status_code,400)

if __name__=='__main__':unittest.main()
