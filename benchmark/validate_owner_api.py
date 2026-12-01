"""Exercise owner recovery/review/download routes against a copied real capture."""
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
sys.path.insert(0,str(ROOT/'benchmark'))
import server
from bot_manager import BotManager
from independent_use_replay import hashes

def main():
    output=ROOT/'reports/independent_use_validation_2026-10-18'
    manager=BotManager(output/'workspace')
    key='1792060349_fc7af6';folder=manager.capture_dir(key)
    source=ROOT/'bot/_captures'/key
    original=hashes(source)
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append({'check':name,'passed':True});print(name,flush=True)
    def wait(client):
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            state=client.get('/api/bot/status').get_json()
            if state['state'] in ('done','failed'):return state
            time.sleep(.2)
        raise AssertionError('Replay did not finish within 120s')
    # Thread and HTTP routes are real; substitute only the subprocess boundary so
    # socket denial covers all analysis, and inject a failure for recovery testing.
    with patch.object(server,'bot_manager',manager),patch('socket.socket.connect',side_effect=RuntimeError('Offline test: no network')):
        client=server.app.test_client()
        report_before=hashes(folder/'report')
        with patch.object(manager,'_analyze_supervised',side_effect=lambda f,p:manager._analyze(f,p)),patch('analyze_capture.analyze_capture',side_effect=RuntimeError('Injected test failure')):
            check('Rebuild request accepted',client.post(f'/api/bot/captures/{key}/analyse',json={'provider':'deepgram'}).status_code==200)
            check('Failure surfaced as failed state',wait(client)['state']=='failed')
        check('Failed rebuild preserves existing report files',hashes(folder/'report')==report_before)
        with patch.object(manager,'_analyze_supervised',side_effect=lambda f,p:manager._analyze(f,p)):
            check('Retry accepted after failure',client.post(f'/api/bot/captures/{key}/analyse',json={'provider':'deepgram'}).status_code==200)
            check('Retry finishes using saved responses',wait(client)['state']=='done')
        detail=client.get(f'/api/bot/captures/{key}').get_json()
        review=detail['report_review']
        before_transcript=detail['report']['transcript']
        body={k:review[k] for k in ('revision','summary','decisions','action_items','pending_topics')}
        body['confirmed']=True
        body['summary']='TEST COPY — review/export exercise. '+body['summary']
        check('Reviewed report saved on copy',client.post(f'/api/bot/captures/{key}/report-review',json=body).status_code==200)
        check('Old edit revision rejected',client.post(f'/api/bot/captures/{key}/report-review',json=body).status_code==400)
        detail=client.get(f'/api/bot/captures/{key}').get_json()
        check('Review approval persisted',detail['report_review']['approved'])
        check('Transcript unchanged by report editing',detail['report']['transcript']==before_transcript)
        for filename in ('report.html','report.md','report.json','transcript.txt','analysis_evidence.json','validation.json'):
            with client.get(f'/api/bot/captures/{key}/download/{filename}?attachment=1') as response:
                check('Download '+filename,response.status_code==200 and bool(response.data) and 'attachment' in response.headers.get('Content-Disposition',''))
        for track in detail['manifest']['tracks']:
            if track['health']=='nonzero_audio':
                with client.get(f'/api/bot/captures/{key}/audio/{track["label"]}') as response:
                    check('Audio playback '+track['label'],response.status_code==200 and response.data[:4]==b'RIFF')
        restarted=BotManager(output/'workspace')
        try:check('Saved capture and approval survive manager restart',restarted.detail(key)['report_review']['approved'])
        finally:restarted.shutdown()
    check('All original saved files unchanged',hashes(source)==original)
    result=dict(checks=checks,scope='Flask test client + real saved-copy analysis/review/downloads. Network disabled. Worker boundary substituted; failure injected. Not a live browser/Meet/ASR test.',original_files=len(original))
    (output/'owner_api_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    manager.shutdown()
if __name__=='__main__':main()
