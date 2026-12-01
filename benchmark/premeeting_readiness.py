"""Offline acceptance replay using real supervised workers and copied recordings.

No Meet join or fresh provider inference is claimed. Never modifies originals.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'app'))
import server
from bot_manager import BotManager

def hashes(folder):
    result = {}
    for p in folder.rglob('*'):
        if p.is_file():
            with p.open('rb') as stream:
                result[str(p.relative_to(folder))] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result

def main():
    out = ROOT/'reports'/f'premeeting_readiness_{int(time.time())}'
    out.mkdir(parents=True)
    guard = out/'offline_guard';guard.mkdir()
    (guard/'sitecustomize.py').write_text("import socket\ndef denied(*args, **kwargs):\n raise RuntimeError('Offline acceptance: network disabled')\nsocket.socket.connect=denied\nsocket.socket.connect_ex=denied\n", encoding='utf-8')
    manager = BotManager(out/'workspace')
    results = {'scope':'Saved data replay with cached provider outputs and real subprocess supervision. Recording orchestration uses a replay substitute, not a live browser. No fresh cloud accuracy or live capture claim.', 'checks':[], 'runs':[]}
    def check(label, condition):
        results['checks'].append({'check':label,'passed':bool(condition)})
        assert condition,label
    def wait(client):
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            status=client.get('/api/bot/status').get_json()
            if status['state'] in ('done','failed'):return status
            time.sleep(.2)
        raise AssertionError('Worker exceeded replay deadline')
    try:
        with patch.object(server,'bot_manager',manager), patch.dict(os.environ,{'PYTHONPATH':str(guard)}):
            client=server.app.test_client()
            for key in ('1792060349_fc7af6','1790512123_1f2e83'):
                source=ROOT/'bot/_captures'/key; before=hashes(source)
                target=manager.captures/key
                shutil.copytree(source,target)
                if (target/'report').exists():(target/'report').rename(target/'previous_report')
                started=time.monotonic()
                check(key+' analysis accepted',client.post(f'/api/bot/captures/{key}/analyse',json={'provider':'deepgram'}).status_code==200)
                status=wait(client)
                results['runs'].append({'capture_id':key,'seconds':round(time.monotonic()-started,3),'status':status})
                check(key+' supervised worker completed',status['state']=='done')
                detail=client.get(f'/api/bot/captures/{key}').get_json()
                check(key+' nonempty transcript',bool(detail['report']['transcript'].strip()))
                for filename in ('report.html','report.json','report.md','transcript.txt','analysis_evidence.json','validation.json'):
                    with client.get(f'/api/bot/captures/{key}/download/{filename}?attachment=1') as response:
                        check(key+' export '+filename,response.status_code==200 and bool(response.data) and 'attachment' in response.headers.get('Content-Disposition',''))
                        if filename=='report.html':
                            text=response.data.decode('utf-8')
                            check(key+' dashboard navigation','Report navigation' in text)
                for track in detail['manifest']['tracks']:
                    if track['health']=='nonzero_audio':
                        with client.get(f'/api/bot/captures/{key}/audio/{track["label"]}',headers={'Range':'bytes=0-43'}) as response:
                            check(key+' seekable WAV '+track['label'],response.status_code==206 and response.data.startswith(b'RIFF'))
                review=detail['report_review']
                body={k:review[k] for k in ('revision','summary','decisions','action_items','pending_topics')}
                body.update(confirmed=True,summary='TEST COPY reviewed findings. '+body['summary'])
                check(key+' save reviewed findings',client.post(f'/api/bot/captures/{key}/report-review',json=body).status_code==200)
                check(key+' reject stale review',client.post(f'/api/bot/captures/{key}/report-review',json=body).status_code==400)
                check(key+' reviewed export',b'TEST COPY reviewed findings.' in client.get(f'/api/bot/captures/{key}/download/report.html').data)
                restarted=BotManager(out/'workspace')
                check(key+' review survives restart',restarted.detail(key)['report_review']['approved']);restarted.shutdown()
                check(key+' original unchanged',hashes(source)==before)
            # Exercise automatic capture-to-worker handoff with a saved-media substitute.
            key='1792060349_fc7af6'
            def replay_record(url, folder, **kwargs):
                kwargs['progress']({'state':'recording','elapsed':180,'audible_tracks':2})
            manager.current={'state':'recording','capture_id':key}
            with patch('track_capture.record_call',side_effect=replay_record):
                manager._record('https://meet.google.com/abc-defg-hij',180,key,'deepgram')
            check('Recording completion automatically builds report',manager.status()['state']=='done')
            # Worker failure must retain the current export and enable retry.
            folder=manager.capture_dir(key);before=hashes(folder/'report')
            manager._analyze_supervised(folder,'invalid-provider')
            check('Worker failure is visible',manager.status()['state']=='failed')
            check('Worker failure retains report',hashes(folder/'report')==before)
            check('Retry after failure accepted',client.post(f'/api/bot/captures/{key}/analyse',json={'provider':'deepgram'}).status_code==200)
            check('Retry completes',wait(client)['state']=='done')
        results['passed']=True
    except Exception as exc:
        results.update(passed=False,error=str(exc))
        raise
    finally:
        manager.shutdown()
        (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(out,flush=True)

if __name__=='__main__':main()
