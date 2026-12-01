"""Replay production analysis against a private copy; never upload test data."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'app'))
from bot_manager import BotManager

def hashes(folder):
    return {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}

def main():
    source=ROOT/'bot/_captures/1792060349_fc7af6'
    output=ROOT/'reports/independent_use_validation_2026-10-18'
    output.mkdir(exist_ok=True)
    target=output/'workspace/bot/_captures/1792060349_fc7af6'
    if target.exists(): raise RuntimeError('Use a fresh validation directory; original and prior evidence preserved')
    before=hashes(source)
    shutil.copytree(source,target)
    # Force fresh report construction, while retaining the source and its caches.
    (target/'report').rename(target/'previous_report')
    manager=BotManager(output/'workspace')
    updates=[]
    original=manager.update
    def update(**values):
        original(**values); updates.append(values)
        print(values.get('stage',values.get('state','progress')),flush=True)
    manager.update=update
    # Saved responses only: a cache miss is a visible failure, never an upload.
    with patch('socket.socket.connect',side_effect=RuntimeError('Offline replay: network disabled')):
        manager._analyze(target,'deepgram')
    after=hashes(source)
    result=dict(source_unchanged=before==after,source_files=len(before),status=manager.status(),stages=updates,
                scope='Copied saved bot capture through production BotManager._analyze, using cached provider outputs. No live join, fresh ASR accuracy or live identity claim.')
    (output/'source_hashes.json').write_text(json.dumps(before,indent=2),encoding='utf-8')
    (output/'replay.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    assert before==after,'Original saved recording changed'
    assert result['status']['state']=='done',result['status']

if __name__=='__main__': main()
