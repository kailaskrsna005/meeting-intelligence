"""Ten-second LOCAL capture test; measures the entire Windows worker process tree."""
import json
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import win32com.client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from desktop_pipeline import read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=int, default=10)
    parser.add_argument('--microphone-device', default='')
    parser.add_argument('--output-device', default='')
    args = parser.parse_args()
    if not 10 <= args.duration <= 180:
        parser.error('Diagnostic duration must be 10–180 seconds')
    folder = ROOT / 'desktop_sessions' / ('hardware_smoke_' + str(int(time.time())))
    folder.mkdir(parents=True)
    write(folder/'config.json', {'monitor':1, 'duration':args.duration, 'local_diagnostic':True,
          'microphone_device':args.microphone_device, 'output_device':args.output_device})
    print(str(folder), flush=True)
    write(folder/'status.json', {'state':'starting', 'stage':'Local hardware test'})
    wmi = win32com.client.GetObject('winmgmts:')
    peak, cpu_seconds = 0, 0
    start = time.monotonic()
    with (folder/'worker.log').open('wb') as log:
        process = subprocess.Popen([sys.executable, str(ROOT/'app/desktop_pipeline.py'), 'record', str(folder)],
            cwd=ROOT, env={**os.environ, 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1'}, stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW)
        while process.poll() is None:
            entries = list(wmi.ExecQuery('SELECT ProcessId,ParentProcessId,WorkingSetSize,KernelModeTime,UserModeTime FROM Win32_Process'))
            ids = {process.pid}
            while True:
                expanded = ids | {int(p.ProcessId) for p in entries if int(p.ParentProcessId) in ids}
                if expanded == ids:
                    break
                ids = expanded
            workers = [p for p in entries if int(p.ProcessId) in ids]
            peak = max(peak, sum(int(p.WorkingSetSize) for p in workers))
            cpu_seconds = max(cpu_seconds, sum(int(p.KernelModeTime)+int(p.UserModeTime) for p in workers)/1e7)
            time.sleep(.25)
    elapsed = time.monotonic()-start
    manifest = read(folder/'manifest.json')
    result = {'exit':process.returncode, 'wall_seconds':round(elapsed,2),
              'peak_worker_tree_rss_mb':round(peak/1024**2,1),
              'observed_cpu_seconds':round(cpu_seconds,2), 'frames':len(manifest['frames']),
              'samples':{k:v['samples'] for k,v in manifest['tracks'].items()},
              'cloud_uploads':False, 'status':read(folder/'status.json')}
    write(folder/'validation.json', result)
    print(json.dumps({'folder':str(folder), **result}, indent=2))
    if process.returncode or len(manifest['frames']) < 3 or not all(v['samples'] for v in manifest['tracks'].values()):
        raise SystemExit('Hardware check failed')


if __name__ == '__main__':
    main()
