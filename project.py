"""Project commands: doctor, check, serve, cleanup [--apply]. No cloud calls."""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
SOURCES=('app','audio','aggregator','bot','llm','output','vision','tests','benchmark','live')
SKIP={'_bot_profile','_captures','session_recordings','node_modules','__pycache__'}


def source_files():
    for directory in SOURCES:
        for base,dirs,files in os.walk(ROOT/directory):
            dirs[:]=[d for d in dirs if d not in SKIP]
            for name in files:
                yield Path(base)/name


def doctor():
    sys.path.insert(0,str(ROOT/'app'))
    from readiness import check_readiness
    data=check_readiness(ROOT,'assemblyai')
    data.update(python=sys.version.split()[0],platform=sys.platform,
        ffmpeg=bool(shutil.which('ffmpeg')),node=bool(shutil.which('node')))
    print(json.dumps(data,indent=2))
    return 0 if data['ready'] and sys.version_info >= (3,11) else 1


def check():
    output=ROOT/'reports'/'engineering_validation_2026-10-15'
    output.mkdir(parents=True,exist_ok=True)
    syntax=[]
    for path in source_files():
        if path.suffix=='.py':
            ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
            syntax.append(str(path.relative_to(ROOT)))
    commands=[('python',[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py']),
              ('javascript',['node','--test','tests/desktop_ui.test.cjs','tests/meet_ui.test.cjs'])]
    results=[]
    for name,command in commands:
        started=time.monotonic()
        with (output/(name+'.log')).open('w',encoding='utf-8') as log:
            try:
                result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    timeout=300,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONIOENCODING':'utf-8'})
                code=result.returncode
            except (OSError,subprocess.TimeoutExpired) as exc:
                code=1;log.write(type(exc).__name__)
        results.append(dict(suite=name,exit_code=code,seconds=round(time.monotonic()-started,2)))
    value=dict(syntax_files=len(syntax),results=results,passed=all(r['exit_code']==0 for r in results),cloud_calls=0)
    (output/'checks.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(value,indent=2))
    return 0 if value['passed'] else 1


def cleanup(apply=False):
    candidates=[]
    skipped=[]
    # Only generated Python bytecode in code folders. Never traverse recordings,
    # browser profiles, models, reports, or arbitrary user paths.
    for directory in (ROOT,*(ROOT/name for name in SOURCES)):
        if directory==ROOT:
            caches=[ROOT/'__pycache__']
        else:
            caches=[]
            for base,dirs,_ in os.walk(directory):
                if '__pycache__' in dirs:caches.append(Path(base)/'__pycache__')
                dirs[:]=[d for d in dirs if d not in SKIP]
        for cache in caches:
            if not cache.is_dir() or cache.is_symlink() or not cache.resolve().is_relative_to(ROOT):continue
            for path in cache.glob('*.pyc'):
                if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT):
                    candidates.append(str(path.relative_to(ROOT)))
                    if apply:
                        try:path.unlink()
                        except OSError:skipped.append(str(path.relative_to(ROOT)))
            if apply and not any(cache.iterdir()):
                try:cache.rmdir()
                except OSError:skipped.append(str(cache.relative_to(ROOT)))
    print(json.dumps(dict(applied=apply,bytecode_files=len(candidates),paths=candidates,skipped=skipped),indent=2))
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('doctor','check','serve','cleanup'))
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    if args.command=='serve':
        sys.exit(subprocess.call([sys.executable,str(ROOT/'app/server.py'),'--no-browser'],cwd=ROOT))
    sys.exit(cleanup(args.apply) if args.command=='cleanup' else doctor() if args.command=='doctor' else check())
