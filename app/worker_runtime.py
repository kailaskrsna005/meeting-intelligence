"""Shared process limits for analysis workers; capture retains normal priority."""
import os
import subprocess


def worker_environment():
    return {**os.environ, 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
            'MKL_NUM_THREADS':'1', 'PYTHONIOENCODING':'utf-8', 'MPLBACKEND':'Agg'}


def terminate_worker(process):
    if process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        process.kill()
    process.wait(timeout=10)
