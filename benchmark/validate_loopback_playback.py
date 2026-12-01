"""Local sound-device test of the production recorder, using a saved WAV."""
import os, subprocess, sys, time, wave, json
from pathlib import Path
import pyaudiowpatch as pa
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from desktop_pipeline import read,write
folder=ROOT/'desktop_sessions'/('hardware_smoke_direct_playback_'+str(int(time.time())))
folder.mkdir(parents=True,exist_ok=True)
write(folder/'config.json',{'monitor':1,'duration':25,'local_diagnostic':True})
with pa.PyAudio() as audio:
    device=audio.get_device_info_by_index(audio.get_host_api_info_by_type(pa.paWASAPI)['defaultOutputDevice'])
rate,channels=int(device['defaultSampleRate']),int(device['maxOutputChannels'])
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(ROOT/'desktop_sessions/saved_video_validation_20261013/remote.wav'),
                '-t','15','-ar',str(rate),'-ac',str(channels),'-y',str(folder/'playback.wav')],check=True)
with (folder/'worker.log').open('ab') as log:
    process=subprocess.Popen([sys.executable,str(ROOT/'app/desktop_pipeline.py'),'record',str(folder)],stdout=log,stderr=log,
         env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(3)
    playback_error=None
    try:
        with wave.open(str(folder/'playback.wav'),'rb') as source,pa.PyAudio() as audio:
            current_device=audio.get_host_api_info_by_type(pa.paWASAPI)['defaultOutputDevice']
            stream=audio.open(format=pa.paInt16,channels=source.getnchannels(),rate=source.getframerate(),output=True,output_device_index=current_device)
            try:
                remaining=15*source.getframerate()
                while remaining>0:
                    n=min(1024,remaining)
                    stream.write(source.readframes(n))
                    remaining-=n
            finally:
                stream.stop_stream();stream.close()
    except Exception as exc:
        playback_error=f'{type(exc).__name__}: {exc}'
        (folder/'stop').touch()
    finally:
        try:
            process.wait(timeout=35)
        except subprocess.TimeoutExpired:
            from desktop_manager import DesktopManager
            DesktopManager._terminate(process)
            process.wait(timeout=10)
manifest=read(folder/'manifest.json')
result={'worker_exit':process.returncode,'playback_error':playback_error,'duration':manifest['duration'],
        'samples':{k:v['samples'] for k,v in manifest['tracks'].items()},'warnings':manifest['warnings'],
        'cloud_calls':False,'note':'15 seconds of saved meeting WAV played through default output; production recorder captured locally. Screenshots and microphone are not uploaded.'}
write(ROOT/'reports/presentation_validation_2026-10-13/loopback_playback.json',result)
print(json.dumps(result,indent=2),flush=True)
