"""Verify recorded signal and known playback locally; no speech recognition."""
import json
import wave
from pathlib import Path
import numpy as np
from scipy.signal import correlate, resample_poly
ROOT=Path(__file__).resolve().parents[1]
folder=sorted((ROOT/'desktop_sessions').glob('hardware_smoke_direct_playback_*'))[-1]
signals={}; result={'capture_folder':str(folder),'cloud_uploads':False}
for name in ('mic','remote','playback'):
    with wave.open(str(folder/(name+'.wav')),'rb') as source:
        rate=source.getframerate();channels=source.getnchannels()
        x=np.frombuffer(source.readframes(source.getnframes()),np.int16).astype(float).reshape(-1,channels).mean(axis=1)
    result[name]={'seconds':len(x)/rate,'rms':float(np.sqrt(np.mean(x*x))) if len(x) else 0,
                  'peak':float(np.max(abs(x))) if len(x) else 0}
    signals[name]=resample_poly(x,8000,rate) if len(x) else np.array([])
x,y=signals['remote'],signals['playback']
if len(x) and len(y):
    lag=int(np.argmax(correlate(x,y,method='fft')))-(len(y)-1)
    start,ys=max(0,lag),max(0,-lag)
    n=min(len(x)-start,len(y)-ys)
    result['playback_correlation']=float(np.corrcoef(x[start:start+n],y[ys:ys+n])[0,1])
else:
    result['playback_correlation']=0
result['pass']=bool(result['mic']['rms']>60 and result['remote']['rms']>60 and result['playback_correlation']>.85)
result['scope']='Non-silent mic input and recognizable known playback via system loopback. Does not establish diarization or microphone speech content.'
(ROOT/'reports/recording_check_2026-10-13.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
if not result['pass']:raise SystemExit('Audio signal verification failed')
