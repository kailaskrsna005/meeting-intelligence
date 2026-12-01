"""Analyze an explicitly authorized saved call sample, retaining raw evidence."""
import argparse, collections, json, shutil, sys, time, wave, os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from desktop_pipeline import read,write,transcribe,report

parser=argparse.ArgumentParser()
parser.add_argument('source')
args=parser.parse_args()
source=ROOT/'desktop_sessions'/args.source
if source.parent.resolve()!=(ROOT/'desktop_sessions').resolve():
    raise ValueError('Source must be a session directory name')
if read(source/'status.json')['state']!='saved':
    raise ValueError('Recording must finish successfully before analysis')
folder=source.with_name(source.name.replace('hardware_smoke_','three_person_'))
if not folder.exists():shutil.copytree(source,folder)
manifest=read(folder/'manifest.json')
metrics={}
for label,track in manifest['tracks'].items():
    n=0;energy=0.;peak=0;clipped=0
    with wave.open(str(folder/track['path'])) as audio:
        while block:=audio.readframes(65536):
            x=np.frombuffer(block,np.int16).astype(np.float64)
            n+=x.size;energy+=float(np.dot(x,x));peak=max(peak,float(np.max(np.abs(x))))
            clipped+=int(np.count_nonzero(np.abs(x)>=32760))
    metrics[label]={'rms':round((energy/max(n,1))**.5,2),'peak':peak,
                    'clipped_fraction':clipped/max(n,1),'seconds':track['samples']/track['rate']}
frames=manifest['frames']
for start in range(0,len(frames),20):
    sheet=Image.new('RGB',(1600,5*250),'#edf0f4');draw=ImageDraw.Draw(sheet)
    for j,frame in enumerate(frames[start:start+20]):
        with Image.open(folder/frame['path']) as pic:
            pic.thumbnail((400,225));x,y=j%4*400,j//4*250;sheet.paste(pic,(x,y))
        draw.text((x+3,y+226),f"{start+j}: {frame['time']:.2f}s",fill='black')
    sheet.save(folder/f'review_{start}.jpg')
write(folder/'signal_validation.json',metrics)
started=time.monotonic();transcribe(folder)
transcript=read(folder/'transcript.json')
counts=dict(collections.Counter(r['speaker'] for r in transcript['rows']))
write(folder/'test_results.json',{'signals':metrics,'clusters_and_turns':counts,
    'transcription_seconds':round(time.monotonic()-started,2),'capture_warnings':manifest['warnings'],
    'scope':'Cluster counts are observations, not verified speaker accuracy. Names and face regions await review.'})
review={**transcript,'regions':[],'require_faces':False}
write(folder/'review.json',review)
report(folder)
print(json.dumps({'folder':str(folder),'signals':metrics,'clusters':counts,'rows':transcript['rows']},ensure_ascii=True,indent=2),flush=True)
