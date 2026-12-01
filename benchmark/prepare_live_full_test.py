"""Finish the explicitly approved live test after local recording completes."""
import json, shutil, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from desktop_pipeline import read,write,stage,transcribe
source=ROOT/'desktop_sessions/hardware_smoke_1791912132'
target=ROOT/'desktop_sessions/live_test_1791912132'
deadline=time.monotonic()+300
while time.monotonic()<deadline:
    status=read(source/'status.json')
    if status['state'] in ('saved','failed'):break
    time.sleep(2)
else: raise TimeoutError('Recording did not finish within the expected time')
if status['state']=='failed':raise RuntimeError(status.get('error','Capture failed'))
if not target.exists():shutil.copytree(source,target)
config=read(target/'config.json');config.update(local_diagnostic=False,full_live_test=True)
write(target/'config.json',config)
manifest=read(target/'manifest.json')
from PIL import Image, ImageDraw
frames=manifest['frames']
chosen=frames[::max(1,len(frames)//12)][:12]
sheet=Image.new('RGB',(1600,3*255),'#e9eef2')
draw=ImageDraw.Draw(sheet)
for i,frame in enumerate(chosen):
    pic=Image.open(target/frame['path']);pic.thumbnail((400,225))
    x,y=i%4*400,i//4*255
    sheet.paste(pic,(x,y));draw.text((x+4,y+229),f"{frame['time']:.1f}s | {frame['path']}",fill='black')
sheet.save(target/'frame_review.jpg')
started=time.monotonic()
try:
    transcribe(target)
except Exception as exc:
    stage(target,'failed','Transcription stopped; saved files retained',error=str(exc))
    raise
write(target/'transcription_validation.json',{'elapsed_seconds':time.monotonic()-started,
    'source_capture':source.name,'audio_tracks':list(manifest['tracks']),
    'frames':len(frames),'duration':manifest['duration'],'warnings':manifest['warnings']})
print(json.dumps({'folder':str(target),'status':read(target/'status.json'),
    'rows':read(target/'transcript.json')['rows']},ensure_ascii=False,indent=2),flush=True)
