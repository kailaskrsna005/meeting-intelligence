"""Saved video integration test; does NOT claim live desktop capture."""
import shutil
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from desktop_pipeline import read, write, stage, transcribe, report, visual

folder=ROOT/'desktop_sessions/saved_video_validation_20261013'
folder.mkdir(parents=True,exist_ok=True)
source=ROOT/'app/static/validation-replay.mp4'
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(source),'-vn','-ac','1','-ar','16000','-y',str(folder/'remote.wav')],check=True)
import cv2
cv2.setNumThreads(1)
video=cv2.VideoCapture(str(source))
frames=[]
for t in range(0,90,2):
    video.set(cv2.CAP_PROP_POS_MSEC,t*1000)
    ok,pixels=video.read()
    if ok:
        filename=f'frame_{len(frames):05d}.jpg'
        cv2.imwrite(str(folder/filename),pixels)
        frames.append({'path':filename,'time':t})
video.release()
warnings=['VALIDATION: saved source video 30–120 seconds, not a successful desktop replay.',
          'Speaker identities are unverified. The visible tile labels must not be assigned to anonymous voices without evidence.']
manifest={'duration':90,'mode':'saved_video_validation','tracks':{'remote':{'path':'remote.wav','offset':0}},'frames':frames,'warnings':warnings}
write(folder/'manifest.json',manifest)
write(folder/'config.json',{'duration':90,'monitor':1,'source':'session_1790071550.mp4','source_start':30,'source_end':120,'fixture':True})
start=time.monotonic()
transcribe(folder)
asr_seconds=time.monotonic()-start
review=read(folder/'transcript.json')
write(folder/'review.json',review)
start=time.monotonic()
value=report(folder)
report_seconds=time.monotonic()-start
# These are visible-region identifiers only, not voice identities or verified names.
regions=[{'name':'Upper visible tile','box':[.642,.154,.352,.355],'start':0,'end':90,'confirmed':True},
         {'name':'Lower visible tile','box':[.642,.517,.352,.350],'start':0,'end':90,'confirmed':True}]
start=time.monotonic()
observations,coverage=visual(folder,manifest,{'regions':regions})
out=ROOT/'reports/presentation_validation_2026-10-13'
write(out/'saved_video_visual.json',{'identity_note':'Region-based pose only; no voice-to-face identity verified. Region coordinates reviewed on the source frame; layout stability requires audit.',
                                    'regions':regions,'observations':observations,'coverage':coverage})
result={'source':'session_1790071550.mp4','interval':[30,120],'mode':'direct saved-video integration',
 'asr_seconds':round(asr_seconds,2),'report_seconds':round(report_seconds,2),'visual_seconds':round(time.monotonic()-start,2),
 'transcript_turns':len(review['rows']),'speaker_clusters':len({r['speaker'] for r in review['rows']}),
 'frames':len(frames),'pose_samples':{k:len(v) for k,v in observations.items()},'coverage_pct':coverage,
 'summary_present':bool(value.summary),'decisions':len(value.decisions),'tasks':len(value.action_items),
 'report_files':{n:(ROOT/'reports/desktop_saved_video_validation_20261013'/n).exists() for n in ['report.html','report.md','report.json','transcript.txt','face_association.json']},
 'verified_speaker_accuracy':False,'verified_voice_face_association':False,
 'note':'Empty decisions/tasks may be correct for this excerpt; no reference transcript or content labels are available. Output generation is not an accuracy pass.'}
write(out/'saved_video_metrics.json',result)
print(__import__('json').dumps(result,indent=2),flush=True)
