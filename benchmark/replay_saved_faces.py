"""Explicit offline CV replay. Sends sampled person crops to Jev/OpenRouter."""
import json
import sys
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
for directory in ('app','vision','aggregator','output','llm'):
    sys.path.insert(0,str(ROOT/directory))
from desktop_pipeline import visual
from jev_analysis import analyze
from review_frames import attach_review_frames
from build_report import MeetingReport
from report_generator import generate_report


def main():
    source=ROOT/'desktop_sessions/three_person_1791913130'
    output=ROOT/'reports/saved_faces_validation_2026-10-17'
    output.mkdir(exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text())
    review=json.loads((source/'review.json').read_text())
    observations,coverage=visual(source,manifest,review)
    cropped={}
    for index,(name,items) in enumerate(observations.items()):
        cropped[name]=[]
        for number,obs in enumerate(items):
            # Sample first minute at native two-second cadence; evaluate all
            # source frames locally. Report coverage uses the full 180 seconds.
            if obs['timestamp']>63:continue
            image=cv2.imread(str(source/obs['frame_path']))
            h,w=image.shape[:2];x,y,bw,bh=obs['box']
            image=image[int(y*h):int((y+bh)*h),int(x*w):int((x+bw)*w)]
            path=output/f'person_{index}_{number:03d}.jpg'
            cv2.imwrite(str(path),image)
            cropped[name].append(dict(obs,frame_path=path.name,box=None))
    print('Local usable faces:',{k:len(v) for k,v in observations.items()},flush=True)
    result=analyze(output,cropped,manifest['duration'],budget_seconds=300)
    (output/'jev_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=MeetingReport.model_validate_json((ROOT/'reports/desktop_three_person_1791913130/report.json').read_text())
    report.analysis_warnings += [
        'Offline CV replay: local microphone is separate; remote speakers share a mixed audio track. This does not validate live bot channel separation or black-frame recovery.',
        'Names/tile regions reuse existing reviewed labels; this test does not validate automatic identity.',
        'Jev evaluated first-minute crops only. Coverage is measured against the full recording; model confidence is not an attention score.']
    for person in report.face_associations:
        person['jev']=result['participants'].get(person['name'])
    attach_review_frames(report,output,cropped)
    generate_report(report,observations,str(output))
    print(json.dumps({k:{a:b for a,b in v.items() if a!='samples'} for k,v in result['participants'].items()},indent=2),flush=True)
    print('Report:',output/'report.html',flush=True)


if __name__=='__main__':main()
