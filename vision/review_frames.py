"""Embed a bounded set of reviewable orientation frames in portable reports."""
import base64
from pathlib import Path
import cv2


def attach_review_frames(report, folder, observations):
    root = Path(folder).resolve()
    for person in report.face_associations:
        pid = person.get('participant_id') or person['name']
        jev = person.get('jev') or {}
        samples = [dict(s, source='Jev (experimental)') for s in jev.get('samples', [])
                   if s.get('label') == 'turned_away' and s.get('confidence',0) >= .8]
        if not jev.get('samples'):
            samples = [dict(s, source='Local head pose') for s in observations.get(pid, [])
                       if s.get('engaged') is False]
        gallery, last = [], -100
        for sample in sorted(samples, key=lambda s:s['timestamp']):
            if sample['timestamp'] - last < 5 or len(gallery) >= 8:
                continue
            path = (root / sample['frame_path']).resolve()
            if not path.is_relative_to(root):
                continue
            image = cv2.imread(str(path))
            if image is None:
                continue
            if sample.get('box'):
                h,w=image.shape[:2];x,y,bw,bh=sample['box']
                image=image[int(y*h):int((y+bh)*h),int(x*w):int((x+bw)*w)]
            if not image.size:
                continue
            h,w=image.shape[:2]
            image=cv2.resize(image,(min(w,320),max(1,round(h*min(w,320)/w))))
            ok,data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,75])
            if ok:
                gallery.append({'timestamp':sample['timestamp'],'source':sample['source'],
                    'image':'data:image/jpeg;base64,'+base64.b64encode(data).decode('ascii')})
                last=sample['timestamp']
        person['review_frames']=gallery
