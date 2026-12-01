"""Reproducible frozen-code, saved-session orientation evaluation."""
import base64
import csv
import hashlib
import json
import shutil
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vision'))
OUT = ROOT / 'reports/cv_holdout_2026-10-18'
SOURCE = ROOT / 'desktop_sessions/three_person_1791913340'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p, value): p.write_text(json.dumps(value, indent=2), encoding='utf-8')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes(): return {s: digest(ROOT/s) for s in ['vision/jev_probe.py', 'vision/jev_analysis.py']}

def prepare():
    import cv2
    from PIL import Image, ImageDraw
    OUT.mkdir(exist_ok=True)
    if (OUT/'sample.json').exists(): raise RuntimeError('Sample already frozen')
    regions = read(SOURCE/'review.json')['regions']
    frames = read(SOURCE/'manifest.json')['frames']
    samples = []
    for person in dict.fromkeys(r['name'] for r in regions):
        eligible = [(f, next((r for r in regions if r['name']==person and r['start']<=f['time']<=r['end']), None)) for f in frames]
        eligible = [(f,r) for f,r in eligible if r]
        sheet = Image.new('RGB',(1200,640),'white')
        draw = ImageDraw.Draw(sheet)
        for i in range(8):
            f,r = eligible[round(i*(len(eligible)-1)/7)]
            image = cv2.imread(str(SOURCE/f['path']))
            h,w = image.shape[:2]; x,y,bw,bh = r['box']
            crop = image[int(y*h):int((y+bh)*h),int(x*w):int((x+bw)*w)]
            sid = len(samples)+1; dest=OUT/f'frame_{sid:02}.jpg'
            cv2.imwrite(str(dest),crop)
            samples.append(dict(id=sid,person=person,timestamp=f['time'],source=f['path'],box=r['box'],frame_path=dest.name,sha256=digest(dest)))
            thumb=Image.open(dest);thumb.thumbnail((290,275))
            left=(i%4)*300;top=(i//4)*320
            draw.text((left+5,top+5),f'#{sid}  {f["time"]:.1f}s',fill='black')
            sheet.paste(thumb,(left+5,top+30))
        sheet.save(OUT/f'blind_{len(samples)//8}.jpg')
    old=read(ROOT/'reports/cv_benchmark_2026-10-18/sample.json')
    old_hashes={digest(ROOT/'reports/saved_faces_validation_2026-10-17'/r['frame_path']) for r in old}
    assert not old_hashes.intersection(r['sha256'] for r in samples)
    save(OUT/'sample.json',samples)
    save(OUT/'protocol.json',dict(source=SOURCE.name,code_hashes=hashes(),selection='Eight evenly spaced indices per person among existing reviewed tile intervals; no filtering by predictions or face detection.',duplicate_crops_with_previous=0,limitations='Different recording segment of same call and same people. Existing assistant-reviewed names/tile boxes. AI visual reference, not human ground truth. Tests orientation, not mental attention or automatic identity.'))

def run():
    from vision.jev_probe import classify
    assert hashes()==read(OUT/'protocol.json')['code_hashes']
    assert (OUT/'reference_labels.json').exists()
    path=OUT/'predictions.json';results=read(path) if path.exists() else []
    for row in read(OUT/'sample.json'):
        if any(r['id']==row['id'] for r in results): continue
        results.append(dict(id=row['id'],result=classify(OUT/row['frame_path'])))
        save(path,results)
        print('Completed',row['id'],flush=True)

def package():
    protocol=read(OUT/'protocol.json');assert hashes()==protocol['code_hashes']
    refs={r['id']:r['reference'] for r in read(OUT/'reference_labels.json')['labels']}
    predictions={r['id']:r['result']['answers']['visible_orientation'] for r in read(OUT/'predictions.json')}
    rows=[dict(r,reference=refs[r['id']],prediction=predictions[r['id']]['choice'],confidence=predictions[r['id']]['confidence']) for r in read(OUT/'sample.json')]
    accepted=[r for r in rows if r['prediction'] in ('camera_facing','turned_away') and r['confidence']>=.8]
    metrics=dict(total=len(rows),agreement=sum(r['reference']==r['prediction'] for r in rows),accepted=len(accepted),accepted_agreement=sum(r['reference']==r['prediction'] for r in accepted),confident_errors=[r['id'] for r in accepted if r['reference']!=r['prediction']],code_unchanged=True)
    metrics['ambiguous_reference_ids']=[r['id'] for r in rows if r['reference']=='uncertain']
    metrics['confusion']={truth:{pred:sum(r['reference']==truth and r['prediction']==pred for r in rows) for pred in ('camera_facing','turned_away','uncertain','unavailable')} for truth in ('camera_facing','turned_away','uncertain','unavailable')}
    metrics['per_person']={name:dict(total=sum(r['person']==name for r in rows),agreement=sum(r['person']==name and r['reference']==r['prediction'] for r in rows)) for name in dict.fromkeys(r['person'] for r in rows)}
    metrics['reference_policy']='Strict four-label agreement; confident predictions on uncertain references count as disagreements, not proven factual errors.'
    save(OUT/'metrics.json',metrics)
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cards=[]
    for r in rows:
        src='data:image/jpeg;base64,'+base64.b64encode((OUT/r['frame_path']).read_bytes()).decode()
        cards.append(f'<article><h3>#{r["id"]} {escape(r["person"])} · {r["timestamp"]:.1f}s</h3><img src="{src}"><p>Reference: {r["reference"]}<br>Jev: {r["prediction"]}<br>Confidence: {r["confidence"]:.3f}</p></article>')
    html='<!doctype html><meta charset="utf-8"><title>CV held-out sample</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:20px}.cards{display:flex;flex-wrap:wrap;gap:16px}article{width:320px;border:1px solid #ccc;padding:12px}img{width:100%;height:230px;object-fit:contain}pre{white-space:pre-wrap}</style><a href="/">Dashboard</a><h1>CV: new saved-frame test</h1>'
    html+=f'<p>Raw agreement: {metrics["agreement"]}/{len(rows)}. Accepted at confidence ≥0.8: {len(accepted)}/{len(rows)}. Agreement among accepted: {metrics["accepted_agreement"]}/{len(accepted)}. Confident errors: {metrics["confident_errors"]}.</p>'
    html+='<p>'+escape(protocol['limitations'])+'</p><p>Code frozen before reference labeling and API calls; no tuning on this set. Labels were recorded before viewing predictions. No model responses were manually corrected. Runtime classification uses the app’s existing classify function. Reference labeling and the previously reviewed tile identities are assisted evaluation steps. This is a classifier test, not a full live capture or report pipeline test.</p><p>'+escape(metrics['reference_policy'])+'</p><div class="cards">'+''.join(cards)+'</div>'
    (OUT/'report.html').write_text(html,encoding='utf-8')
    shutil.copy2(__file__,OUT/'reproduce.py')
    shutil.make_archive(str(OUT),'zip',OUT)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': {'prepare':prepare,'run':run,'package':package}[sys.argv[1]]()
