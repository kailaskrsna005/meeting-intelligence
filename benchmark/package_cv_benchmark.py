"""Recompute the presentation evidence from saved labels and model responses."""
import base64
import csv
import json
import shutil
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'reports/cv_benchmark_2026-10-18'
samples=json.loads((p/'sample.json').read_text())
reference=json.loads((p/'reference_labels.json').read_text())
refs={x['id']:x for x in reference['labels']}
after={x['id']:x['result']['answers']['visible_orientation'] for x in json.loads((p/'after.json').read_text())}
assert len(after)==len(samples)==24
rows=[]
for item in samples:
    a=after[item['id']]
    rows.append(dict(item,reference=refs[item['id']]['reference'],after=a['choice'],after_confidence=a['confidence']))
def metrics(label,confidence):
    accepted=[r for r in rows if r[confidence]>=.8 and r[label] in ('camera_facing','turned_away')]
    return dict(total=len(rows),agreement=sum(r[label]==r['reference'] for r in rows),
        accepted=len(accepted),accepted_agreement=sum(r[label]==r['reference'] for r in accepted),
        confident_errors=[r['id'] for r in accepted if r[label]!=r['reference']],
        confusion={truth:{prediction:sum(r['reference']==truth and r[label]==prediction for r in rows)
            for prediction in ['camera_facing','turned_away','uncertain','unavailable']}
            for truth in ['camera_facing','turned_away']})
result={'before':metrics('prediction','confidence'),'after':metrics('after','after_confidence'),
    'scope':'24 time-stratified frames, eight per person, one meeting first minute. AI-assisted visual reference, not human ground truth. Same sample used for diagnosis and retest; no held-out accuracy claim.'}
(p/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
with (p/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
cards=[]
for r in rows:
    image=ROOT/'reports/saved_faces_validation_2026-10-17'/r['frame_path']
    src='data:image/jpeg;base64,'+base64.b64encode(image.read_bytes()).decode()
    cards.append(f'<article><h3>#{r["id"]} · {escape(r["person"])} · {r["timestamp"]:.1f}s</h3>'
        f'<img src="{src}" height="180"><p>Reference: {r["reference"]}</p>'
        f'<p>Before: {r["prediction"]}, confidence {r["confidence"]:.2f}<br>After: {r["after"]}, confidence {r["after_confidence"]:.2f}</p></article>')
summary=[]
for label,m in [('Before',result['before']),('After',result['after'])]:
    summary.append(f'<tr><td>{label}</td><td>{m["agreement"]}/24</td><td>{m["accepted"]}/24</td>'
        f'<td>{m["accepted_agreement"]}/{m["accepted"]}</td><td>{escape(str(m["confident_errors"]))}</td></tr>')
html='''<!doctype html><meta charset="utf-8"><title>CV benchmark</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:20px}table{border-collapse:collapse}td,th{padding:12px;border:1px solid #ccc}.cards{display:flex;flex-wrap:wrap;gap:16px}article{width:320px;border:1px solid #ccc;padding:12px}img{max-width:100%;object-fit:contain}.note{padding:16px;background:#fff2cf}</style><a href="/">Back to dashboard</a><h1>Saved-frame CV benchmark</h1>'''
html+='<p class="note">'+escape(result['scope'])+'</p><p>Reference labels were recorded before viewing per-frame Jev outputs. Prior session results were already known, so this is not a fully independent blinded study. Sideways and clear downward head tilt count as turned away; neither implies mental inattention.</p><h2>Before / after</h2><table><tr><th>Version</th><th>Raw label agreement</th><th>Accepted at confidence ≥0.8</th><th>Agreement among accepted</th><th>Confident errors (frame IDs)</th></tr>'+''.join(summary)+'</table><p>Change: focus wide tiles on one locally detected face with margin, preserve orientation, and explicitly include downward head tilt in the rubric. Cache namespace changed so old classifications cannot masquerade as new ones. Source images unchanged. Rejected/uncertain frames do not count as attentive.</p><h2>All reviewed frames</h2><div class="cards">'+''.join(cards)+'</div>'
(p/'report.html').write_text(html,encoding='utf-8')
shutil.make_archive(str(p),'zip',p)
print(json.dumps(result,indent=2))
