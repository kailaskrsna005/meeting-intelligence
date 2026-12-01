"""Publish a local evidence page and presentation bundle, excluding audio/screenshots."""
import json
import shutil
import zipfile
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/identity_validation_2026-10-14'
data=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
rows=[]
for item in data['results']:
    name=item['session']
    counts=item.get('claim_status_counts',{})
    rows.append('<tr><td>'+escape(name)+'</td><td>'+escape(str(item.get('linked_turns','unavailable')))+
        '</td><td>'+escape(str(counts.get('source_located_unreviewed','—')))+
        '</td><td>'+escape(str(counts.get('missing_source_unreviewed','—')))+
        '</td><td><a href="/report/identity_validation_2026-10-14/'+name+'">Report</a></td></tr>')
page='''<!doctype html><html><meta charset="utf-8"><title>Identity and report validation</title>
<style>body{font:17px/1.6 system-ui;max-width:1000px;margin:40px auto;padding:0 24px;color:#22323c}h1,h2{line-height:1.2}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}.note{padding:18px;background:#fff2d2;border-radius:10px}a{color:#086a61}</style>
<h1>Identity and report validation</h1><p>14 October 2026 · saved real recordings plus automated regression tests</p>
<p class="note"><strong>Ready for controlled live acceptance testing, not yet validated automatic identity.</strong>
Old bot recordings lack named frame/caption metadata. Desktop replay uses previously reviewed names and tile intervals.
Neither proves that the current Meet interface supplies usable automatic identity evidence.</p>
<h2>Fixes applied</h2><ul>
<li>Unresolved or mixed active audio sources cannot fall back to a highlighted participant. Unknown, bot-self and presentation identities are excluded.</li>
<li>Bot video analysis processes frames in time order and requires a known participant plus a valid identity source. Conflicting frames remain unassigned.</li>
<li>Bot reports now include per-person speech-to-face association with sample counts and identity source.</li>
<li>Generated reports display an explicit draft status in HTML, Markdown and JSON. Human review is recorded separately from factual verification.</li>
<li>Extraction requests verbatim timestamped citations, checked locally against the transcript.</li>
<li>A separate skeptical check verifies decisions/tasks. Failed checks, missing citations and ambiguous agreement withhold the candidate from the main lists.</li></ul>
<h2>Saved-recording results</h2><table><tr><th>Recording</th><th>Face-linked turns</th><th>Cited findings*</th><th>Missing citation*</th><th>Output</th></tr>'''+''.join(rows)+'''</table>
<p>*Source quotes locate evidence; they do not prove ASR wording or the model’s interpretation. Remaining summary/pending-topic claims stay drafts.</p>
<ul><li>Three desktop samples: 51 of 109 turns contain a face sample within a reviewed tile interval. Sparse two-second frames miss short turns; later windows obscure Meet. This is coverage, not association accuracy.</li>
<li>Bot replay: 0/13 named turns without metadata; 13/13 with the previously confirmed recording-specific labels. No invented automatic names.</li>
<li>Observed failure reproduced and fixed: a clarification about freemium was incorrectly extracted as adoption. The separate audit withheld it with an explanation.</li>
<li>Original desktop manifests, transcripts, review labels and reports are unchanged, checked by hashes. Images stayed local.</li></ul>
<h2>Final bot meeting: five-minute acceptance script</h2><ol>
<li>Join with three distinct accounts/devices and headphones. Admit the bot and enable captions. Wait for the recording indicator. Keep cameras on initially.</li>
<li>Each person states their name and speaks alone for ten seconds. Repeat in a different order. Check names against the recording, not output track numbers.</li>
<li>Agree explicitly: “We agree to use the blue design.” Assign “Jordan, send the slides tomorrow”; Jordan accepts. Taylor says “I will test the export tomorrow.”</li>
<li>Discuss an unaccepted proposal: “Should we release Friday?” / “Let’s decide later.” It must not appear as an agreed decision or task.</li>
<li>Share a screen, change the layout, briefly turn one camera off, then return. Names must not swap; missing faces must be unavailable, not inattentive.</li>
<li>Stop and generate the report. Verify all three solo introductions, the one decision, two task owners/deadlines, withheld proposal and face evidence. Confirm exports and saved audio.</li></ol>
<p><strong>Pass criteria:</strong> no wrong names on scripted solo turns; identity metadata available for each named speaker; face samples bound to the same participant and time; no decision from the deferred proposal; correct explicit assignments; no capture failure or stuck processing. UNKNOWN on clear introductions means automatic mapping still needs work.</p>
<p>Unmeasured: long-session reliability, real-world automatic name accuracy, and mental attention. Head pose only measures visible orientation.</p></html>'''
(OUT/'index.html').write_text(page,encoding='utf-8')
(ROOT/'app/static/identity-validation.html').write_text(page,encoding='utf-8')
shutil.copy2(ROOT/'reports/identity_guard_tests.log',OUT/'regression_tests.log')
with zipfile.ZipFile(ROOT/'reports/identity_validation_2026-10-14.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for path in OUT.rglob('*'):
        if path.is_file() and path.suffix in ('.json','.html','.md','.txt','.log'):
            archive.write(path,path.relative_to(OUT))
print('Evidence page and report-only bundle written.')
