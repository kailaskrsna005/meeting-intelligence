"""Package the independent-use audit without duplicating private media."""
import json
import shutil
import zipfile
from html import escape
from pathlib import Path
from independent_use_replay import hashes

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/independent_use_validation_2026-10-18'
source=ROOT/'bot/_captures/1792060349_fc7af6'
assert hashes(source)==json.loads((OUT/'source_hashes.json').read_text()),'Original files changed'
api=json.loads((OUT/'owner_api_checks.json').read_text())
assert all(c['passed'] for c in api['checks'])
tests=ROOT/'reports/engineering_validation_2026-10-15'
assert json.loads((tests/'checks.json').read_text())['passed']
for name in ('checks.json','python.log','javascript.log'):shutil.copy2(tests/name,OUT/name)
for name in ('OWNER_FLOW.md','INDEPENDENT_USE_AUDIT.md'):shutil.copy2(ROOT/'docs'/name,OUT/name)
audit=(OUT/'INDEPENDENT_USE_AUDIT.md').read_text(encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><title>Independent-use validation</title><style>body{font:16px system-ui;max-width:960px;margin:40px auto;padding:24px;color:#172b35}pre{white-space:pre-wrap;font:inherit;line-height:1.6}li{margin:10px 0}</style><h1>Independent-use validation</h1><p>Offline preparation complete. Live acceptance remains pending.</p><h2>Saved-copy API checks</h2><ul>'
page+=''.join('<li>Passed: '+escape(c['check'])+'</li>' for c in api['checks'])
page+='</ul><p>'+escape(api['scope'])+'</p><h2>Audit and final meeting checklist</h2><pre>'+escape(audit)+'</pre>'
(OUT/'report.html').write_text(page,encoding='utf-8')
with zipfile.ZipFile(OUT.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
    for p in OUT.iterdir():
        if p.is_file():archive.write(p,p.name)
print(json.dumps({'original_files_unchanged':len(hashes(source)),'api_checks_passed':len(api['checks']),'archive':str(OUT.with_suffix('.zip'))}))
