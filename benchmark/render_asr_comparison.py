"""Render local same-audio provider results beside playable, scoped recordings."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = [('1790512123_1f2e83', 'Three-minute presentation'), ('1790449529', 'Thirty-second conversation')]


def render():
    sections = []
    for capture_id, title in CAPTURES:
        folder = ROOT / 'bot/_captures' / capture_id
        rows = json.loads((folder / 'assemblyai_comparison/comparison.json').read_text(encoding='utf-8'))
        if len(rows) != 4 or any('result' not in row for row in rows):
            raise RuntimeError(f'Comparison not complete: {capture_id}')
        review = json.loads((folder / 'local_review/speaker_verification.json').read_text(encoding='utf-8'))
        names = {r['track']: r['participant_name'] for r in review['tracks'] if r.get('human_identity_verified')}
        for track in dict.fromkeys(row['track'] for row in rows):
            panels = []
            for row in [r for r in rows if r['track'] == track]:
                label = 'AssemblyAI · Universal-3.5 Pro' if row['provider'] == 'assemblyai' else 'Deepgram · Nova-3'
                timing = 'Cached transcript; not a latency measurement' if row['cached'] else f"Upload + processing: {row['elapsed_seconds']:.1f}s"
                paragraphs = ''.join(f'<p>{html.escape(s["text"])}</p>' for s in row['result']['segments'])
                panels.append(f'<article><h3>{label}</h3><small>{timing}</small>{paragraphs}</article>')
            sections.append(f'''<section><h2>{title} · {html.escape(names.get(track, track))}</h2>
                <p class="note">{track} · Name verified by the participant for this recording only.</p>
                <audio controls preload="none" src="/api/bot/captures/{capture_id}/audio/{track}"></audio>
                <div class="columns">{''.join(panels)}</div></section>''')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>AssemblyAI and Deepgram — saved audio comparison</title><style>
    *{box-sizing:border-box}body{font:16px/1.65 'Segoe UI',sans-serif;color:#18352f;background:#f3f6f5;margin:0}
    main{max-width:1200px;margin:auto;padding:36px 24px}h1{line-height:1.2}h2{font-size:22px;margin-bottom:0}h3{font-size:18px;margin:0}
    a{color:#176550}.note,small{color:#5e706a}.intro,section{background:white;border:1px solid #dce4e1;border-radius:14px;padding:24px;margin:24px 0}
    audio{width:100%;margin:8px 0 22px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:24px}article{min-width:0;padding:20px;background:#f6f8f7;border-radius:10px}
    article p{white-space:pre-wrap;overflow-wrap:anywhere}small{display:block;margin-top:8px}.eyebrow{font-size:12px;letter-spacing:2px;color:#176550}
    @media(max-width:760px){.columns{grid-template-columns:1fr}main{padding:20px 12px}section,.intro{padding:16px}}
    </style></head><body><main><a href="/">Back to meeting app</a><p class="eyebrow">SAVED AUDIO · 30 SEPTEMBER 2026</p>
    <h1>Which transcript matches what you hear?</h1><div class="intro"><p>Two recordings, four audio tracks, identical timed WAV bytes sent to each provider. Listen for missing words, invented phrases, repetitions and names.</p>
    <p>These are raw ASR outputs, with no vocabulary hints or manual text corrections. Neither provider's output is a reference transcript. More words or more fluent wording does not prove higher accuracy.</p>
    <p class="note">Speaker names below come from your earlier listening confirmation. This comparison does not validate automatic Meet identity or face attention.</p>
    <a href="/report/assemblyai_validation_2026-09-30">Open the separate AssemblyAI-based meeting report</a></div>'''
    output = ROOT / 'reports/assemblyai_comparison_2026-09-30'
    output.mkdir(exist_ok=True)
    (output / 'report.html').write_text(page + ''.join(sections) + '</main></body></html>', encoding='utf-8')
    print(output / 'report.html')


if __name__ == '__main__':
    render()
