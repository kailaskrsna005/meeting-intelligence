"""Local evidence page and a cached saved-audio pipeline integration check."""
import hashlib
import html
import json
import shutil
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from desktop_pipeline import read,write,transcribe
OUT=ROOT/'reports/accuracy_comparison_2026-10-14'

def main():
    scores=read(OUT/'ami_scores.json')
    records=[]
    for p in sorted(OUT.glob('*.json')):
        value=read(p)
        if isinstance(value,dict) and 'segments' in value:
            records.append({'candidate':p.stem,'words':sum(len(s.get('words',[])) for s in value['segments']),
                'speakers':len({s.get('speaker') for s in value['segments']}),
                'short_utterances_over_4_seconds':sum(len(s['text'].split())<=3 and s['end']-s['start']>4 for s in value['segments'])})
    source=ROOT/'desktop_sessions/three_person_1791913573'
    def hashes():
        result={}
        for name in ('remote.wav','mic.wav','config.json','manifest.json','transcript.json','review.json'):
            with (source/name).open('rb') as f:result[name]=hashlib.file_digest(f,'sha256').hexdigest()
        return result
    before=hashes()
    fixture=OUT/'pipeline_fixture';fixture.mkdir(exist_ok=True)
    shutil.copy2(source/'remote.wav',fixture/'remote.wav')
    manifest=read(source/'manifest.json')
    manifest['tracks']={'remote':manifest['tracks']['remote']};manifest['frames']=[]
    write(fixture/'manifest.json',manifest)
    write(fixture/'config.json',{'duration':180,'monitor':1,'transcription':{'language':'en','remote_speakers':2,'keyterms':[]}})
    options={'disfluencies':True,'speakers_expected':2}
    settings=hashlib.sha256(json.dumps(options,sort_keys=True).encode()).hexdigest()[:16]
    cache=fixture/f'assemblyai_universal-3-5-pro_en_v1_diarize_{before["remote.wav"]}_{settings}.json'
    result=read(OUT/'1791913573_remote_assemblyai_verbatim.json')
    assert result['source_sha256']==before['remote.wav']
    write(cache,result)
    def no_network(*args,**kwargs):raise AssertionError('Expected previously measured provider output')
    transcribe(fixture,no_network)
    output=read(fixture/'transcript.json')
    assert len(output['rows'])==len(result['segments'])
    offset=manifest['tracks']['remote']['offset'] or 0
    assert abs(output['rows'][0]['start']-result['segments'][0]['start']-offset)<1e-6
    assert hashes()==before
    proof={'source':'three_person_1791913573','scope':'remote-only cached integration replay, not a new live capture',
        'rows':len(output['rows']),'offset_preserved':True,'source_hashes_unchanged':True,'cloud_calls':0,
        'source_hashes':before}
    write(OUT/'pipeline_validation.json',proof)
    write(OUT/'candidate_inventory.json',records)
    labels={'ami_raw_asr':'Previous default (English)','ami_assemblyai_auto':'Unrestricted language detection',
        'ami_assemblyai_u2':'Universal-2 multilingual','ami_assemblyai_known_count':'English + known four voices',
        'ami_assemblyai_verbatim':'Full speech + known four voices','ami_assemblyai_fullspeech':'New default: full speech, automatic voices',
        'ami_deepgram_multi':'Deepgram Nova-3 multilingual','ami_deepgram_fullspeech':'Deepgram Nova-3 English, full speech'}
    rows=''.join(f"<tr><td>{labels.get(r['candidate'],r['candidate'])}</td><td>{r['wer_percent']:.2f}%</td><td>{r['der_percent']:.2f}%</td><td>{r['speakers']}/4</td><td>{r['matched_word_speaker_check']['wrong_speaker_words']} / {r['matched_word_speaker_check']['matched_words']}</td></tr>" for r in scores['results'])
    inventory=''.join(f"<tr><td>{html.escape(r['candidate'])}</td><td>{r['words']}</td><td>{r['speakers']}</td><td>{r['short_utterances_over_4_seconds']}</td></tr>" for r in records)
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Speech accuracy · measured comparison</title>
<style>body{{font:16px/1.6 system-ui;background:#f4f7f5;color:#203c35;margin:0}}main{{max-width:1080px;margin:35px auto;background:white;padding:32px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ddd;padding:10px;text-align:left}}.note{{background:#eef5f0;padding:15px}}a{{color:#276951}}h1{{line-height:1.2}}</style><main>
<a href="/">← Open app</a><p>14 OCTOBER 2026 · SAVED AUDIO · REPRODUCIBLE RESULTS</p><h1>Better speech settings, measured against human annotations</h1>
<p class="note">Keep AssemblyAI Universal-3.5 Pro. Preserve full speech by default. Optional known voice counts improve clustering; vocabulary hints can help names. No local heavy model runs, no new meeting required.</p>
<h2>AMI ES2002a: one annotated benchmark</h2><table><tr><th>Configuration</th><th>Word error ↓</th><th>Diarization error ↓</th><th>Voices</th><th>Wrong labels / matched words ↓</th></tr>{rows}</table>
<p>{html.escape(scores['note'])}</p><p>The matched-word check covers only correctly recognized words within one second of a human word timestamp. It is not overall accuracy. Full-speech results cover 248 of 307 reference words in this diagnostic. DER includes pauses inside human turn annotations, missing speech, and overlap.</p>
<h2>What changed in the app</h2><ul><li>Full speech is preserved instead of removing hesitations before alignment.</li><li>Choose English or English + Hindi; unrestricted auto-language was rejected after Chinese appeared on a quiet microphone sample.</li><li>Optional remote voice count excludes your microphone. Do not count silent attendees.</li><li>Optional vocabulary hints for names and technical terms, including retrying saved audio.</li><li>Settings have separate caches; older reviews are archived if the transcript changes.</li><li>Deepgram comparison completed after explicit permission. Its adapter separates silence, retains confidence and supports full speech; AssemblyAI remains the desktop default.</li></ul>
<h2>Deepgram comparison completed</h2><p>All six private call audio tracks and the AMI clip were tested with Nova-3 multilingual. An additional English full-speech AMI run kept filler words for comparison with AssemblyAI. Deepgram full speech scored 22.15% WER and 39.14% DER, detecting 2 of 4 benchmark voices. The AssemblyAI default scored 20.20% WER and 30.43% DER, detecting 4 of 4. Neither was given a speaker-count hint in this comparison.</p>
<p>Deepgram returned 2, 2 and 1 remote voice clusters across the three calls, versus AssemblyAI's two in each. It avoided long acknowledgement spans in the tested microphone clips but still mistranscribed wording and produced Spanish text in one English–Hindi microphone passage. No human transcript exists for those calls, so their word accuracy is unmeasured. We did not replace the default or blend conflicting transcripts automatically.</p>
<p>Format: Deepgram's adapter uploads 16 kHz mono PCM; AssemblyAI receives native WAV. The AMI source is already 16 kHz mono. Live-call timing includes conversion, upload and inference, so it is an end-to-end pipeline comparison, not a pure model-speed test. Screenshots stayed local.</p>
<h2>Real saved call findings</h2><p>Six original audio tracks were tested with automatic language detection. Additional model/settings comparisons targeted difficult clips. Universal-2 dropped words; explicit English–Hindi constraints did not reliably improve the quiet microphone. Vocabulary changed “Dilas” to “Alex” in one remote passage, but did not consistently recover the product spelling. These calls lack a full human transcript, so no live-call WER is claimed.</p>
<p>Full speech with two known remote voices was replayed through the application on the third saved recording: {proof['rows']} turns, correct capture offset, original audio/transcripts/reviews unchanged. This check uses the cached real provider result and makes no additional cloud calls. Weak microphone speech and long acknowledgement timestamps remain limitations.</p>
<details><summary>All completed candidate runs (word count is not accuracy)</summary><table><tr><th>Candidate</th><th>Words</th><th>Voices</th><th>Short utterances &gt;4 sec</th></tr>{inventory}</table></details>
<h2>Viva explanation</h2><p>Transcription predicts words. Diarization assigns anonymous voice clusters. Channel separation keeps local microphone audio separate from remote audio. A known voice count constrains clustering; vocabulary provides spelling context. Neither feature establishes a person's identity. Names still need one confirmation per voice. These settings reduce corrections; they do not guarantee an error-free transcript.</p>
<p>Older benchmark scores included unannotated opening chatter. The corrected evaluation scores 50.163–180 seconds for every candidate and retains the original results for traceability. This is one small benchmark, not proof of general accuracy.</p>
<p>References: <a href="https://www.assemblyai.com/docs/pre-recorded-audio/include-filler-words">Full speech</a> · <a href="https://www.assemblyai.com/docs/pre-recorded-audio/label-speakers">Speaker counts</a> · <a href="https://www.assemblyai.com/docs/pre-recorded-audio/code-switching">Languages</a> · <a href="https://groups.inf.ed.ac.uk/ami/corpus/">AMI corpus</a> (manual annotations 1.6.2, CC BY 4.0).</p></main></html>'''
    (OUT/'report.html').write_text(page,encoding='utf-8')
    (ROOT/'app/static/accuracy-validation.html').write_text(page,encoding='utf-8')
    print(json.dumps({'completed_provider_runs':len(records),'pipeline_validation':proof},indent=2))

if __name__=='__main__':main()
