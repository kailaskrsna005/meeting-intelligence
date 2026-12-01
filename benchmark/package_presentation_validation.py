"""Package observed results, including failures, without private diagnostic frames."""
import html, json, shutil, sys, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from desktop_pipeline import read,write
out=ROOT/'reports/presentation_validation_2026-10-13'
ami=read(out/'ami_metrics.json'); video=read(out/'saved_video_metrics.json')
from pyannote.core import Annotation,Segment,Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
def annotation(rows):
    value=Annotation()
    for i,r in enumerate(rows):
        if r['end']>r['start']: value[Segment(r['start'],r['end']),str(i)]=r['speaker']
    return value
reference=annotation(read(out/'ami_reference.json'))
hypothesis=annotation(read(out/'ami_raw_asr.json')['segments'])
metric=DiarizationErrorRate(collar=.25,skip_overlap=False)
supplement={'der_250ms_collar_percent':100*metric(reference,hypothesis,uem=Timeline([Segment(0,180)])),
 'scorer_self_check_der':DiarizationErrorRate()(reference,reference),
 'reference_speech_seconds_by_person':{s:reference.label_duration(s) for s in reference.labels()}}
write(out/'ami_supplement.json',supplement)
diagnostics=[]
for key in ['hardware_smoke_1791890524','hardware_smoke_1791890594','hardware_smoke_1791890710']:
    result=read(ROOT/'desktop_sessions'/key/'validation.json')
    diagnostics.append({'session':key,**result})
write(out/'desktop_replay_attempts.json',diagnostics)
write(out/'windows_playback_failure.json',{'default_output_attempt':'PortAudio -9999 Unanticipated host error',
 'native_WASAPI_attempt':'PortAudio -9996 Invalid device','result':'Failed; no successful output-to-loopback replay established.',
 'privacy':'Diagnostic microphone and desktop frames kept local, excluded from presentation package.'})
saved=ROOT/'reports/desktop_saved_video_validation_20261013'
for filename in ['report.html','report.md','report.json','transcript.txt','face_association.json']:
    shutil.copyfile(saved/filename,out/('saved_'+filename))
css='''body{font:17px/1.55 system-ui;margin:0;background:#eef2f5;color:#172b3a}main{max-width:1050px;margin:40px auto;padding:36px;background:white;border-radius:16px}h1{font-size:38px;line-height:1.15}h2{margin-top:36px}.lead{font-size:21px}.cards{display:flex;gap:16px;flex-wrap:wrap}.card{background:#f2f5f8;border-radius:12px;padding:20px;flex:1;min-width:180px}.number{font-size:36px;font-weight:750}.bad{color:#a42c26}.good{color:#126b56}.note{background:#fff3d8;padding:18px;border-left:5px solid #d4a123}td,th{padding:12px;border-bottom:1px solid #dde4ea;text-align:left}table{width:100%;border-collapse:collapse}a{color:#155db2}small{color:#516474}@media print{body{background:white}main{margin:0;padding:0}.card{break-inside:avoid}}'''
page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Meeting Intelligence — Validation evidence</title><style>{css}</style><main>
<small>COLLEGE PROJECT · OBSERVED TEST RESULTS · 13 OCTOBER 2026</small>
<h1>Meeting Intelligence<br>Validation evidence</h1>
<p class="lead">Saved-video processing works. Automatic speaker accuracy and desktop audio capture have not passed acceptance.</p>
<div class="cards"><div class="card"><div class="number bad">{ami['der_percent']}%</div>Strict diarization error<br><small>AMI, 180 seconds; lower is better</small></div>
<div class="card"><div class="number">3 / 4</div>Reference speakers detected<br><small>Anonymous clusters, no forced speaker count</small></div>
<div class="card"><div class="number good">85 / 90</div>Usable face-region observations<br><small>Two regions × 45 sampled frames</small></div></div>
<h2>1. Labeled speaker benchmark</h2><p>AssemblyAI Universal-3.5 Pro processed the existing AMI ES2002a first-three-minute recording. Raw output was scored against the stored human speaker segments using optimal anonymous-label mapping. No names or speaker-count hint were supplied.</p>
<table><tr><th>Measure</th><th>Observed result</th></tr>
<tr><td>Missed reference speech</td><td>{ami['seconds']['missed detection']:.2f} seconds</td></tr><tr><td>False speech detection</td><td>{ami['seconds']['false alarm']:.2f} seconds</td></tr><tr><td>Speaker confusion</td><td>{ami['seconds']['confusion']:.2f} seconds</td></tr>
<tr><td>Strict DER, zero collar, overlap included</td><td>{ami['der_percent']}%</td></tr><tr><td>Supplement: 250 ms boundary collar, overlap included</td><td>{supplement['der_250ms_collar_percent']:.2f}%</td></tr></table>
<p class="note">FAILED the exploratory ≤20% DER target. This is one short benchmark, not a general accuracy estimate. ASR segment boundaries are compared with manual speech intervals; missed speech, gaps and overlap contribute to the score. DER is not word error rate.</p>
<h2>2. Saved-video integration</h2><p>Source: session_1790071550.mp4, seconds 30–120. Real saved audio → AssemblyAI → anonymous transcript → Groq/Gemini report. Video → local MediaPipe pose inference, one frame every two seconds.</p>
<table><tr><th>Check</th><th>Result</th></tr><tr><td>Transcript and summary</td><td>Generated; 8 turns and 2 unverified clusters</td></tr><tr><td>Report exports</td><td>HTML, Markdown, JSON, transcript and association evidence saved</td></tr><tr><td>Decisions / tasks</td><td>0 / 0; no labeled reference to prove content accuracy</td></tr><tr><td>Upper / lower region face coverage</td><td>42/45 (93.3%) / 43/45 (95.6%)</td></tr><tr><td>Voice-to-face identity</td><td>UNVERIFIED — no guessed mapping</td></tr></table>
<p>The original run took 22.69 s for transcription, 12.12 s for reporting and 7.17 s for local vision. A later report rebuild used cached ASR. The transcript contains mixed-script and uncertain wording; human review remains required.</p>
<p><a href="saved_report.html">Open generated meeting report</a> · <a href="saved_transcript.txt">Read unedited transcript</a> · <a href="ami_metrics.json">Benchmark metrics</a></p>
<h2>3. Desktop replay and fixes</h2><p>The browser video advanced but the Windows loopback track had zero samples. Direct playback attempts also failed with Windows audio-device errors. The captured desktop did not show the meeting video. This is a failed replay test, not evidence of a functioning live capture pipeline.</p>
<ul><li>Fixed silent loopback being treated as a disconnected device.</li><li>Device discontinuities now retain explicit warnings; callback pauses are padded to preserve timing. Buffer overflow still stops capture.</li><li>Prevented the summary prompt from treating anonymous cluster count as participant count.</li><li>Flagged unexpected Devanagari-script output under the English ASR setting for review.</li></ul>
<p>After the recorder fixes, the local worker saved instead of crashing: 67.77 s wall time, 98.8 MB peak worker-tree memory, 6.52 CPU seconds. It still captured no system audio. These measurements exclude the browser and cloud processing.</p>
<h2>What I can say in my viva</h2><p>“The system produces meeting reports from saved recordings and analyzes visible head orientation locally. I evaluated speaker diarization against labeled reference data, and it did not meet the accuracy target. Names and face associations require human confirmation. My Windows desktop capture path still needs its output-device problem resolved.”</p>
<p class="note">Head orientation is an observable proxy, not mental attention. Successful report generation does not establish factual accuracy. Named speech-to-face association and reliable live capture remain unproven.</p>
<small>Evidence includes raw ASR, reference segments, metrics, failures and report exports. Private diagnostic microphone audio and desktop screenshots are intentionally excluded.</small></main></html>'''
(out/'report.html').write_text(page,encoding='utf-8')
summary=f'''# Validation results — 13 October 2026

- AMI: {ami['der_percent']}% strict DER; 3 of 4 reference speakers. Failed accuracy target.
- Saved 90-second video: transcript, summary and all report exports generated. 42/45 and 43/45 face samples.
- Voice/face identity: unverified. Transcript wording needs review.
- Desktop replay: failed; no system audio, Windows output-device errors. Recorder now saves rather than aborting on idle output.
- Presentation entry point: report.html. Meeting output: saved_report.html.

Do not describe this as fully validated live meeting capture or automatic face identification.
'''
(out/'README.md').write_text(summary,encoding='utf-8')
names=['report.html','README.md','ami_metrics.json','ami_supplement.json','ami_reference.json','ami_raw_asr.json','ami_transcript.txt','saved_video_metrics.json','saved_video_visual.json','desktop_replay_attempts.json','windows_playback_failure.json','saved_report.html','saved_report.md','saved_report.json','saved_transcript.txt','saved_face_association.json']
with zipfile.ZipFile(out/'presentation_evidence.zip','w',zipfile.ZIP_DEFLATED) as bundle:
    for name in names: bundle.write(out/name,name)
web=ROOT/'app/static/presentation-validation'
web.mkdir(parents=True,exist_ok=True)
for name in names+['presentation_evidence.zip']:
    shutil.copyfile(out/name,web/name)
print(str(out/'report.html'),flush=True)
