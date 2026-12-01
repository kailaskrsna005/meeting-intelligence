"""Simplify prose while retaining every table byte-for-byte in document XML."""
from pathlib import Path
from copy import deepcopy
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
source=ROOT/'Meeting_Intelligence_Full_Paper_Draft.docx'
dest=ROOT/'Meeting_Intelligence_Paper_Simplified.docx'
source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
d=Document(source);pars=list(d.paragraphs)
tables_before=[t._tbl.xml for t in d.tables]
replacements={
4:'Abstract—We present a Google Meet analysis system that combines participant-attributed transcripts, per-person visual observations and structured meeting reports. A browser bot captures timestamped audio and camera evidence. Speech processing supplies the transcript, computer vision estimates visible orientation, and language models extract summaries, decisions, tasks and deadlines. Source checks and coverage rules keep the report traceable. Evaluation uses saved recordings, controlled reporting checks and accelerated repeated-media workloads. Saved report reconstruction completed in 16.85 s, and the visual diagnostic produced 23 agreements across 24 AI-assisted reference labels. The application brings capture, analysis, review and export into one workflow. Final live-demo results remain pending.',
7:'Online meetings contain discussions, decisions and responsibilities that are difficult to recover quickly from a recording. A useful meeting assistant should provide a readable transcript, a concise summary, assigned tasks and supporting visual observations. Meeting intelligence therefore combines speech processing, computer vision and language understanding.',
8:'Errors can arise when speech is associated with the wrong person, a proposal is treated as a decision, or a small number of camera observations is presented as a meeting-wide score. Prior research connects transcription quality to summary quality [1] and identifies supporting evidence as an important part of explainable summarization [2]. Our design retains that evidence throughout the reporting workflow.',
9:'The application provides three capabilities: participant attribution using available source and timing information; per-person visual observations with explicit coverage; and structured meeting findings linked to transcript evidence. A local interface manages recording, processing, review and export. Capture and local pose analysis run on the laptop, while hosted services supply transcription and language-model inference.',
10:'Our contribution is an integrated system and an evaluation of its reporting safeguards. We examine saved-report reconstruction, visual coverage, citation checks and local processing cost. The implementation is a proof of concept initially scoped to short meetings and small groups.',
13:'MISP-Meeting [1] studies transcription and summarization using speech, vision and text, supporting evaluation across the full processing chain. pyannote.audio [3] provides speaker-diarization components, while Whisper [4] provides pretrained speech recognition. Diarization produces speaker clusters; mapping these clusters or transport tracks to participant names is a separate step. Our bot preserves available source metadata to support this association.',
16:'ExplainMeetSum [2] links meeting summaries to supporting transcript sentences. Factual Consistency Oriented Speech Recognition [5] demonstrates why recognition should also be considered in terms of downstream factual meaning: errors in names, dates or negations can change a reported outcome. These studies motivate retaining source evidence for decisions and tasks.',
17:'Studies of meeting-summary metrics [6] show that standard scores can miss important errors. What’s Wrong? [7] explores identifying and correcting summary mistakes with LLM feedback. Our implementation combines structured extraction, source-line matching and a separate commitment check before presenting findings for review.',
19:'Facial geometry estimation [8] enables head-orientation measurement. Functional-attention research [9] distinguishes observable direction from broader engagement. We therefore report visible camera-facing and turned-away observations, with uncertain or unavailable states, rather than treating head direction as mental attention.',
20:'Selective prediction studies the trade-off between error and coverage [10]. Our system applies confidence and coverage rules to decide when a visual aggregate is supported. The evaluation reports both agreement and retained samples so that withholding predictions is not mistaken for improved accuracy.',
23:'Figure 1 shows the primary workflow. The owner enters a Google Meet link and selects 3, 5 or 10 minutes. A browser bot requests admission and begins timed capture after joining. A Flask backend coordinates analysis in a supervised worker and displays progress. The completed report can be reviewed and exported.',
24:'The bot stores timestamped audio tracks, camera samples and available participant metadata in a capture manifest. Audio is cropped to the recording interval, and received-sample coverage is recorded. The primary bot route is shown in the diagram; desktop recording remains an alternative capture mode.',
27:'Speech-recognition adapters return timed words and segments. The primary bot workflow uses Deepgram, with other configured providers available. The saved-data experiments reuse recorded provider responses; their timings measure local reconstruction rather than fresh hosted inference.',
28:'Speech is associated with a participant only when source intervals provide sufficient support. Caption text and timing can supply additional evidence, while conflicts remain unknown. Human-confirmed names are recorded separately. Speech and visual samples are linked by participant identifier and time, not by tile position.',
30:'Frames with supported participant metadata are checked for readability, black pixels and a single visible face. MediaPipe Face Landmarker provides the head transformation used to estimate yaw and pitch. The local camera-facing rule uses absolute yaw below 25 degrees and pitch below 20 degrees, with smoothing of isolated away observations.',
31:'The complementary Jev branch classifies person crops through OpenRouter as camera-facing, turned-away, uncertain or unavailable. Samples are selected at intervals of at least two seconds per person. Content-based caching and bounded requests control processing cost. Local pose and hosted classifications remain separate observations.',
32:'Hosted aggregates use camera-facing or turned-away predictions with confidence at least 0.8. A score requires five accepted samples and at least 20% temporal coverage. The camera-facing percentage is calculated over accepted observations, not the entire meeting. Timestamped images allow the user to inspect the evidence.',
35:'Language models extract the summary, decisions, tasks and unresolved topics into a validated schema. Each task contains a description, owner and deadline; missing values remain unknown. Configured hosted providers perform inference without task-specific model training.',
36:'Decisions and tasks must have a matching transcript citation and a positive commitment check. This check distinguishes explicit acceptance from a suggestion or question. Unavailable verification withholds the commitment. Source matching establishes where a claim came from; the interface retains an unreviewed state until the user confirms or edits the findings.',
37:'Long transcripts are split into bounded chunks and their findings reconciled. Oversized verification requests are withheld rather than silently truncated. Short-session analysis is the primary demonstration scope.',
39:'The evaluation runs offline on saved artifacts. A copied 180.16-second bot capture is processed through the production report path using cached provider responses and existing speaker-review metadata. The visual experiment recomputes a saved 24-frame comparison and checks whether one frame is sufficient to produce a 180-second aggregate.',
40:'The citation experiment uses five saved tasks and a controlled positive audit response. It compares valid source lines with corrupted citations and unavailable verification. This isolates the source-checking behavior; it is not a new factual-accuracy benchmark.',
41:'Additional local stress workloads represent one hour. Two saved audio tracks and their transcript timings are repeated to 3,600 seconds. Separately, 24 saved crops are repeated into 5,400 visual inputs. Local audio/report processing and face-pose inference execute normally, while hosted outputs are replayed or replaced by explicit fixtures. These are accelerated component tests, not a one-hour live meeting.',
42:'A distinct-cache variant tests the visual request cap using repeated image content. It adds no independent visual examples.',
43:'CPU time and resident memory are measured for the benchmark process, with memory sampled every 0.1 seconds. The host has 16 logical processors, 12 physical cores and 23.7 GiB RAM. One core corresponds to 100% CPU utilization. Reported timings are single-run local measurements, include workload setup and exclude cloud inference. Source hashes confirm that original recordings remain unchanged.',
46:'The saved capture reached the report-ready state in 16.85 s and produced transcript, report and evidence files. Original inputs were unchanged. The replay retains cached model responses and existing human name verification, so it demonstrates report reconstruction rather than fresh automatic speaker-identification accuracy.',
48:'The visual comparison uses AI-assisted labels from the same call and participants as earlier development material. Raw agreement was 23/24; among 17 accepted predictions it was 16/17. Confidence gating therefore did not improve agreement in this sample. These are diagnostic results, not independent human-ground-truth attention accuracy.',
49:'One image over 180 seconds correctly produced no aggregate. All five task candidates passed the controlled valid-citation condition; none passed with corrupted citations or unavailable verification. This confirms the reporting conditions without establishing the factual correctness of the original candidates.',
50:'B. Local workload resources',
51:'The repeated one-hour audio workload produced 763 utterances and a 63,825-character transcript, divided losslessly into four chunks. Local setup and processing completed in 12.53 s. The separate visual workload processed all 5,400 repeated frames in 186.46 s, including cached-label and request-budget checks. Table III reports the measured resources.',
52:'The longer workload also reached the existing visual-request and transcript-verification bounds. The pipeline withheld outputs with insufficient coverage or oversized audit inputs. These component results do not establish complete one-hour live-report readiness.',
57:'The final three-minute live test will check admission, capture of both speakers, usable named face samples, automatic report generation and export. Participants will state a clear decision and an accepted task with an owner and deadline. Fresh attribution, provider latency and live output quality remain pending.',
59:'The results demonstrate repeatable saved-report construction and the intended behavior of coverage and citation checks. The system combines speech, CV and language-model outputs in one inspectable report.',
60:'Evaluation currently uses a small saved-data collection, AI-assisted visual labels and offline model responses. Independent labels and fresh live sessions are required for broader accuracy claims. Visual orientation is an observable cue, not a direct measure of concentration. Recording and hosted processing should be disclosed to participants.',
62:'We presented an integrated Google Meet analysis application that produces participant-attributed transcripts, visual observations and structured meeting findings. Source citations, coverage-aware reporting and review controls make outputs inspectable. Saved-data experiments verify repeatable report generation and the implemented safeguards, with local workload measurements retained for reproducibility.',
63:'The next evaluation will validate the complete short live-meeting workflow. Further work includes independent reference annotation, broader session testing and extended support for longer meetings.'
}
removed={14:'Duplicate comparison of source-aware and mixed-audio paths; the main distinction remains in related work.',33:'Separate legacy saved-video presentation heuristic, outside the primary demo route.',53:'Detailed one-candidate long-audit probe narrative; the long-session boundary is retained in the condensed workload discussion.'}
for index,text in replacements.items():
 p=pars[index];formatting=deepcopy(p.runs[0]._r.rPr) if p.runs and p.runs[0]._r.rPr is not None else None
 p.clear();r=p.add_run(text)
 if formatting is not None:r._r.insert(0,formatting)
for index in removed:pars[index]._element.getparent().remove(pars[index]._element)

# Deterministic architecture figure; a software diagram, not a generated photo.
im=Image.new('RGB',(1100,1300),'white');draw=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',35)
bold=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',36)
def box(x,y,w,h,lines):
 draw.rectangle((x,y,x+w,y+h),outline='black',width=3)
 for i,line in enumerate(lines):
  f=bold if i==0 else font;b=draw.textbbox((0,0),line,font=f)
  draw.text((x+(w-(b[2]-b[0]))/2,y+15+i*44),line,font=f,fill='black')
def arrow(points):
 draw.line(points,fill='black',width=4)
 x,y=points[-1];draw.polygon([(x,y),(x-11,y-18),(x+11,y-18)],fill='black')
box(210,10,680,120,['Owner interface','Meet link and recording duration'])
arrow([(550,130),(550,175)])
box(140,175,820,160,['Meet bot and capture storage  [local]','Audio tracks, camera frames,','participant metadata and timestamps'])
arrow([(550,335),(550,370),(270,370),(270,415)])
arrow([(550,335),(550,370),(830,370),(830,415)])
box(30,415,480,160,['Speech and attribution','ASR  [hosted]','Names and timing  [local]'])
box(590,415,480,160,['Visual preparation  [local]','Participant crops','Face and quality checks'])
arrow([(270,575),(270,635)]);arrow([(830,575),(830,635)])
box(30,635,480,200,['Meeting findings','LLM extraction  [hosted]','Commitment audit  [hosted]','Source matching  [local]'])
box(590,635,480,200,['Visual observations','MediaPipe pose  [local]','Jev classification  [hosted]','Coverage rules  [local]'])
arrow([(270,835),(270,885),(550,885),(550,930)])
draw.line([(830,835),(830,885),(550,885)],fill='black',width=4)
box(140,930,820,160,['Report assembly  [local]','Transcript, summary, tasks and decisions','Visual observations and evidence images'])
arrow([(550,1090),(550,1140)])
box(210,1140,680,120,['Review and export','Confirm names, edit findings, download'])
image_path=ROOT/'meeting_architecture.png';im.save(image_path)
anchor=pars[24]
pic=d.add_paragraph();pic.alignment=WD_ALIGN_PARAGRAPH.CENTER
pic.paragraph_format.keep_with_next=True;pic.add_run().add_picture(str(image_path),width=Inches(3.47))
anchor._p.addnext(pic._p)
cap=d.add_paragraph('Fig. 1. Primary bot workflow. Hosted services receive the relevant audio, text or image inputs; local processing assembles the report.')
cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
for r in cap.runs:r.font.size=Pt(8)
pic._p.addnext(cap._p)
d.save(dest)
reopened=Document(dest)
assert [t._tbl.xml for t in reopened.tables]==tables_before,'Tables changed'
assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash
check=dict(source=source.name,output=dest.name,source_sha256=source_hash,tables_identical=True,table_count=len(tables_before),
 table_hashes=[hashlib.sha256(t.encode()).hexdigest() for t in tables_before],paragraphs_rewritten=len(replacements),paragraphs_removed=len(removed),
 words_before=len(' '.join(p.text for p in Document(source).paragraphs).split()),words_after=len(' '.join(p.text for p in reopened.paragraphs).split()))
(ROOT/'simplification_checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
(ROOT/'Paper_Simplification_Changes.md').write_text('''# Paper simplification changes

The previous full draft is preserved. The revised file is Meeting_Intelligence_Paper_Simplified.docx.

## Kept unchanged

- All three tables, including all numbers, labels and formatting. Their OOXML was compared byte-for-byte after saving.
- Author 1, Author 2, Author 3 and Author 4; title; references; main section order; template page geometry.
- The short-session proof-of-concept scope and pending live test.
- Context needed to interpret the statistics: cached responses, repeated hour-long inputs, AI-assisted labels and controlled citation tests.

## Removed or condensed

1. Removed the separate legacy presentation-layout detector discussion. It is not part of the primary bot demo.
2. Removed a duplicate explanation of the mixed-audio alternative. The paper briefly acknowledges the alternative but explains the bot route.
3. Replaced provider/model-version lists and fallback details with the functional roles of ASR, LLM and vision services. Exact configuration remains in code and engineering records.
4. Condensed low-level attribution thresholds, request-cap mechanics and long-input implementation details into understandable method descriptions. Core visual thresholds and coverage rules remain because they define the reported result.
5. Condensed repeated statements about what the project does not invent. The paper focuses on what was implemented and evaluated, without making first-ever claims.
6. Condensed the hour-long experiment to its setup, measured processing outcomes and a short boundary statement. Tables II and III are unchanged. Detailed stress-test results remain in reports/paper_saved_study_2026-10-18.
7. Removed the standalone paragraph detailing the one-candidate audit size probe. Its outcome remains represented in the long-session boundary statement and private test evidence.
8. Shortened the live-test plan and future-work list to the next demonstration and essential follow-up work.

## Added

Figure 1 shows the owner interface, browser bot, timestamped capture, parallel speech and visual branches, structured findings, evidence checks, report assembly, review and export. It explicitly distinguishes local processing from hosted inference. Visual observations join report assembly; the diagram does not imply that faces determine spoken decisions or that CV corrects the ASR transcript.

## Important interpretation retained

The saved-frame agreement is not human-ground-truth mental-attention accuracy. The hour test is accelerated repeated-media processing with replayed hosted outputs, not a one-hour live test. Coverage and verification bounds remain stated briefly because the retained statistics must not imply complete long-meeting readiness. Tomorrow’s live results are not invented or presented as completed.
''',encoding='utf-8')
print(json.dumps(check,indent=2))
