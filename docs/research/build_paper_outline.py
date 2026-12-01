"""Build an outline from the supplied paper's styles and section geometry.

Run with the bundled document Python runtime. Does not modify the reference.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import re
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
TEMPLATE = Path(r'templates/EdgeLearn - An Offline Textbook-Grounded AI Tutoring System-final-2 (1).docx')
OUTPUT = ROOT / 'Meeting_Intelligence_Paper_Outline.docx'

# Each record audits the supplied claim, not the entire field. IDs match the user's list.
papers = [
(1, 'Tracking Virtual Meetings in the Wild', 'https://arxiv.org/abs/2409.09841', 'Full text inspected', 'Narrow the claim', 'Addresses participant re-identification in changing meeting grids. This is direct prior work against the claim that nobody studies composite meeting recordings. Its visual tracking focus differs from our transcript-to-report integration. Do not repeat a dated absence-of-benchmarks statement as a current universal fact.'),
(2, 'FaceNet', 'https://arxiv.org/abs/1503.03832', 'Abstract and task scope', 'Replace the gap', 'An embedding method for recognition, verification and clustering. Its scope does not establish that multi-face identity assignment is an unsolved problem. Our current identity path uses meeting metadata and temporal evidence; do not describe FaceNet as an implemented module.'),
(3, 'BlazeFace', 'https://arxiv.org/abs/1907.05047', 'Abstract and task scope', 'Narrow the claim', 'A fast mobile-GPU face detector. Small meeting tiles motivate application-specific testing, but the statement that small-face behavior is uncharacterized anywhere is unsupported. Its published mobile speed is not the speed of our laptop pipeline.'),
(4, 'Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs', 'https://arxiv.org/abs/1907.06724', 'Abstract and task scope', 'Retain as background', 'Facial geometry is not a validated measure of cognitive attention. Cite this work as geometry background, with separate documentation of the actual MediaPipe Face Landmarker API used. Do not imply that geometry alone identifies attention or the speaking person.'),
(5, 'AVA-ActiveSpeaker', 'https://arxiv.org/html/1901.01342v2', 'Full text sections 3 and limitations', 'Correct a false premise', 'Face tracks are detected from movies and paired with synchronized soundtrack audio. These are not necessarily separately supplied participant streams. Cropping tracks from a composite grid is possible in principle; robustness under changing layouts is a domain-transfer question. Our app does not implement AVA-style audiovisual active-speaker detection.'),
(6, 'TalkNet', 'https://arxiv.org/pdf/2107.06592', 'Full text task, method and evaluation', 'Correct and narrow', 'Uses temporal face tracks and audio, including AVA and Columbia evaluation. It explicitly discusses off-screen voices and noise robustness; clean isolated speaker audio is not the premise. A conferencing-grid evaluation would be a separate study, not proof the method cannot process such recordings.'),
(7, 'Blendshapes GHUM', 'https://arxiv.org/abs/2309.05782', 'Abstract and task scope', 'Retain as background only', 'Predicts blendshape coefficients for facial animation. These outputs do not by themselves validate speaking or engagement classification. The stronger claim that occlusion or low-resolution behavior is wholly unaddressed was not established. Do not claim our implementation trains or validates GHUM for attention.'),
(8, 'Computer-Vision Based Attention Monitoring for Online Meetings', 'https://ieeexplore.ieee.org/document/9904097/', 'Publisher title found; full text inaccessible', 'Detailed gap unverified', 'The cited paper exists, but the publisher blocked full-text access. Claims about shared rooms, moving tiles and camera-off handling could not be confirmed. Exclude those detailed criticisms from the paper until the PDF is supplied or an accessible author manuscript is found.'),
(9, 'Analyzing Participants Engagement during Online Meetings Using Unsupervised Remote Photoplethysmography with Behavioral Features', 'https://arxiv.org/abs/2404.04394', 'Abstract and reported scope', 'Narrow and contextualize', 'The abstract reports 94% HRV and 96% fused classification in its study, with two-to-four-minute windows improving performance. These are not comparable to our sparse orientation labels. Reliable physiological estimation motivates visibility constraints, but total failure under every intermittent-visibility condition was not verified.'),
(10, 'Glass Chirolytics', 'https://arxiv.org/abs/2603.05864', 'Abstract and venue metadata', 'Retain as complementary HCI work', 'Studies reciprocal compositing and gestural interaction for remote collaborative visualization, with a 16-person study. It motivates the importance of nonverbal communication during shared visual work. It does not establish that post-meeting multimodal analysis is universally absent. arXiv metadata identifies CHI 2026.'),
(11, 'pyannote.audio', 'https://arxiv.org/pdf/1911.01255', 'Full text section 6 and tables', 'Correct a false premise', 'Evaluates AMI, DIHARD and ETAPE, including diverse recording domains and overlapping speech. The claim that evaluation is limited to one close-talking microphone per speaker is false. Our useful question is performance on our particular compressed Meet recordings, not whether mixed-audio diarization exists.'),
(12, 'Robust Speech Recognition via Large-Scale Weak Supervision', 'https://arxiv.org/pdf/2212.04356', 'Full text sections 2.3 and 4.5', 'Correct a false premise', 'Whisper includes no-speech training and long-form decoding heuristics using no-speech probability and log probability. The claim that it offers no silence handling is false. Residual errors still require measuring on our audio. Do not describe our silence checks as the first mitigation.'),
(13, 'PriorNet', 'https://arxiv.org/html/2605.03615v1', 'Full text method and scope', 'Correct the characterization', 'Explicitly represents missing faces with zero-frame placeholders and uses evidential uncertainty-weighted learning. It therefore cannot support a broad claim that prior work ignores missingness or uncertainty. Our coverage-based report suppression is a different operational policy, not a demonstrated algorithmic advance over PriorNet.'),
(14, 'DAiSEE', 'https://arxiv.org/abs/1609.01885', 'Abstract and version metadata', 'Replace categorical assertions', 'Contains affective-state labels, including engagement, for user videos. The abstract does not justify saying every subject faces the camera throughout. Transfer to small meeting tiles needs validation; non-transfer is not established. Its subjective engagement labels are not equivalent to camera orientation. The reviewed arXiv record was revised in 2022.'),
(15, 'Multimodal Engagement Analysis from Facial Videos in the Classroom', 'https://arxiv.org/abs/2101.04215', 'Abstract and study setting', 'Narrow the claim', 'Studies repeated classroom sessions with 15 students and facial-video engagement classification. This is a different setting from changing meeting tiles. The assertion that every participant is continuously visible was not verified; retain the domain difference without inventing that assumption.'),
(16, 'Engagement Measurement Based on Facial Landmarks and Spatial-Temporal Graph Convolutional Networks', 'https://arxiv.org/abs/2403.17175', 'Abstract and method scope', 'Narrow the claim', 'Uses MediaPipe landmarks, temporal graph models and interpretable engagement measurement. This is relevant learned temporal modeling, whereas our local branch uses pose rules. The reviewed abstract does not establish that it requires uninterrupted visibility. A small-grid missing-data evaluation remains a proposed test, not a proven literature absence.'),
(17, 'Private Eyes They See Your Every Move', 'https://pubmed.ncbi.nlm.nih.gov/39114270/', 'PubMed abstract; publisher record', 'Use for ethics not novelty', 'Reports associations between perceived surveillance, work stressors and well-being. It does not establish causal harm from this app. It motivates consent, limited interpretation and restricted use. The absence of an engineering design in a social-science paper is not a technical research gap.'),
(18, 'Nonverbal Overload', 'https://vhil.stanford.edu/sites/g/files/sbiybj29011/files/media/file/bailenson-apa-nonverbal-overload.pdf', 'Full text theoretical framing', 'Retain with qualification', 'Explicitly develops theoretical arguments requiring direct testing in the Zoom context. It motivates caution about reading gaze as engagement. It does not prove that all in-person behavioral measures are invalid online or that camera-facing time measures mental attention.'),
(19, 'QMSum', 'https://arxiv.org/pdf/2104.05938', 'Full text task and dataset', 'Retain a scoped evaluation difference', 'A query-based meeting summarization benchmark, not an end-to-end validation of our capture, attribution and reporting chain. Evaluate our upstream errors separately. Avoid calling all its transcripts perfectly labeled or claiming that error propagation has never been studied elsewhere.'),
(20, 'Summaries Highlights and Action Items', 'https://arxiv.org/abs/2307.15793', 'Abstract and revision metadata', 'Retain as close prior system', 'Studies LLM meeting recap designs and user interaction with generated recaps. This directly limits novelty claims about summary, highlights and editable action-item interfaces. Our proposed distinction is linking these outputs to visual evidence and uncertainty. Do not infer absence of attendance metadata merely from a text-oriented recap. Latest reviewed arXiv version is March 2025.'),
(21, 'The AMI Meeting Corpus', 'https://groups.inf.ed.ac.uk/ami/corpus/', 'Official corpus documentation', 'Correct a false premise', 'AMI includes individual and room-view cameras, close-talking and far-field microphones, and synchronized signals. It is not a single-wide-camera corpus. Its room recordings can benchmark audio components; they do not replicate a Meet transport or changing interface. The supplied original chapter DOI is 10.1007/11677482_3; use the corpus site for this correction.'),
(22, 'Automatic nonverbal analysis of social interaction in small groups', 'https://www.idiap.ch/~gatica/publications/Gatica-ivc09.pdf', 'Full text review sections on sensors and dominance', 'Correct an overgeneralization', 'Reviews varied sensor arrangements, including single-camera and single-distant-microphone studies, and discusses associating speaker clusters with people. It does not uniformly assume a camera and microphone per person. Multimodal group analysis and identity association are established topics; our contribution must be scoped to this implementation and evaluation.'),
]

audit = ['# Literature and research gap audit', '', 'Reviewed 18 October 2026. IDs match the 22 items supplied. This is a targeted source audit, not a systematic review. Full text was inspected where stated; abstract-level checks cannot establish absence of a capability. No claim of exhaustive novelty is supported.', '',
'## Recommended framing', '',
'**Evidence-aware multimodal meeting intelligence using browser media capture and structured language-model reporting.** The primary input is a Google Meet bot capturing transport audio tracks and camera evidence. Desktop mixed-audio recording is a fallback. The project contributes an integrated prototype and evaluation, not a new foundation model, validated psychological attention estimator or universal speaker-identification algorithm.', '',
'## Defensible questions to investigate', '',
'1. How reliably does the bot pipeline retain attributable speech and usable participant frames under ordinary meeting conditions?',
'2. How do coverage and abstention rules affect the reliability of per-person visual-orientation reports?',
'3. How much correction remains after evidence-linked structured extraction of decisions and tasks?',
'4. What local CPU, memory and wall-clock cost does the complete local-plus-cloud workflow incur?', '',
'These are scoped engineering and evaluation questions. The supplied papers do not establish that nobody has built a similar system.', '',
'## Source-by-source verification', '']
for n,t,u,depth,status,note in papers:
    audit.extend([f'### {n}. {t}', '', f'**Verdict:** {status}. **Check depth:** {depth}.', '', note, '', f'Source: [{t}]({u}).', ''])
audit.extend(['## Claims to remove from the supplied problem statement', '',
'- “Meeting assistants capture nothing beyond words” and “nobody addresses composite recordings”: unsupported universal claims.',
'- “From recording alone”: incorrect for the main bot path, which uses browser/participant metadata.',
'- “Detects screen-sharing periods and suspends all attention scoring”: a geometric presentation detector exists in the saved-video main.py path, but universal suppression is not established for the primary bot/Jev route. Keep the mode distinction explicit.',
'- “One independent voice channel per participant”: a transport track can be reused; attribution requires time-local evidence.',
'- “No GPU” or “offline”: local capture/CV can run on the laptop, but hosted model inference uses external infrastructure.',
'- “Attention accuracy”: the current observable target is camera/head orientation; cognitive engagement is not established.',
'- “Automatically confirmed facts”: report claims remain evidence-linked drafts, with review provenance.', '',
'## Before submission', '',
'Obtain paper 8 if it will be discussed in detail. Finalize bibliographic author lists and venue/page/DOI metadata using the exact cited version. Keep the development chronology honest: the implementation preceded this retrospective literature survey. Human-annotated reference transcripts and image labels are still needed for defensible accuracy claims. Add the final live run only after its artifacts and measurements exist.'])
(ROOT/'Literature_and_Gap_Audit.md').write_text('\n'.join(audit),encoding='utf-8')
(ROOT/'source_ledger.json').write_text(json.dumps([dict(id=n,title=t,url=u,check_depth=d,verdict=v,assessment=a) for n,t,u,d,v,a in papers],indent=2),encoding='utf-8')

# Preserve supplied section geometry and styles; replace all unrelated contents.
d = Document(TEMPLATE)
sections = [deepcopy(s._sectPr) for s in d.sections]
template_hash = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
body = d._element.body
for child in list(body): body.remove(child)
body.append(deepcopy(sections[-1]))
for name,size in [('Normal',10),('Title',24),('Heading 1',10),('Heading 2',10)]:
    st=d.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
    st.paragraph_format.space_after=Pt(4)
    if name.startswith('Heading'):
        st.paragraph_format.keep_with_next=True;st.paragraph_format.space_before=Pt(8)
normal=d.styles['Normal'].paragraph_format
normal.line_spacing=1.0
normal.first_line_indent=Pt(0)
for prop in ['author','last_modified_by','subject','keywords','comments','category']:
    setattr(d.core_properties,prop,'')
d.core_properties.title='Evidence Aware Multimodal Meeting Intelligence'

outline=[]
def p(text,style=None,bold=False,size=None):
    x=d.add_paragraph(style=style);r=x.add_run(text);r.bold=bold
    if size:r.font.size=Pt(size)
    r.font.name='Times New Roman'
    outline.append(('# ' if style=='Title' else '## ' if style=='Heading 1' else '### ' if style=='Heading 2' else '')+text)
    return x
def h(text): return p(text,'Heading 1')
def sub(text): return p(text,'Heading 2')

p('Evidence Aware Multimodal Meeting Intelligence','Title').alignment=WD_ALIGN_PARAGRAPH.CENTER
p('Author 1     Author 2     Author 3     Author 4',size=11).alignment=WD_ALIGN_PARAGRAPH.CENTER
p('Paper outline   •   18 October 2026   •   Live evaluation pending',size=9).alignment=WD_ALIGN_PARAGRAPH.CENTER
# End the title section, using the original single-column section properties.
sec=d.add_paragraph();sec._p.get_or_add_pPr().append(deepcopy(sections[0]))
p('Abstract—Draft the final abstract around the implemented Google Meet bot, timestamped audio and camera evidence, structured meeting reports, and explicit limits on attribution and visual interpretation. State that this is a prototype using pretrained models. Insert measured live-run results only after evaluation. End with the main limitation: visual orientation is an observable proxy, not a measurement of cognitive attention.',bold=True,size=9)
p('Index Terms—Meeting intelligence, computer vision, speech recognition, speaker attribution, large language models, evidence provenance.',bold=True,size=9)

h('I. INTRODUCTION')
p('Problem and motivation. Meeting review requires both conversational content and context about the available visual evidence. Transcription, participant attribution, visual observations and report generation can fail independently. Explain why a fluent report must expose uncertain identities, missing observations and unsupported conclusions.')
p('System scope. Present the bot as the primary acquisition route and desktop recording as a fallback. Limit the study to short Google Meet sessions with small groups. The workflow is local orchestration with hosted model inference; it is not an offline system.')
p('Contributions to substantiate. (1) An integrated acquisition-to-report prototype with timestamped evidence. (2) Conservative identity and visual-coverage policies. (3) Traceable structured findings and a review/export step. (4) A reproducible small-scale evaluation reporting failures, timing and local resource use. Do not claim a novel ASR, face-recognition or attention algorithm.')
p('Research questions. RQ1 concerns acquisition and attribution reliability; RQ2 concerns orientation classification and abstention; RQ3 concerns evidence-supported report quality; RQ4 concerns processing time and laptop resource cost. Treat these as evaluation questions, not claims of universal novelty.')

h('II. LITERATURE REVIEW')
sub('A. Meeting identity and audiovisual evidence')
p('Discuss meeting-grid re-identification [1], audiovisual active-speaker detection [2], and TalkNet [3]. Distinguish identity recognition, anonymous diarization and active-speaker detection. Face tracks can be extracted from shared video; individually supplied participant streams are not universally required. Our current system uses metadata and temporal matching, rather than a trained lip-synchronization model.')
sub('B. Speech and meeting summarization')
p('Use pyannote.audio [4] and Whisper [5] for diarization and transcription background. QMSum [6] and the meeting-recap study [7] establish existing summarization and editable recap work. Our study examines errors across the whole acquisition-to-report chain. It does not establish that earlier systems cannot use meeting metadata.')
sub('C. Visual interpretation and uncertainty')
p('Use facial geometry [8] as background, PriorNet [9] for missing-face and uncertainty-aware learning, and DAiSEE [10] for the distinction between engagement labels and observable head orientation. These sources prevent a claim that uncertainty or missing visibility is new. Discuss Zoom nonverbal behavior [11] when explaining why looking away may be legitimate.')
sub('D. Identified research need and proposed response')
p('Frame the need as a scoped integration and evaluation problem: the app must link speech, visual samples and report claims while preserving what each evidence source can support. Test capture reliability, source attribution, selective visual reporting and correction effort in the implemented environment. Do not state that all meeting tools are text-only or that no related multimodal work exists.')
p('Literature selection note. The supplied references were reviewed retrospectively after development. Describe this as a targeted related-work review, not a systematic survey or the original basis of every design choice. The accompanying audit checks all 22 supplied entries and identifies unsupported criticisms.')

h('III. METHODOLOGY')
sub('A. Acquisition and common meeting timeline')
p('Describe the Flask interface, 3/5/10-minute choices, automated join request, admission, timed capture and saved artifacts. The dedicated browser bot captures incoming WebRTC audio tracks and camera evidence. A track is a transport source, not a permanent person. Log track intervals and participant metadata on a common timeline. The desktop fallback records the local microphone and mixed remote audio; it does not create one channel per remote person.')
p('Figure 1 to add: architecture with two acquisition paths, local processing, hosted API boundaries, identity evidence, visual sampling, structured report generation and review/export. Mark microphone, audio, images and transcript data flows separately.')
sub('B. Transcription and participant association')
p('Document the provider and version actually selected for each experiment. Current options include Deepgram, AssemblyAI and Whisper paths. Explain normalization, silence handling and timestamp alignment. Bot association uses participant/source metadata and temporal caption/activity evidence. Conflicts or insufficient evidence must remain unknown; diarization labels alone are not names. Keep automatic mappings separate from user-confirmed labels.')
p('Table I to add: run ID, input mode, provider/model, language setting, track count, audio duration, automatic mapping coverage and manual interventions. State how overlapping speech and reused tracks were handled. Do not present transport-track count as participant count.')
sub('C. Computer vision and per-person evidence')
p('Describe frame acquisition, participant-tile association, invalid/black-frame rejection, face detection and quality gating. A sampled tile or face crop has a timestamp and an identity-evidence source. Ambiguous or unavailable images cannot support an individual score. Explain that generic biometric face recognition is not the basis of the current named-tile association.')
p('Local branch. MediaPipe Face Landmarker supplies geometry for head-pose estimation; configured yaw/pitch rules and smoothing produce orientation observations. Document the exact thresholds from the frozen configuration. Pose rules are engineered heuristics, not a trained engagement classifier.')
p('Hosted branch. Jev via OpenRouter classifies prepared person crops as camera-facing, turned-away, uncertain or unavailable. Record the exact model ID, prompt, crop processing, confidence threshold, sampling interval, request cap and timeout. The local and hosted branches are reported separately; do not call them a validated ensemble.')
p('Aggregation. Define accepted-sample coverage and the denominator of every percentage. Current reporting requires a minimum accepted count and coverage. A sparse observation must not become a whole-meeting attention score. Include timestamped image examples as evidence of visible orientation, not proof of inattention. Do not claim automatic suppression during screen sharing unless separately implemented and tested.')
p('Separate saved-video path. The repository also contains a geometric screen-sharing detector, invoked by main.py, with presentation windows passed to report aggregation. Its development notes describe tuning on one recording. This is not evidence of universal presentation detection or suppression in the primary bot/Jev route; describe or evaluate it separately if retained in the paper.')
sub('D. Language-model extraction and report provenance')
p('Describe transcript-based structured extraction of summaries, decisions, tasks, owners and deadlines. Include schema validation, cited source-line checks, commitment auditing and withholding unsupported findings. Missing owners and dates remain unknown. Explain chunking and reconciliation for longer transcripts. These checks reduce risks but cannot make an incorrect transcript true or guarantee entailment.')
p('Identify the actual Groq/Gemini/OpenRouter route used per run. This implementation uses pretrained inference and prompt/validation logic; it does not fine-tune a model or use a conventional vector-database RAG pipeline. Record report revision and review state so automatic drafts and human-confirmed edits remain distinguishable.')
sub('E. Interface and experimental protocol')
p('Describe link entry, admission/status feedback, report generation, evidence gallery, transcript review, name confirmation, editable tasks/decisions and export. Test the full user path without manual artifact repair. State consent and cloud data flow, and use anonymous participant codes in publication figures.')
p('Freeze the code/configuration before evaluation. Keep development frames separate from a distinct-session test set when possible. Obtain human reference transcripts and independent visual labels; predeclare the orientation rubric and uncertain category. Record corrections and failures instead of silently fixing benchmark outputs.')

h('IV. RESULTS AND DISCUSSION')
sub('A. Existing evidence and its limits')
p('Existing saved-frame checks are diagnostic, not independent population validation. The later 24-frame set uses different frames from the same call and participants. Its stored metrics show 23/24 raw label agreement; among 17 accepted predictions, 16 agree. The reference labels were AI-assisted, not independently established human ground truth. These numbers must not be advertised as general attention accuracy.')
p('Keep historical capture failures visible. Earlier bot output included predominantly black video samples, so replay tests alone cannot establish that the repaired live camera path works. Engineering/API tests establish selected software behavior, not ASR accuracy, participant identity correctness or psychological validity.')
sub('B. Final live run results pending')
p('Table II to populate after the meeting: planned/actual duration, participants, audio sources, usable audio time, attempted/valid/face-containing/named frames, automatic attribution coverage and incorrect mappings. Record no-face and camera-off periods separately from visible turned-away samples. Report a single successful run as a case study, not reliability at scale.')
p('Table III to populate: human-reference word error rate; diarization error rate only if time-aligned speaker ground truth exists; automatic identity precision and coverage; per-class visual confusion counts and abstention rate; supported decision/task counts, owner/deadline correctness and edits required. Show denominators and uncertain cases. If annotation is absent, label the metric not measured.')
p('Table IV to populate: capture duration, post-record processing wall time, stage timing where instrumented, local process-tree CPU mean/peak, normalized CPU mean/peak, and memory. Record machine, OS, browser, code version, API models and network conditions. Separate API wait time from local computation where measurable.')
p('Resource definitions. The prepared monitor samples once per second. Process-tree CPU uses 100% for one logical core; also report the machine-normalized value. Summed process RSS may double-count shared pages. Whole-system CPU includes other applications. Poll-observed processing duration has approximately one-second boundary resolution. Do not infer cloud inference CPU from local measurements.')
sub('C. Discussion and threats to validity')
p('Discuss compressed/code-switched audio, overlapping voices, recycled transport tracks, changing tiles, black frames, blur, camera-off intervals and screen-sharing layout changes. Human review remains a fallback. One short meeting and same-call image samples cannot establish generalization, long-session stability or performance across devices and demographics.')
p('Distinguish observable orientation from cognition. Camera-facing people may be disengaged; turned-away people may be reading notes. Avoid ranking people for employment or academic performance. Explain consent, hosted inference and publication anonymization. Include failure examples and uncertainty alongside successful outputs.')

h('V. CONCLUSION AND FUTURE SCOPE')
p('Conclude only what the final evidence supports: feasibility and measured behavior of a small integrated prototype. Summarize acquisition, evidence-aware visual reporting and structured report generation without claiming perfect identity, attention or factuality. Insert the main measured finding after the live run; retain unresolved failures.')
sub('Future scope')
p('Propose independent multi-session evaluation, human reference annotation, calibrated confidence, stronger audiovisual association, robustness across layout changes, privacy controls and longer-duration testing. Clearly separate these future tasks from implemented features.')

h('REFERENCES')
refs=[papers[i-1] for i in [1,5,6,11,12,19,20,4,13,14,18,21]]
for i,(_,title,url,_,_,_) in enumerate(refs,1):
    p(f'[{i}] {title}. {url}',size=8).alignment=WD_ALIGN_PARAGRAPH.LEFT
p('Reference list is an outline source map. Finalize complete bibliographic metadata for the exact cited versions before submission. The separate literature audit includes all 22 supplied items.',size=8)

d.save(OUTPUT)
# Drop unused image relationships inherited from the old paper. They are unrelated content.
import zipfile
from lxml import etree
with zipfile.ZipFile(OUTPUT) as z: contents={n:z.read(n) for n in z.namelist()}
rel='http://schemas.openxmlformats.org/package/2006/relationships'
for name in list(contents):
    if name.startswith('word/media/') or name.startswith('docProps/thumbnail'):
        del contents[name]
    elif name.endswith('.rels'):
        tree=etree.fromstring(contents[name])
        for node in list(tree):
            typ=node.get('Type','')
            if typ.endswith('/image') or typ.endswith('/thumbnail'):
                tree.remove(node)
        contents[name]=etree.tostring(tree,xml_declaration=True,encoding='UTF-8',standalone=True)
with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as z:
    for name,data in contents.items():z.writestr(name,data)
(ROOT/'Meeting_Intelligence_Paper_Outline.md').write_text('\n\n'.join(outline),encoding='utf-8')
(ROOT/'artifact.md').write_text(f'''# Artifact contract

Task: template-based research paper outline, not a completed manuscript.
Reference SHA256: {template_hash}
Reference: user-supplied EdgeLearn DOCX, opened read-only and never edited.
Preserve: Letter portrait; original single-column title section and continuous two-column body geometry; Times New Roman; 24 pt title; 10 pt body/headings; abstract/index terms; five main sections; numbered references.
Replace: all project-specific prose, images, tables, bibliography, author names, affiliations and metadata. Authors are only Author 1, Author 2, Author 3, Author 4. No inherited results or content claims.
Adapt: compact centered author line instead of the source's 2x3 author grid, because only four anonymous author labels were requested. Outline subsections reflect this application. Bibliography is a source map pending final citation formatting.
Content slots: abstract plan; introduction; related-work synthesis; five methodology areas; existing evidence; pending live results; threats; conclusion/future work; references.
Implementation: load reference copy with python-docx, retain original sectPr elements and style definitions, rebuild body, remove inherited image relationships, clear author metadata.
Rendering: standard renderer unavailable because LibreOffice is not installed; installed Word automation used for PDF QA if permitted. See qa_status.json for final status.
''',encoding='utf-8')
assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()==template_hash
check=Document(OUTPUT)
assert len(check.sections)==2
assert all(f'Author {i}' in '\n'.join(p.text for p in check.paragraphs) for i in range(1,5))
print(json.dumps({'output':str(OUTPUT),'paragraphs':len(check.paragraphs),'sections':len(check.sections),'template_sha256':template_hash,'source_count':len(papers)}))
