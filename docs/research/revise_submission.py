from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.section import WD_SECTION_START
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
src=ROOT/'Meeting_Intelligence_Paper_Simplified.docx'
d=Document(src); before=[t._tbl.xml for t in d.tables]
replacements={
2:'Manuscript draft | 21 October 2026',
22:'Figure 1 outlines the workflow, and Appendix A expands the implementation. The owner enters a Google Meet link and selects 3, 5 or 10 minutes. The application opens a dedicated browser; the operator clicks Ask to join and the host admits it. Timed capture begins after admission detection. A Flask backend coordinates a supervised analysis worker, report review and export.',
23:'The browser hook observes meeting transport metadata and decoded playback outputs. The current audio path uses an AudioWorklet to accumulate quarter-second PCM batches, with audio-clock timestamps and bounded buffering before transfer to Python WAV storage. Participant-owned camera elements are sampled every two seconds. A capture manifest retains audio, frame paths, participant identifiers and sample-coverage measurements. Desktop recording remains a separate mixed-audio alternative.',
55:'C. Live integration observations',
56:'A three-minute live integration test used a phone for the participant and a laptop for the bot. It completed capture, analysis and export with 100% received audio sample coverage, 81 usable camera frames and 77 face observations. An offline replay of the saved provider outputs applied a sole-remote-participant rule to infer the account name for all 18 transcript turns. This rule requires one remote device throughout the saved roster history and one audible playback track, and rejects ambiguous sessions. It is topology-based inference, not voice recognition. Sample coverage measures acquisition continuity rather than transcription accuracy. An earlier same-laptop run achieved 33.8% coverage; device setup and workload were not independently controlled. Tables II and III retain their separate saved-data evaluation conditions.',
59:'The evaluation concerns a small saved-data collection with AI-assisted visual references and cached inference. Visual orientation describes an observable cue. Independent labels and additional live acquisition tests are needed before extending accuracy claims beyond these conditions.',
62:'Further evaluation will isolate acquisition performance across devices, compare speech against independently annotated references, and extend testing across meeting durations. The current contribution is the implemented integration of timed speech, participant-linked visual evidence and reviewable structured reports.'
}
for i,text in replacements.items():
 p=d.paragraphs[i];p.text=text
 for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(10 if i!=2 else 9)
p=d.paragraphs[4];p.text=p.text.replace('Final live-demo results remain pending.','Live acquisition is evaluated separately from the saved-data experiments.')

im=Image.new('RGB',(1800,1920),'white');draw=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',29)
bold=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',32)
def box(x,y,w,h,title,lines):
 draw.rounded_rectangle((x,y,x+w,y+h),radius=12,fill='#F3F6F8',outline='#253746',width=3)
 draw.text((x+20,y+15),title,font=bold,fill='#142A38')
 for n,line in enumerate(lines):draw.text((x+20,y+64+n*38),line,font=font,fill='#16252E')
def arrow(x1,y1,x2,y2):
 draw.line((x1,y1,x2,y2),fill='#304A5A',width=4)
 draw.polygon([(x2,y2),(x2-9,y2-16),(x2+9,y2-16)],fill='#304A5A')
box(300,20,1200,145,'1  Owner interface and session control  [local]', ['Meet URL + duration → Flask → capture worker','Operator joins manually; host admits; timer starts'])
arrow(900,165,900,205)
box(100,205,1600,165,'2  Dedicated browser and injected capture hook  [local]', ['Google Meet receiver and decoded playback outputs; participant roster','Track slots are transport channels; they are not permanent person IDs'])
for x in (450,1350):arrow(x,370,x,420)
box(50,420,800,250,'3A  Audio acquisition  [local]', ['Decoder outputs → AudioWorklet PCM','0.25 s batches; audio-clock timestamps','Bounded queue → Python WAV files','Sample coverage and overflow diagnostics'])
box(950,420,800,250,'3B  Camera acquisition  [local]', ['Participant-owned video elements','One tile sample every 2 seconds','JPEG + participant ID + timestamp','Unreadable and black-frame checks'])
for x in (450,1350):arrow(x,670,x,720)
box(50,720,800,220,'4A  Speech and identity', ['Crop audio to recording interval [local]','ASR adapter → timed words [hosted]','Metadata / activity / captions [local]','Sole-peer inference; otherwise unresolved'])
box(950,720,800,220,'4B  Visual observations', ['Single-face crop and pose [local]','MediaPipe yaw / pitch [local]','Jev through OpenRouter [hosted]','Confidence and temporal coverage rules'])
for x in (450,1350):arrow(x,940,x,990)
box(50,990,800,230,'5A  Structured meeting findings', ['Transcript chunks → LLM [hosted]','Summary, decisions, tasks and deadlines','Schema + source matching [local]','Commitment verification [hosted]'])
box(950,990,800,230,'5B  Per-person visual evidence', ['Camera-facing / turned-away observations','Unknown when evidence is insufficient','Timestamped review images','Visible orientation, not mental attention'])
draw.line((450,1220,450,1270,900,1270),fill='#304A5A',width=4)
draw.line((1350,1220,1350,1270,900,1270),fill='#304A5A',width=4)
arrow(900,1270,900,1310)
box(200,1310,1400,180,'6  Evidence-aware report assembly  [local]', ['Join speech and visual evidence by supported participant ID and time','Unknown identities remain explicit; visual cues do not establish decisions','Capture manifest, source citations and validation results accompany outputs'])
arrow(900,1490,900,1540)
box(300,1540,1200,170,'7  Review and export  [local]', ['Confirm names; edit generated decisions and tasks','HTML report + JSON + Markdown + transcript + evidence images'])
draw.text((100,1770),'Persistence: WAV / JPEG / JSON files; provider-response caches.',font=font,fill='black')
draw.text((100,1820),'Alternative input: desktop mixed audio → diarization → name review.',font=font,fill='black')
image=ROOT/'meeting_architecture_detailed.png';im.save(image)
section=d.add_section(WD_SECTION_START.NEW_PAGE)
section._sectPr.find(qn('w:cols')).set(qn('w:num'),'1')
p=d.add_paragraph('APPENDIX A  DETAILED SYSTEM ARCHITECTURE');p.alignment=1
p=d.add_paragraph();p.alignment=1;p.add_run().add_picture(str(image),width=Inches(6.85))
p=d.add_paragraph('Fig. 2. Implementation architecture as of 21 October 2026. Local and hosted stages are distinguished. Speech and vision share identifiers and timestamps; the visual branch does not infer transcript content.');p.alignment=1
for r in p.runs:r.font.size=Pt(9)
dest=ROOT/'Meeting_Intelligence_Team_Draft_2026-10-21.docx';d.save(dest)
assert [t._tbl.xml for t in Document(dest).tables]==before
(ROOT/'team_draft_checks.json').write_text(json.dumps({'tables_unchanged':True,'table_count':len(before),'source_preserved':True,'live_acceptance_passed':False,'detailed_diagram':'meeting_architecture_detailed.png'},indent=2))
print(dest)
