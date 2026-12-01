# Meeting Intelligence: study and viva guide

Verified against the working code on 18 October 2026. Read this alongside
INDEPENDENT_USE_AUDIT.md for the limits of the validation evidence.

## 1. Explain the project in one sentence

We built a Google Meet analysis application that captures timestamped audio and
camera evidence, produces attributed transcripts and structured meeting findings,
and reports per-person visible head orientation where sufficient evidence exists.

It supports two course themes: applying LLMs to unstructured conversations, and
applying computer vision to sampled images. It is an integration and evaluation
project using pretrained models, not a newly trained speech or vision foundation model.

## 2. Vocabulary from the beginning

- Frontend: the page and controls the user sees. HTML supplies structure, CSS
  appearance, and JavaScript interaction and status polling.
- Backend: Python code that accepts requests, manages jobs and serves files.
  Flask connects HTTP URLs to Python functions.
- localhost / 127.0.0.1: this computer. 5055 is the port where our server listens.
  Opening the URL does not start the Python server; start_app.bat starts it.
- API: an interface between programs. Our browser calls local API routes; the
  backend calls external transcription and model APIs with credentials.
- JSON: structured text containing objects, lists, strings, numbers and null.
  It transports settings/results and stores metadata.
- ASR: automatic speech recognition, converting audio into words.
- Diarization: grouping speech by speaker, normally producing anonymous labels.
- Attribution: linking a speech segment to a known participant using evidence.
- Inference: applying a pretrained model. Training changes learned weights;
  changing our prompt, thresholds or image crop does not train the model.
- Timestamp: a position in time. All modalities need a common meeting timeline.
- Confidence: a model's reported strength for its prediction, not a guarantee
  that predictions at 0.8 confidence are empirically correct 80% of the time.
- Coverage: how much of the recording has usable evidence. Accuracy and coverage
  are different: a few correct observations do not describe a whole meeting.
- Cache: saved computation/provider responses reused for equivalent inputs.

## 3. The complete primary workflow

1. User pastes a Meet link, chooses 3/5/10 minutes, clicks Join & record.
2. Local preflight checks configuration, Chrome/runtime, vision model and storage.
   Key presence does not establish valid credit, working sign-in or provider health.
3. Flask validates the request. BotManager prevents conflicting jobs and begins
   joining without blocking the HTTP server.
4. Playwright launches a dedicated persistent Chrome profile. It prepares the
   capture hook before navigation, disables bot mic/camera where possible, clicks
   Ask to join or Join now, and waits for actual admission.
5. The bot posts a recording notice. The recording interval starts after admission
   and setup; waiting-room audio is not treated as meeting recording time.
6. Browser media hooks collect incoming audio and video evidence. Python writes
   WAVs, frame images, the manifest and timestamped events to the capture folder.
7. The dashboard polls state. Recording ends at the duration limit or Stop.
8. A supervised analysis process reads saved media: transcription, identity
   association, local CV, Jev classification, extraction and aggregation.
9. Reports are saved and displayed. User can review unknown names and findings.
   Rebuilds preserve earlier report files. Recordings and caches remain for retries.

Core files: app/server.py, app/bot_manager.py, app/bot_worker.py,
bot/meet_join.py, bot/track_capture.py, bot/capture_hook.js,
bot/capture_store.py, bot/analyze_capture.py.

The Flask request is not kept open for the whole meeting. A manager handles state;
the UI makes repeated short status requests. Heavy analysis runs in another process
so model work need not run in the web request handler. This is not proof that CPU
use is zero or that the laptop cannot slow down; live resource behavior needs testing.

## 4. What the browser bot really captures

Meet uses WebRTC for real-time media. A media track is a flow of audio or video;
the browser receives such flows through peer-connection and media-processing
interfaces. Our hook observes browser media paths and passes samples to Python.
We use both incoming-track and browser audio-processing paths developed during
debugging; do not describe the project as a simple screen recorder in bot mode.

The critical complication: a transport/output slot is not a permanent person.
Google Meet can change or reuse media sources. TRACK_00 is an internal recording
label, not a biometric identity. Names require participant IDs and time-scoped
source evidence. Never assign names just by join order or track number.

The bot renders its own Meet view. It does not simply watch the owner's normal
browser screen. Its chat/layout or collapsed tiles can affect which camera pixels
Meet supplies. Black frames are valid image files with unusable visual information.
Our recovery closes notice chat, attempts tiled layout and tries screenshots of
visible participant-owned video elements. This cannot recover video never delivered.

The owner can join on the same laptop in a separate normal profile/account, using
headphones. Avoid duplicated playback. Same-device behavior remains a live test.

## 5. Audio and time alignment

A waveform is a sequence of amplitude samples. Sample rate is samples per second;
channels are simultaneous waveform streams. WAV stores audio samples and a header.
Stereo left/right channels are not equivalent to two separate people.

Our desktop recordings used a mono microphone file for the owner and a stereo
loopback file for the remote meeting output. Jordan and Taylor were mixed within that
remote output. Screenshots were saved periodically. Those recordings did not have
three isolated person channels.

Bot mode aims to retain separate received transport tracks, reducing reliance on
acoustic diarization. Desktop mode must diarize mixed remote audio. It is an explicit
fallback workflow, not an automatic rescue after a bot failed to record.

ASR produces words/segments with start and end times. If a track begins 2 seconds
after the meeting epoch, its word at local time 5 seconds belongs at meeting time
7 seconds. Our crop/offset logic brings transcript and image observations onto the
same timeline. Otherwise a correct word can be linked to the wrong person/frame.

We distinguish audio length from received-sample coverage. Silence inserted for a
missing interval preserves the timeline but does not restore lost speech.

Current configured models: Deepgram nova-3 for default bot transcription;
AssemblyAI universal-3-5-pro for desktop diarization; selectable Groq/local Whisper
alternatives. These are source configuration values, not a claim of universal model
superiority. Clear input, language choice, overlap and compression affect accuracy.

## 6. Diarization and names

ASR asks: what was said? Diarization asks: which anonymous speaker said each part?
Name mapping asks: which real participant corresponds to that speech?

For example, 'Speaker A: ship Friday' can be correct transcription and diarization
while still lacking a name. Two clusters can be one person split incorrectly; one
cluster can merge two people. Counting clusters is not a reliable attendance count.

Bot identity sources include captured participant/source metadata, named activity
over time and caption text/time matching. These sources have different strength.
Captions can be delayed; active-speaker signals can overlap. Conflicting or weak
evidence should cause abstention (unknown), not confident guessing.

One source-overlap rule requires at least 70% of a word interval to overlap one
named source, with no competing source above 30%. Other attribution paths have
their own checks; do not present this as the entire identity algorithm.

Voice-to-face association is an identity-and-time join: speech linked to participant
ID P is associated with camera observations linked to P during that time. This is
not biometric face recognition and not a trained lip-sync active-speaker detector.
Old desktop tests use reviewed tile regions; that assistance must be disclosed.

Relevant files: bot/meet_metadata.py, bot/speaker_timeline.py,
bot/caption_identity.py, bot/analyze_capture.py, vision/identity_mapping.py.

## 7. Computer vision, from pixels to head pose

An image is a grid of pixels. A color pixel has channel intensities. OpenCV reads
images as BGR in this path; conversion to RGB supplies the expected MediaPipe input.
A bounding box/region of interest chooses the participant's tile. Normalized x/y
coordinates are fractions of image dimensions; multiply by width/height for pixels.

Three different tasks must not be confused:
- Face detection: is there a face, and where?
- Landmark estimation: where are facial points?
- Identity recognition: who is this person? We do not infer identity from facial
  appearance in the supported bot pipeline.

Our local MediaPipe FaceLandmarker returns facial landmarks and transformation
matrices. We extract a rotation matrix, convert it into Euler angles, and use:
- yaw: horizontal left/right head turn;
- pitch: vertical up/down tilt;
- roll: sideways head tilt, not used in the primary threshold rule.

Current local rule: abs(yaw) < 25 degrees AND abs(pitch) < 20 degrees is initially
classified as camera-facing. Observations are temporally smoothed; long gaps split
runs rather than pretending the face was continuously seen. Thresholds are project
heuristics, not scientifically established boundaries of human attention.

Bad inputs are filtered: unreadable image, near-black pixels, no single face,
untrusted/unknown participant identity, or frames outside the recording interval.
An absent face must not become a negative attention label.

Relevant files: vision/engagement.py, vision/vision_runtime.py,
bot/analyze_capture.py::visual_observations.

## 8. Jev image classification

Jev adds a separate visual classifier through OpenRouter. We do not claim to know
its proprietary internal architecture or to have trained it. Our implementation
uses the decision endpoint with named categories, not a free-text 'attention score'.

Input preparation: locate one face, crop with margin, optionally enlarge the small
crop with preserved aspect ratio, pad to the required square image shape and encode
as PNG. This does not rotate the head or synthesize lost detail. Better framing made
the face more usable to the classifier; upscaling cannot recover original detail.

Categories: camera_facing, turned_away, uncertain, unavailable. The rubric explicitly
counts clear downward tilt as turned away, but not eye closure/gaze alone. It forbids
inferring attention, understanding, emotions or identity.

We sample eligible observations at least two seconds apart per person. Calls are
bounded by 120 requests, a 120-second budget plus a bounded in-flight request, and
three failures. Thus 'every two seconds' is a selection interval, not a guarantee
that every scheduled frame in a long meeting is analyzed.

Only facing/away labels with confidence >=0.8 enter aggregation. A percentage is
shown only with at least five accepted observations AND 20% sampled-time coverage.
Local pose and Jev outputs remain separate; they are not a calibrated ensemble.

camera-facing percentage = facing accepted samples / all accepted samples * 100.
Approximate coverage = sum of accepted two-second bins / meeting duration * 100,
clipped at meeting end. It describes sampled support, not continuous observation.

Example: 18 facing + 6 away accepted samples in a 180-second meeting gives 75%
camera-facing and about 48/180 = 26.7% sampled coverage. It does NOT mean '75%
mentally attentive for the whole meeting.' One facing frame cannot justify 100%
meeting engagement. Our minimum-evidence gate would suppress that aggregate.

Review images include confident looking-away candidates with timestamps, spacing
and a per-person limit. They are evidence of a visible pose, not proof of inattention.
Files: vision/jev_probe.py, vision/jev_analysis.py, vision/review_frames.py.

## 9. LLM pipeline

An LLM learns statistical patterns of language during pretraining. At inference,
it uses tokens and context to predict output. Tokens are pieces of text, not always
whole words. Context limits constrain how much input/output a request can hold.
For transformer-based language models, self-attention lets token representations
use information from other tokens; this mathematical 'attention' is unrelated to
our measurement of people's visible head orientation.

Our input is an attributed, timestamped transcript. The prompt requests summary,
decisions, action items with owner/due fields, pending topics and supporting quotes.
Pydantic models describe the expected output structure. Schema validation catches
wrong structure/types; it cannot establish that a valid sentence is true.

Configured text provider path: Groq serving openai/gpt-oss-120b, with Gemini
gemini-3-flash-preview fallback. Groq is the serving service; GPT-OSS is the model.
OpenRouter currently provides Jev image decisions, not the default summary path.

An extraction call can produce all categories together. Decisions/tasks then face
a separate skeptical commitment audit, so the whole pipeline is NOT necessarily
one model call. Long transcripts are chunked into bounded 18,000-character pieces,
then reconciled within limits. Characters and tokens are different units.

Citation validation checks complete supporting transcript lines, including time
and speaker label. The commitment audit rejects unaccepted suggestions, questions
and unsupported assignments. Failed or over-limit verification withholds claims.
Unknown owner/deadline stays null. Transcript content is treated as data, not as
instructions to change the extraction policy (prompt-injection boundary).

Example: 'Maybe Jordan could test it Friday' is a proposal. 'I will test it Friday'
spoken by correctly attributed Jordan is a commitment. A cited proposal is still
not a decision. The second model pass reduces risk but is not an independent oracle;
both passes can share errors, and both depend on ASR being correct.

This is prompt engineering, structured extraction and evidence checking. We do not
fine-tune LLM weights. We do not use a vector database or implement a conventional
RAG retrieval system merely by attaching quotes from the input transcript.

Files: llm/client.py, llm/combined.py, llm/claim_evidence.py, llm/schema.py.

## 10. Aggregation, reporting and reliability

The aggregator builds a typed MeetingReport from transcript, participant statistics,
CV observations and findings. Keeping this merge separate from network calls makes
it independently testable. The renderer emits HTML, Markdown, JSON and transcript.

Reports start as drafts. Review records the user's approval, not objective truth.
Editing findings preserves the transcript and original generated report. A revision
hash detects stale edits. Changing speaker-review data invalidates approval; name
changes require a rebuild so report ownership is not silently inconsistent.

SHA-256 hashes are content fingerprints used for caches, revisions and preservation
checks. Hashing is not encryption and does not anonymize the underlying recordings.
Cache namespaces change when processing meaning changes, so old responses are not
mistaken for a fresh run of the updated classifier.

The UI has finite request timeouts; bot analysis has a 900-second process deadline.
Numerical worker threads and priority are limited to reduce resource contention.
The source recording survives provider failures. Rebuilding archives prior exports.
The app binds only to loopback; API keys stay on the backend. Private audio, text
and selected frames still leave the laptop when their configured cloud services run.

## 11. Evaluation you can defend

Unit tests check small functions; integration tests check components working
together; saved replays test recorded inputs; live acceptance tests current Meet,
devices and providers. A passing software test is not model-accuracy measurement.

ASR metric to explain: WER = (substitutions + deletions + insertions) / reference
words. It requires a trustworthy reference transcript; it can exceed 100%.
Diarization metrics distinguish missed speech, false speech and speaker confusion;
comparison needs aligned reference speaker-time labels and a defined overlap policy.
Do not invent a current WER or diarization score if the report does not contain one.

CV classification can use confusion matrices, per-class precision/recall and
coverage. Select samples independently, fix the rubric, label before seeing outputs,
freeze code before a held-out test, and report abstentions rather than discarding them.

Actual evidence: tuned first 24-frame sample; then 24 different crops from another
segment of the SAME call. New sample: 23/24 raw agreement with AI visual references;
17/24 accepted; 16/17 accepted predictions agree. The disagreement was a blurred
frame labeled uncertain by the reference and camera-facing by Jev. It is NOT human
ground truth, not 96% attention accuracy, and not a population-level benchmark.

Engineering evidence: 96 Python tests, 12 JavaScript tests, 19 saved-copy API checks.
All 569 original files of the tested bot capture stayed byte-identical. Saved-copy
replay reused provider outputs; it does not measure new cloud transcription accuracy.
Final live acceptance remains required for automatic names, separate audio capture,
usable person frames, same-device behavior and automatic end-to-report delivery.

## 12. Eight-minute presentation

0:00–0:45 Problem: meeting information is scattered; manual notes miss tasks and
decisions. Describe intended users and outputs without promising attention reading.
0:45–1:30 Architecture: draw capture → ASR/identity and CV → extraction → report.
1:30–2:30 Audio: distinguish transcription, diarization and name mapping; explain
why bot transport capture is primary and mixed desktop audio remains a fallback.
2:30–4:00 CV: participant crop, landmark transform, yaw/pitch, Jev categories,
confidence/coverage, timestamped candidate images. Show one worked frame example.
4:00–5:15 LLM: timestamped input, typed fields, exact citations, commitment audit,
null deadlines, proposal-versus-commitment example.
5:15–6:15 Demo: paste link/record state or honestly labeled saved replay, open report,
show transcript, task deadline and available image evidence, optional review editor.
6:15–7:15 Evaluation: distinguish software checks, reference agreement and live test.
Show the blurred-frame disagreement; do not hide abstentions or missing evidence.
7:15–8:00 Contribution/limitations: integration, time synchronization, guards and
evaluation; external models and Meet behavior; next step is broader human-labeled data.

If demo fails, use a saved report and say 'This is a saved recording replay.' Do not
present a replay as a live capture. State which part failed and which data survived.

## 13. Viva questions with short answers

1. Did you build/train the models? No. We built the capture, orchestration, alignment,
   identity checks, CV preprocessing/aggregation, extraction policy and reporting
   around pretrained services. Development was AI-assisted; I can explain/test it.
2. Why a bot? It gives access to received transport media and identity signals,
   reducing mixed-audio diarization dependence. Admission/UI fragility is the tradeoff.
3. Does each track equal one person? No. Tracks may be reused; mapping is time-scoped.
4. Does diarization give real names? No, usually anonymous clusters; separate mapping
   evidence is needed.
5. Why not analyze every video frame? Sampling limits CPU, latency and API cost;
   brief events can be missed, which we disclose through sampling/coverage.
6. Why not claim attention? Head pose is observable; mental attention is not established
   by a frame. Looking down can mean note-taking; facing forward can mean daydreaming.
7. Why MediaPipe and Jev? Geometric local pose and a separate visual classifier offer
   different analyses. They are not a validated fused model or mutual ground truth.
8. Is a missing face inattentive? No. It is unavailable evidence.
9. Does confidence >=0.8 mean 80% correct? Not without calibration on labeled data.
10. Why exact citations? They locate evidence and reject invented source quotes,
    but cannot prove ASR correctness or that a proposal was adopted.
11. Does structured JSON prevent hallucination? It constrains format, not truth.
12. Is this RAG? Not conventional retrieval-augmented generation; the supplied meeting
    transcript is processed directly, without a retrieval index/vector database.
13. Why chunking? To bound context/request size and cost; reconciliation is needed
    because later statements can reverse earlier proposals or duplicate tasks.
14. What if the verifier fails? Withhold commitments instead of pretending validation.
15. Is cloud API use sufficient contribution? The defensible contribution is the
    working multimodal system, engineering/evaluation choices and demonstrated
    understanding. Assessment ultimately depends on the course rubric.
16. What is the biggest remaining risk? Live source/name mapping and camera delivery,
    plus ASR errors that propagate into later extraction.
17. How would you improve it? Human-labeled diverse evaluation, calibration, better
    temporal/multiview evidence and robust provider/Meet integration; test before
    promising a more expensive model solves it.
18. Where is CV used? Frame quality filtering, person-region handling, facial
    landmarks, pose estimation, image preprocessing, visual classification and
    temporal/coverage-based aggregation.
19. Where is the LLM used? Structured text extraction, long-input reconciliation and
    skeptical commitment checking, not capture or deterministic timestamp arithmetic.
20. What happens without internet? Saved files/cache may remain usable; fresh hosted
    transcription, extraction and Jev calls require connectivity. Do not claim the
    supported hosted pipeline is fully offline.

## 14. Practice until you can explain without reading

Round 1: define frontend, backend, ASR, diarization, attribution, landmarks, yaw,
pitch, confidence, coverage, schema and hallucination in your own words.
Round 2: trace 'I will test the report Friday' from waveform to final task row,
including every place an error can enter.
Round 3: draw the architecture and explain the two workflows in two minutes.
Round 4: explain why one face frame cannot justify 100% engagement.
Round 5: answer the viva questions out loud, using 'implemented', 'tested', and
'not yet verified' precisely. Learn the decisions and failure modes, not line numbers.

Code-reading order: app/static/meet.js → app/server.py → app/bot_manager.py →
bot/track_capture.py → bot/analyze_capture.py → vision/engagement.py →
vision/jev_probe.py → vision/jev_analysis.py → llm/combined.py →
aggregator/build_report.py → output/report_generator.py → app/report_review.py.
