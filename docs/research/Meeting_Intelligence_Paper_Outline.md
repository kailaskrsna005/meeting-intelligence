# Evidence Aware Multimodal Meeting Intelligence

Author 1     Author 2     Author 3     Author 4

Paper outline   •   18 October 2026   •   Live evaluation pending

Abstract—Draft the final abstract around the implemented Google Meet bot, timestamped audio and camera evidence, structured meeting reports, and explicit limits on attribution and visual interpretation. State that this is a prototype using pretrained models. Insert measured live-run results only after evaluation. End with the main limitation: visual orientation is an observable proxy, not a measurement of cognitive attention.

Index Terms—Meeting intelligence, computer vision, speech recognition, speaker attribution, large language models, evidence provenance.

## I. INTRODUCTION

Problem and motivation. Meeting review requires both conversational content and context about the available visual evidence. Transcription, participant attribution, visual observations and report generation can fail independently. Explain why a fluent report must expose uncertain identities, missing observations and unsupported conclusions.

System scope. Present the bot as the primary acquisition route and desktop recording as a fallback. Limit the study to short Google Meet sessions with small groups. The workflow is local orchestration with hosted model inference; it is not an offline system.

Contributions to substantiate. (1) An integrated acquisition-to-report prototype with timestamped evidence. (2) Conservative identity and visual-coverage policies. (3) Traceable structured findings and a review/export step. (4) A reproducible small-scale evaluation reporting failures, timing and local resource use. Do not claim a novel ASR, face-recognition or attention algorithm.

Research questions. RQ1 concerns acquisition and attribution reliability; RQ2 concerns orientation classification and abstention; RQ3 concerns evidence-supported report quality; RQ4 concerns processing time and laptop resource cost. Treat these as evaluation questions, not claims of universal novelty.

## II. LITERATURE REVIEW

### A. Meeting identity and audiovisual evidence

Discuss meeting-grid re-identification [1], audiovisual active-speaker detection [2], and TalkNet [3]. Distinguish identity recognition, anonymous diarization and active-speaker detection. Face tracks can be extracted from shared video; individually supplied participant streams are not universally required. Our current system uses metadata and temporal matching, rather than a trained lip-synchronization model.

### B. Speech and meeting summarization

Use pyannote.audio [4] and Whisper [5] for diarization and transcription background. QMSum [6] and the meeting-recap study [7] establish existing summarization and editable recap work. Our study examines errors across the whole acquisition-to-report chain. It does not establish that earlier systems cannot use meeting metadata.

### C. Visual interpretation and uncertainty

Use facial geometry [8] as background, PriorNet [9] for missing-face and uncertainty-aware learning, and DAiSEE [10] for the distinction between engagement labels and observable head orientation. These sources prevent a claim that uncertainty or missing visibility is new. Discuss Zoom nonverbal behavior [11] when explaining why looking away may be legitimate.

### D. Identified research need and proposed response

Frame the need as a scoped integration and evaluation problem: the app must link speech, visual samples and report claims while preserving what each evidence source can support. Test capture reliability, source attribution, selective visual reporting and correction effort in the implemented environment. Do not state that all meeting tools are text-only or that no related multimodal work exists.

Literature selection note. The supplied references were reviewed retrospectively after development. Describe this as a targeted related-work review, not a systematic survey or the original basis of every design choice. The accompanying audit checks all 22 supplied entries and identifies unsupported criticisms.

## III. METHODOLOGY

### A. Acquisition and common meeting timeline

Describe the Flask interface, 3/5/10-minute choices, automated join request, admission, timed capture and saved artifacts. The dedicated browser bot captures incoming WebRTC audio tracks and camera evidence. A track is a transport source, not a permanent person. Log track intervals and participant metadata on a common timeline. The desktop fallback records the local microphone and mixed remote audio; it does not create one channel per remote person.

Figure 1 to add: architecture with two acquisition paths, local processing, hosted API boundaries, identity evidence, visual sampling, structured report generation and review/export. Mark microphone, audio, images and transcript data flows separately.

### B. Transcription and participant association

Document the provider and version actually selected for each experiment. Current options include Deepgram, AssemblyAI and Whisper paths. Explain normalization, silence handling and timestamp alignment. Bot association uses participant/source metadata and temporal caption/activity evidence. Conflicts or insufficient evidence must remain unknown; diarization labels alone are not names. Keep automatic mappings separate from user-confirmed labels.

Table I to add: run ID, input mode, provider/model, language setting, track count, audio duration, automatic mapping coverage and manual interventions. State how overlapping speech and reused tracks were handled. Do not present transport-track count as participant count.

### C. Computer vision and per-person evidence

Describe frame acquisition, participant-tile association, invalid/black-frame rejection, face detection and quality gating. A sampled tile or face crop has a timestamp and an identity-evidence source. Ambiguous or unavailable images cannot support an individual score. Explain that generic biometric face recognition is not the basis of the current named-tile association.

Local branch. MediaPipe Face Landmarker supplies geometry for head-pose estimation; configured yaw/pitch rules and smoothing produce orientation observations. Document the exact thresholds from the frozen configuration. Pose rules are engineered heuristics, not a trained engagement classifier.

Hosted branch. Jev via OpenRouter classifies prepared person crops as camera-facing, turned-away, uncertain or unavailable. Record the exact model ID, prompt, crop processing, confidence threshold, sampling interval, request cap and timeout. The local and hosted branches are reported separately; do not call them a validated ensemble.

Aggregation. Define accepted-sample coverage and the denominator of every percentage. Current reporting requires a minimum accepted count and coverage. A sparse observation must not become a whole-meeting attention score. Include timestamped image examples as evidence of visible orientation, not proof of inattention. Do not claim automatic suppression during screen sharing unless separately implemented and tested.

Separate saved-video path. The repository also contains a geometric screen-sharing detector, invoked by main.py, with presentation windows passed to report aggregation. Its development notes describe tuning on one recording. This is not evidence of universal presentation detection or suppression in the primary bot/Jev route; describe or evaluate it separately if retained in the paper.

### D. Language-model extraction and report provenance

Describe transcript-based structured extraction of summaries, decisions, tasks, owners and deadlines. Include schema validation, cited source-line checks, commitment auditing and withholding unsupported findings. Missing owners and dates remain unknown. Explain chunking and reconciliation for longer transcripts. These checks reduce risks but cannot make an incorrect transcript true or guarantee entailment.

Identify the actual Groq/Gemini/OpenRouter route used per run. This implementation uses pretrained inference and prompt/validation logic; it does not fine-tune a model or use a conventional vector-database RAG pipeline. Record report revision and review state so automatic drafts and human-confirmed edits remain distinguishable.

### E. Interface and experimental protocol

Describe link entry, admission/status feedback, report generation, evidence gallery, transcript review, name confirmation, editable tasks/decisions and export. Test the full user path without manual artifact repair. State consent and cloud data flow, and use anonymous participant codes in publication figures.

Freeze the code/configuration before evaluation. Keep development frames separate from a distinct-session test set when possible. Obtain human reference transcripts and independent visual labels; predeclare the orientation rubric and uncertain category. Record corrections and failures instead of silently fixing benchmark outputs.

## IV. RESULTS AND DISCUSSION

### A. Existing evidence and its limits

Existing saved-frame checks are diagnostic, not independent population validation. The later 24-frame set uses different frames from the same call and participants. Its stored metrics show 23/24 raw label agreement; among 17 accepted predictions, 16 agree. The reference labels were AI-assisted, not independently established human ground truth. These numbers must not be advertised as general attention accuracy.

Keep historical capture failures visible. Earlier bot output included predominantly black video samples, so replay tests alone cannot establish that the repaired live camera path works. Engineering/API tests establish selected software behavior, not ASR accuracy, participant identity correctness or psychological validity.

### B. Final live run results pending

Table II to populate after the meeting: planned/actual duration, participants, audio sources, usable audio time, attempted/valid/face-containing/named frames, automatic attribution coverage and incorrect mappings. Record no-face and camera-off periods separately from visible turned-away samples. Report a single successful run as a case study, not reliability at scale.

Table III to populate: human-reference word error rate; diarization error rate only if time-aligned speaker ground truth exists; automatic identity precision and coverage; per-class visual confusion counts and abstention rate; supported decision/task counts, owner/deadline correctness and edits required. Show denominators and uncertain cases. If annotation is absent, label the metric not measured.

Table IV to populate: capture duration, post-record processing wall time, stage timing where instrumented, local process-tree CPU mean/peak, normalized CPU mean/peak, and memory. Record machine, OS, browser, code version, API models and network conditions. Separate API wait time from local computation where measurable.

Resource definitions. The prepared monitor samples once per second. Process-tree CPU uses 100% for one logical core; also report the machine-normalized value. Summed process RSS may double-count shared pages. Whole-system CPU includes other applications. Poll-observed processing duration has approximately one-second boundary resolution. Do not infer cloud inference CPU from local measurements.

### C. Discussion and threats to validity

Discuss compressed/code-switched audio, overlapping voices, recycled transport tracks, changing tiles, black frames, blur, camera-off intervals and screen-sharing layout changes. Human review remains a fallback. One short meeting and same-call image samples cannot establish generalization, long-session stability or performance across devices and demographics.

Distinguish observable orientation from cognition. Camera-facing people may be disengaged; turned-away people may be reading notes. Avoid ranking people for employment or academic performance. Explain consent, hosted inference and publication anonymization. Include failure examples and uncertainty alongside successful outputs.

## V. CONCLUSION AND FUTURE SCOPE

Conclude only what the final evidence supports: feasibility and measured behavior of a small integrated prototype. Summarize acquisition, evidence-aware visual reporting and structured report generation without claiming perfect identity, attention or factuality. Insert the main measured finding after the live run; retain unresolved failures.

### Future scope

Propose independent multi-session evaluation, human reference annotation, calibrated confidence, stronger audiovisual association, robustness across layout changes, privacy controls and longer-duration testing. Clearly separate these future tasks from implemented features.

## REFERENCES

[1] Tracking Virtual Meetings in the Wild. https://arxiv.org/abs/2409.09841

[2] AVA-ActiveSpeaker. https://arxiv.org/html/1901.01342v2

[3] TalkNet. https://arxiv.org/pdf/2107.06592

[4] pyannote.audio. https://arxiv.org/pdf/1911.01255

[5] Robust Speech Recognition via Large-Scale Weak Supervision. https://arxiv.org/pdf/2212.04356

[6] QMSum. https://arxiv.org/pdf/2104.05938

[7] Summaries Highlights and Action Items. https://arxiv.org/abs/2307.15793

[8] Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs. https://arxiv.org/abs/1907.06724

[9] PriorNet. https://arxiv.org/html/2605.03615v1

[10] DAiSEE. https://arxiv.org/abs/1609.01885

[11] Nonverbal Overload. https://vhil.stanford.edu/sites/g/files/sbiybj29011/files/media/file/bailenson-apa-nonverbal-overload.pdf

[12] The AMI Meeting Corpus. https://groups.inf.ed.ac.uk/ami/corpus/

Reference list is an outline source map. Finalize complete bibliographic metadata for the exact cited versions before submission. The separate literature audit includes all 22 supplied items.