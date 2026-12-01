# Literature and research gap audit

Reviewed 18 October 2026. IDs match the 22 items supplied. This is a targeted source audit, not a systematic review. Full text was inspected where stated; abstract-level checks cannot establish absence of a capability. No claim of exhaustive novelty is supported.

## Recommended framing

**Evidence-aware multimodal meeting intelligence using browser media capture and structured language-model reporting.** The primary input is a Google Meet bot capturing transport audio tracks and camera evidence. Desktop mixed-audio recording is a fallback. The project contributes an integrated prototype and evaluation, not a new foundation model, validated psychological attention estimator or universal speaker-identification algorithm.

## Defensible questions to investigate

1. How reliably does the bot pipeline retain attributable speech and usable participant frames under ordinary meeting conditions?
2. How do coverage and abstention rules affect the reliability of per-person visual-orientation reports?
3. How much correction remains after evidence-linked structured extraction of decisions and tasks?
4. What local CPU, memory and wall-clock cost does the complete local-plus-cloud workflow incur?

These are scoped engineering and evaluation questions. The supplied papers do not establish that nobody has built a similar system.

## Source-by-source verification

### 1. Tracking Virtual Meetings in the Wild

**Verdict:** Narrow the claim. **Check depth:** Full text inspected.

Addresses participant re-identification in changing meeting grids. This is direct prior work against the claim that nobody studies composite meeting recordings. Its visual tracking focus differs from our transcript-to-report integration. Do not repeat a dated absence-of-benchmarks statement as a current universal fact.

Source: [Tracking Virtual Meetings in the Wild](https://arxiv.org/abs/2409.09841).

### 2. FaceNet

**Verdict:** Replace the gap. **Check depth:** Abstract and task scope.

An embedding method for recognition, verification and clustering. Its scope does not establish that multi-face identity assignment is an unsolved problem. Our current identity path uses meeting metadata and temporal evidence; do not describe FaceNet as an implemented module.

Source: [FaceNet](https://arxiv.org/abs/1503.03832).

### 3. BlazeFace

**Verdict:** Narrow the claim. **Check depth:** Abstract and task scope.

A fast mobile-GPU face detector. Small meeting tiles motivate application-specific testing, but the statement that small-face behavior is uncharacterized anywhere is unsupported. Its published mobile speed is not the speed of our laptop pipeline.

Source: [BlazeFace](https://arxiv.org/abs/1907.05047).

### 4. Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs

**Verdict:** Retain as background. **Check depth:** Abstract and task scope.

Facial geometry is not a validated measure of cognitive attention. Cite this work as geometry background, with separate documentation of the actual MediaPipe Face Landmarker API used. Do not imply that geometry alone identifies attention or the speaking person.

Source: [Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs](https://arxiv.org/abs/1907.06724).

### 5. AVA-ActiveSpeaker

**Verdict:** Correct a false premise. **Check depth:** Full text sections 3 and limitations.

Face tracks are detected from movies and paired with synchronized soundtrack audio. These are not necessarily separately supplied participant streams. Cropping tracks from a composite grid is possible in principle; robustness under changing layouts is a domain-transfer question. Our app does not implement AVA-style audiovisual active-speaker detection.

Source: [AVA-ActiveSpeaker](https://arxiv.org/html/1901.01342v2).

### 6. TalkNet

**Verdict:** Correct and narrow. **Check depth:** Full text task, method and evaluation.

Uses temporal face tracks and audio, including AVA and Columbia evaluation. It explicitly discusses off-screen voices and noise robustness; clean isolated speaker audio is not the premise. A conferencing-grid evaluation would be a separate study, not proof the method cannot process such recordings.

Source: [TalkNet](https://arxiv.org/pdf/2107.06592).

### 7. Blendshapes GHUM

**Verdict:** Retain as background only. **Check depth:** Abstract and task scope.

Predicts blendshape coefficients for facial animation. These outputs do not by themselves validate speaking or engagement classification. The stronger claim that occlusion or low-resolution behavior is wholly unaddressed was not established. Do not claim our implementation trains or validates GHUM for attention.

Source: [Blendshapes GHUM](https://arxiv.org/abs/2309.05782).

### 8. Computer-Vision Based Attention Monitoring for Online Meetings

**Verdict:** Detailed gap unverified. **Check depth:** Publisher title found; full text inaccessible.

The cited paper exists, but the publisher blocked full-text access. Claims about shared rooms, moving tiles and camera-off handling could not be confirmed. Exclude those detailed criticisms from the paper until the PDF is supplied or an accessible author manuscript is found.

Source: [Computer-Vision Based Attention Monitoring for Online Meetings](https://ieeexplore.ieee.org/document/9904097/).

### 9. Analyzing Participants Engagement during Online Meetings Using Unsupervised Remote Photoplethysmography with Behavioral Features

**Verdict:** Narrow and contextualize. **Check depth:** Abstract and reported scope.

The abstract reports 94% HRV and 96% fused classification in its study, with two-to-four-minute windows improving performance. These are not comparable to our sparse orientation labels. Reliable physiological estimation motivates visibility constraints, but total failure under every intermittent-visibility condition was not verified.

Source: [Analyzing Participants Engagement during Online Meetings Using Unsupervised Remote Photoplethysmography with Behavioral Features](https://arxiv.org/abs/2404.04394).

### 10. Glass Chirolytics

**Verdict:** Retain as complementary HCI work. **Check depth:** Abstract and venue metadata.

Studies reciprocal compositing and gestural interaction for remote collaborative visualization, with a 16-person study. It motivates the importance of nonverbal communication during shared visual work. It does not establish that post-meeting multimodal analysis is universally absent. arXiv metadata identifies CHI 2026.

Source: [Glass Chirolytics](https://arxiv.org/abs/2603.05864).

### 11. pyannote.audio

**Verdict:** Correct a false premise. **Check depth:** Full text section 6 and tables.

Evaluates AMI, DIHARD and ETAPE, including diverse recording domains and overlapping speech. The claim that evaluation is limited to one close-talking microphone per speaker is false. Our useful question is performance on our particular compressed Meet recordings, not whether mixed-audio diarization exists.

Source: [pyannote.audio](https://arxiv.org/pdf/1911.01255).

### 12. Robust Speech Recognition via Large-Scale Weak Supervision

**Verdict:** Correct a false premise. **Check depth:** Full text sections 2.3 and 4.5.

Whisper includes no-speech training and long-form decoding heuristics using no-speech probability and log probability. The claim that it offers no silence handling is false. Residual errors still require measuring on our audio. Do not describe our silence checks as the first mitigation.

Source: [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/pdf/2212.04356).

### 13. PriorNet

**Verdict:** Correct the characterization. **Check depth:** Full text method and scope.

Explicitly represents missing faces with zero-frame placeholders and uses evidential uncertainty-weighted learning. It therefore cannot support a broad claim that prior work ignores missingness or uncertainty. Our coverage-based report suppression is a different operational policy, not a demonstrated algorithmic advance over PriorNet.

Source: [PriorNet](https://arxiv.org/html/2605.03615v1).

### 14. DAiSEE

**Verdict:** Replace categorical assertions. **Check depth:** Abstract and version metadata.

Contains affective-state labels, including engagement, for user videos. The abstract does not justify saying every subject faces the camera throughout. Transfer to small meeting tiles needs validation; non-transfer is not established. Its subjective engagement labels are not equivalent to camera orientation. The reviewed arXiv record was revised in 2022.

Source: [DAiSEE](https://arxiv.org/abs/1609.01885).

### 15. Multimodal Engagement Analysis from Facial Videos in the Classroom

**Verdict:** Narrow the claim. **Check depth:** Abstract and study setting.

Studies repeated classroom sessions with 15 students and facial-video engagement classification. This is a different setting from changing meeting tiles. The assertion that every participant is continuously visible was not verified; retain the domain difference without inventing that assumption.

Source: [Multimodal Engagement Analysis from Facial Videos in the Classroom](https://arxiv.org/abs/2101.04215).

### 16. Engagement Measurement Based on Facial Landmarks and Spatial-Temporal Graph Convolutional Networks

**Verdict:** Narrow the claim. **Check depth:** Abstract and method scope.

Uses MediaPipe landmarks, temporal graph models and interpretable engagement measurement. This is relevant learned temporal modeling, whereas our local branch uses pose rules. The reviewed abstract does not establish that it requires uninterrupted visibility. A small-grid missing-data evaluation remains a proposed test, not a proven literature absence.

Source: [Engagement Measurement Based on Facial Landmarks and Spatial-Temporal Graph Convolutional Networks](https://arxiv.org/abs/2403.17175).

### 17. Private Eyes They See Your Every Move

**Verdict:** Use for ethics not novelty. **Check depth:** PubMed abstract; publisher record.

Reports associations between perceived surveillance, work stressors and well-being. It does not establish causal harm from this app. It motivates consent, limited interpretation and restricted use. The absence of an engineering design in a social-science paper is not a technical research gap.

Source: [Private Eyes They See Your Every Move](https://pubmed.ncbi.nlm.nih.gov/39114270/).

### 18. Nonverbal Overload

**Verdict:** Retain with qualification. **Check depth:** Full text theoretical framing.

Explicitly develops theoretical arguments requiring direct testing in the Zoom context. It motivates caution about reading gaze as engagement. It does not prove that all in-person behavioral measures are invalid online or that camera-facing time measures mental attention.

Source: [Nonverbal Overload](https://vhil.stanford.edu/sites/g/files/sbiybj29011/files/media/file/bailenson-apa-nonverbal-overload.pdf).

### 19. QMSum

**Verdict:** Retain a scoped evaluation difference. **Check depth:** Full text task and dataset.

A query-based meeting summarization benchmark, not an end-to-end validation of our capture, attribution and reporting chain. Evaluate our upstream errors separately. Avoid calling all its transcripts perfectly labeled or claiming that error propagation has never been studied elsewhere.

Source: [QMSum](https://arxiv.org/pdf/2104.05938).

### 20. Summaries Highlights and Action Items

**Verdict:** Retain as close prior system. **Check depth:** Abstract and revision metadata.

Studies LLM meeting recap designs and user interaction with generated recaps. This directly limits novelty claims about summary, highlights and editable action-item interfaces. Our proposed distinction is linking these outputs to visual evidence and uncertainty. Do not infer absence of attendance metadata merely from a text-oriented recap. Latest reviewed arXiv version is March 2025.

Source: [Summaries Highlights and Action Items](https://arxiv.org/abs/2307.15793).

### 21. The AMI Meeting Corpus

**Verdict:** Correct a false premise. **Check depth:** Official corpus documentation.

AMI includes individual and room-view cameras, close-talking and far-field microphones, and synchronized signals. It is not a single-wide-camera corpus. Its room recordings can benchmark audio components; they do not replicate a Meet transport or changing interface. The supplied original chapter DOI is 10.1007/11677482_3; use the corpus site for this correction.

Source: [The AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

### 22. Automatic nonverbal analysis of social interaction in small groups

**Verdict:** Correct an overgeneralization. **Check depth:** Full text review sections on sensors and dominance.

Reviews varied sensor arrangements, including single-camera and single-distant-microphone studies, and discusses associating speaker clusters with people. It does not uniformly assume a camera and microphone per person. Multimodal group analysis and identity association are established topics; our contribution must be scoped to this implementation and evaluation.

Source: [Automatic nonverbal analysis of social interaction in small groups](https://www.idiap.ch/~gatica/publications/Gatica-ivc09.pdf).

## Claims to remove from the supplied problem statement

- “Meeting assistants capture nothing beyond words” and “nobody addresses composite recordings”: unsupported universal claims.
- “From recording alone”: incorrect for the main bot path, which uses browser/participant metadata.
- “Detects screen-sharing periods and suspends all attention scoring”: a geometric presentation detector exists in the saved-video main.py path, but universal suppression is not established for the primary bot/Jev route. Keep the mode distinction explicit.
- “One independent voice channel per participant”: a transport track can be reused; attribution requires time-local evidence.
- “No GPU” or “offline”: local capture/CV can run on the laptop, but hosted model inference uses external infrastructure.
- “Attention accuracy”: the current observable target is camera/head orientation; cognitive engagement is not established.
- “Automatically confirmed facts”: report claims remain evidence-linked drafts, with review provenance.

## Before submission

Obtain paper 8 if it will be discussed in detail. Finalize bibliographic author lists and venue/page/DOI metadata using the exact cited version. Keep the development chronology honest: the implementation preceded this retrospective literature survey. Human-annotated reference transcripts and image labels are still needed for defensible accuracy claims. Add the final live run only after its artifacts and measurements exist.