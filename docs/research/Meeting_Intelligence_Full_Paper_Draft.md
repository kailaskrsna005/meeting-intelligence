# Evidence Aware Multimodal Meeting Intelligence

Author 1     Author 2     Author 3     Author 4

Manuscript draft   •   18 October 2026

Abstract—Meeting reports depend on reliable acquisition, speaker attribution and interpretation of incomplete visual evidence. We present a Google Meet analysis system that combines timestamped audio, participant-linked camera observations and structured language-model findings. The pipeline preserves attribution provenance, conditions visual reporting on evidence coverage, and checks decisions and tasks against transcript citations. A browser bot is the primary capture route, with desktop recording available as a fallback. Offline evaluation includes production report replay, controlled evidence-check experiments and accelerated workloads representing one hour of saved audio and visual observations. The saved report replay completed in 16.85 s. A 24-frame diagnostic produced 23 agreements with existing reference labels, while coverage rules suppressed a score from a single frame. The one-hour workloads completed local processing and exposed limits in visual request coverage and long-transcript commitment verification. The system provides a practical basis for traceable meeting review and a reproducible evaluation of reporting safeguards. Live meeting acceptance results remain pending.

Index Terms—Meeting intelligence, speaker attribution, computer vision, large language models, selective reporting, evidence provenance.

## I. INTRODUCTION

Online meetings produce information that is difficult to recover from recordings alone. Participants need a concise account of discussions, decisions, responsibilities and deadlines, while reviewers may also need to inspect the visual observations available during the interaction. These requirements span speech processing, computer vision and language understanding. Their integration introduces a practical challenge: uncertainty in one stage can become an apparently confident statement in the final report.

For example, a transport audio track may be mistaken for a permanent participant identity, a camera-off interval may be interpreted as disengagement, or a suggestion may become an assigned task. A fluent summary does not reveal these errors. Multimodal transcription research connects input quality with downstream summary quality [1], while explainable summarization studies show the importance of identifying evidence for generated statements [2]. These findings motivate a system that retains evidence throughout acquisition, attribution and report construction.

We develop a Google Meet reporting workflow with three complementary capabilities. First, timestamped media and available participant metadata support source-aware transcript attribution. Second, per-person visual observations are quality-filtered and aggregated only when coverage is sufficient. Third, structured meeting findings retain supporting transcript lines and review status. A local interface manages joining, recording, processing, review and export. Hosted inference supplies transcription and language-model capabilities, while capture, orchestration and local pose analysis execute on the user’s computer.

The contribution is an implemented reporting pipeline and an evaluation of its evidence-handling behavior. The study asks whether source information is retained, whether insufficient visual observations lead to abstention, whether invalid citations are rejected, and how the local processing path behaves under longer workloads. The work applies pretrained models and engineered policies; it does not introduce a new foundation model. The implementation is a proof of concept intended initially for short meetings and small groups.

## II. LITERATURE REVIEW

### A. Multimodal meetings and attributed transcription

MISP-Meeting [1] provides a multimodal corpus and evaluates transcription and summarization using speech, vision and text. Its results support assessing how upstream recognition affects downstream language outputs. In a complementary direction, pyannote.audio [3] provides components for speaker diarization across different domains. Diarization assigns speaker clusters; associating a cluster with a named participant remains a separate task. Whisper [4] demonstrates large-scale weakly supervised speech recognition and includes mechanisms for no-speech handling. These systems provide important speech-processing foundations, but their published results are not measurements of our browser capture conditions.

Our primary path preserves available source metadata before applying name-association rules. This differs from relying entirely on acoustic clustering after all remote audio has been mixed. We retain a mixed-audio fallback, but do not assume that a transport track or diarization label is permanently equivalent to a person. The present experiments evaluate saved processing behavior; a controlled accuracy comparison between these capture routes is reserved for subsequent evaluation.

### B. Evidence and factuality in meeting reports

ExplainMeetSum [2] augments meeting summarization with supporting evidence sentences. This establishes evidence alignment as an evaluable property, rather than a cosmetic addition to a report. Factual Consistency Oriented Speech Recognition [5] further shows that transcription quality should be assessed beyond word error rate when downstream factual consistency matters. A name, deadline or negation error may have a substantial effect on a meeting outcome even if most words are correct.

Research on automatic meeting-summary metrics [6] finds that common metrics can fail to reflect important errors. What’s Wrong? [7] studies mistake identification and summary refinement using LLM feedback. Accordingly, our report path combines schema validation, exact source-line checks, a separate commitment audit and an explicit review state. These are operational safeguards built on established ideas; evaluating their effect requires distinguishing deterministic validation behavior from the factual accuracy of model judgments.

### C. Visual observations and selective reporting

Facial geometry estimation [8] provides a basis for extracting head orientation from images. However, observable direction is not equivalent to cognitive engagement. The functional-attention framework of Kuzminykh and Rintel [9] distinguishes direction, purposeful action and broader attention state. We therefore interpret our visual output as camera-facing or turned-away observations, with uncertain and unavailable states, rather than a direct measure of mental attention.

Selective prediction examines the trade-off between error and the fraction of inputs on which a model predicts [10]. Our implementation uses confidence and coverage thresholds as practical rejection rules, not a learned SelectiveNet model. This distinction informs evaluation: withholding more predictions can reduce available information without improving correctness. Both retained coverage and classification agreement must be reported.

## III. METHODOLOGY

### A. System architecture and acquisition

The system consists of a Flask application, a browser-controlled meeting bot, audio processing adapters, local and hosted visual analysis, structured report extraction and export. The owner supplies a Meet link and selects a recording duration. The bot opens a dedicated browser profile, requests admission and starts timed capture after joining. Processing runs in a supervised worker so that the user interface can continue displaying status. The dashboard currently exposes 3-, 5- and 10-minute durations; the one-hour workload in this study is constructed offline.

Incoming audio is stored as timestamped transport tracks together with received-sample events. Camera samples retain timestamps and participant metadata where available. A manifest describes the recording interval, tracks, frames and participants. Analysis crops audio to this interval and computes the union of received intervals, preventing overlapping events from inflating coverage. Missing received audio is surfaced as a quality issue. The desktop alternative records local microphone audio and mixed remote audio, accompanied by screen observations; it does not create a separate remote-person channel for every attendee.

TABLE I. PROCESSING STAGES

| Stage | Evidence retained |

| --- | --- |

| Acquisition | Manifest, timestamps, tracks and frames |

| Attribution | Source interval and mapping provenance |

| Visual analysis | Person, time, orientation and coverage |

| LLM extraction | Structured finding and source quote |

| Review and export | Revision, status and downloadable report |

### B. Transcription and participant attribution

Provider adapters normalize speech-recognition output into timed segments and words. The application supports Deepgram, AssemblyAI and Whisper-based paths. The main bot workflow defaults to Deepgram; model and language configuration should be recorded for each live evaluation. The offline experiments replay previously saved provider responses, so they measure no fresh ASR accuracy or hosted latency.

For each word, attribution checks overlapping source intervals. A named source must cover at least 70% of the word interval, while substantial competing overlap or blocked identity evidence prevents assignment. Caption text and timing can supply additional utterance-level evidence. Conflicting caption and source identities produce an unknown label. Human listening verification is stored separately with its capture and time scope; it is not relabeled as automatic recognition. Speech and face observations are joined by participant identifier and time, not by tile order or biometric resemblance.

### C. Per-person visual analysis

The bot visual path accepts frames with supported participant metadata and rejects unreadable or near-black images. MediaPipe Face Landmarker is applied locally, and frames without exactly one detected face are excluded from orientation analysis. The transformation matrix supplies yaw and pitch estimates. The current camera-facing rule uses absolute yaw below 25 degrees and absolute pitch below 20 degrees, with temporal smoothing of isolated away observations. These thresholds describe the configured heuristic and are not independently calibrated psychological boundaries.

A complementary hosted branch sends prepared person crops to Jev through OpenRouter, using model identifier typesafe/jev-1.14. It records one of four labels: camera_facing, turned_away, uncertain or unavailable. Samples are selected at intervals of at least two seconds per participant. Requests are cached by image content and bounded by a 120-call cap, a 120-second processing budget and a three-failure stop condition. Local pose and hosted classifications remain separate outputs.

Only camera-facing or turned-away predictions with confidence at least 0.8 contribute to the hosted aggregate. A report requires at least five accepted samples and at least 20% temporal coverage. Coverage is computed from accepted sample bins, each contributing at most two seconds within the session. The camera-facing percentage is the fraction of accepted classifications labeled camera-facing. It is not the percentage of the entire meeting during which the person was mentally attentive. Timestamped review images allow inspection of the underlying observations.

The repository also includes a saved-video presentation-layout heuristic. It is separate from the primary bot/Jev route evaluated here. We therefore do not assume universal score suppression during screen sharing. Camera-off and missing-face periods are handled through unavailability and coverage reporting.

### D. Structured extraction and evidence checks

The language-model interface produces a summary, decisions, action items and unresolved topics in a validated schema. Action items contain task, owner and due fields, with unknown values retained as null. The configured language-model clients include Groq openai/gpt-oss-120b and Gemini gemini-3-flash-preview; a configured OpenRouter route is also available. These are pretrained inference services. The system does not fine-tune their weights or maintain a vector database for retrieval.

Each finding can include complete supporting transcript lines with timestamps and speaker labels. Decisions and tasks undergo a separate commitment audit intended to distinguish explicit adoption or acceptance from proposals, questions and quoted material. Retention requires one positive audit decision and a source quote that matches a normalized transcript line. Failed or ambiguous verification withholds the commitment. Exact quotation establishes source location, not semantic entailment; reports therefore remain machine-generated drafts until reviewed.

Long transcripts are divided into chunks of at most 18,000 characters, preserving complete lines where possible. Chunk findings undergo reconciliation before final commitment verification. Reconciliation and audit inputs are bounded to approximately 54,000 characters. The current implementation fails conservatively when these bounds are exceeded instead of silently truncating later discussion. This behavior is explicitly probed in the hour-long workload.

### E. Experimental design and resource measurement

All experiments in this draft use saved artifacts with outbound socket connections disabled. The first experiment copies a real 180.16-second bot capture and invokes the production BotManager analysis path using cached transcription and extraction responses. Existing human speaker-review metadata is preserved. A second experiment recomputes the existing 24-frame classification comparison and tests whether a single saved face image can produce an aggregate for a 180-second session.

The citation experiment uses five saved task candidates. A controlled audit response marks them supported, allowing the exact-source condition to be isolated. The experiment is repeated after replacing their citations with a nonexistent transcript line, and again with the audit unavailable. This is a deterministic safeguard experiment, not an independent judgment of whether all five tasks are factually correct.

For the long workload, two saved audio tracks are resampled to 16 kHz and repeated to produce 3,600 seconds per track. Saved word timings are shifted with each repetition. Production audio cropping, attribution, transcript assembly and report export run on these files, with an explicit extraction fixture replacing fresh language-model inference. In a separate visual workload, 24 saved participant crops are repeated across three constructed identities at two-second intervals, producing 5,400 frames. The actual local face/pose model processes those frames. Hosted labels are replayed from saved responses.

A second visual-budget condition gives repeated images unique cache keys while preserving their displayed pixels. This isolates the request cap that distinct live images would encounter. The construction is deliberately artificial and does not add independent visual examples. Both hour-long workloads are processed faster than real time; they are not an hour of live browser operation or a wall-clock endurance test.

Resource measurements use process CPU-time deltas and resident-memory samples every 0.1 seconds. The host has 16 logical processors, 12 physical cores and 23.7 GiB of RAM. CPU utilization uses 100% for one logical core; machine-normalized means divide by the logical-processor count. Memory is sampled RSS for the benchmark process. Measurements exclude cloud inference and are single-run observations. Source-file hashes are checked before and after the study.

## IV. RESULTS AND DISCUSSION

### A. Saved-data replay and reporting safeguards

The copied production capture reached the report-ready state in 16.85 s using saved provider outputs. It generated the report, transcript and evidence artifacts without modifying the original capture. The result demonstrates repeatable reconstruction from retained evidence. It does not establish that the older capture contained complete usable camera data or that its reviewed speaker names were assigned automatically.

TABLE II. SAVED-DATA CHECKS

| Condition | Observed result |

| --- | --- |

| Saved-frame label agreement | 23 / 24 (95.8%) |

| Accepted at confidence ≥ 0.8 | 17 / 24 (70.8%) |

| Agreement among accepted | 16 / 17 (94.1%) |

| One frame over 180 seconds | Aggregate withheld |

| Five tasks with valid citations | 5 retained |

| Same tasks with corrupted citations | 0 retained |

| Same tasks with audit unavailable | 0 retained |

The 24-frame reference labels are AI-assisted and come from the same call and participants as earlier development material. They are therefore diagnostic agreement results, not independent human-ground-truth accuracy. Confidence gating did not improve agreement in this sample: accepted agreement was 94.1%, compared with 95.8% before gating. One reference was uncertain while the classifier gave a confident camera-facing prediction. This result supports reporting coverage alongside agreement and avoiding a claim of calibrated confidence.

The sparse-image experiment correctly withheld an aggregate instead of presenting a single observation as a meeting-wide percentage. In the citation experiment, exact-source candidates were retained under the controlled positive audit, whereas corrupted-source and unavailable-audit conditions retained none. These results verify the implemented source and availability conditions. They do not quantify semantic factuality or the recall cost of a real model audit.

### B. One-hour workload behavior

The audio workload materialized two one-hour tracks and produced 763 utterances spanning the replay timeline. The assembled transcript contained 63,825 characters and was split into 4 chunks; the largest contained 17,967 characters. Rejoining the chunks reproduced the input exactly, and all utterance intervals remained within the 3,600-second recording. Local workload construction and processing completed in 12.53 s. ASR responses and report extraction were replayed or substituted, so this value is not an end-to-end hosted processing estimate.

The local visual branch processed 5,400 repeated frames and accepted 5,400 pose observations. It completed in 186.46 s, including the subsequent cached-label and unique-cache budget checks. The repeated-content condition benefited from response caching. The distinct-cache condition reached 120 simulated provider calls, after which the existing cap stopped further classification. Its coverage was insufficient for an hour-long per-person aggregate. The call count measures the budget logic using replayed responses, not external API throughput.

The long-transcript verification probe retained 0 of one controlled candidate and made 0 audit-model calls. The size guard withheld the candidate because the verification input exceeded the safe request limit. This confirms conservative handling of excessive input while identifying an engineering requirement for longer meetings: bounded, context-preserving verification must retain useful commitments without discarding later reversals.

TABLE III. LOCAL WORKLOAD RESOURCES

| Workload | Wall s | CPU %¹ | RSS MiB |

| --- | --- | --- | --- |

| Saved replay | 16.85 | 56.2 | 210.5 |

| Hour audio | 12.53 | 12.5 | 223.6 |

| Hour visual | 186.46 | 90.2 | 215.6 |

¹ Mean CPU with one core equal to 100%. RSS is peak sampled resident memory. Hour workloads use repeated data and offline model boundaries; timings include their workload setup. Measurements are not service-level guarantees.

### C. Live meeting evaluation pending

The final live evaluation will run the owner workflow from meeting-link entry through admission, timed recording, automatic processing and report export. It will verify fresh audio and named camera capture, separate and overlapping speech, visible orientation changes, an explicit decision, a task with a stated owner/deadline and a tentative proposal. Capture artifacts and processing/resource measurements will be retained. Live acceptance, automatic name accuracy and fresh provider latency are pending and are not included in the preceding tables.

### D. Interpretation and scope

The saved-data experiments show that the reporting path is executable, evidence checks respond to controlled failures, and local components can process workloads representing one hour. The results also make the current resource policies visible: a fixed visual-call budget limits longer-session coverage, and the full-transcript audit guard can withhold long-session commitments. These observations guide capacity planning rather than establishing one-hour live readiness.

The study uses a small saved-data collection, repeated media and AI-assisted visual labels. Independent human annotations, multiple sessions and fresh hosted inference are required for general accuracy estimates. Visual orientation remains an observable cue, not a validated psychological score. Meeting participants should be informed of recording and hosted processing; public figures should be anonymized or used with permission. The report retains review status so that automatic findings are distinguishable from user-confirmed edits.

## V. CONCLUSION AND FUTURE SCOPE

We presented a meeting intelligence application that connects browser media capture, participant attribution, per-person visual observations and structured language-model reporting. Timestamped evidence, coverage-aware aggregates and source-checked commitments make the output inspectable. Saved-data experiments confirm repeatable report construction and conservative behavior under sparse visual evidence, invalid citations and unavailable verification. Accelerated one-hour workloads establish local processing feasibility while revealing specific limits in hosted visual coverage and long-transcript auditing.

Future work will evaluate the complete live workflow, obtain independent speech and visual reference annotations, compare source-aware attribution with matched mixed-audio inputs, and extend long-session budgets and verification strategies. The next manuscript revision will incorporate the planned live case study and its measured resource and output-quality results.

## REFERENCES

[1] H. Chen, C.-H. H. Yang, J.-C. Gu, S. M. Siniscalchi, and J. Du, “MISP-Meeting: A Real-World Dataset with Multimodal Cues for Long-form Meeting Transcription and Summarization,” ACL, 2025. doi:10.18653/v1/2025.acl-long.753.

[2] H. Kim, M. Cho, and S.-H. Na, “ExplainMeetSum: A Dataset for Explainable Meeting Summarization Aligned with Human Intent,” ACL, 2023. doi:10.18653/v1/2023.acl-long.731.

[3] H. Bredin et al., “pyannote.audio: Neural Building Blocks for Speaker Diarization,” ICASSP, 2020. arXiv:1911.01255.

[4] A. Radford et al., “Robust Speech Recognition via Large-Scale Weak Supervision,” ICML, 2023. arXiv:2212.04356.

[5] N. Kanda, T. Yoshioka, and Y. Liu, “Factual Consistency Oriented Speech Recognition,” Interspeech, 2023. arXiv:2302.12369.

[6] F. Kirstein, J. P. Wahle, T. Ruas, and B. Gipp, “What’s under the hood: Investigating Automatic Metrics on Meeting Summarization,” Findings of EMNLP, 2024. doi:10.18653/v1/2024.findings-emnlp.393.

[7] F. Kirstein, T. Ruas, and B. Gipp, “What’s Wrong? Refining Meeting Summaries with LLM Feedback,” COLING, pp. 2100–2120, 2025. doi:10.18653/v1/2025.coling-main.143.

[8] Y. Kartynnik, A. Ablavatski, I. Grishchenko, and M. Grundmann, “Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs,” arXiv:1907.06724, 2019.

[9] A. Kuzminykh and S. Rintel, “Classification of Functional Attention in Video Meetings,” CHI, 2020. doi:10.1145/3313831.3376546.

[10] Y. Geifman and R. El-Yaniv, “SelectiveNet: A Deep Neural Network with an Integrated Reject Option,” ICML, PMLR 97, pp. 2151–2159, 2019.