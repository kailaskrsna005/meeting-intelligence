# Implementation evidence for the paper outline

Prepared 18 October 2026. Paths below are relative to the application root. This is a writing aid, not an assertion that every branch passed a live acceptance test.

| Paper topic | Code or evidence to consult | Boundary to preserve |
|---|---|---|
| Bot acquisition | `bot/meet_join.py`, `bot/capture_hook.js`, `bot/capture_store.py` | Browser transport tracks are not permanent person identities. |
| Attribution | `bot/meet_metadata.py`, `bot/caption_identity.py`, `bot/analyze_capture.py` | Keep automatic evidence, uncertain mappings and human confirmations distinct. |
| Speech providers | `audio/transcribe_deepgram.py`, `audio/transcribe_assemblyai.py`, `audio/transcribe_groq.py`, `audio/asr_options.py` | Cite the actual provider and configuration used in each run, not every installed option. |
| Per-person vision | `vision/` and `docs/COURSE_STUDY_GUIDE.md` | Observable orientation is not cognitive attention; identify crop quality and coverage. |
| Saved-video presentation detection | `main.py`, `vision/presentation.py`, `aggregator/build_report.py` | A separate geometric heuristic exists; its own notes describe one-recording tuning, not independent validation or universal bot/Jev suppression. |
| LLM findings | `llm/combined.py`, `llm/claim_evidence.py`, `llm/schema.py`, `llm/client.py` | Schema checks and citations do not guarantee truth or a correct upstream transcript. |
| Report assembly | `aggregator/build_report.py`, `output/report_generator.py` | Distinguish generated drafts from reviewed findings. |
| Owner flow | `docs/OWNER_FLOW.md`, `docs/INDEPENDENT_USE_AUDIT.md` | Offline API checks are not a replacement for a complete live run. |
| Existing visual diagnostic | `reports/cv_holdout_2026-10-18/metrics.json`, `benchmark/cv_holdout.py` | New frames from the same call, with AI-assisted reference labels; not an independent human benchmark. |
| Live evaluation | `docs/FIVE_MINUTE_PAPER_TEST.md`, `benchmark/monitor_live_test.py` | Pending; measure process-tree resources separately from whole-system utilization and cloud compute. |

## Freeze and report the actual run

Save the run ID, source artifact hashes, code snapshot identifier, configured provider/model IDs, prompt versions, thresholds, sampling interval, limits, machine specifications, timestamps and manual interventions. If the working folder has no Git repository, use a file-hash manifest rather than inventing a commit ID.

The current outline does not claim universal attention-score suppression during presentations, biometric name recognition in the main bot route, learned lip-sync association, model fine-tuning or fully offline inference. The separate saved-video pipeline includes presentation and speaker-face modules; their existence must not be confused with the evaluated main bot route. Verify each enabled branch before making a method claim about the final run.

## Complete before calling the paper submission-ready

1. Run the live bot test and retain failures as well as successes.
2. Annotate a short transcript and speaker timeline manually to support accuracy metrics.
3. Independently label orientation samples with an explicit uncertain category.
4. Check every decision/task against the source audio and transcript; record edits.
5. Insert measured values with denominators and separate automatic from reviewed output.
6. Finish full bibliographic metadata for retained references. Detailed criticisms of the inaccessible IEEE paper remain excluded.
7. Anonymize participant names and faces in public figures, or obtain permission to publish them.
