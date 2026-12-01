# Paper simplification changes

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
