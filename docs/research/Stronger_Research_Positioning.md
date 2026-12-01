# Stronger research positioning and additional literature

18 October 2026. Research addendum to the paper outline. No new experiments or application changes were performed for this addendum.

## Main finding

The strongest direction is **evidence-aware reporting under imperfect meeting capture**. Ask whether the implemented evidence checks reduce unsupported report claims and unreliable visual aggregates, while retaining useful information at acceptable processing cost.

This is a testable systems question, not a claim that combining speech, vision and summarization is new. The additional literature supplies a scientific rationale and suitable evaluation concepts. It does not establish that our system already outperforms existing work.

Suggested working title: **Evidence Aware Multimodal Meeting Reporting Under Imperfect Capture**.

Proposed thesis: We implement and evaluate a Google Meet reporting pipeline that preserves source attribution, associates visual observations with available participant evidence, and selectively withholds unsupported outputs. We measure correctness, coverage, correction effort and local resource cost, with explicit separation between observable orientation and cognitive attention.

## Additional papers worth citing

### 1. MISP-Meeting — ACL 2025

Hang Chen, Chao-Han Huck Yang, Jia-Chen Gu, Sabato Marco Siniscalchi, and Jun Du. *MISP-Meeting: A Real-World Dataset with Multimodal Cues for Long-form Meeting Transcription and Summarization.*

Source: https://aclanthology.org/2025.acl-long.753/

Verified from the official abstract and surfaced paper text: this work studies multimodal meeting transcription and summarization and reports a relationship between ASR quality and summary coherence. It is direct prior art for an audio/vision/text meeting pipeline.

Use in our argument: upstream acquisition and transcription quality matter to downstream reports. Evaluate the whole chain. Our browser-based capture conditions differ from its instrumented meeting dataset, but this difference alone is not proof of novelty or superiority. We do not implement its audiovisual speech fusion, guided source separation or fine-tuning.

### 2. ExplainMeetSum — ACL 2023

Hyun Kim, Minsoo Cho, and Seung-Hoon Na. *ExplainMeetSum: A Dataset for Explainable Meeting Summarization Aligned with Human Intent.*

Source: https://aclanthology.org/2023.acl-long.731/

Verified from the official abstract and extracted paper sections: annotates evidence sentences supporting meeting summaries and introduces explainable evidence extraction. This establishes that evidence links should be evaluated, rather than assumed helpful because they are displayed.

Use in our argument: assess whether cited transcript spans actually support each decision/task. Our app uses inference-time extraction and checks, not the paper's trained Multi-DYLE model. Evidence-supported summarization is established prior work, not our invention.

### 3. SelectiveNet — ICML 2019

Yonatan Geifman and Ran El-Yaniv. *SelectiveNet: A Deep Neural Network with an Integrated Reject Option.* Proceedings of Machine Learning Research 97, pp. 2151–2159.

Source: https://proceedings.mlr.press/v97/geifman19a.html

Verified from official proceedings: selective prediction evaluates the trade-off between prediction error and coverage. SelectiveNet learns prediction and rejection jointly.

Use in our argument: evaluate the app's choice to withhold weak visual outputs using error-versus-coverage measurements. Our thresholds are heuristic rejection rules; they are not SelectiveNet, calibrated probabilities, statistical guarantees, or a newly learned rejection model.

### 4. Classification of Functional Attention in Video Meetings — CHI 2020

Anastasia Kuzminykh and Sean Rintel. *Classification of Functional Attention in Video Meetings.*

Source: https://doi.org/10.1145/3313831.3376546

Verified from publisher text: separates observable direction, purposeful attention actions and broader engagement state. Direction alone lacks the context required to interpret mental engagement.

Use in our argument: our camera/head-orientation observations belong to the observable level. This provides a conceptual foundation for the CV output's limited meaning. It does not validate Jev's labels or our pose thresholds; those still need independent testing.

### 5. Factual Consistency Oriented Speech Recognition — Interspeech 2023

Naoyuki Kanda, Takuya Yoshioka, and Yang Liu. *Factual Consistency Oriented Speech Recognition.*

Source: https://arxiv.org/abs/2302.12369

Verified from the paper abstract and extracted experiment discussion: factual-consistency-oriented ASR training improves consistency measures while maintaining similar word error rates, and improves downstream meeting-summary consistency.

Use in our argument: WER alone does not answer whether owners, actions, dates or negations survived transcription correctly. Add fact-level checks to our evaluation. Our app does not train an ASR model with this objective.

### 6. What’s under the hood — Findings of EMNLP 2024

Frederic Kirstein, Jan Philip Wahle, Terry Ruas, and Bela Gipp. *What's under the hood: Investigating Automatic Metrics on Meeting Summarization.*

Source: https://aclanthology.org/2024.findings-emnlp.393/
Verified version record and abstract: https://arxiv.org/abs/2404.11124

The study compares automatic metrics with human-annotated meeting-summary errors and finds that commonly used metrics can fail to reflect important errors.

Use in our argument: report specific error counts, such as wrong assignee, unsupported decision and invented deadline. Do not use a polished-looking summary, ROUGE alone, or one LLM judge as proof of factual correctness.

### 7. What’s Wrong — COLING 2025

Frederic Kirstein, Terry Ruas, and Bela Gipp. *What's Wrong? Refining Meeting Summaries with LLM Feedback.* Proceedings of COLING, pp. 2100–2120.

Source: https://aclanthology.org/2025.coling-main.143/

Verified from official abstract: introduces a two-phase mistake-identification/refinement approach and QMSum Mistake, containing 200 human-annotated generated summaries across nine error types.

Use in our argument: validation and refinement are legitimate research subjects. They are also established prior art, so our commitment audit is an implementation to evaluate, not the first use of an LLM to check meeting reports.

### 8. EmotiConf — PACM HCI 2022

Pragma Kar, Samiran Chattopadhyay, and Sandip Chakraborty. *Bifurcating Cognitive Attention from Visual Concentration: Utilizing Cooperative Audiovisual Sensing for Demarcating Inattentive Online Meeting Participants.*

Source: https://doi.org/10.1145/3555656

Verified at abstract level: motivates separating productive multitasking from visual concentration and proposes an audiovisual approach. Its detailed performance was not independently assessed here.

Use in our argument: a person looking away may still participate meaningfully. This is close competing attention research. We neither reproduce its emotion-based method nor claim to measure cognitive attention better than it.

### 9. The CALO Meeting Assistant — NAACL HLT Demo 2007

L. Lynn Voss and Patrick Ehlen. *The CALO Meeting Assistant.* Demonstration Program, pp. 17–18.

Source: https://aclanthology.org/N07-4009/
Paper inspected: https://aclanthology.org/N07-4009.pdf

Already describes multimodal meeting capture, a browsable meeting record and action-oriented assistance using ordinary computing equipment. It directly prevents claiming the first multimodal meeting assistant or the first laptop-based meeting analysis system.

Use as historical context and a necessary counterexample. Omitting close prior work would weaken the paper's credibility.

## Three stronger contribution candidates

### C1. Source-aware meeting attribution under real capture conditions

Implement a browser-based capture path that preserves transport-source and temporal participant evidence. Evaluate its mapping correctness and coverage against a matched mixed-audio path, if the same audio can be validly rendered in both forms. Do not describe transport tracks as guaranteed person-isolated channels.

**Question:** Does preserving source information reduce speaker-attribution errors for our recordings?

**Measurements:** correctly named speech duration / automatically named speech duration; automatically named speech duration / reference speech duration; named-speaker word error measures where reference annotation permits; unresolved segments; wrong mappings. Score automatic results before any manual confirmation.

### C2. Selective visual reporting with explicit evidence coverage

Implement and evaluate quality gating, uncertainty handling and minimum-coverage rules around per-person orientation observations.

**Question:** Do these safeguards reduce unsupported visual conclusions, and how much coverage is lost?

**Measurements:** class confusion counts, accepted-prediction error, rejected proportion, valid-face coverage and erroneous aggregate-score issuance during insufficient evidence. Keep frame-classification accuracy separate from whether an aggregate should have been issued.

**Important existing result:** the same-call 24-frame diagnostic had 23/24 raw label agreement and 16/17 accepted agreement. Thus it does not demonstrate improved per-frame accuracy from the confidence gate. The reference also contains an ambiguous case and is AI-assisted. Human labels and a distinct-session test are needed; do not choose new thresholds on the test set to create a favorable result.

### C3. Evidence-checked structured meeting findings

Implement report extraction with transcript evidence, commitment checks, unknown-value handling and traceable review status.

**Question:** Does the checked pipeline produce fewer unsupported decisions, owners and deadlines than generation without those checks, without discarding too many real commitments?

**Measurements:** supported-claim precision, recall of reference commitments, owner/deadline correctness, citation entailment, number of user corrections and post-record processing time. A lower error count obtained by returning an empty report is not a successful result.

## Small ablation study that would materially strengthen the paper

An ablation means removing one safeguard while holding other conditions constant to measure what that safeguard contributes. These are proposed experiments, not completed results.

| Comparison | Hold fixed | What it tests |
|---|---|---|
| Raw generated findings vs the same findings after checks | Transcript, model output, prompt and reference commitments | Effect of evidence and commitment checks; count withheld true claims too |
| Eligible visual predictions before vs after confidence gating | Frames, raw predictions and human labels | Error/coverage trade-off; unavailable input remains unavailable in both |
| Aggregate reporting without vs with minimum-coverage rules | Observations and aggregation formula | Whether sparse evidence causes misleading scores |
| Source-aware audio vs a correctly mixed version of the same capture | Meeting content and ASR settings as far as possible | Attribution advantage of capture metadata; report any provider-setting differences |

Use saved artifacts first. Independently label the final live sample before inspecting the predictions when practical. Treat the live run as a case study if only one session is available. Record model versions, thresholds, source hashes, manual intervention, duration and local CPU/RAM. Do not equate API latency with local computation or laptop CPU with cloud inference resources.

## Suggested paper contribution paragraph

We present a browser-based multimodal meeting reporting system that preserves acquisition evidence across participant attribution, visual observation and structured report generation. The system exposes uncertain identities, conditions visual aggregates on observation coverage, and checks generated findings against transcript evidence. We evaluate these safeguards through component ablations and an end-to-end case study, measuring correctness, retained coverage, review effort and local resource cost.

Use the last sentence only after the proposed experiments are actually completed. Until then write “We propose an evaluation” rather than “We evaluate.” The claim is a scoped systems contribution; novelty over the complete literature is not established by this targeted search.

## Viva explanation

“The research problem is that errors at one stage can become confident claims in the final report. We preserve the evidence and test whether withholding weak conclusions makes the report more reliable. We measure both correctness and how much information remains, so saying nothing cannot count as success. For computer vision we report observable orientation; we do not claim to read mental attention.”

## Search record and limitations

Exa searches covered three themes: speech/report factuality, selective visual reporting, and existing multimodal systems. Seven queries requested 47 result slots, including duplicates and irrelevant results; this is not 47 unique papers read in full. Nine additional papers were selected here. Check depth is stated per item. No systematic-review or exhaustive novelty claim is made. Original paper outline and prior audit are retained separately; this addendum supplies the revised framing and proposed experiment plan.
