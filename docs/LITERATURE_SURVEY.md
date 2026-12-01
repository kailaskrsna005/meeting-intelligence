# Literature Survey — Mid Review

**Proposed title:** *Beyond the Transcript: Multimodal Meeting
Intelligence from Screen Capture Alone*

---

## How to read this survey (and how to present it)

This is organised **backwards from the system we are building.** Each
section states one thing our product does, then the papers that show the
research community either does not do it, or does it under assumptions a
real desktop user cannot satisfy.

That ordering is deliberate and worth saying out loud in the video: every
gap listed here is one **we actually hit while building**, and most come
with a number we measured ourselves. This is not a survey of interesting
open problems — it is the evidence that the problems we solved were real.

**21 papers.** The single most important one is P1.

---

## P1. The nearest prior art — and where it stops

### Tracking Virtual Meetings in the Wild: Re-identification in Multi-Participant Virtual Meetings
Perl, Leshem, Franko & Goldman (Novacy), ECCV 2024 Workshop.
https://arxiv.org/abs/2409.09841

**This is the closest published work to our system, and it validates our
problem framing.** It takes the identical input we do: "the most general
form of video recording, usually consisting of a grid of participants
from a single video source with no metadata on participant locations."
It confirms that conventional trackers fail here because tiles jump
around rather than moving smoothly, and reports a ~95% error reduction
over YOLO-based tracking baselines.

**What it does:** detect and re-identify *how many unique people* are in
the meeting (YOLO+StrongSORT → MTCNN → FaceNet, merged across "scenes").
Its headline metric is K, the participant count, MAE 0.2.

**Where it stops, and we continue — four gaps, all ours:**

1. **No audio whatsoever.** It never links a face to a voice, because it
   never processes speech. Our entire speaker↔face linking problem does
   not exist in their formulation.
2. **Screen-sharing is named as a problem, never solved.** They write
   that "every time there is a change in participants or screen sharing,
   the gallery view grid reshuffles, breaking the continuous motion" —
   it is a nuisance to be survived. We *detect* it and use it (§4).
3. **Per-frame exclusivity is an assumption; we make it a mechanism.**
   They assume "all attendees appear once per frame." We enforce that at
   assignment time — and measured what happens when you don't: one
   identity matched **607 times across 299 frames (203%)**, because
   greedy per-face matching let several people collapse into one ID (§2).
4. **Not real-time.** Their own limitations section calls real-time an
   open direction. Our fast lane runs live (§5).

Also useful to us: they state "to the best of our knowledge there are no
open-source benchmarks available" for this task, and could only use a
proprietary dataset. That independently corroborates our own finding
that AMI cannot validate the vision half of this problem (§7).

---

## §2. Turning face embeddings into stable per-person identity

**What we built:** a `PERSON_XX` registry with per-frame *exclusive*
assignment — all faces in a frame are embedded, then assigned together by
globally-best matching with each identity usable at most once, plus a
confidence gate so uncertain matches resolve without dragging an
identity's reference embedding.

**The gap:** the embedding literature gives excellent *distances* and is
largely silent on the *assignment* step that a multi-person frame forces.

### P2. FaceNet: A Unified Embedding for Face Recognition and Clustering
Schroff, Kalenichenko & Philbin, CVPR 2015. https://arxiv.org/abs/1503.03832
Our embedding model. Defines the compact 128-D space where distance means
similarity — but recognition/verification is framed one face at a time.
**Our measured failure:** matching independently let two different people
in the same frame both resolve to one identity (the 203% above), and
because the reference is a running average it then drifted into a blend
that attracted everyone else.

### P3. BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs
Bazarevsky et al., 2019. https://arxiv.org/abs/1907.05047
Our detector, chosen for CPU real-time.
**Our measured limit:** it is a *short-range* model. Against AMI's room
camera (352×288, four distant people) we measured **0.02 faces per frame —
177 of 180 frames found nothing.** Video-call grids sit inside its design
envelope; room cameras do not. Worth stating as a scope boundary, not
hidden as a weakness.

### P4. Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs
Kartynnik, Ablavatski, Grishchenko & Grundmann, 2019.
https://arxiv.org/abs/1907.06724
Supplies the 468-point mesh and head transform we derive yaw/pitch from.

---

## §3. Linking a voice to a face by reading the platform's own UI

**What we built:** instead of inferring who is speaking, we detect Google
Meet's active-speaker highlight — a pale-blue ring around the speaking
tile — and assign it to whichever face sits inside it, then vote per
diarized turn with a binomial significance test against chance.

**The gap, and our strongest novelty claim.** Active speaker detection is
a mature field, but every method below *infers* speaking from
audio-visual evidence, and all of them assume **cropped face tracks from
source video**. Nobody reads the conferencing interface's own indicator —
which is the one piece of ground truth the platform renders for free.

### P5. AVA-ActiveSpeaker: An Audio-Visual Dataset for Active Speaker Detection
Roth et al., ICASSP 2020. https://arxiv.org/abs/1901.01342
Defines the task and benchmark. Input is labelled face tracks.

### P6. Is Someone Speaking? Long-term Temporal Features for Audio-visual ASD (TalkNet)
Tao et al., ACM MM 2021. https://arxiv.org/abs/2107.06592
The strong audio-visual baseline: cross-attention over audio and face
crops. Excellent — and unavailable to us, since we have a screen
recording of a UI, not per-participant streams.

### P7. Blendshapes GHUM: Real-time Monocular Facial Blendshape Prediction
Grishchenko et al., 2023. https://arxiv.org/abs/2309.05782
Supplies `jawOpen`, which we used as our first (inference-based) linking
signal — the lightweight stand-in for full ASD.
**Our measured failure, and the reason we switched:** one participant's
jawOpen range was **0.068 against another's 0.272** — noise, not signal.
The linker then pointed the second speaker at the *first speaker's face*.
We tested crop resolution as the cause and **ruled it out** (upscaling
changed the range by nothing; MediaPipe resizes internally). Blendshapes
are validated for animation fidelity, not as a speaking-activity signal.
Measured head-to-head, the UI border beat it: correct attribution where
jawOpen was wrong, with roughly double the separation margin.

### P8. Computer-vision based attention monitoring for online meetings
Dacayan, Kwak & Zhang, PRAI 2022. IEEE.
### P9. Towards automatic detection of participant attention in virtual meetings
Teka & Shastri, CSCE 2023. IEEE.
The two closest works on monitoring online-meeting participants (both
cited by P1 as the state of this niche). They extract video-feed windows
and track eye gaze. P1 notes they struggle when participants share a
physical location or move non-linearly in the grid. Neither reads UI
affordances, and neither addresses the camera-off case.

---

## §4. Detecting screen-share periods so attention isn't measured when it can't be

**What we built:** a detector that spots screen-sharing from the *layout
change* — during a share, tiles collapse into a narrow strip and shrink —
using two geometric features. Measured **100% accuracy on 368 samples**
of a real 30-minute meeting, recovering the window as 565–1155s against a
true 565–1150s. Engagement is then excluded for those periods and the
report says so.

**The gap:** screen sharing is treated as noise to be survived, or
ignored entirely. We could find no work that detects it in order to
*suspend* attention measurement.

- **P1 (Perl et al.)** names grid reshuffling from screen sharing as a
  tracking hazard, and does not detect it.

### P10. Glass Chirolytics: Reciprocal Compositing and Shared Gestural Control for Face-to-Face Collaborative Visualization at a Distance
2026. https://www.alphaxiv.org/abs/2603.05864
Directly states the problem we act on: in videoconference conversations
involving screen sharing, "nonverbal communication goes largely ignored."
They address it by redesigning the interface. We address it by detecting
the period and declining to report a number for it.

**Why this matters, in one number:** in our own test, the same meeting
reads **57.5% engagement without excluding the share and 100% with it.**
A ten-minute presentation was making an attentive room look half
checked-out.

---

## §5. A live transcript that keeps up, and a vision report that follows later

**What we built:** a two-lane architecture. The fast lane does audio-only
15-second chunks with per-speaker colours, live. The slow lane runs the
full vision pipeline afterwards on a recording of the same session.

**The gap:** streaming diarization research optimises latency for the
diarization component; nobody addresses the *product* consequence that
vision is too slow to be live while text must be.

### P11. Overlap-aware low-latency online speaker diarization
Coria, Bredin, Ghannay & Rosset, ASRU 2021. https://arxiv.org/abs/2109.06483
The principled streaming solution (500 ms rolling buffer).
**Our different constraint, with a measurement:** we chose chunked
re-diarization, and can justify the chunk size empirically — diarization
needs enough context to hear a speaker change at all. At 10-second chunks
only **2 of 4** chunks separated two speakers; at 15 seconds, **2 of 2**.
That latency/accuracy floor is a concrete, reportable finding.

### P12. pyannote.audio: Neural Building Blocks for Speaker Diarization
Bredin et al., ICASSP 2020. https://arxiv.org/abs/1911.01255
Our diarization library. Evaluated on close-talking microphone corpora;
we feed it one mixed WASAPI loopback stream of already-compressed
conference audio, which nothing in the literature characterises.

### P13. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)
Radford et al., 2022. https://arxiv.org/abs/2212.04356
Our ASR backbone.
**Our observed problem:** the paper does not address hallucination on
silence. We watched Whisper invent a complete, fluent sentence from a
near-silent chunk — hence our RMS silence gate before transcription.

### P14. ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation
Desplanques, Thienpondt & Demuynck, Interspeech 2020.
https://arxiv.org/abs/2005.07143
Behind our voice-identity registry (`VOICE_XX` stable across chunks).
**Our measured limit:** built for *verification* with clean enrolment
audio; we use it for *open-set online enrolment* from seconds of
conference audio, where we measured same-speaker and different-speaker
distance distributions genuinely overlapping.

---

## §6. Reporting that abstains instead of accusing

**What we built:** `video_coverage_pct` per participant — the share of
sampled frames we could actually see them — and refusal to report an
engagement figure below a coverage floor. "Camera off" must never read as
"not paying attention."

**The gap:** engagement research assumes the face is there. When evidence
is incomplete, the field's instinct is to *impute*; ours is to *abstain*.

### P15. PriorNet: Prior-Guided Engagement Estimation from Face Video
2026. https://www.alphaxiv.org/abs/2605.03615
The most direct contrast available. It opens by naming our exact problem
— "engagement estimation from face video remains challenging because
facial evidence is often incomplete" — and responds with priors to
estimate anyway. We respond by declining to output a number. Both are
defensible; ours is the right default when a real person's reputation is
downstream of the answer.

### P16. DAiSEE: Towards User Engagement Recognition in the Wild
Gupta, D'Cunha, Awasthi & Balasubramanian, 2016. https://arxiv.org/abs/1609.01885
The canonical engagement dataset (9,068 clips).
**Gap:** one webcam, one person, facing the camera. A meeting grid is many
small tiles and people legitimately look away at shared content, so
labels trained on single-user e-learning footage do not transfer.

### P17. Multimodal Engagement Analysis from Facial Videos in the Classroom
Sümer et al., 2021. https://arxiv.org/abs/2101.04215
Closest prior art for engagement of *several* people from video.
**Gap:** classroom cameras, stable seating, everyone visible. No treatment
of a participant whose camera is simply off — which in a video call is
routine and, we argue, the most consequential case to get right.

### P18. Private Eyes, They See Your Every Move: Workplace Surveillance and Worker Well-Being
Siegel, König & Lazar, 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11300163/
**The paper that most shaped our design.** Monitoring harms well-being and
provokes anticipatory conformity. This is the justification for abstention
as a *design principle* rather than a nicety: a tool that reports
engagement must be able to say "I could not see them."

### P19. Nonverbal Mechanisms Predict Zoom Fatigue
Fauville, Luo, Queiroz, Bailenson & Hancock, 2021. https://ssrn.com/abstract=3820035
Evidence that videoconferencing distorts nonverbal behaviour — gaze in a
grid does not mean what gaze means face to face. Positions our work as
needing video-call-specific methods, and warns against over-reading gaze.

---

## §7. What a meeting produces, and what breaks on the way there

**What we built:** an LLM chain for decisions/action items/pending topics
that is fed only *identified* speakers, and skips entirely when the
attributable transcript is too thin.

**The gap:** summarization research evaluates on gold human transcripts;
real systems consume ASR plus diarization errors, and the errors compound
into confident, named fabrications.

### P20. QMSum: A New Benchmark for Query-based Multi-domain Meeting Summarization
Zhong et al., NAACL 2021. https://arxiv.org/abs/2104.05938
Establishes meeting summarization as its own task.
**Our observed compounding failure:** audio from a video played during a
meeting became extra "speakers", and the LLM turned their words into
fabricated *decisions attributed to real participants by name*. Fixed by
excluding unidentified speakers from the chain — a failure mode invisible
when you evaluate on gold transcripts.

### P21. Summaries, Highlights, and Action Items: Design, implementation and evaluation of an LLM-powered meeting recap system
Asthana et al., 2023/2024. https://arxiv.org/abs/2307.15793
The closest system-level prior art, user-evaluated, hallucination
acknowledged. **Text-only** — no notion of who was visually present, who
had their camera off, or whether anyone was attending. That axis is ours.

### P22. The AMI Meeting Corpus: A Pre-announcement
Carletta et al., MLMI 2005. https://link.springer.com/chapter/10.1007/11677482_3
100 hours of annotated multimodal meetings — our only independent ground
truth, used to compute a real Diarization Error Rate rather than eyeball
our own clips.
**What using it taught us:** AMI's video is a single room camera our
detector cannot use (see P3). **AMI can validate our audio half and cannot
validate our vision half.** P1 reports the same absence of benchmarks
independently. That is a genuine finding about this research area.

### P23. Automatic nonverbal analysis of social interaction in small groups: A review
Gatica-Perez, Image and Vision Computing 2009.
https://www.idiap.ch/~gatica/publications/Gatica-ivc09.pdf
The foundational survey establishing that nonverbal cues — speaking time,
attention, interruptions — carry real information about participation and
dominance. This is the academic answer to "isn't the vision part a
gimmick?": no, and here is the literature that says so.

---

## The gap statement, for the video (read this almost verbatim)

> Meeting analysis splits into two literatures that never meet. On the
> audio side, diarization and ASR are mature, but assume clean
> per-speaker microphones. On the visual side, active speaker detection
> and engagement estimation are mature, but assume cropped
> per-participant video and a single user facing a webcam.
>
> One recent paper — Perl et al. at ECCV 2024 — takes our exact input, a
> screen-recorded meeting grid, and shows conventional tracking fails on
> it. But it uses no audio at all, and stops at counting unique
> participants.
>
> So nobody addresses what an actual user has: **one screen recording of
> a conferencing grid, several people, some with cameras off, someone
> screen-sharing, on a laptop with no GPU.**
>
> Our contribution is a system built for exactly those constraints, plus
> three things that fall out of taking them seriously. We **read the
> platform's own active-speaker indicator** instead of inferring who is
> talking. We **detect screen-sharing** and stop measuring attention
> during it. And we **abstain** — reporting how much of each person we
> could actually see, so "camera off" is never reported as "not paying
> attention."

---

## Verification note

P1 was read in full. The remaining arXiv entries were located by live
search and their IDs resolve to the stated papers. Before submitting,
**open each link and confirm author and year** — two minutes, and a wrong
citation in a review is expensive. Three to check:
- **P8 and P9** are IEEE conference papers without open arXiv copies;
  they are cited here as they appear in P1's reference list. Confirm the
  full citation via IEEE Xplore or your library.
- **P21** carries a 2307 arXiv ID (July 2023) but is often cited as 2024
  after revision — decide which year to use.
