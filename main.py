"""Orchestrates the full pipeline, end to end, on one recording.

transcribe -> diarize -> link speakers to faces -> interruptions ->
engagement -> LLM chain (decisions/action-items/pending-topics) ->
aggregate into one MeetingReport.

The LLM chain is 3 independent calls (llm/decisions.py, action_items.py,
summary.py), each already schema-validated with its own retry logic
(see llm/client.py) -- if any of the three fails twice in a row (and
its Groq fallback also fails), it returns None here, and that field is
left empty in the final report rather than crashing the whole run.
"manual review needed" in that case, not a silent wrong answer.

Participants are keyed by PERSON_XX (face identity), not SPEAKER_XX
(diarization). Reason: PERSON_XX is assigned by the order faces first
appear on screen, which is deterministic for a given video + code --
SPEAKER_XX comes from pyannote's internal clustering, which can label
the same two real voices in a different order between runs/environments
(confirmed: local CPU vs. Colab GPU produced swapped labels on an
identical clip). PERSON_XX is the more stable identity to report against.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __name__ == '__main__' and hasattr(sys.stdout, 'reconfigure'):
    # LLM output and participant names can contain Unicode outside Windows cp1252.
    sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')

sys.path.insert(0, str(Path(__file__).parent / "audio"))
sys.path.insert(0, str(Path(__file__).parent / "vision"))
sys.path.insert(0, str(Path(__file__).parent / "aggregator"))
sys.path.insert(0, str(Path(__file__).parent / "llm"))
sys.path.insert(0, str(Path(__file__).parent / "output"))

from action_items import extract_action_items  # noqa: E402
from combined import extract_all  # noqa: E402
from align_transcript import assign_speakers_to_segments  # noqa: E402
from build_report import build_report  # noqa: E402
from decisions import extract_decisions  # noqa: E402
from diarize import diarize  # noqa: E402
from engagement import analyze_engagement  # noqa: E402
from interruptions import find_interruptions, summarize as summarize_interruptions  # noqa: E402
from presentation import detect_presentation_windows, total_seconds  # noqa: E402
from roster import match_roster_to_people, read_roster_from_video  # noqa: E402
from report_generator import generate_report  # noqa: E402
from speaker_face_linking import link_speakers_to_faces  # noqa: E402
from summary import extract_pending_topics, extract_summary  # noqa: E402
from transcribe import transcribe  # noqa: E402


# Below this many words in the identified-speaker transcript, the LLM
# chain is skipped entirely. All three prompts already say "return an
# empty list if none", but instructing a model not to invent structure
# is not the same as not asking it: given three or four words and a
# schema with a list in it, the pressure is toward filling that list.
# The transcript can legitimately be near-empty -- a very short meeting,
# or one where everything audible came from unidentified speakers and
# was filtered out (see _build_chat_transcript's only_identified) -- and
# "insufficient content" is the honest output there, not a summary
# conjured from nothing. It also saves three API calls that had nothing
# to work with.
MIN_TRANSCRIPT_WORDS = 20


class _Stage:
    """Minimal timer context manager -- records one pipeline stage's
    elapsed wall-clock time into a shared dict, keyed by label. See
    run()'s _stage() for why this was added."""

    def __init__(self, label: str, sink: dict[str, float]):
        self.label = label
        self.sink = sink

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, *exc_info):
        self.sink[self.label] = time.time() - self._start
        return False


def _build_chat_transcript(
    transcript_result: dict,
    diarization_turns: list[dict],
    participant_names: dict[str, str] | None,
    only_identified: bool = False,
) -> str:
    """Speaker-labeled transcript ("PERSON_02: text", one line per turn),
    used both as the LLM chain's input (so it can actually attribute
    action items to the right owner -- the flat transcript alone can't)
    and as the report's stored transcript (more useful to a human reader
    than one undifferentiated wall of text).

    only_identified: drops any line whose speaker is still a raw
    SPEAKER_XX label (i.e. speaker_face_linking.py never found a
    confident face match for them -- see its MIN_CORRELATION). Confirmed
    necessary on real data: a played video's own voices, left unmapped by
    that threshold fix, were still getting fed to the LLM chain as if
    they were real participants, producing fabricated "decisions"/"action
    items" under an anonymous SPEAKER_XX label -- better than corrupting
    a real person's identity, but still not something to present as a
    real commitment. The full (non-filtered) transcript is still what
    gets stored in the report, so a human reviewer can see everything;
    only the LLM chain's input is filtered."""
    participant_names = participant_names or {}
    segments = assign_speakers_to_segments(transcript_result, diarization_turns)

    lines = []
    for seg in segments:
        if not seg["text"]:
            continue
        speaker = seg["speaker"] or "UNKNOWN_SPEAKER"
        if only_identified and speaker.startswith(("SPEAKER_", "UNKNOWN_")):
            continue
        label = participant_names.get(speaker, speaker)
        lines.append(f"[{seg['start']:.2f}–{seg['end']:.2f}s] {label}: {seg['text']}")
    return "\n".join(lines)


def run(
    video_path: str,
    participant_names: dict[str, str] | None = None,
    output_dir: str | None = None,
    face_registry: list[dict] | None = None,
    transcriber=None,
    speaker_link_sample_fps: float | None = None,
    progress=None,
):
    """face_registry: pass a list across multiple calls (live mode,
    one call per chunk) to keep PERSON_XX identity stable between
    chunks instead of each chunk re-registering faces from scratch.
    Defaults to None, i.e. today's single-file behavior, unchanged.

    transcriber: defaults to local Whisper (transcribe.py). Live mode
    passes transcribe_groq (audio/transcribe_groq.py) instead -- local
    Whisper measured ~4x slower than real time on this machine (see
    PROGRESS.md), which would make live mode fall further behind with
    every chunk. Upload mode keeps local Whisper by default, where
    processing time isn't time-sensitive.

    speaker_link_sample_fps: defaults to None, i.e. speaker_face_linking's
    own default (1 sample/sec). Measured at ~267s of a ~846s total chunk
    run -- the single largest local-CPU cost after diarization, since it
    calls DeepFace on every detected face in every sampled frame. Live
    mode passes a lower value to cut that cost, trading some correlation-
    matching resolution for speed. Upload mode keeps full resolution,
    processing time isn't time-sensitive."""
    # Default to Groq-hosted Whisper when a key is present, falling back
    # to local Whisper otherwise. Local Whisper measured ~4x SLOWER than
    # real time on this machine, so a 6-minute meeting spends ~24 minutes
    # transcribing before anything else starts -- which is most of the
    # report budget, spent on the one stage we can make nearly free.
    # Measured alternative: Groq transcribed a 3-minute slice in 4.4s
    # (~40x real time).
    #
    # Falls back silently rather than failing: no key, or no network, and
    # the pipeline still completes -- just slowly. A missing API key must
    # not be the difference between a report and no report.
    deepgram_active = False
    if transcriber is None:
        # Load .env here: the key lives there, and this check happens
        # before transcribe_groq (which loads it itself) is imported.
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except Exception:
            pass

        if os.environ.get("DEEPGRAM_API_KEY"):
            # Deepgram returns transcription AND diarization in one call,
            # which lets the pyannote stage be skipped entirely below --
            # measured at ~19 minutes for a 6-minute meeting, the single
            # largest cost left in the pipeline.
            try:
                from transcribe_deepgram import transcribe_and_diarize

                transcriber = transcribe_and_diarize
                deepgram_active = True
                print("      (using Deepgram -- transcription + diarization in one pass)")
            except Exception as e:
                print(f"      (Deepgram unavailable: {e} -- falling back)")
        if transcriber is None and os.environ.get("GROQ_API_KEY"):
            try:
                from transcribe_groq import transcribe_groq

                transcriber = transcribe_groq
                print("      (using Groq-hosted Whisper)")
            except Exception as e:
                print(f"      (Groq unavailable: {e} -- falling back to local Whisper)")
                transcriber = transcribe
        if transcriber is None:
            print("      (no GROQ_API_KEY -- using local Whisper, roughly 4x slower than real time)")
            transcriber = transcribe
    run_start = time.time()
    stage_times: dict[str, float] = {}

    # Optional progress callback: progress(label, done, total). Exists so
    # the app can show which stage is running rather than an unexplained
    # spinner -- a 10-minute wait with visible stages reads as working,
    # the same wait behind a blank bar reads as hung.
    stages = ["Transcribing", "Identifying speakers", "Matching speakers to faces",
              "Measuring engagement", "Detecting screen shares", "Extracting decisions",
              "Building report"]

    def _report(label: str) -> None:
        if progress is not None:
            try:
                progress(label, stages.index(label) if label in stages else 0, len(stages))
            except Exception:
                pass  # a broken UI callback must never break the analysis

    def _stage(label: str):
        """Context-manager-ish timer: prints the stage label, then its
        elapsed time once the `with` block exits. Added specifically to
        find out where per-chunk time actually goes in live mode -- local
        Whisper's ~4x-slower-than-real-time cost was known, but the
        remaining stages (diarization, engagement, face linking) had never
        been measured in isolation, and guessing which one to optimize
        next without this would just be guessing."""
        return _Stage(label, stage_times)

    _report("Transcribing")
    print("[1/5] Transcribing audio (Whisper)...")
    with _stage("transcribe"):
        try:
            transcript_result = transcriber(video_path)
        except Exception as e:
            # A fallback that only exists on paper isn't one -- see the
            # Groq fallback that sat dead for weeks (PROGRESS.md,
            # 2026-09-22) because it was never exercised. Deepgram is
            # a live network call to a paid API (bad/expired key,
            # exhausted balance, an outage) and this stage had no
            # fallback of its own despite Groq/local Whisper already
            # being right here. Falls through the same selection order
            # used when no Deepgram key exists at all.
            if not deepgram_active:
                raise
            print(f"      (Deepgram failed: {e} -- falling back)")
            deepgram_active = False
            transcriber = None
            if os.environ.get("GROQ_API_KEY"):
                try:
                    from transcribe_groq import transcribe_groq

                    transcriber = transcribe_groq
                    print("      (using Groq-hosted Whisper)")
                except Exception as e2:
                    print(f"      (Groq unavailable: {e2} -- falling back to local Whisper)")
            if transcriber is None:
                print("      (using local Whisper, roughly 4x slower than real time)")
                transcriber = transcribe
            transcript_result = transcriber(video_path)

    _report("Identifying speakers")
    if deepgram_active and transcript_result.get("turns"):
        # Already done: Deepgram diarized in the same request that
        # transcribed, so running pyannote here would redo ~19 minutes of
        # work to answer a question we already have an answer to.
        diarization_turns = transcript_result["turns"]
        print(f"[2/5] Speakers from Deepgram -- {len(diarization_turns)} turns, "
              f"{len({t['speaker'] for t in diarization_turns})} speaker(s)")
        stage_times["diarize"] = 0.0
    else:
        print("[2/5] Running diarization (pyannote)...")
        with _stage("diarize"):
            diarization_turns = diarize(video_path)

    # Retain provider evidence before resolving face identities. In particular,
    # Deepgram's turns belong to transcript_result and must not be mutated.
    raw_diarization_turns = [dict(turn) for turn in diarization_turns]
    _report("Matching speakers to faces")
    print("      Linking speakers to faces (mouth-movement correlation)...")
    link_kwargs = {"registry": face_registry}
    if speaker_link_sample_fps is not None:
        link_kwargs["sample_fps"] = speaker_link_sample_fps
    with _stage("speaker_face_linking"):
        link_result = link_speakers_to_faces(video_path, diarization_turns, **link_kwargs)
    speaker_to_person = link_result["mapping"]
    video_coverage = link_result["coverage"]
    print(f"      {speaker_to_person}")
    if video_coverage:
        print("      video coverage: " + ", ".join(f"{p}={c}%" for p, c in sorted(video_coverage.items())))

    # remap every turn from its (unstable) SPEAKER_XX to the correlated,
    # more stable PERSON_XX -- falls back to the original label if a
    # speaker had no confidently-linked face (e.g. camera off, or -- see
    # speaker_face_linking.py's MIN_CORRELATION -- audio from a played
    # video with no real face of its own)
    diarization_turns = [
        {**turn, "speaker": speaker_to_person.get(turn["speaker"], turn["speaker"])}
        for turn in raw_diarization_turns
    ]

    print("      Detecting interruptions...")
    with _stage("interruptions"):
        interruption_counts = summarize_interruptions(diarization_turns)

    _report("Measuring engagement")
    print("[3/5] Analyzing engagement (MediaPipe head-pose)...")
    # Head pose now comes from the SAME pass that identified the faces, so
    # every observation belongs to a known person. The old standalone
    # analyze_engagement() ran a second pass over the whole video with no
    # identity at all -- it could only produce one room-wide number, and
    # measured roughly half the participants because it skipped the
    # multi-scale detection the rest of the pipeline uses.
    engagement_by_person = link_result.get("engagement", {})
    engagement_observations = [e for series in engagement_by_person.values() for e in series]
    print(f"      {len(engagement_observations)} observations across "
          f"{len(engagement_by_person)} identified participant(s)")

    _report("Detecting screen shares")
    print("      Detecting screen-share periods...")
    with _stage("presentation"):
        presentation_windows = detect_presentation_windows(video_path)
    if presentation_windows:
        print(f"      {len(presentation_windows)} screen-share period(s), "
              f"{total_seconds(presentation_windows) / 60:.1f} min total -- "
              "engagement will be excluded for these")
    else:
        print("      none detected")

    print("      Reading the participant list from the screen...")
    with _stage("roster"):
        roster = read_roster_from_video(video_path)
    present = []
    if roster:
        present = [
            {"name": p.name, "camera_on": p.camera_on, "is_presenting": p.is_presenting}
            for p in roster.participants
        ]
        names = ", ".join(p["name"] or "unnamed" for p in present)
        print(f"      {len(present)} participant(s) present: {names}")

        # Put real names on the measured rows where the pairing is
        # unambiguous. match_roster_to_people refuses when it isn't --
        # a wrong name attached to attention statistics is worse than
        # no name.
        matched = match_roster_to_people(
            roster,
            link_result.get("positions", {}),
            link_result.get("frame_size", (0, 0)),
            coverage=video_coverage,
        )
        if matched:
            participant_names = {**(participant_names or {}), **matched}
            print(f"      named from the screen: {matched}")
        else:
            print("      (could not match names to faces unambiguously -- keeping PERSON_XX)")
        voices = len({t["speaker"] for t in diarization_turns})
        if len(present) > voices:
            # Worth saying out loud rather than silently reporting fewer
            # people than were in the room: on a real 4-person call the
            # audio separated only 2 voices, and both pyannote and
            # Deepgram agreed -- a limit of mixed loopback capture, not a
            # fact about who attended.
            print(f"      NOTE: {len(present)} people present but only {voices} "
                  "distinct voice(s) separable from the audio")
    else:
        print("      (roster unavailable -- continuing without it)")

    _report("Extracting decisions")
    print("[4/5] Running LLM chain (decisions, action items, pending topics)...")
    # speaker-labeled, not the flat Whisper text -- the LLM chain needs to
    # see who said what to attribute action items to the right owner.
    # Include camera-off/unmatched speakers. Prompts distinguish explicit
    # commitments from quoted media and do not invent names for unknown labels.
    transcript_text = _build_chat_transcript(transcript_result, diarization_turns, participant_names)
    # Lack of a face match does not imply lack of a meeting contribution.
    llm_transcript_text = transcript_text
    summary_text = ""
    analysis_warnings = list(link_result.get("warnings", []))
    if present and len(present) > len({t['speaker'] for t in diarization_turns}):
        analysis_warnings.append('Fewer speaker labels than attendees were recovered. Some attendees may have been silent, or diarization may have merged voices; speaker names and participation figures need review.')

    word_count = len(llm_transcript_text.split())
    if word_count < MIN_TRANSCRIPT_WORDS:
        print(
            f"      SKIPPED: only {word_count} attributable word(s) -- too little to extract "
            "decisions/action items/pending topics from. Reporting none rather than inventing them."
        )
        decisions_result = action_items_result = pending_result = None
        analysis_warnings.append('Insufficient transcript content for reliable summary and extraction.')
    else:
        # One call for all three extractions instead of three. Same
        # output, a third of the quota -- which matters because Gemini's
        # free tier allows 20 requests PER DAY across everything.
        print("      Extracting decisions, action items and pending topics...")
        with _stage("llm_chain"):
            combined = extract_all(llm_transcript_text)

        if combined is not None:
            summary_text = combined.summary
            decisions_result = type("R", (), {"decisions": combined.decisions})()
            action_items_result = type("R", (), {"action_items": combined.action_items})()
            pending_result = type("R", (), {"pending_topics": combined.pending_topics})()
        else:
            summary_result = extract_summary(llm_transcript_text)
            summary_text = summary_result.summary if summary_result else ""
            # Fall back to the three separate calls: a partial answer
            # beats none, and they fail independently.
            print("      combined extraction failed -- falling back to separate calls")
            with _stage("llm_decisions"):
                decisions_result = extract_decisions(llm_transcript_text)
            if decisions_result is None:
                print("      WARNING: decisions extraction failed -- left empty, manual review needed")
            with _stage("llm_action_items"):
                action_items_result = extract_action_items(llm_transcript_text)
            if action_items_result is None:
                print("      WARNING: action-item extraction failed -- left empty, manual review needed")
            with _stage("llm_pending_topics"):
                pending_result = extract_pending_topics(llm_transcript_text)
            if pending_result is None:
                print("      WARNING: pending-topics extraction failed -- left empty, manual review needed")
            if not summary_text or any(r is None for r in (decisions_result, action_items_result, pending_result)):
                analysis_warnings.append('One or more LLM extractions failed; manual review needed. Empty sections may be unavailable, not absent.')

    _report("Building report")
    print("[5/5] Building report...")
    with _stage("build_report"):
        report = build_report(
            transcript_text=transcript_text,
            diarization_turns=diarization_turns,
            interruption_counts=interruption_counts,
            engagement_observations=engagement_observations,
            speaker_names=participant_names,
            decisions=decisions_result.decisions if decisions_result else None,
            action_items=(
                [item.model_dump() for item in action_items_result.action_items] if action_items_result else None
            ),
            pending_topics=pending_result.pending_topics if pending_result else None,
            video_coverage=video_coverage,
            presentation_windows=presentation_windows,
            engagement_by_person=engagement_by_person,
            present=present,
            summary=summary_text,
            analysis_warnings=analysis_warnings,
        )

    if output_dir:
        print(f"      Writing report files to '{output_dir}'...")
        with _stage("write_report_files"):
            paths = generate_report(report, engagement_by_person, output_dir)
            evidence = {
                "transcription_backend": "Deepgram" if deepgram_active else getattr(transcriber, "__name__", "unknown"),
                "transcription": transcript_result,
                "raw_diarization_turns": raw_diarization_turns,
                "resolved_diarization_turns": diarization_turns,
                "face_mapping": speaker_to_person,
                "rejected_face_mapping": link_result.get("rejected_mapping", {}),
                "face_link_method": link_result.get("method"),
                "stage_seconds": stage_times,
            }
            (Path(output_dir) / "analysis_evidence.json").write_text(
                json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(f"      Wrote {paths['markdown']} and {paths['html']}")

    total = time.time() - run_start
    print(f"\n[TIMING] total {total:.1f}s -- " + ", ".join(f"{k}={v:.1f}s" for k, v in stage_times.items()))

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full meeting-analysis pipeline on a recording.")
    parser.add_argument("video_path")
    parser.add_argument(
        "--names",
        help='Optional PERSON_XX -> real name mapping as inline JSON, e.g. '
        '\'{"PERSON_00":"Alex","PERSON_01":"Sam"}\'. Windows/PowerShell quoting around '
        "embedded double-quotes is fragile -- prefer --names-file instead if this misbehaves.",
    )
    parser.add_argument(
        "--names-file",
        help="Optional path to a JSON file with the same PERSON_XX -> real name mapping -- "
        "avoids shell-quoting problems entirely, e.g. --names-file names.json",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to write report.md/report.html into. Defaults to 'reports/<video filename>'. "
        "Pass --no-report to skip file output entirely.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip writing report.md/report.html -- just print the MeetingReport JSON.",
    )
    args = parser.parse_args()

    if args.names_file:
        with open(args.names_file, encoding="utf-8") as f:
            participant_names = json.load(f)
    elif args.names:
        participant_names = json.loads(args.names)
    else:
        participant_names = None

    if args.no_report:
        output_dir = None
    elif args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = str(Path("reports") / Path(args.video_path).stem)

    report = run(args.video_path, participant_names=participant_names, output_dir=output_dir)

    print("\n--- MeetingReport ---\n")
    print(report.model_dump_json(indent=2))
