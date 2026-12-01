"""The aggregator -- merges audio + video + LLM signals into one
structured MeetingReport.

Deliberately doesn't call the LLM chain itself (decisions/action_items/
pending_topics arrive as plain arguments, already-extracted) -- keeps
this function a pure "merge what you're given" step, testable without
needing an API key, matching how it was first built (CV/audio proved
out fully on its own before the LLM chain existed at all). main.py is
what actually calls llm/decisions.py, action_items.py, summary.py and
passes the results in here.

Per-person identity for interruptions/speaking-time comes from
main.py's speaker-to-face linking (see main.py's own docstring) --
already resolved there, not something this function needs to handle.
Engagement stays one room-wide percentage rather than per-person, since
linking a specific engagement observation to a specific speaker turn
would need the same active-speaker-detection problem solved for
*engagement* specifically, which hasn't been attempted.

video_coverage_pct exists to stop the report making an accusation it has
no evidence for. Engagement is measured from head pose, which requires a
visible face; a participant with their camera off produces no
observations at all. Without a coverage figure alongside it, "no
engagement data" is indistinguishable from "disengaged" to whoever reads
the report -- and telling a manager that someone was inattentive when in
fact their camera was simply off is the single worst thing this tool
could do. Coverage makes the absence explicit and attributable, so a low
engagement reading can be judged against whether we could see the person
at all.

Deliberately NOT split into "camera off" vs "off-screen" vs "detection
failed": all three look identical from here (no face found in the tile),
and guessing between them would be inventing a cause. See EDGE_CASES.md
B1/B3/B5 -- those are three genuinely different situations that produce
byte-identical evidence.
"""

from pydantic import BaseModel

# Below this coverage, we have too few face observations to say anything
# about a person's attention, so engagement for them is reported as
# unavailable rather than as a number computed from a handful of frames.
# Set by reasoning, not measurement: one in five sampled frames is the
# point below which a percentage stops being a summary and starts being
# an anecdote. Worth revisiting once the friends-session recordings give
# real camera-off footage to check it against.
MIN_COVERAGE_FOR_ENGAGEMENT = 20.0

# A face seen in fewer than this share of frames isn't reported as a
# participant of its own. Guards against phantom people: a face appearing
# briefly in a played video, or a one-off false positive, would otherwise
# be listed alongside real attendees. Anyone who actually speaks is always
# reported regardless of coverage -- this gate only applies to people we
# know solely from vision.
MIN_COVERAGE_TO_REPORT = 10.0


class ParticipantStats(BaseModel):
    name: str
    participant_id: str | None = None
    speaking_time_seconds: float = 0.0
    participation_pct: float = 0.0
    interruptions_made: int = 0
    interruptions_received: int = 0
    engagement_pct: float | None = None  # per-person -- None until speaker/face linking exists
    # % of sampled video frames this person's face was visible in. None
    # means vision never ran (audio-only path), which is different from
    # 0.0, meaning vision ran and never saw them. See module docstring.
    video_coverage_pct: float | None = None
    # True when we can't honestly report engagement for this person
    # because we could barely see them. Precomputed here rather than left
    # to each renderer to re-derive from the threshold.
    engagement_unavailable: bool = False


class PresentParticipant(BaseModel):
    """Someone seen in the meeting, from reading the interface itself.

    Separate from ParticipantStats on purpose. ParticipantStats is what
    we MEASURED (speaking time, attention); this is who was THERE. They
    differ, and the difference is informative: on a real 4-person call
    the audio could only separate 2 voices, and a report that silently
    listed 2 participants would have been wrong about the meeting rather
    than honest about its own limits."""
    name: str | None = None
    camera_on: bool | None = None
    is_presenting: bool = False


class MeetingReport(BaseModel):
    duration_seconds: float
    face_associations: list[dict] = []
    # Who was in the meeting, read from the interface. Empty when the
    # roster could not be read -- the pipeline predates it and works
    # without it.
    present: list[PresentParticipant] = []
    participants: list[ParticipantStats]
    # Room-wide, not per-person (see module docstring), and computed with
    # screen-share periods EXCLUDED -- see presentation_windows.
    overall_engagement_pct: float | None = None
    # [(start, end), ...] seconds where someone was screen-sharing. During
    # a share the video tiles collapse to a strip and head-pose becomes
    # unreliable, so engagement measured then isn't missing -- it's wrong,
    # and wrong in one direction (people are looking at shared content,
    # not their camera). Averaging it in would drag a whole meeting's
    # engagement down and read as a distracted room.
    presentation_windows: list[tuple[float, float]] = []
    transcript: str
    summary: str = ""
    findings_status: str = 'machine_generated_unreviewed'
    claim_evidence: list[dict] = []
    withheld_claims: list[dict] = []
    analysis_warnings: list[str] = []
    # True when the participant table almost certainly reflects a
    # speaker-face linking failure rather than reality -- see build_report.
    linking_suspect: bool = False
    decisions: list[str] = []
    action_items: list[dict] = []
    pending_topics: list[str] = []


def build_report(
    transcript_text: str,
    diarization_turns: list[dict],
    interruption_counts: dict[str, dict],
    engagement_observations: list[dict],
    speaker_names: dict[str, str] | None = None,
    duration_seconds: float | None = None,
    decisions: list[str] | None = None,
    action_items: list[dict] | None = None,
    pending_topics: list[str] | None = None,
    video_coverage: dict[str, float] | None = None,
    presentation_windows: list[tuple[float, float]] | None = None,
    engagement_by_person: dict[str, list[dict]] | None = None,
    present: list[dict] | None = None,
    summary: str = "",
    analysis_warnings: list[str] | None = None,
) -> MeetingReport:
    """video_coverage: {person_id: pct of sampled frames their face was
    visible}, from speaker_face_linking.link_speakers_to_faces. Optional
    -- omitting it keeps the previous behaviour exactly, with every
    participant's video_coverage_pct left as None (unknown), which is
    what the audio-only paths want."""
    speaker_names = speaker_names or {}

    presentation_windows = presentation_windows or []

    def _during_share(obs) -> bool:
        t = obs.get("timestamp")
        if t is None:
            return False
        return any(a <= t <= b for a, b in presentation_windows)

    engagement_by_person = engagement_by_person or {}

    # Per-person engagement, computed with the SAME screen-share exclusion
    # as the room-wide figure. Previously engagement came from a separate
    # pass that had no idea who anyone was, so it could only ever be one
    # room-wide number -- and it saw roughly half the participants.
    per_person_engagement: dict[str, float | None] = {}
    for person_id, series in engagement_by_person.items():
        usable = [e for e in series if not _during_share(e)]
        per_person_engagement[person_id] = (
            round(100 * sum(1 for e in usable if e["engaged"]) / len(usable), 1) if usable else None
        )

    # Prefer the identity-linked observations when we have them: same
    # data the per-person figures come from, so the headline number and
    # the per-person rows can never disagree.
    if engagement_by_person:
        engagement_observations = [e for series in engagement_by_person.values() for e in series]

    speaking_time: dict[str, float] = {}
    for turn in diarization_turns:
        speaking_time[turn["speaker"]] = speaking_time.get(turn["speaker"], 0.0) + (
            turn["end"] - turn["start"]
        )
    total_speaking = sum(speaking_time.values()) or 1.0

    participants = []
    for speaker_id, seconds in speaking_time.items():
        counts = interruption_counts.get(
            speaker_id, {"interruptions_made": 0, "interruptions_received": 0}
        )
        # A speaker with no coverage entry was never matched to a face, and
        # that is NOT the same as "was not on camera" -- we simply don't
        # know. Recording 0.0 here would assert absence we have no evidence
        # for, which is the exact error this whole field exists to prevent.
        # Confirmed on a real 2-person recording: both faces were detected
        # at 58% coverage, but only one of three diarized speakers linked,
        # so the other two would have been reported "not on camera" while
        # sitting visibly on screen. None + engagement_unavailable is the
        # honest encoding: can't measure, and can't say why.
        coverage = video_coverage.get(speaker_id) if video_coverage is not None else None
        unavailable = (coverage is None or coverage < MIN_COVERAGE_FOR_ENGAGEMENT
                       or per_person_engagement.get(speaker_id) is None)
        participants.append(
            ParticipantStats(
                name=speaker_names.get(speaker_id, speaker_id),
                participant_id=speaker_id,
                speaking_time_seconds=round(seconds, 1),
                participation_pct=round(100 * seconds / total_speaking, 1),
                interruptions_made=counts["interruptions_made"],
                interruptions_received=counts["interruptions_received"],
                video_coverage_pct=coverage,
                engagement_unavailable=unavailable,
                engagement_pct=None if unavailable else per_person_engagement.get(speaker_id),
            )
        )

    # People we saw but never heard. Without this they'd be missing from
    # the report entirely, since participants were previously derived only
    # from diarization -- a silent attendee simply didn't exist. That's the
    # wrong default for a tool whose stated job is covering *everyone* in
    # the meeting, and "attended but said nothing" is itself a finding.
    if video_coverage:
        for person_id, coverage in video_coverage.items():
            if person_id in speaking_time or coverage < MIN_COVERAGE_TO_REPORT:
                continue
            participants.append(
                ParticipantStats(
                    name=speaker_names.get(person_id, person_id),
                    participant_id=person_id,
                    speaking_time_seconds=0.0,
                    participation_pct=0.0,
                    video_coverage_pct=coverage,
                    engagement_unavailable=(coverage < MIN_COVERAGE_FOR_ENGAGEMENT or per_person_engagement.get(person_id) is None),
                    engagement_pct=(
                        None if coverage < MIN_COVERAGE_FOR_ENGAGEMENT
                        else per_person_engagement.get(person_id)
                    ),
                )
            )

    # Faces we saw the whole meeting but linked to no voice, at the same
    # time as voices we linked to no face, is overwhelmingly one thing:
    # speaker-face linking failed, not a room containing both a silent
    # attendee and a disembodied speaker. Say so, rather than letting the
    # table imply someone sat through the meeting without a word.
    unmatched_speakers = [p.name for p in participants if p.video_coverage_pct is None and video_coverage]
    silent_but_visible = [p.name for p in participants if p.speaking_time_seconds == 0.0 and p.video_coverage_pct]
    linking_suspect = bool(unmatched_speakers and silent_but_visible)

    measurable = [o for o in engagement_observations if not _during_share(o)]
    if measurable:
        engaged_count = sum(1 for o in measurable if o["engaged"])
        overall_engagement_pct = round(100 * engaged_count / len(measurable), 1)
    else:
        # Either no observations at all, or every one of them fell inside a
        # screen-share. Reporting None is right in both cases: we have no
        # engagement figure we'd stand behind.
        overall_engagement_pct = None

    if duration_seconds is None:
        duration_seconds = max((t["end"] for t in diarization_turns), default=0.0)

    return MeetingReport(
        duration_seconds=round(duration_seconds, 3),
        present=[PresentParticipant(**p) for p in (present or [])],
        participants=participants,
        overall_engagement_pct=overall_engagement_pct,
        transcript=transcript_text,
        summary=summary,
        analysis_warnings=analysis_warnings or [],
        linking_suspect=linking_suspect,
        presentation_windows=presentation_windows,
        decisions=decisions or [],
        action_items=action_items or [],
        pending_topics=pending_topics or [],
    )
