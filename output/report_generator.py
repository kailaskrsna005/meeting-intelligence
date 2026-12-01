"""Turns a MeetingReport into human-readable output: a self-contained
HTML file (charts embedded as base64, no external files to lose track
of) and a plain markdown file (text-only, easy to read/diff without a
browser). Both are built from the same MeetingReport the aggregator
already produces -- this module doesn't compute anything new, only
presents it.

Engagement is charted bucketed over time (room-wide, matching
build_report's overall_engagement_pct -- see that module's docstring
for why it's not per-person yet) from the raw observations
vision/engagement.py produces, since MeetingReport itself only keeps
the final aggregate percentage, not the time series.
"""

import base64
import io
import os
from html import escape
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_report import MeetingReport

ENGAGEMENT_BUCKET_SECONDS = 10.0


def findings_notice(report):
    if report.findings_status == 'human_reviewed':
        return 'Human-reviewed report. Review records approval, not independent verification of the meeting.'
    return ('DRAFT — machine-generated findings, not confirmed facts. Check decisions, task owners and dates. '
            'Source quotes locate transcript evidence; they do not prove the transcription or interpretation is correct.')


def evidence_rows(report):
    return [(f'{item["kind"]} {item["index"] + 1}',
             'Source located; unreviewed' if item.get('quotes') else 'No validated citation; unreviewed',
             '\n'.join(item.get('quotes', []))) for item in report.claim_evidence]


def _speaking_time_chart_png(report: MeetingReport) -> bytes | None:
    if not report.participants:
        return None
    names = [p.name for p in report.participants]
    seconds = [p.speaking_time_seconds for p in report.participants]

    fig, ax = plt.subplots(figsize=(6, max(2, 0.5 * len(names))))
    ax.barh(names, seconds, color="#4C72B0")
    ax.set_xlabel("Speaking time (seconds)")
    ax.set_title("Speaking Time by Participant")
    ax.invert_yaxis()
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()


def _engagement_chart_png(
    report: MeetingReport,
    engagement_by_person: dict[str, list[dict]] | None = None,
    bucket_seconds: float = ENGAGEMENT_BUCKET_SECONDS,
) -> bytes | None:
    """One row per participant, with screen-share periods shaded.

    Two bugs this replaces, both seen on a real report. The old chart was
    a single room-wide line, so a reader could not tell whether a dip was
    one distracted person or everyone. Worse, it plotted EVERY
    observation while the headline percentage EXCLUDED screen-share
    periods -- so a report showed peaks at 100% above a headline of 1.9%
    and looked broken. Shading the excluded periods makes the two agree
    by construction: what is shaded is what the number ignores.
    """
    if not engagement_by_person:
        return None

    people = [p for p in report.participants if not p.engagement_unavailable
              and p.video_coverage_pct is not None and p.video_coverage_pct >= 20
              and ((p.participant_id or p.name) in engagement_by_person or p.name in engagement_by_person)]
    if not people:
        return None

    rows = len(people)
    fig, axes = plt.subplots(rows, 1, figsize=(7, 1.55 * rows + 0.6), sharex=True, squeeze=False)

    for ax, person in zip(axes[:, 0], people):
        series = engagement_by_person.get(getattr(person, 'participant_id', None) or person.name,
                                          engagement_by_person.get(person.name, []))
        buckets: dict[int, list[bool]] = {}
        for obs in series:
            if any(a <= obs['timestamp'] <= b for a, b in report.presentation_windows):
                continue
            buckets.setdefault(int(obs["timestamp"] // bucket_seconds), []).append(obs["engaged"])

        xs = sorted(buckets)
        ax.plot([b * bucket_seconds for b in xs],
                [100 * sum(buckets[b]) / len(buckets[b]) for b in xs],
                marker="o", markersize=3, linewidth=1.4, color="#444444")

        for start, end in report.presentation_windows:
            ax.axvspan(start, end, color="#cccccc", alpha=0.45, linewidth=0)

        ax.set_ylim(-5, 105)
        ax.set_ylabel("%", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)

        label = person.name
        pct = getattr(person, "engagement_pct", None)
        if getattr(person, "engagement_unavailable", False):
            label += "  (not measurable)"
        elif pct is not None:
            label += f"  ({pct:.0f}% visually engaged)"
        ax.set_title(label, fontsize=10, loc="left")

    axes[-1, 0].set_xlabel("Time (seconds)", fontsize=9)
    if report.presentation_windows:
        fig.text(0.5, 0.005, "Shaded = screen share; attention not measured and excluded "
                             "from the figures above.", ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()


def _png_to_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _coverage_cell(p) -> str:
    """How a participant's on-camera coverage is shown in both renderers.

    Kept as one function so the markdown and HTML tables can't drift into
    describing the same number differently -- the whole point of the
    figure is that a reader interprets a low engagement score correctly,
    and that fails if the two reports word it differently."""
    if p.video_coverage_pct is None:
        # Two different unknowns. engagement_unavailable is what tells them
        # apart: set means vision DID run and still couldn't place this
        # person, unset means vision never ran at all. Neither may be
        # rendered as "not on camera" -- that claims evidence of absence
        # from an absence of evidence, which is the whole failure this
        # column exists to prevent.
        return "not matched to a face" if p.engagement_unavailable else "—"
    if p.video_coverage_pct == 0.0:
        return "no usable face samples"
    return f"{p.video_coverage_pct:.0f}%"


def _present_section(report: MeetingReport) -> list[str]:
    """Who was in the meeting, as read from the interface itself.

    Kept separate from the measured participant table because they
    answer different questions -- who was THERE versus what we could
    MEASURE. When they disagree, that gap is the honest headline: on a
    real 4-person call only 2 voices were separable from the audio, and
    reporting 2 participants would have been a claim about the meeting
    rather than about our evidence."""
    if not report.present:
        return []

    lines = ["## Who was in the meeting", ""]
    for person in report.present:
        bits = []
        if person.camera_on is False:
            bits.append("camera off")
        if person.is_presenting:
            bits.append("presented")
        suffix = f" ({', '.join(bits)})" if bits else ""
        lines.append(f"- {person.name or '_name not legible_'}{suffix}")
    lines.append("")

    measured = len([p for p in report.participants if p.speaking_time_seconds > 0])
    if len(report.present) > measured > 0:
        lines.append(
            f"> {len(report.present)} people were present, but only {measured} distinct "
            "speaker label(s) have measured speech. Some attendees may have been silent; "
            "speaker attribution may also be incomplete. This is not evidence of a fixed "
            "limit on the number of voices in mixed audio."
        )
        lines.append("")
    return lines


def _presentation_note(report: MeetingReport) -> str:
    """One line about screen-share periods, or "" if there were none.
    Stated wherever engagement is stated, because the engagement figure
    is computed with these periods removed and a reader who doesn't know
    that is reading a different number than the one we produced."""
    if not report.presentation_windows:
        return ""
    total = sum(b - a for a, b in report.presentation_windows)
    spans = ", ".join(f"{a/60:.0f}-{b/60:.0f} min" for a, b in report.presentation_windows)
    return (
        f"Someone was screen-sharing for {total/60:.1f} min ({spans}). During a share the "
        "video tiles shrink and head-pose stops being readable, so engagement is not measured "
        "for those periods and they are excluded from the figures above -- rather than "
        "reported as low attention."
    )


def _coverage_caveat(report: MeetingReport) -> str:
    """One sentence naming anyone whose engagement can't be trusted, or ""
    if everyone was visible enough. Deliberately phrased as a limit on
    what WE could see rather than a statement about the person."""
    hidden = [p.name for p in report.participants if p.engagement_unavailable]
    if not hidden:
        return ""
    parts = [
        f"Engagement could not be measured for {', '.join(hidden)} -- their camera was off, "
        "they were off-screen, their video tile was too small to detect, or we could not match "
        "their voice to a face on screen. This is a limit of what the recording captured, not a "
        "finding about their attention, and the engagement figures above exclude them entirely."
    ]
    if report.linking_suspect:
        parts.append(
            "The rows above are likely to be wrong in a specific way: this meeting contains both "
            "voices we could not match to a face and faces we could not match to a voice, which "
            "usually means one real person has been split across two rows -- appearing once as a "
            "silent attendee and once as an unidentified speaker. Read speaking time and "
            "participation with that in mind; nobody here necessarily sat in silence."
        )
    return " ".join(parts)


def generate_markdown(report: MeetingReport) -> str:
    lines = [
        "# Meeting Report",
        "",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        f"**Duration:** {report.duration_seconds / 60:.1f} min",
    ]
    if report.overall_engagement_pct is not None:
        lines.append(f"**Observed visual engagement:** {report.overall_engagement_pct}%")
    lines.append("")

    lines.extend([f'> {findings_notice(report)}', ''])
    lines.extend(["## Summary", "", report.summary or "_Summary unavailable._", ""])
    if report.analysis_warnings:
        lines.extend(["## Analysis notes", "", *[f"- {w}" for w in report.analysis_warnings], ""])
    lines.extend(["Visual engagement estimates head orientation when visible; it does not measure mental attention.", ""])

    lines.extend(_present_section(report))
    if report.face_associations:
        lines.extend(['## Speech-to-face association', '', 'Links use identity and time evidence; they are not biometric face recognition.', ''])
        for item in report.face_associations:
            lines.append(f'- {item["name"]}: {item["face_samples"]} usable face samples; {item["linked_turns"]} speech turns with a face sample inside the turn; {item["status"]}. Source: {item.get("identity_source", "Unavailable")}.')
        lines.append('')

    lines.append("## Participants")
    lines.append("")
    lines.append("| Name | Speaking time | Participation | Usable video coverage | Visual engagement | Interruptions made | Interruptions received |")
    lines.append("|---|---|---|---|---|---|---|")
    for p in report.participants:
        lines.append(
            f"| {p.name} | {p.speaking_time_seconds:.0f}s | {p.participation_pct:.1f}% "
            f"| {_coverage_cell(p)} | {_engagement_cell(p)} | {p.interruptions_made} | {p.interruptions_received} |"
        )
    lines.append("")

    caveat = _coverage_caveat(report)
    if caveat:
        lines.append(f"> {caveat}")
        lines.append("")
    note = _presentation_note(report)
    if note:
        lines.append(f"> {note}")
        lines.append("")

    lines.append("## Decisions")
    lines.append("")
    if report.decisions:
        lines.extend(f"- {d}" for d in report.decisions)
    else:
        lines.append("_None extracted._")
    lines.append("")

    lines.append("## Action Items")
    lines.append("")
    if report.action_items:
        lines.append("| Task | Owner | Due |")
        lines.append("|---|---|---|")
        for item in report.action_items:
            lines.append(f"| {item.get('task', '')} | {item.get('owner') or '—'} | {item.get('due') or '—'} |")
    else:
        lines.append("_None extracted._")
    lines.append("")

    lines.append("## Pending / Unresolved Topics")
    lines.append("")
    if report.pending_topics:
        lines.extend(f"- {t}" for t in report.pending_topics)
    else:
        lines.append("_None extracted._")
    lines.append("")

    if report.withheld_claims:
        lines.extend(['## Withheld candidate findings', '', 'These were excluded from decisions/tasks because support was insufficient.', ''])
        for item in report.withheld_claims:
            lines.append(f'- {item["claim"]}: {item["reason"]}')
        lines.append('')
    if report.claim_evidence:
        lines.extend(['## Finding evidence', ''])
        for label, status, quotes in evidence_rows(report):
            lines.extend([f'### {label}: {status}', '', quotes or 'No source citation was validated.', ''])
    lines.append("## Transcript")
    lines.append("")
    lines.append("```")
    lines.append(report.transcript)
    lines.append("```")

    return "\n".join(lines)


def generate_html(report: MeetingReport, engagement_by_person: dict[str, list[dict]] | None = None) -> str:
    speaking_png = _speaking_time_chart_png(report)
    speaking_chart_html = (
        f'<img src="{_png_to_data_uri(speaking_png)}" alt="Speaking time by participant">'
        if speaking_png
        else "<p><em>No participant data available.</em></p>"
    )

    engagement_png = _engagement_chart_png(report, engagement_by_person)
    engagement_chart_html = (
        f'<img src="{_png_to_data_uri(engagement_png)}" alt="Attention over time, per participant">'
        if engagement_png
        else "<p><em>Insufficient usable face coverage to show a visual engagement score or chart. Missing or black frames are not inattention.</em></p>"
    )

    participants_rows = "".join(
        f"<tr><td>{escape(p.name)}</td><td>{p.speaking_time_seconds:.0f}s</td>"
        f"<td>{p.participation_pct:.1f}%</td><td>{_coverage_cell(p)}</td>"
        f"<td>{_engagement_cell(p)}</td>"
        f"<td>{p.interruptions_made}</td>"
        f"<td>{p.interruptions_received}</td></tr>"
        for p in report.participants
    )
    caveat = _coverage_caveat(report)
    caveat_html = f'<p class="caveat">{escape(caveat)}</p>' if caveat else ""
    note = _presentation_note(report)
    caveat_html += f'<p class="caveat">{escape(note)}</p>' if note else ""
    decisions_html = "".join(f"<li>{escape(d)}</li>" for d in report.decisions) or "<li><em>None extracted.</em></li>"
    action_items_html = (
        "".join(
            f"<tr><td>{escape(str(i.get('task', '')))}</td><td>{escape(str(i.get('owner') or '—'))}</td><td>{escape(str(i.get('due') or '—'))}</td></tr>"
            for i in report.action_items
        )
        or "<tr><td colspan='3'><em>None extracted.</em></td></tr>"
    )
    pending_html = "".join(f"<li>{escape(t)}</li>" for t in report.pending_topics) or "<li><em>None extracted.</em></li>"
    notes_html = ''.join(f'<li>{escape(w)}</li>' for w in dict.fromkeys(report.analysis_warnings))
    summary_html = ''.join(f'<p>{escape(part.strip())}</p>' for part in
                           (report.summary or 'Summary unavailable.').split('\n\n') if part.strip())
    status_text = ('Reviewed report' if report.findings_status == 'human_reviewed'
                   else 'Draft report · Review findings before sharing')
    roster_html = ''.join(f'<li>{escape(p.name or "Unknown participant")}{" (camera off)" if p.camera_on is False else ""}{" (presented)" if p.is_presenting else ""}</li>' for p in report.present)
    roster_html = f'<h2>Who was in the meeting</h2><ul>{roster_html}</ul>' if roster_html else ''
    faces_html = ''
    if report.face_associations:
        face_rows = ''.join(f'<tr><td>{escape(item["name"])}</td><td>{item["face_samples"]}</td><td>{item["linked_turns"]}</td><td>{escape(item["status"])}</td><td>{escape(item.get("identity_source", "Unavailable"))}</td></tr>' for item in report.face_associations)
        faces_html = ('<h2>Speech-to-face association</h2><p>Links use identity and time evidence, not biometric face recognition. '
                      'A short utterance may fall between the two-second samples. Missing samples do not mean inattention.</p>'
                      '<table><tr><th>Name</th><th>Usable face samples</th><th>Speech turns with a face sample</th><th>Status</th><th>Identity source</th></tr>' + face_rows + '</table>')
    evidence_html = ''.join(f'<details><summary>{escape(label)} — {escape(status)}</summary><pre>{escape(quotes or "No source citation was validated.")}</pre></details>'
                            for label, status, quotes in evidence_rows(report))
    jev_rows = []
    for person in report.face_associations:
        j = person.get('jev')
        if not j:
            continue
        score = f"{j['camera_facing_pct']:.1f}%" if j.get('camera_facing_pct') is not None else 'Insufficient coverage'
        jev_rows.append(f"<tr><td>{escape(person['name'])}</td><td>{j['classified_samples']}</td><td>{j['coverage_pct']:.1f}%</td><td>{score}</td></tr>")
    if jev_rows:
        faces_html += ('<h2>Jev visual classification · experimental</h2><p>Camera-facing observations among confidently classified samples. '
                      'This is not an attention or comprehension score. Minimum five samples and 20% coverage.</p>'
                      '<table><tr><th>Participant</th><th>Classified samples</th><th>Coverage</th><th>Camera-facing</th></tr>' + ''.join(jev_rows) + '</table>')
    gallery = []
    for person in report.face_associations:
        cards = []
        for frame in person.get('review_frames', []):
            uri = frame.get('image','')
            if not uri.startswith('data:image/jpeg;base64,'):
                continue
            seconds = max(0,int(frame['timestamp']))
            cards.append(f'<figure><img width="240" src="{escape(uri, quote=True)}" alt="Frame for orientation review">'
                         f'<figcaption>{seconds//60:02d}:{seconds%60:02d} · {escape(frame["source"])} · looking-away candidate</figcaption></figure>')
        if cards:
            gallery.append(f'<h3>{escape(person["name"])}</h3><div style="display:flex;flex-wrap:wrap">'+''.join(cards)+'</div>')
    faces_html += ('<h2>Frames to review</h2><p>Sampled looking-away candidates, not proof of inattention. '
                  'Reading notes or another screen can look similar. Up to eight examples per person; timestamps are meeting-relative.</p>'
                  + (''.join(gallery) or '<p>No reviewable looking-away frames were selected.</p>'))
    withheld_html = ''.join(f'<li>{escape(item["claim"])} — {escape(item["reason"])}</li>' for item in report.withheld_claims)
    if withheld_html:
        evidence_html += '<h3>Withheld candidate findings</h3><p>Excluded from decisions/tasks because support was insufficient.</p><ul>' + withheld_html + '</ul>'

    engagement_stat = (
        f"<span class='stat'><strong>Observed visual engagement:</strong> {report.overall_engagement_pct}%</span>"
        if report.overall_engagement_pct is not None
        else ""
    )

    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Meeting Report</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }}
  h1, h2 {{ border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; }}
  th, td {{ text-align: left; padding: 0.4rem 0.6rem; border-bottom: 1px solid #eee; }}
  th {{ background: #f5f5f5; }}
  img {{ max-width: 100%; }}
  .stat {{ display: inline-block; margin-right: 2rem; font-size: 1.1rem; }}
  pre {{ background: #f7f7f7; padding: 1rem; white-space: pre-wrap; border-radius: 6px; }}
  .caveat, .report-status {{ color: #59676b; font-size: 0.9rem; line-height: 1.6; }}
  .meeting-summary p {{ line-height: 1.75; margin: 0 0 1rem; }}
  .analysis-details {{ border-top: 1px solid #ddd; margin-top: 2rem; padding-top: 1rem; color: #59676b; }}
  summary {{ cursor: pointer; font-weight: 600; }}
  .analysis-details li {{ margin: .6rem 0; line-height: 1.6; }}
</style>
</head>
<body>
  <nav aria-label="Report navigation"><a target="_top" href="http://127.0.0.1:5055/">Back to dashboard</a></nav>
  <h1>Meeting Report</h1>
  <p class="report-status">{escape(status_text)}</p>
  <p>
    <span class="stat"><strong>Duration:</strong> {report.duration_seconds / 60:.1f} min</span>
    {engagement_stat}
  </p>

  <h2>Summary</h2>
  <div class="meeting-summary">{summary_html}</div>
  <p>Visual engagement estimates head orientation when visible; it does not measure mental attention.</p>
  {roster_html}
  <h2>Participants</h2>
  <table>
    <tr><th>Name</th><th>Speaking time</th><th>Participation</th><th>Usable video coverage</th><th>Visual engagement</th><th>Interruptions made</th><th>Interruptions received</th></tr>
    {participants_rows}
  </table>
  {speaking_chart_html}
  {faces_html}

  <h2>Visual Engagement Over Time</h2>
  {engagement_chart_html}

  <h2>Decisions</h2>
  <ul>{decisions_html}</ul>

  <h2>Action Items</h2>
  <table>
    <tr><th>Task</th><th>Owner</th><th>Due</th></tr>
    {action_items_html}
  </table>

  <h2>Pending / Unresolved Topics</h2>
  <ul>{pending_html}</ul>

  <h2>Transcript</h2>
  {('<h3>Finding evidence</h3>' + evidence_html) if evidence_html else ''}
  <pre>{escape(report.transcript)}</pre>
  <details class="analysis-details"><summary>Recording quality and analysis notes</summary>
    <p>{escape(findings_notice(report))}</p>
    <ul>{notes_html}</ul>
    {caveat_html}
  </details>
</body>
</html>"""


def generate_report(
    report: MeetingReport, engagement_by_person: dict[str, list[dict]] | None, output_dir: str
) -> dict[str, str]:
    """Writes report.md and report.html into output_dir. Returns their paths."""
    os.makedirs(output_dir, exist_ok=True)
    md_path = os.path.join(output_dir, "report.md")
    html_path = os.path.join(output_dir, "report.html")

    # Finish potentially failing chart/render work before modifying any report.
    markdown = generate_markdown(report)
    html = generate_html(report, engagement_by_person)
    report_json = report.model_dump_json(indent=2)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    json_path = os.path.join(output_dir, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(report_json)
    transcript_path = os.path.join(output_dir, "transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(report.transcript)
    return {"markdown": md_path, "html": html_path, "json": json_path, "transcript": transcript_path}


def _engagement_cell(participant):
    if participant.engagement_unavailable or participant.engagement_pct is None:
        return "unavailable"
    return f"{participant.engagement_pct:.1f}%"
