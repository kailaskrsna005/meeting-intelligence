"""Streamlit harness -- upload a recorded meeting, run the full pipeline
(main.run(), unchanged), and show the generated report.

This is upload mode: works on any recording regardless of whether the
uploader attended, per the "upload mode" spec in
../meeting-intelligence-analyzer-handoff.md and the phased plan in the
project's memory notes. Live mode is a separate, not-yet-built piece.

Deliberately calls main.run() synchronously (blocks until the pipeline
finishes) -- this is a single-user demo harness, not a queued service,
so a blocking spinner is the right amount of engineering here.
"""

import contextlib
import io
import json
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Meeting Intelligence Analyzer", layout="wide")
st.title("Meeting Intelligence Analyzer")
st.caption(
    "Upload a recorded meeting to get speaking time, interruptions, visual engagement, "
    "decisions, action items, and pending topics -- for every participant, not just you."
)

video_file = st.file_uploader("Meeting recording", type=["mp4", "mov", "mkv", "avi", "webm"])
names_file = st.file_uploader(
    "Optional: PERSON_XX -> real name mapping (JSON)",
    type=["json"],
    help='e.g. {"PERSON_00": "Alex", "PERSON_01": "Sam"}. If you don\'t know the '
    "PERSON_XX labels yet, skip this and re-run once you've seen the report.",
)

run_clicked = st.button("Run analysis", type="primary", disabled=video_file is None)

if run_clicked and video_file is not None:
    participant_names = json.load(names_file) if names_file is not None else None

    with tempfile.TemporaryDirectory() as tmp_dir:
        video_path = Path(tmp_dir) / video_file.name
        video_path.write_bytes(video_file.getvalue())
        output_dir = Path(tmp_dir) / "report"

        log_buffer = io.StringIO()
        with st.spinner("Loading models (Whisper, pyannote, MediaPipe, DeepFace) -- first run can take a "
                         "minute or two -- then running the pipeline. A 15-20 min recording can take "
                         "several minutes overall."):
            with contextlib.redirect_stdout(log_buffer):
                from main import run  # deferred: keeps the page responsive until you actually click Run

                report = run(str(video_path), participant_names=participant_names, output_dir=str(output_dir))

        st.success("Done.")

        with st.expander("Pipeline log"):
            st.text(log_buffer.getvalue())

        html_path = output_dir / "report.html"
        md_path = output_dir / "report.md"
        html_content = html_path.read_text(encoding="utf-8")
        md_content = md_path.read_text(encoding="utf-8")

        col1, col2 = st.columns(2)
        col1.download_button(
            "Download report.html", html_content, file_name="report.html", mime="text/html"
        )
        col2.download_button(
            "Download report.md", md_content, file_name="report.md", mime="text/markdown"
        )

        st.components.v1.html(html_content, height=1600, scrolling=True)
