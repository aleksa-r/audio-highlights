"""Audio Highlights - web app.

Run locally with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

# allow running from a fresh clone without `pip install .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_highlights import HighlightConfig, analyze, load_audio, make_demo_audio  # noqa: E402
from audio_highlights.io import clip_to_wav_bytes, zip_clips  # noqa: E402
from audio_highlights.plotting import plot_analysis  # noqa: E402

st.set_page_config(page_title="Audio Highlights", page_icon="🎧", layout="wide")


@st.cache_data(show_spinner=False)
def _load_upload(data: bytes, suffix: str):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        return load_audio(path)
    finally:
        Path(path).unlink(missing_ok=True)


@st.cache_data(show_spinner=False)
def _load_example():
    y, sr, _ = make_demo_audio()
    return y, sr


st.title("🎧 Audio Highlights")
st.write(
    "Upload a podcast, meeting, lecture or match recording and get the **most lively "
    "moments** - laughter, applause, raised voices - as ready-to-play clips. "
    "Everything runs on this page; your file is not stored."
)

with st.sidebar:
    st.header("Settings")
    top = st.slider("How many highlights?", 1, 15, 5)
    fixed = st.toggle("Fixed clip length", value=True,
                      help="Off: each clip follows the detected moment exactly.")
    clip = st.slider("Clip length (seconds)", 5, 120, 20, disabled=not fixed)
    sensitivity = st.slider(
        "Strictness", 0.50, 0.98, 0.70, 0.01,
        help="Higher keeps only the most intense moments.",
    )
    with st.expander("Advanced"):
        min_duration = st.slider("Minimum moment length (s)", 0.0, 15.0, 2.0, 0.5)
        min_gap = st.slider("Merge moments closer than (s)", 0.0, 30.0, 3.0, 0.5)
        pre_roll = st.slider("Seconds of lead-in before each moment", 0.0, 10.0, 2.0, 0.5)

col_up, col_ex = st.columns([3, 1])
upload = col_up.file_uploader(
    "Audio or video file",
    type=["wav", "mp3", "ogg", "flac", "m4a", "aac", "mp4", "mov", "webm"],
)
use_example = col_ex.button("Try an example recording", use_container_width=True)
if use_example:
    st.session_state["example"] = True
if upload is not None:
    st.session_state["example"] = False

if upload is None and not st.session_state.get("example"):
    st.info("Upload a file or click **Try an example recording** to start.")
    st.stop()

with st.spinner("Listening..."):
    if upload is not None:
        y, sr = _load_upload(upload.getvalue(), Path(upload.name).suffix)
        name = upload.name
    else:
        y, sr = _load_example()
        name = "the example recording"
        st.caption("Synthetic 2-minute talk show with three bursts of applause at 0:25, 1:01 and 1:35.")

cfg = HighlightConfig(
    max_highlights=top,
    clip_length=float(clip) if fixed else None,
    sensitivity=sensitivity,
    min_duration=min_duration,
    min_gap=min_gap,
    pre_roll=pre_roll,
)
result = analyze(y, sr, cfg)

st.subheader(f"Results for {name}")
st.pyplot(plot_analysis(result), use_container_width=True)

if not result.highlights:
    st.warning("No highlights found. Try lowering **Strictness**.")
    st.stop()

table = result.to_frame()
c1, c2 = st.columns(2)
c1.download_button("⬇️ Download table (CSV)", table.to_csv(index=False), "highlights.csv",
                   "text/csv", use_container_width=True)
c2.download_button("⬇️ Download all clips (ZIP)", zip_clips(y, sr, result.highlights),
                   "highlights.zip", "application/zip", use_container_width=True)

for h in result.highlights:
    with st.container(border=True):
        left, right = st.columns([1, 3])
        left.markdown(f"### #{h.rank}")
        left.caption(f"{h.fmt(h.start)} → {h.fmt(h.end)}  ·  strength {h.score:.0%}")
        right.audio(clip_to_wav_bytes(y, sr, h.start, h.end), format="audio/wav")

with st.expander("How does it work?"):
    st.markdown(
        """
        1. The recording is split into short frames and two things are measured in each:
           **loudness** and **onset strength** (how many sudden sounds start).
        2. Both are combined into one *excitement* curve (mostly loudness: ordinary speech has
           plenty of onsets too) and smoothed over about two seconds.
        3. Moments where the curve stays above the strictness threshold become candidates;
           nearby ones are merged and very short ones are dropped.
        4. Candidates are ranked by how loud **and** how long they are, and the best ones
           are returned as clips.
        """
    )
