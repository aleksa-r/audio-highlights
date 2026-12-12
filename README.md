# 🎧 Audio Highlights

[![CI](https://github.com/aleksa-r/audio_sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/audio_sentiment/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Find the most lively moments in any recording** (laughter, applause, cheering, raised
voices) and get them back as ready-to-share clips. It works for podcasts, meetings,
lectures, live streams and match commentary, on audio or video files.

It comes in three forms: a **web app** for anyone, a **command-line tool** and a small
**Python library**.

![Web app](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/audio_sentiment.git
cd audio_sentiment
pip install -e ".[app]"
```

### 1. Web app (no coding needed)

```bash
streamlit run app/streamlit_app.py
```

A page opens in your browser. Upload a file (or click **Try an example recording**),
move the sliders, listen to the clips and download them as a ZIP.

### 2. Command line

```bash
audio-highlights podcast.mp3 --top 5 --clip 30 --export clips/
```

```
 rank start_hms end_hms  duration  score
    1      0:56    1:16      20.0  1.000
    2      0:23    0:43      20.0  0.634
    3      1:33    1:53      20.0  0.565
```

Useful flags:

| flag | meaning |
|---|---|
| `--top N` | number of highlights |
| `--clip S` | clip length in seconds (`0` = follow the detected moment exactly) |
| `--sensitivity P` | 0–1, higher keeps only the most intense moments |
| `--export DIR` | save clips as WAV |
| `--cut DIR` | cut the **original file** (keeps video) with ffmpeg, without re-encoding |
| `--json` / `--plot chart.png` | machine-readable output / analysis chart |

### 3. Python

```python
from audio_highlights import HighlightConfig, analyze_file

result = analyze_file("lecture.mp4", HighlightConfig(max_highlights=3, clip_length=15))
print(result.to_frame())
for h in result.highlights:
    print(h.rank, h.fmt(h.start), "->", h.fmt(h.end))
```

### Demo

```bash
python examples/demo.py            # offline, synthetic recording with known answers
python examples/demo.py talk.mp3   # your own file
```

It writes `demo_output/` with the test recording, the clips and this chart:

![Analysis chart](docs/analysis.png)

## How it works

1. **Features.** The audio is cut into ~23 ms frames. For each frame the tool measures
   **loudness** (RMS energy in dB) and **onset strength**, i.e. how many sudden sound
   events begin, which is what laughter, clapping and cheering have in common.
2. **Excitement curve.** Both features are robustly standardised (median/IQR, so a single
   bang doesn't dominate), averaged and smoothed over ~1 s.
3. **Moments.** Frames above a percentile threshold (*strictness*) form active regions.
   Regions closer than `min_gap` are merged; regions shorter than `min_duration` are dropped.
4. **Ranking.** Each region is scored by the *area* of the curve above the threshold, so
   a moment that is both loud **and** sustained wins over a short spike. The best
   non-overlapping regions become clips, with a little lead-in so they don't start abruptly.

No model or training data is needed. It is fast (minutes of audio per second) and runs offline.

## Deploy it for free

The app is ready for [Streamlit Community Cloud](https://streamlit.io/cloud): create
an app from this repository with main file `app/streamlit_app.py`. `requirements.txt`
and `packages.txt` (ffmpeg, for mp3/mp4 support) are picked up automatically.

## Project layout

```
src/audio_highlights/
    core.py       feature extraction, detection and ranking
    io.py         loading media, exporting / zipping / ffmpeg-cutting clips
    synth.py      synthetic test recording with known highlight times
    plotting.py   analysis chart
    cli.py        `audio-highlights` command
app/streamlit_app.py   web app
examples/demo.py       end-to-end demo
tests/                 unit tests + headless app test
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

## Background

This started as a notebook for extracting highlight clips from multi-speaker event
recordings by isolating the longest runs of audio onsets. The same idea, longest sustained
activity with merging of nearby peaks, is kept here, rebuilt as a reusable, tested tool.

## License

[MIT](LICENSE). Free to use, modify and share.
