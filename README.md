# 🎧 Audio Highlights

[![CI](https://github.com/aleksa-r/audio-highlights/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/audio-highlights/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://audio-highlights.streamlit.app)

**Find the most lively moments in any recording** (laughter, applause, cheering, raised
voices) and get them back as ready-to-share clips. It works for podcasts, meetings,
lectures, live streams and match commentary, on audio or video files.

It comes in three forms: a **web app** for anyone, a **command-line tool** and a small
**Python library**.

**▶ Try it online, no installation: [audio-highlights.streamlit.app](https://audio-highlights.streamlit.app)**

![Web app](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/audio-highlights.git
cd audio-highlights
pip install -e ".[app]"          # or: conda env create -f environment.yml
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
    1      0:52    1:12      20.0  1.000
    2      0:22    0:42      20.0  0.676
    3      1:23    1:43      20.0  0.559
```

Useful flags:

| flag | meaning |
|---|---|
| `--top N` | number of highlights |
| `--clip S` | clip length in seconds (`0` = follow the detected moment exactly) |
| `--sensitivity P` | 0–1 (default 0.7), higher keeps only the most intense moments |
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
   bang doesn't dominate), blended 75 % loudness / 25 % onsets and smoothed over ~2 s.
3. **Moments.** Frames above a percentile threshold (*strictness*) form active regions.
   Regions closer than `min_gap` are merged; regions shorter than `min_duration` are dropped.
4. **Ranking.** Each region is scored by the *area* of the curve above the threshold, so
   a moment that is both loud **and** sustained wins over a short spike. The best
   non-overlapping regions become clips: short moments keep a little lead-in, long ones are
   centred on their most intense part.

No model or training data is needed. It is fast (about 10 minutes of audio per second) and
runs offline.

## Results on public recordings

`python examples/benchmark_public_audio.py` builds 2-minute test recordings from two public
datasets: continuous **LibriSpeech** read speech (CC BY 4.0) with 2–4 real **laughter and
applause** recordings from **ESC-50** (CC BY-NC 3.0) inserted at random times and loudness
(−3 to +9 dB relative to the speech). The detector is asked for as many highlights as there
are events. Settings were tuned on mixtures built from ESC-50 folds 1–3 and evaluated on
40 mixtures from folds 4–5, so the test clips were never seen during tuning.

| detector (held-out folds) | events found | highlights correct | F1 |
|---|---|---|---|
| onset strength only | 38.5 % | 39.4 % | 39.0 % |
| first version (50/50 blend, 1 s smoothing, strictness 0.8) | 71.9 % | 67.9 % | 69.8 % |
| **current defaults** (75 % loudness, 2 s smoothing, strictness 0.7) | **98.8 %** | **95.8 %** | **97.3 %** |
| loudness only (same smoothing / strictness) | 99.2 % | 99.2 % | 99.2 % |

What the benchmark changed: ordinary speech is full of onsets, so onset strength alone
can't tell a lively moment from talking, and the original equal blend under-weighted
loudness. On these folds loudness alone did marginally better than the tuned 75/25 blend
(which won on the tuning folds). The blend is kept because onsets help with percussive
events such as clapping in quiet rooms; set `loudness_weight=1.0` to use loudness only.

Neither dataset is redistributed: the script downloads them into `~/.cache/audio_highlights`.

## Deploy it for free

The public instance runs on [Streamlit Community Cloud](https://streamlit.io/cloud). To host
your own copy, fork the repository and create an app with main file `app/streamlit_app.py`.
Streamlit picks up `app/requirements.txt` and `app/packages.txt` (ffmpeg, for mp3/mp4 support)
automatically.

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
examples/benchmark_public_audio.py   evaluation on LibriSpeech + ESC-50
tests/                 11 unit tests + headless app test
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
