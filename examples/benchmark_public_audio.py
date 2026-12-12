"""Benchmark on public recordings: can the detector find real laughter and applause in speech?

    python examples/benchmark_public_audio.py           # downloads ~35 MB on first run

Test material is built from two public datasets (downloaded, never redistributed):

* **Speech**: LibriSpeech read-speech excerpts (CC BY 4.0) from the librosa example-data repo.
* **Events**: real *laughing* and *clapping* recordings from ESC-50 (Piczak, 2015; CC BY-NC 3.0).

For each 2-minute mixture, 2-4 events (5-10 s each) are inserted into continuous speech at
random times and loudness (-3 to +9 dB relative to the speech). The detector is asked for as
many highlights as there are events. A true event counts as *found* if a returned highlight
overlaps it, and a highlight counts as *correct* if it overlaps any event.

Parameters are tuned on mixtures built from ESC-50 folds 1-3 and reported on folds 4-5, so
the event recordings used for testing were never seen during tuning.
"""

from __future__ import annotations

import itertools
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from audio_highlights import HighlightConfig, analyze

SR = 22050
CACHE = Path.home() / ".cache" / "audio_highlights"
ESC_META = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
ESC_AUDIO = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{}"
LIBRI = ["198-209-0000.hq.ogg", "5703-47212-0000.hq.ogg", "3436-172162-0000.hq.ogg"]
LIBRI_URL = "https://raw.githubusercontent.com/librosa/data/main/audio/{}"


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_material():
    import librosa

    speech = []
    for name in LIBRI:
        y, _ = librosa.load(_fetch(LIBRI_URL.format(name), CACHE / "libri" / name), sr=SR)
        speech.append(y)
    meta = pd.read_csv(_fetch(ESC_META, CACHE / "esc50.csv"))
    meta = meta[meta["category"].isin(["laughing", "clapping"])]
    events = {}
    for row in meta.itertuples():
        y, _ = librosa.load(_fetch(ESC_AUDIO.format(row.filename), CACHE / "esc50" / row.filename), sr=SR)
        y, _ = librosa.effects.trim(y, top_db=30)
        if len(y) > SR:  # keep clips with at least 1 s of sound
            events[row.filename] = (row.fold, y)
    return speech, events


def _rms(y):
    return float(np.sqrt(np.mean(y**2)) + 1e-12)


def make_mixture(speech, clips, rng, duration=120.0):
    """Continuous speech with 2-4 inserted events; returns (audio, [(start, end), ...])."""
    n = int(duration * SR)
    bg = []
    while sum(len(b) for b in bg) < n:
        s = speech[rng.integers(len(speech))]
        a = rng.integers(0, len(s) // 2)
        bg.append(s[a:] / _rms(s))
        bg.append(np.zeros(int(rng.uniform(0.2, 0.8) * SR)))  # pauses between sentences
    y = np.concatenate(bg)[:n] * 0.05

    k = int(rng.integers(2, 5))
    slots = rng.permutation(np.arange(8, int(duration) - 20, 16))[:k]
    events = []
    for start in sorted(slots + rng.uniform(0, 4, k)):
        parts = [clips[i] for i in rng.choice(len(clips), int(rng.integers(1, 3)), replace=False)]
        ev = np.concatenate(parts)[: int(10 * SR)]
        gain = 0.05 * 10 ** (rng.uniform(-3, 9) / 20) / _rms(ev)
        a = int(start * SR)
        b = min(n, a + len(ev))
        y[a:b] += gain * ev[: b - a]
        events.append((start, b / SR))
    return y, events


def score(result, events) -> tuple[float, float]:
    hl = [(h.start, h.end) for h in result.highlights]
    if not hl:
        return 0.0, 0.0
    hit = lambda a, b: a[0] < b[1] and b[0] < a[1]  # noqa: E731
    recall = np.mean([any(hit(e, h) for h in hl) for e in events])
    precision = np.mean([any(hit(h, e) for e in events) for h in hl])
    return float(recall), float(precision)


def evaluate(mixtures, cfg: HighlightConfig) -> dict[str, float]:
    rec, prec = [], []
    for y, events in mixtures:
        r, p = score(analyze(y, SR, replace(cfg, max_highlights=len(events))), events)
        rec.append(r)
        prec.append(p)
    r, p = float(np.mean(rec)), float(np.mean(prec))
    return {"recall": r, "precision": p, "f1": 2 * r * p / (r + p) if r + p else 0.0}


def main() -> None:
    speech, events = load_material()
    print(f"{len(events)} ESC-50 event clips, {len(speech)} LibriSpeech excerpts")

    def build(folds, n, seed):
        rng = np.random.default_rng(seed)
        clips = [y for f, y in events.values() if f in folds]
        return [make_mixture(speech, clips, rng) for _ in range(n)]

    dev, test = build({1, 2, 3}, 40, 0), build({4, 5}, 40, 1)
    base = HighlightConfig(clip_length=None, pre_roll=0.0, min_gap=3.0, min_duration=2.0)

    grid = []
    for w, sens, sm in itertools.product((0.0, 0.25, 0.5, 0.75, 1.0), (0.7, 0.8, 0.9), (0.5, 1.0, 2.0)):
        cfg = replace(base, loudness_weight=w, sensitivity=sens, smoothing=sm)
        grid.append({"loudness_weight": w, "sensitivity": sens, "smoothing": sm, **evaluate(dev, cfg)})
    grid = pd.DataFrame(grid).sort_values("f1", ascending=False)
    print("\nTop settings on the development folds:")
    print(grid.head(5).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best = grid.iloc[0]
    rows = []
    for name, w in (("loudness only", 1.0), ("onsets only", 0.0), ("package default", base.loudness_weight)):
        cfg = replace(base, loudness_weight=w)
        rows.append({"detector": name, **evaluate(test, cfg)})
    tuned = replace(base, loudness_weight=best.loudness_weight, sensitivity=best.sensitivity,
                    smoothing=best.smoothing)
    rows.append({"detector": "best dev setting", **evaluate(test, tuned)})
    print("\nHeld-out test folds (40 mixtures, 120 s each):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1%}"))


if __name__ == "__main__":
    main()
