"""Highlight detection: turn a waveform into an "excitement" curve and pick the best moments.

The pipeline is intentionally simple and transparent:

1. **Features** - short-term energy (RMS, in dB) and onset strength (how many sudden
   sound events happen, e.g. laughter, applause, raised voices).
2. **Excitement score** - both features are robustly standardised, blended (75 % loudness,
   25 % onsets by default) and smoothed over ~2 s, giving one curve per audio frame.
3. **Regions** - frames above a percentile threshold form "active" regions. Regions
   separated by less than ``min_gap`` seconds are merged, regions shorter than
   ``min_duration`` are dropped.
4. **Ranking** - each region is scored by the area of the curve above the threshold
   (loud *and* sustained beats loud but short) and the top ``max_highlights``
   non-overlapping regions become clips of ``clip_length`` seconds.

The detection step (:func:`detect_highlights`) works on any 1-D score, so it is easy
to test and to reuse with other features. Default parameters were tuned on public speech +
laughter/applause recordings (see ``examples/benchmark_public_audio.py``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

#: Highlights weaker than this fraction of the strongest one are discarded.
MIN_RELATIVE_STRENGTH = 0.05

@dataclass(frozen=True)
class HighlightConfig:
    """Parameters controlling which moments count as highlights.

    Attributes:
        max_highlights: Maximum number of highlights returned.
        min_duration: Minimum length (s) of a continuously active region.
        min_gap: Active regions closer than this (s) are merged into one.
        clip_length: Length (s) of each returned clip. ``None`` keeps the detected
            region boundaries instead of fixed-length clips.
        pre_roll: Seconds of context kept before the start of an active region.
        sensitivity: Percentile (0-1) of the score used as activity threshold.
            Higher means fewer, more intense highlights.
        smoothing: Width (s) of the moving-average window applied to the score.
        loudness_weight: Share of loudness (RMS) in the score; the rest is onset strength.
            ``1.0`` = loudness only, ``0.0`` = onsets only.
        hop_length: Hop size (samples) of the frame analysis.
    """

    max_highlights: int = 5
    min_duration: float = 2.0
    min_gap: float = 3.0
    clip_length: float | None = 20.0
    pre_roll: float = 2.0
    sensitivity: float = 0.70
    smoothing: float = 2.0
    loudness_weight: float = 0.75
    hop_length: int = 512

    def __post_init__(self) -> None:
        if self.max_highlights < 1:
            raise ValueError("max_highlights must be >= 1")
        if not 0.0 < self.sensitivity < 1.0:
            raise ValueError("sensitivity must be between 0 and 1 (exclusive)")
        if self.min_duration < 0 or self.min_gap < 0 or self.pre_roll < 0:
            raise ValueError("durations must be non-negative")
        if self.clip_length is not None and self.clip_length <= 0:
            raise ValueError("clip_length must be positive or None")
        if not 0.0 <= self.loudness_weight <= 1.0:
            raise ValueError("loudness_weight must be between 0 and 1")


@dataclass(frozen=True)
class Highlight:
    """One detected highlight. Times are in seconds from the start of the file."""

    rank: int
    start: float
    end: float
    peak_time: float
    score: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    @staticmethod
    def fmt(seconds: float) -> str:
        """Format seconds as ``H:MM:SS`` (or ``M:SS`` under an hour)."""
        seconds = int(round(seconds))
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@dataclass
class AnalysisResult:
    """Everything produced by :func:`analyze`: the score curve and the highlights."""

    sample_rate: int
    duration: float
    times: np.ndarray
    score: np.ndarray
    threshold: float
    highlights: list[Highlight]
    config: HighlightConfig = field(default_factory=HighlightConfig)

    def to_frame(self) -> pd.DataFrame:
        """Highlights as a tidy table (one row per highlight)."""
        rows = []
        for h in self.highlights:
            row = asdict(h)
            row["duration"] = round(h.duration, 2)
            row["start_hms"] = Highlight.fmt(h.start)
            row["end_hms"] = Highlight.fmt(h.end)
            rows.append(row)
        cols = ["rank", "start_hms", "end_hms", "start", "end", "duration", "peak_time", "score"]
        return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- features


def _robust_z(x: np.ndarray) -> np.ndarray:
    """Standardise with median / IQR so a few very loud frames don't dominate."""
    med = np.median(x)
    q75, q25 = np.percentile(x, [75, 25])
    scale = q75 - q25
    if scale <= 1e-12:
        scale = np.std(x) or 1.0
    return (x - med) / scale


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return x
    kernel = np.ones(width) / width
    return np.convolve(x, kernel, mode="same")


def excitement_score(
    y: np.ndarray, sr: int, hop_length: int = 512, smoothing: float = 2.0, loudness_weight: float = 0.75
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a per-frame excitement score in ``[0, 1]``.

    Args:
        y: Mono waveform.
        sr: Sample rate in Hz.
        hop_length: Frame hop in samples.
        smoothing: Moving-average window in seconds.
        loudness_weight: Weight of loudness vs. onset strength (0-1).

    Returns:
        ``(times, score)`` - frame centre times in seconds and the score.
    """
    import librosa  # imported lazily so the detection logic stays lightweight

    if y.ndim != 1:
        raise ValueError("expected a mono waveform")
    if len(y) == 0:
        raise ValueError("audio is empty")

    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    n = min(len(rms_db), len(onset))
    w = loudness_weight
    raw = w * _robust_z(rms_db[:n]) + (1 - w) * _robust_z(onset[:n])

    width = max(1, int(round(smoothing * sr / hop_length)))
    smooth = _moving_average(raw, width)

    lo, hi = smooth.min(), smooth.max()
    score = (smooth - lo) / (hi - lo) if hi > lo else np.zeros_like(smooth)
    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop_length)
    return times, score


# -------------------------------------------------------------------------- detection


def _active_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[(start, stop), ...]`` index pairs (stop exclusive) of True runs."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2], strict=True))


def detect_highlights(
    times: np.ndarray,
    score: np.ndarray,
    config: HighlightConfig | None = None,
    duration: float | None = None,
) -> tuple[list[Highlight], float]:
    """Pick highlights from a score curve.

    Args:
        times: Frame times in seconds (monotonic, same length as ``score``).
        score: Excitement score per frame.
        config: Detection parameters.
        duration: Total media length in seconds (defaults to the last frame time).

    Returns:
        ``(highlights, threshold)`` with highlights ordered by rank (best first).
    """
    cfg = config or HighlightConfig()
    times = np.asarray(times, dtype=float)
    score = np.asarray(score, dtype=float)
    if times.shape != score.shape or times.ndim != 1:
        raise ValueError("times and score must be 1-D arrays of equal length")
    if len(score) < 2:
        return [], float("nan")

    total = float(duration if duration is not None else times[-1])
    dt = float(np.median(np.diff(times)))
    threshold = float(np.quantile(score, cfg.sensitivity))

    # 1) active regions, 2) merge close ones, 3) drop short ones
    runs = _active_runs(score > threshold)
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * dt < cfg.min_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    regions = [(a, b) for a, b in merged if (b - a) * dt >= cfg.min_duration]

    # 4) rank by area above threshold
    candidates = []
    for a, b in regions:
        seg = score[a:b]
        area = float(np.clip(seg - threshold, 0, None).sum() * dt)
        peak = a + int(np.argmax(seg))
        candidates.append((area, a, b, peak))
    candidates.sort(key=lambda c: c[0], reverse=True)

    chosen: list[tuple[float, float, float, float]] = []
    for area, a, b, peak in candidates:
        if cfg.clip_length is None:
            start = max(0.0, times[a] - cfg.pre_roll)
            end = min(total, times[b - 1] + dt)
        else:
            length = min(cfg.clip_length, total)
            region_start = times[a] - cfg.pre_roll
            region_end = times[b - 1] + dt
            if region_end - region_start <= length:
                start = region_start  # whole moment fits: keep the lead-in
            else:  # long moment: centre the clip on its most intense part
                start = min(max(times[peak] - 0.4 * length, region_start), region_end - length)
            start = max(0.0, min(start, total - length))
            end = start + length
        if any(start < e and s < end for s, e, *_ in chosen):
            continue  # overlaps a better highlight
        chosen.append((start, end, float(times[peak]), area))
        if len(chosen) == cfg.max_highlights:
            break

    best = max((c[3] for c in chosen), default=1.0) or 1.0
    # drop near-flat regions that only exist because the threshold is a percentile
    chosen = [c for c in chosen if c[3] >= MIN_RELATIVE_STRENGTH * best]
    highlights = [
        Highlight(
            rank=i + 1,
            start=round(s, 2),
            end=round(e, 2),
            peak_time=round(p, 2),
            score=round(area / best, 3),
        )
        for i, (s, e, p, area) in enumerate(chosen)
    ]
    return highlights, threshold


def analyze(y: np.ndarray, sr: int, config: HighlightConfig | None = None) -> AnalysisResult:
    """Run the full pipeline on a mono waveform."""
    cfg = config or HighlightConfig()
    times, score = excitement_score(y, sr, hop_length=cfg.hop_length, smoothing=cfg.smoothing,
                                    loudness_weight=cfg.loudness_weight)
    duration = len(y) / sr
    highlights, threshold = detect_highlights(times, score, cfg, duration=duration)
    return AnalysisResult(
        sample_rate=sr,
        duration=duration,
        times=times,
        score=score,
        threshold=threshold,
        highlights=highlights,
        config=cfg,
    )


def analyze_file(path: str, config: HighlightConfig | None = None, sr: int = 22050) -> AnalysisResult:
    """Load an audio/video file and run :func:`analyze` on it."""
    from .io import load_audio

    y, sr = load_audio(path, sr=sr)
    return analyze(y, sr, config)
