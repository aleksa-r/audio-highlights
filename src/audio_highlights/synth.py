"""Synthetic test audio with known highlight positions.

Used by the demo, the web app's "try an example" button and the tests, so everything
runs offline and the expected answer is known.
"""

from __future__ import annotations

import numpy as np


def make_demo_audio(
    duration: float = 120.0,
    sr: int = 22050,
    events: tuple[tuple[float, float], ...] = ((25.0, 6.0), (61.0, 9.0), (95.0, 5.0)),
    seed: int = 7,
) -> tuple[np.ndarray, int, list[tuple[float, float]]]:
    """Generate a "talk show" recording: calm speech-like sound with lively bursts.

    The background is band-limited noise modulated at a syllable-like rate (about
    4 Hz), which mimics a calm speaker. Each event adds loud broadband "applause"
    made of dense random clap transients.

    Args:
        duration: Length in seconds.
        sr: Sample rate.
        events: ``(start, length)`` pairs in seconds for the lively moments.
        seed: Random seed for reproducibility.

    Returns:
        ``(waveform, sample_rate, events)`` where ``events`` are ``(start, end)`` times.
    """
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr

    # calm "speech": smoothed noise with a slow syllable envelope
    noise = rng.standard_normal(n)
    kernel = np.hanning(64)
    voice = np.convolve(noise, kernel / kernel.sum(), mode="same")
    syllables = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, np.pi)))
    phrases = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t) ** 2
    y = 0.08 * voice * syllables * phrases

    out_events = []
    for start, length in events:
        a, b = int(start * sr), int(min(duration, start + length) * sr)
        seg = b - a
        env = np.ones(seg)
        ramp = min(int(0.4 * sr), seg // 4)
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
        claps = np.zeros(seg)
        n_claps = int(length * 40)  # ~40 claps per second
        for pos in rng.integers(0, max(1, seg - 400), n_claps):
            claps[pos : pos + 400] += rng.standard_normal(400) * np.exp(-np.arange(400) / 60)
        y[a:b] += 0.35 * env * claps / (np.abs(claps).max() + 1e-9)
        out_events.append((start, min(duration, start + length)))

    y = y / (np.abs(y).max() + 1e-9) * 0.9
    return y.astype(np.float32), sr, out_events
