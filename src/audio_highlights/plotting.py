"""Matplotlib figure of the excitement curve with highlights marked."""

from __future__ import annotations

from .core import AnalysisResult, Highlight


def plot_analysis(result: AnalysisResult, ax=None, title: str | None = None):
    """Plot the score curve, the threshold and shaded highlight regions.

    Returns the matplotlib ``Figure``.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 3.2))
    else:
        fig = ax.figure

    ax.plot(result.times, result.score, color="#4c566a", lw=1.0, label="excitement")
    ax.axhline(result.threshold, color="#bf616a", ls="--", lw=1, label="threshold")
    for h in result.highlights:
        ax.axvspan(h.start, h.end, color="#ebcb8b", alpha=0.45, lw=0)
        ax.text(
            (h.start + h.end) / 2, 1.02, f"#{h.rank}", ha="center", va="bottom",
            fontsize=9, transform=ax.get_xaxis_transform(),
        )
    ax.set_xlim(0, result.duration)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("score")
    ax.set_title(title or f"{len(result.highlights)} highlights in {Highlight.fmt(result.duration)}",
                 loc="left", pad=16)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
