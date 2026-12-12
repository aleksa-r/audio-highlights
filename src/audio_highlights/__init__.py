"""audio_highlights - find the most lively moments in a recording."""

from .core import (
    AnalysisResult,
    Highlight,
    HighlightConfig,
    analyze,
    analyze_file,
    detect_highlights,
    excitement_score,
)
from .io import export_clips, load_audio
from .synth import make_demo_audio

__all__ = [
    "AnalysisResult",
    "Highlight",
    "HighlightConfig",
    "analyze",
    "analyze_file",
    "detect_highlights",
    "excitement_score",
    "export_clips",
    "load_audio",
    "make_demo_audio",
]
__version__ = "1.0.0"
