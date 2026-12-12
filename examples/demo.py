"""End-to-end demo: build a test recording, find its highlights, save clips and a chart.

    python examples/demo.py              # uses a synthetic recording (offline)
    python examples/demo.py my_talk.mp3  # or your own file
"""

from __future__ import annotations

import sys
from pathlib import Path

import soundfile as sf

from audio_highlights import HighlightConfig, analyze, export_clips, load_audio, make_demo_audio
from audio_highlights.plotting import plot_analysis

OUT = Path("demo_output")


def main() -> None:
    OUT.mkdir(exist_ok=True)

    if len(sys.argv) > 1:
        y, sr = load_audio(sys.argv[1])
        print(f"Loaded {sys.argv[1]} ({len(y) / sr:.0f} s)")
    else:
        y, sr, events = make_demo_audio()
        sf.write(OUT / "example.wav", y, sr)
        print("Synthetic recording written to demo_output/example.wav")
        print("True lively moments (s):", events)

    config = HighlightConfig(max_highlights=3, clip_length=15, sensitivity=0.8)
    result = analyze(y, sr, config)

    print("\nDetected highlights:")
    print(result.to_frame()[["rank", "start_hms", "end_hms", "duration", "score"]].to_string(index=False))

    clips = export_clips(y, sr, result.highlights, OUT / "clips")
    print(f"\nSaved {len(clips)} clips to {OUT / 'clips'}")

    plot_analysis(result).savefig(OUT / "analysis.png", dpi=130)
    print(f"Saved chart to {OUT / 'analysis.png'}")


if __name__ == "__main__":
    main()
