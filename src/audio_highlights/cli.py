"""Command line interface: ``audio-highlights recording.mp3 --top 5 --export clips/``."""

from __future__ import annotations

import argparse
import json
import sys

from .core import HighlightConfig, analyze
from .io import cut_media, export_clips, load_audio


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audio-highlights",
        description="Find the most lively moments in an audio or video file.",
    )
    p.add_argument("file", help="audio/video file (wav, mp3, ogg, flac, m4a, mp4, ...)")
    p.add_argument("--top", type=int, default=5, help="number of highlights (default 5)")
    p.add_argument("--clip", type=float, default=20.0,
                   help="clip length in seconds; 0 keeps detected boundaries (default 20)")
    p.add_argument("--sensitivity", type=float, default=0.70,
                   help="activity threshold percentile 0-1; higher = stricter (default 0.7)")
    p.add_argument("--min-duration", type=float, default=2.0, help="min active seconds")
    p.add_argument("--min-gap", type=float, default=3.0, help="merge regions closer than this")
    p.add_argument("--export", metavar="DIR", help="write WAV clips to this folder")
    p.add_argument("--cut", metavar="DIR",
                   help="cut the original file (keeps video) with ffmpeg into this folder")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    p.add_argument("--plot", metavar="PNG", help="save a chart of the analysis")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = HighlightConfig(
        max_highlights=args.top,
        clip_length=args.clip or None,
        sensitivity=args.sensitivity,
        min_duration=args.min_duration,
        min_gap=args.min_gap,
    )
    y, sr = load_audio(args.file)
    result = analyze(y, sr, cfg)
    table = result.to_frame()

    if args.json:
        print(json.dumps(table.to_dict(orient="records"), indent=2))
    elif table.empty:
        print("No highlights found - try a lower --sensitivity.")
    else:
        print(table[["rank", "start_hms", "end_hms", "duration", "score"]].to_string(index=False))

    if args.export:
        for path in export_clips(y, sr, result.highlights, args.export):
            print(f"saved {path}", file=sys.stderr)
    if args.cut:
        for path in cut_media(args.file, result.highlights, args.cut):
            print(f"saved {path}", file=sys.stderr)
    if args.plot:
        from .plotting import plot_analysis

        plot_analysis(result).savefig(args.plot, dpi=120)
        print(f"saved {args.plot}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
