"""Loading media and exporting highlight clips."""

from __future__ import annotations

import io
import shutil
import subprocess
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .core import Highlight

AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


def load_audio(path: str | Path, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Load any audio (or video, if ffmpeg is installed) file as a mono waveform.

    Args:
        path: File to load.
        sr: Target sample rate. Resampling keeps analysis consistent across files.

    Returns:
        ``(waveform, sample_rate)``.
    """
    import librosa

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    y, sr_out = librosa.load(path, sr=sr, mono=True)
    return y, int(sr_out)


def clip_to_wav_bytes(y: np.ndarray, sr: int, start: float, end: float) -> bytes:
    """Return the ``[start, end)`` slice of a waveform encoded as WAV bytes."""
    import soundfile as sf

    a, b = int(start * sr), int(end * sr)
    buf = io.BytesIO()
    sf.write(buf, y[a:b], sr, format="WAV")
    return buf.getvalue()


def export_clips(
    y: np.ndarray,
    sr: int,
    highlights: Iterable[Highlight],
    out_dir: str | Path,
    prefix: str = "highlight",
) -> list[Path]:
    """Write each highlight as a WAV file and return the created paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for h in highlights:
        p = out / f"{prefix}_{h.rank:02d}_{int(h.start)}s-{int(h.end)}s.wav"
        p.write_bytes(clip_to_wav_bytes(y, sr, h.start, h.end))
        paths.append(p)
    return paths


def zip_clips(y: np.ndarray, sr: int, highlights: Iterable[Highlight]) -> bytes:
    """All highlights as WAV files inside an in-memory ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for h in highlights:
            name = f"highlight_{h.rank:02d}_{int(h.start)}s-{int(h.end)}s.wav"
            zf.writestr(name, clip_to_wav_bytes(y, sr, h.start, h.end))
    return buf.getvalue()


def cut_media(
    source: str | Path, highlights: Iterable[Highlight], out_dir: str | Path
) -> list[Path]:
    """Cut the original file (audio *or video*) into highlight clips with ffmpeg.

    Streams are copied without re-encoding, so this is fast and lossless. Cuts snap
    to the nearest key frame, so clip boundaries may shift by a second or so.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed; use export_clips() for WAV output")
    source = Path(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for h in highlights:
        p = out / f"{source.stem}_highlight_{h.rank:02d}{source.suffix}"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{h.start:.2f}", "-i", str(source),
            "-t", f"{h.duration:.2f}", "-c", "copy", str(p),
        ]
        subprocess.run(cmd, check=True)
        paths.append(p)
    return paths
