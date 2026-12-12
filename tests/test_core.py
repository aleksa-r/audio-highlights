import numpy as np
import pytest

from audio_highlights import HighlightConfig, analyze, detect_highlights, make_demo_audio
from audio_highlights.cli import main
from audio_highlights.core import _active_runs
from audio_highlights.io import export_clips, zip_clips


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def test_active_runs():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert _active_runs(mask) == [(1, 3), (5, 6), (7, 10)]
    assert _active_runs(np.zeros(5, dtype=bool)) == []


def test_detect_merges_close_regions_and_drops_short_ones():
    times = np.arange(0, 100, 0.1)
    score = np.zeros_like(times)
    score[(times >= 10) & (times < 15)] = 1.0  # region A
    score[(times >= 16) & (times < 20)] = 1.0  # 1 s gap -> merged with A
    score[(times >= 50) & (times < 50.5)] = 1.0  # too short
    cfg = HighlightConfig(sensitivity=0.5, min_gap=2, min_duration=1, clip_length=None, pre_roll=0)
    hl, _ = detect_highlights(times, score, cfg)
    assert len(hl) == 1
    assert hl[0].start == pytest.approx(10, abs=0.11)
    assert hl[0].end == pytest.approx(20, abs=0.11)


def test_detect_ranks_by_area_and_avoids_overlap():
    times = np.arange(0, 200, 0.1)
    score = np.zeros_like(times)
    score[(times >= 20) & (times < 25)] = 0.6
    score[(times >= 100) & (times < 120)] = 0.9
    cfg = HighlightConfig(sensitivity=0.5, max_highlights=5, clip_length=30)
    hl, _ = detect_highlights(times, score, cfg)
    assert [h.rank for h in hl] == [1, 2]
    assert hl[0].peak_time >= 100  # long + loud wins
    assert hl[0].score == 1.0
    assert not _overlaps((hl[0].start, hl[0].end), (hl[1].start, hl[1].end))
    assert all(h.duration == pytest.approx(30) for h in hl)


def test_long_moment_clip_is_centred_on_peak():
    times = np.arange(0, 200, 0.1)
    score = np.where((times > 40) & (times < 120), 0.5, 0.0)
    score[(times > 100) & (times < 104)] = 1.0  # the real climax, late in a long region
    cfg = HighlightConfig(sensitivity=0.5, clip_length=20, max_highlights=1)
    hl, _ = detect_highlights(times, score, cfg)
    assert hl[0].start <= 102 <= hl[0].end


def test_clip_is_kept_inside_the_file():
    times = np.arange(0, 60, 0.1)
    score = np.where(times > 55, 1.0, 0.0)
    hl, _ = detect_highlights(times, score, HighlightConfig(sensitivity=0.5, clip_length=20, min_duration=1),
                              duration=60)
    assert hl[0].end <= 60 and hl[0].duration == pytest.approx(20)


def test_finds_the_synthetic_events():
    y, sr, events = make_demo_audio()
    result = analyze(y, sr, HighlightConfig(max_highlights=3))
    assert len(result.highlights) == 3
    for ev in events:
        assert any(_overlaps(ev, (h.start, h.end)) for h in result.highlights)
    # the longest event (9 s) is ranked first
    assert _overlaps(events[1], (result.highlights[0].start, result.highlights[0].end))


def test_silence_gives_no_crash():
    sr = 22050
    result = analyze(np.zeros(sr * 10, dtype=np.float32), sr)
    assert result.highlights == [] or all(h.score >= 0 for h in result.highlights)


def test_invalid_config():
    with pytest.raises(ValueError):
        HighlightConfig(sensitivity=1.5)
    with pytest.raises(ValueError):
        HighlightConfig(max_highlights=0)


def test_export_and_zip(tmp_path):
    y, sr, _ = make_demo_audio(duration=40, events=((10.0, 5.0),))
    result = analyze(y, sr, HighlightConfig(max_highlights=1, clip_length=8))
    paths = export_clips(y, sr, result.highlights, tmp_path)
    assert len(paths) == 1 and paths[0].stat().st_size > 1000
    assert zip_clips(y, sr, result.highlights)[:2] == b"PK"


def test_cli(tmp_path, capsys):
    import soundfile as sf

    y, sr, _ = make_demo_audio(duration=40, events=((10.0, 5.0),))
    wav = tmp_path / "talk.wav"
    sf.write(wav, y, sr)
    assert main([str(wav), "--top", "2", "--export", str(tmp_path / "clips")]) == 0
    out = capsys.readouterr().out
    assert "rank" in out
    assert list((tmp_path / "clips").glob("*.wav"))
