"""Offline checks for the independent mastering API and command line."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

if __package__ and "." in __package__:
    from .. import master
    
else:
    import master

def tones(sr=48000):
    t = np.arange(sr) / sr
    return (0.08 * (np.sin(2 * np.pi * 75 * t) + np.sin(2 * np.pi * 900 * t))).astype(np.float32)


@pytest.mark.parametrize("shape", [(1,), (2, 1), (3, 2), (12000, 2)])
def test_shapes_and_silence(shape):
    x = np.zeros(shape, dtype=np.float64)
    y, stats = master.master_audio(x, 44100, preset="deep", compression=0.5, return_stats=True)
    assert y.shape == shape and y.dtype == np.float32 and not y.any()
    json.dumps(stats, allow_nan=False)


def test_dry_input_flat_gain_mono_and_width():
    x = np.column_stack((tones(), np.zeros(48000)))[:, ::-1]
    before = x.copy()
    x.setflags(write=False)
    y = master.master_audio(x, preset="flat", gain_db=-6)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_allclose(y, x * 10 ** (-6 / 20), atol=1e-7)
    folded = master.master_audio(x, preset="flat", width=0, match_level=False)
    np.testing.assert_allclose(folded[:, 0], x.mean(1), atol=1e-7)
    np.testing.assert_array_equal(folded[:, 0], folded[:, 1])
    np.testing.assert_array_equal(master.master_audio(x[:, 1], preset="flat"), x[:, 1])


def test_tone_and_loudness_matching():
    x = tones()
    ratios = []
    for name in ("flat", "natural", "warm", "deep"):
        y = master.master_audio(x, preset=name)
        np.testing.assert_allclose(np.linalg.norm(y), np.linalg.norm(x), rtol=2e-5)
        spec = np.abs(np.fft.rfft(y))
        ratios.append(20 * np.log10(spec[75] / spec[900]))
    assert ratios == sorted(ratios) and ratios[-1] - ratios[0] > 4.0
    # At low level, an explicit negative override must win over a positive preset.
    z = master.master_audio(x, preset="deep", bass_db=-6, match_level=False)
    assert abs(np.fft.rfft(z)[75]) < 0.7 * abs(np.fft.rfft(x)[75])


def test_peak_guard_stereo_link_and_intersample_overshoot():
    # A sine at fs/4, 45 degrees has peaks between the samples.
    y = np.tile(np.array([0.78, 0.78, -0.78, -0.78], np.float32), 40000)
    y[131071:131074] *= 1.5
    x = np.column_stack((y, -y * 0.25))
    for limiter in (True, False):
        z, stats = master.master_audio(
            x, preset="flat", ceiling_db=-1, limiter=limiter, return_stats=True
        )
        assert stats["peak_4x_db"] <= -1 + 1e-6
        assert (stats["max_limiter_db"] > 0) == limiter
        # Independent oversampling of the whole file also checks block stitching.
        probe = resample_poly(z[:, 0].astype(np.float64), 4, 1, window=("kaiser", 9.0))
        assert np.max(np.abs(probe)) <= 10 ** (-1 / 20) + 0.002
        np.testing.assert_array_equal(z[:, 1], -0.25 * z[:, 0])


def test_loudness_and_compression():
    pytest.importorskip("pyloudnorm")
    x = tones()
    y, stats = master.master_audio(x, target_lufs=-24, return_stats=True)
    assert stats["output_lufs"] == pytest.approx(-24, abs=0.1)
    assert y.shape == x.shape
    with pytest.raises(ValueError, match="400 ms"):
        master.master_audio(x[:40], target_lufs=-24)
    loud = 4 * x
    dry = master.master_audio(loud, preset="flat")
    compressed = master.master_audio(loud, preset="flat", compression=1.0)
    assert np.linalg.norm(compressed) < np.linalg.norm(dry)


@pytest.mark.parametrize("x", [np.zeros(0), np.zeros((3, 3)), np.array([np.nan]), np.ones(40, int)])
def test_reject_bad_audio(x):
    with pytest.raises(ValueError):
        master.master_audio(x)


@pytest.mark.parametrize(
    "option",
    [
        {"width": -1},
        {"bass_db": np.inf},
        {"ceiling_db": 1},
        {"compression": 3},
        {"gain_db": np.nan},
        {"preset": "unknown"},
    ],
)
def test_reject_bad_settings(option):
    with pytest.raises(ValueError):
        master.master_audio(tones(), **option)


def test_cli_matches_api_and_protects_source(tmp_path, capsys, monkeypatch):
    src, dst = tmp_path / "take.wav", tmp_path / "nested/master.flac"
    sf.write(src, tones(44100), 44100, subtype="PCM_24")
    original = src.read_bytes()
    master.main([str(src), "-o", str(dst), "--gain-db", "-0.5", "--preset", "natural"])
    report = json.loads(capsys.readouterr().out)
    assert report["samples"] == 44100 and report["gain_db"] == -0.5
    y, sr = sf.read(dst)
    arr, rate = sf.read(src, dtype="float32")
    assert rate == sr == 44100 and sf.info(dst).subtype == "PCM_24"
    np.testing.assert_allclose(
        y, master.master_audio(arr, rate, preset="natural", gain_db=-0.5), atol=2e-7
    )
    with pytest.raises(FileExistsError):
        master.master_file(src, dst)
    with pytest.raises(ValueError):
        master.master_file(src, src, overwrite=True)
    assert master.master_file(src, dst, overwrite=True) == dst

    def unsupported(*args):
        raise OSError("No hard links on this drive")

    monkeypatch.setattr(master.os, "link", unsupported)
    assert master.master_file(src).name == "take.mastered.wav"
    assert src.read_bytes() == original
