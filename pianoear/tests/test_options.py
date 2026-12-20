"""Offline regression tests for pedal handling, configurable splits and duration policy."""

import argparse
import csv
import io
import json
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import soundfile as sf
import torch

if __package__ and "." in __package__:
    from .. import MIDI
    from .. import prepare
    from .. import render
    from .. import train
    from ..batches import Windows
    from ..codec import HOP, LATENT, RATE, SHA
    from ..flow import Config, PianoFlow
    from ..performance import FEATURES, KEYS, WIDTH, make_roll, read_midi, resolve_pedals

else:
    import MIDI
    import prepare
    import render
    import train
    from batches import Windows
    from codec import HOP, LATENT, RATE, SHA
    from flow import Config, PianoFlow
    from performance import FEATURES, KEYS, WIDTH, make_roll, read_midi, resolve_pedals


def performance_bytes(offset=0):
    """Return a short performance with note-off at 40 ms and damper-up at 120 ms."""
    track = [
        ["set_tempo", 0, 500000],
        ["note_on", offset, 0, 60, 92],
        ["control_change", 2, 0, 64, 90],
        ["note_off", 2, 0, 60, 0],
        ["control_change", 8, 0, 64, 0],
    ]
    return MIDI.opus2midi([50, track])


def write_pair(root, name="take", offset=0, samples=RATE // 4):
    (root / f"{name}.mid").write_bytes(performance_bytes(offset))
    sf.write(root / f"{name}.wav", np.linspace(-0.1, 0.1, samples), RATE)
    return {"midi": f"{name}.mid", "audio": f"{name}.wav"}


def test_resolve_repeated_key_reset_and_short_tap():
    events = [
        (0, "on", 0, 0, 97),
        (1, "cc", 0, 64, 64),
        (2, "off", 0, 0, 0),
        (3, "on", 0, 0, 71),
        (5, "off", 0, 0, 0),
        (6, "cc", 0, 67, 96),
        (8, "cc", 0, 121, 0),
        (9, "on", 0, 1, 60),
        (9, "off", 0, 1, 0),
    ]
    original = make_roll(events, 3, 0.12)
    saved = original.copy()
    original.setflags(write=False)
    result = resolve_pedals(original)
    np.testing.assert_array_equal(original, saved)
    np.testing.assert_array_equal(original, make_roll(events, 3, 0.12, pedals=True))
    np.testing.assert_array_equal(result, make_roll(events, 3, 0.12, pedals=False))
    np.testing.assert_array_equal(resolve_pedals(result), result)
    assert result.shape == (3, 1420) and result.dtype == np.uint8
    x = result.reshape(-1, WIDTH)
    assert not x[:, -3:].any()
    np.testing.assert_array_equal(x[:, :KEYS], x[:, 3 * KEYS : 4 * KEYS])
    assert x[:, 0].tolist() == [97] * 3 + [71] * 5 + [0] * 4
    assert x[[0, 3], KEYS].tolist() == [97, 71]
    assert np.flatnonzero(x[:, 2 * KEYS]).tolist() == [3, 8]
    assert x[9, KEYS + 1] == 60 and x[9, 2 * KEYS + 1] == 127


def test_sostenuto_damper_transfer_soft_pedal_and_stuck_tail():
    events = [
        (0, "on", 1, 0, 80),
        (1, "cc", 0, 66, 100),
        (2, "off", 1, 0, 0),
        (2, "cc", 0, 67, 127),
        (2, "on", 0, 1, 99),
        (3, "off", 0, 1, 0),
        (4, "cc", 0, 64, 80),
        (5, "cc", 0, 66, 0),
        (7, "cc", 0, 64, 63),
        (8, "on", 0, 2, 77),
        (9, "cc", 0, 64, 127),
        (10, "off", 0, 2, 0),
    ]
    x = make_roll(events, 5, 0.12, pedals=False).reshape(-1, WIDTH)
    assert x[:7, 0].tolist() == [80] * 7 and x[7, 0] == 0
    assert x[2, 1] == 99 and x[3, 1] == 0
    assert x[11, 2] == 77 and not x[13:].any()
    assert not x[:, -3:].any()
    for k, t in enumerate([7, 3, 12]):
        assert np.flatnonzero(x[:, 2 * KEYS + k]).tolist() == [t]


def test_legacy_mmap_resolution_matches_complete_piece_at_window_boundaries(tmp_path):
    events = [
        (0, "on", 0, 0, 90),
        (1, "cc", 0, 64, 100),
        (2, "off", 0, 0, 0),
        (8, "cc", 0, 64, 0),
        (13, "on", 1, 1, 72),
        (19, "off", 1, 1, 0),
    ]
    full = make_roll(events, 6, 0.24)
    np.save(tmp_path / "a.m.npy", full)
    np.save(tmp_path / "a.z.npy", np.zeros((6, LATENT), np.float16))
    doc = {
        "records": [{"key": "a", "split": "train", "frames": 6}],
        "mean": [0.0] * LATENT,
        "std": [1.0] * LATENT,
    }
    data = Windows(tmp_path, doc, "train", "cpu", pedals=False)
    m, _, _ = data.get(torch.zeros(6, dtype=torch.long), torch.arange(6), 2)
    padded = np.pad(resolve_pedals(full), ((2, 2), (0, 0)))
    for i in range(6):
        np.testing.assert_array_equal(m[i].numpy(), padded[i : i + 4])
    assert m[4, 0, 2 * KEYS] == 127
    np.testing.assert_array_equal(np.load(tmp_path / "a.m.npy"), full)
    with pytest.raises(ValueError, match="no pedal CCs"):
        Windows(tmp_path, dict(doc, pedals=False), "train", "cpu", pedals=True)


@pytest.mark.parametrize(
    "n,ratios,expected",
    [
        (100, (90, 5, 5), (90, 5, 5)),
        (100, (0.98, 0.01, 0.01), (98, 1, 1)),
        (3, (98, 1, 1), (1, 1, 1)),
        (9, (80, 20, 0), (7, 2, 0)),
        (5, (100, 0, 0), (5, 0, 0)),
    ],
)
def test_split_counts(n, ratios, expected):
    assert prepare.split_counts(n, ratios) == expected


@pytest.mark.parametrize(
    "ratios", [(0, 50, 50), (99, 1, -1), (90, 10, 5), (float("nan"), 0, 0), (0.9, 0.1)]
)
def test_invalid_ratios(ratios):
    with pytest.raises(ValueError):
        prepare.split_counts(100, ratios)


def test_explicit_ratios_override_labels_only_on_request(tmp_path):
    with (tmp_path / "maestro.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["midi_filename", "audio_filename", "split"])
        for i in range(20):
            for ext in ("mid", "wav"):
                (tmp_path / f"{i}.{ext}").touch()
            writer.writerow([f"{i}.mid", f"{i}.wav", "train"])
    assert all(p["split"] == "train" for p in prepare.discover(tmp_path))
    custom = prepare.discover(tmp_path, split_ratios=(75, 20, 5))
    assert Counter(p["split"] for p in custom) == {"train": 15, "validation": 4, "test": 1}
    (tmp_path / "maestro.csv").unlink()
    assert prepare.discover(tmp_path, split_ratios=(0.75, 0.2, 0.05)) == custom
    fallback = prepare.discover(tmp_path)
    assert [p["split"] for p in fallback] == ["validation"] * 2 + ["test"] * 2 + ["train"] * 16
    assert [p["midi"] for p in fallback] == [p["midi"] for p in custom]
    with pytest.raises(ValueError, match="Too few"):
        prepare.split_counts(2, (98, 1, 1))


@pytest.mark.parametrize("samples", [HOP * 2, RATE // 4])
def test_signed_tolerance_and_other_audio_checks(tmp_path, caplog, samples):
    pair = write_pair(tmp_path, samples=samples)
    assert prepare.load_pair(tmp_path, pair, 0.01) is None
    assert "Skipping take.mid and take.wav" in caplog.text
    x, m, info = prepare.load_pair(tmp_path, pair, 0.01, ignore_alignment_threshold=True, pedals=False)
    assert "Keeping take.mid and take.wav" in caplog.text
    assert f"{info['delta']:+.6f}s" in caplog.text
    assert x.shape == (samples, 2) and not m.reshape(-1, WIDTH)[:, -3:].any()
    assert prepare.load_pair(tmp_path, pair, abs(info["delta"])) is not None
    sf.write(tmp_path / pair["audio"], np.zeros(samples), RATE)
    with pytest.raises(ValueError, match="Silent audio"):
        prepare.load_pair(tmp_path, pair, 0.01, ignore_alignment_threshold=True)


def test_override_keeps_midi_that_starts_after_the_audio(tmp_path, caplog):
    p = write_pair(tmp_path, offset=100)
    x, m, info = prepare.load_pair(tmp_path, p, 0.1, ignore_alignment_threshold=True)
    assert not m.any() and len(x) == RATE // 4
    assert info["attacks_outside_audio"] and "no MIDI attacks" in caplog.text


class OfflineCodec:
    """Exercise complete CLI paths without external weights."""

    def __init__(self, *args):
        pass

    def encode(self, audio, *args):
        frames = (len(audio) + HOP - 1) // HOP
        return np.repeat(np.arange(frames, dtype=np.float32)[:, None], LATENT, axis=1)

    def decode_blocks(self, z, block=None):
        yield np.repeat(z[:, :2], HOP, axis=0) * 0.01


def test_relaxed_cache_cannot_bypass_strict_filter(tmp_path, caplog, monkeypatch):
    root, cache = tmp_path / "pairs", tmp_path / "cache"
    root.mkdir()
    write_pair(root, "aligned", samples=3 * HOP)
    write_pair(root, "late", offset=100)
    monkeypatch.setattr(prepare, "Codec", OfflineCodec)
    a = argparse.Namespace(
        root=root,
        cache=cache,
        allow_missing=False,
        metadata=None,
        prefetch=1,
        scan_only=False,
        limit_per_split=None,
        block=64,
        batch=1,
        device="cpu",
        weights=None,
        tolerance=0.01,
        force=False,
        verify=True,
        split_ratios=(100, 0, 0),
        ignore_alignment_threshold=True,
    )
    prepare.main(a)
    doc = json.loads((cache / "manifest.json").read_text())
    assert len(doc["records"]) == 2
    caplog.clear()
    with monkeypatch.context() as m:
        m.setattr(prepare, "Codec", lambda *args: pytest.fail("Cache hit should skip the codec"))
        prepare.main(a)
    assert "Keeping late.mid" in caplog.text
    a.ignore_alignment_threshold = False
    prepare.main(a)
    strict = json.loads((cache / "manifest.json").read_text())
    assert [p["midi"] for p in strict["records"]] == ["aligned.mid"]
    assert strict["id"] != doc["id"] and "Skipping late.mid" in caplog.text


@pytest.mark.parametrize("explicit_pedals", [True, False])
def test_checkpoint_inheritance_and_render_overrides(tmp_path, monkeypatch, explicit_pedals):
    pair = write_pair(tmp_path)
    path = tmp_path / pair["midi"]
    events, stats = read_midi(path)
    original = make_roll(events, 3, stats["midi_seconds"])
    cfg = Config(64, 1, 2, 4)
    model = PianoFlow(cfg, flash=False)
    state = dict(
        config=asdict(cfg),
        ema=model.state_dict(),
        codec=SHA,
        step=29,
        cache_id="sample",
        mean=[0.0] * LATENT,
        std=[1.0] * LATENT,
    )
    if not explicit_pedals:
        state["pedals"] = False
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(state, checkpoint)
    monkeypatch.setattr(render, "Codec", OfflineCodec)
    rolls = []

    def capture(model, m, *args, **kwargs):
        rolls.append(m)
        return torch.zeros((len(m), LATENT))

    monkeypatch.setattr(render, "generate", capture)
    piano = render.PianoRenderer(checkpoint, device="cpu", flash=False)
    assert piano.pedals is explicit_pedals
    assert set(piano.model.state_dict()) == set(state["ema"])
    piano.render(path, tail=0)
    np.testing.assert_array_equal(rolls[-1], original if explicit_pedals else resolve_pedals(original))
    piano.render(io.BytesIO(path.read_bytes()), tail=0, pedals=False)
    np.testing.assert_array_equal(rolls[-1], resolve_pedals(original))
    piano.render_score(MIDI.midi2score(path.read_bytes()), tail=0, pedals=True)
    np.testing.assert_array_equal(rolls[-1], original)
    assert piano.pedals is explicit_pedals
    render.render_midi(path.read_bytes(), checkpoint, tail=0, device="cpu", pedals=False)
    np.testing.assert_array_equal(rolls[-1], resolve_pedals(original))
    doc = dict(
        schema=1,
        codec=SHA,
        id="sample",
        records=[dict(midi=pair["midi"], key="x", frames=3, samples=HOP * 3, split="test")],
    )
    np.save(tmp_path / "x.m.npy", original)
    np.save(tmp_path / "x.z.npy", np.zeros((3, LATENT), np.float16))
    prepare.save_json(tmp_path / "manifest.json", doc)
    result = piano.render(cache=tmp_path, split="test", pedals=False)
    assert result.reference_audio.shape == (3 * HOP, 2)
    np.testing.assert_array_equal(rolls[-1], resolve_pedals(original))
    np.testing.assert_array_equal(np.load(tmp_path / "x.m.npy"), original)
    doc["pedals"] = False
    np.save(tmp_path / "x.m.npy", resolve_pedals(original))
    prepare.save_json(tmp_path / "manifest.json", doc)
    with pytest.raises(ValueError, match="no pedal CCs"):
        piano.render(cache=tmp_path, split="test", pedals=True)


@pytest.mark.parametrize("train_only", [False, True])
def test_training_saves_and_restores_pedal_mode(tmp_path, monkeypatch, train_only):
    cache, run = tmp_path / "cache", tmp_path / "run"
    cache.mkdir()
    pieces = []
    for split in ("train",) if train_only else ("train", "validation"):
        pieces.append(dict(key=split, frames=8, split=split))
        np.save(cache / f"{split}.m.npy", np.zeros((8, FEATURES), np.uint8))
        np.save(cache / f"{split}.z.npy", np.ones((8, LATENT), np.float16))
    doc = dict(
        schema=1, id="sample", codec=SHA, records=pieces, mean=[0.0] * LATENT, std=[1.0] * LATENT
    )
    if train_only:
        doc.update(pedals=False, split_ratios=[100, 0, 0])
    prepare.save_json(cache / "manifest.json", doc)
    monkeypatch.setattr(train, "plot", lambda *args: None)
    a = argparse.Namespace(
        cache=cache,
        run=run,
        device="cpu",
        preset="tiny",
        store="mmap",
        steps=1,
        batch=1,
        chunk=4,
        warmup=1,
        accum=1,
        log_every=1,
        val_every=1,
        val_batches=1,
        save_every=1,
        rollout_every=0,
        rollout_start=1,
        seed=42,
        threads=2,
        lr=0.0002,
        ema=0.99,
        compile=False,
        auto_batch=False,
        no_flash=True,
        fp32=True,
        resume=False,
        debug=False,
        benchmark=False,
        pedals=None if train_only else False,
    )
    train.train(a)
    assert (run / "best.pt").exists() != train_only
    for filename in ("last.pt",) if train_only else ("last.pt", "best.pt"):
        state = torch.load(run / filename, weights_only=True, map_location="cpu")
        assert state["pedals"] is False and "pedals" not in state["config"]
    a.resume, a.steps, a.pedals = True, 2, True
    with pytest.raises(ValueError, match="Cannot change pedal mode"):
        train.train(a)
    a.pedals = None
    train.train(a)
    state = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
    assert state["step"] == 2 and state["pedals"] is False
