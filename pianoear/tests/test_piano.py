"""Offline checks. Run from the project root with python -m pytest -q."""

import csv

import numpy as np
import pytest
import soundfile as sf
import torch

if __package__ and "." in __package__:
    from .. import MIDI
    from ..batches import Windows
    from ..codec import HOP, LATENT, Codec
    from ..flow import Config, PianoFlow, generate, generated_history, objective
    from ..performance import FEATURES, KEYS, WIDTH, make_roll, read_midi
    from ..prepare import discover, load_pair, metadata_rows
    from ..render import write_audio
    
else:
    import MIDI
    from batches import Windows
    from codec import HOP, LATENT, Codec
    from flow import Config, PianoFlow, generate, generated_history, objective
    from performance import FEATURES, KEYS, WIDTH, make_roll, read_midi
    from prepare import discover, load_pair, metadata_rows
    from render import write_audio    

torch.set_num_threads(2)


def make_midi(path):
    tempo = [["set_tempo", 0, 500000], ["set_tempo", 480, 1000000]]
    notes = [
        ["note_on", 0, 0, 60, 100],
        ["control_change", 240, 0, 64, 81],
        ["note_on", 240, 0, 60, 0],
        ["control_change", 240, 0, 64, 0],
        ["note_on", 240, 0, 61, 93],
        ["note_off", 120, 0, 61, 17],
    ]
    path.write_bytes(MIDI.opus2midi([480, tempo, notes]))


def test_multitrack_tempo_and_pedals(tmp_path):
    path = tmp_path / "tempo.mid"
    make_midi(path)
    events, stats = read_midi(path)
    assert stats["notes"] == 2
    assert [e[0] for e in events] == [0, 25, 50, 100, 150, 175]
    x = make_roll(events, 50, stats["midi_seconds"]).reshape(-1, WIDTH)
    k = 60 - 21
    assert x[0, KEYS + k] == 100 and x[49, k] == 100
    assert x[50, k] == 0 and x[50, KEYS * 2 + k] == 127
    assert x[25, -3] == 81 and x[99, KEYS * 3 + k] == 100
    assert x[100, KEYS * 3 + k] == 0 and x[150, KEYS + k + 1] == 93
    assert not x[176:].any()


def test_sostenuto_only_latches_held_keys():
    ev = [
        (0, "on", 0, 0, 83),
        (1, "cc", 0, 66, 127),
        (2, "on", 0, 1, 90),
        (3, "off", 0, 0, 0),
        (4, "off", 0, 1, 0),
        (5, "cc", 0, 67, 42),
        (6, "cc", 0, 66, 0),
    ]
    x = make_roll(ev, 3, 0.12).reshape(-1, WIDTH)
    assert x[5, 3 * KEYS] == 83 and x[5, 3 * KEYS + 1] == 0 and x[5, -1] == 42
    assert x[6, 3 * KEYS] == 0


def test_invalid_midi_is_rejected(tmp_path):
    f = tmp_path / "bad.mid"
    f.write_bytes(b"bad input")
    with pytest.raises(ValueError):
        read_midi(f)


def test_nested_real_io_and_official_split(tmp_path):
    root = tmp_path / "maestro-v3.0.0"
    (root / "2018").mkdir(parents=True)
    make_midi(root / "2018/foo.midi")
    t = np.arange(2 * 44100) / 44100
    sf.write(root / "2018/foo.wav", 0.15 * np.sin(2 * np.pi * 220 * t), 44100)
    with (root / "maestro-v3.0.0.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "midi_filename", "audio_filename"])
        w.writerow(["validation", "2018/foo.midi", "2018/foo.wav"])
        w.writerow(["test", "2018/missing.mid", "2018/missing.wav"])
    with pytest.raises(ValueError, match="missing pairs"):
        discover(tmp_path)
    (p,) = discover(tmp_path, allow_missing=True)
    assert p["split"] == "validation"
    audio, m, info = load_pair(tmp_path, p, 1)
    assert audio.shape == (96000, 2) and m.shape == (50, FEATURES)
    np.testing.assert_array_equal(audio[:, 0], audio[:, 1])
    assert info["delta"] == pytest.approx(0.25)


def test_json_and_stem_fallback(tmp_path):
    f = tmp_path / "maestro.json"
    f.write_text(
        '{"midi_filename":{"0":"abc.mid"},"audio_filename":{"0":"abc.wav"},"split":{"0":"train"}}'
    )
    assert metadata_rows(f)[0]["split"] == "train"
    f.unlink()
    for directory in ("train", "validation", "test"):
        d = tmp_path / directory / "2009"
        d.mkdir(parents=True)
        (d / "same.MID").touch()
        (d / "same.WAV").touch()
    assert sorted(p["split"] for p in discover(tmp_path)) == ["test", "train", "validation"]


def test_padded_batches_never_cross_songs(tmp_path):
    d = dict(records=[], mean=[1.0] * 128, std=[2.0] * 128)
    for i in [5, 9]:
        np.save(tmp_path / f"{i}.m.npy", np.full((5, FEATURES), i, np.uint8))
        np.save(tmp_path / f"{i}.z.npy", np.full((5, 128), i, np.float16))
        d["records"].append(dict(split="train", frames=5, key=str(i)))
    w = Windows(tmp_path, d, "train", torch.device("cpu"))
    m, z, v = w.get(torch.tensor([0, 1]), torch.tensor([4, 0]), 3)
    assert v.tolist() == [[True] * 4 + [False] * 2, [False] * 3 + [True] * 3]
    assert m[0, :, 0].tolist() == [5, 5, 5, 5, 0, 0]
    assert z[1, :, 0].tolist() == [0, 0, 0, 4, 4, 4]


@pytest.mark.parametrize("flash", [True, False])
def test_training_and_generated_examples(flash):
    cfg = Config(64, 1, 2, 8)
    net = PianoFlow(cfg, flash=flash)
    gen = torch.Generator().manual_seed(7)
    batch = (
        torch.randint(128, (4, 16, FEATURES), dtype=torch.uint8),
        torch.randn(4, 16, 128),
        torch.ones(4, 16, dtype=torch.bool),
    )
    old = batch[1].clone()
    generated_history(net, batch, gen, steps=2)
    assert not torch.equal(old[0, :8], batch[1][0, :8])
    torch.testing.assert_close(old[:, 8:], batch[1][:, 8:])
    loss = objective(net, batch, gen)
    loss.backward()
    assert torch.isfinite(loss) and net.out.weight.grad.abs().sum() > 0


def test_history_is_exact_previous_generation_and_resets():
    model = PianoFlow(Config(64, 1, 2, 8)).eval()
    # Record the history supplied to the actual transformer velocity function.
    seen = []
    fn = model.velocity

    def spy(score, history, x, t, roles):
        seen.append(history.detach().clone())
        return fn(score, history, x, t, roles)

    model.velocity = spy
    data = np.zeros((19, FEATURES), np.uint8)

    def run():
        return generate(
            model, data, torch.Generator().manual_seed(115), steps=1, guidance=1, solver="euler"
        )

    a = run()
    assert a.shape == (19, 128)
    assert not seen[0].any()
    torch.testing.assert_close(seen[1][0], a[:8])
    torch.testing.assert_close(seen[2][0], a[8:16])
    torch.testing.assert_close(run(), a)
    assert not seen[3].any()


def test_padding_not_optimized():
    net = PianoFlow(Config(64, 1, 2, 4))
    m = torch.zeros((1, 8, FEATURES), dtype=torch.uint8)
    v = torch.tensor([[True] * 6 + [False] * 2])
    z = torch.randn((1, 8, LATENT))

    def compute():
        return objective(net, (m, z, v), torch.Generator().manual_seed(1), False)

    first = compute()
    z[:, -2:] += 1000
    torch.testing.assert_close(first, compute())


class FrameEcho:
    def encode_audio(self, a, chunked, deterministic):
        assert deterministic and not chunked
        return a[:, :1, ::HOP].expand(-1, LATENT, -1)

    def decode_audio(self, z, chunked):
        return z[:, :2].repeat_interleave(HOP, dim=2)


def test_codec_overlap_and_sample_exact_tail(tmp_path):
    codec = Codec.__new__(Codec)
    codec.net = FrameEcho()
    codec.device = torch.device("cpu")
    codec.cuda = False
    a = np.repeat(np.linspace(0, 1.9, 23, dtype=np.float32), HOP)[:-71]
    z = codec.encode(np.column_stack((a, a)), batch=3, block=4, guard=2)
    np.testing.assert_allclose(z[:, 0], a[::HOP])
    y = np.concatenate(list(codec.decode_blocks(z, block=4, guard=2)))
    np.testing.assert_allclose(y[: len(a), 0], a)
    path = tmp_path / "tiny.wav"
    result = write_audio(codec, z, path, len(a), block=4)
    assert result["gain"] < 1
    audio, sr = sf.read(path, always_2d=True)
    assert sr == 48000 and audio.shape == (len(a), 2)
    assert audio.max() <= 0.9951 and audio[-1, 0] == 0


def test_cfg_knows_the_difference_between_a_rest_and_no_midi():
    model = PianoFlow(Config(64, 1, 2, 8)).eval()
    seen = []
    fn = model.velocity

    def spy(score, history, x, t, roles):
        seen.append(roles.clone())
        return fn(score, history, x, t, roles)

    model.velocity = spy
    generate(
        model,
        np.zeros((8, FEATURES), np.uint8),
        torch.Generator(),
        steps=1,
        guidance=1.2,
        solver="euler",
    )
    assert torch.equal(seen[0][0] + 4, seen[0][1])


def test_nonzero_readout_uses_both_inputs():
    torch.manual_seed(12)
    model = PianoFlow(Config(64, 2, 2, 8)).eval()
    torch.nn.init.normal_(model.out.weight, std=0.02)
    x = torch.randint(0, 128, (1, 16, FEATURES), dtype=torch.uint8)
    z = torch.randn(1, 8, 128)
    y = torch.randn_like(z)
    t = torch.tensor([0.3])
    roles = torch.tensor([[1] * 8 + [2] * 8])
    with torch.no_grad():
        baseline = model(x, z, y, t, roles)
        no_past = model(x, z * 0, y, t, roles)
        no_score = model(x * 0, z, y, t, roles)
    assert not torch.allclose(baseline, no_past)
    assert not torch.allclose(baseline, no_score)
