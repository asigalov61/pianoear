"""Fast, offline wiring checks. Use check_compile.py for numerical Inductor tests."""

import argparse

import numpy as np
import pytest
import torch

if __package__ and "." in __package__:
    from ..compile_utils import add_compile_args, compile_kernel, compile_modes, mode_from_args
    from ..flow import Config, PianoFlow, generate
    from ..performance import FEATURES

else:
    from compile_utils import add_compile_args, compile_kernel, compile_modes, mode_from_args
    from flow import Config, PianoFlow, generate
    from performance import FEATURES


def test_cli_mode_selection_and_legacy_switch():
    ap = argparse.ArgumentParser()
    add_compile_args(ap)
    assert mode_from_args(ap.parse_args([])) == "eager"
    assert mode_from_args(argparse.Namespace(compile=True)) == "default"
    assert mode_from_args(ap.parse_args(["--compile"])) == "default"
    assert mode_from_args(ap.parse_args(["--no-compile"])) == "eager"
    for mode in compile_modes():
        assert mode_from_args(ap.parse_args(["--compile-mode", mode])) == mode
    with pytest.raises(SystemExit):
        ap.parse_args(["--compile", "--no-compile"])


def test_eager_never_compiles(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Eager mode called torch.compile")

    monkeypatch.setattr(torch, "compile", unexpected)
    for mode in ("eager", "off", "disabled", False, None):
        assert compile_kernel(abs, mode) is abs
    with pytest.raises(ValueError, match="Unknown compile mode"):
        compile_kernel(abs, "bogus")


def test_velocity_hook_drives_all_midpoint_calls_without_state_changes(monkeypatch):
    model = PianoFlow(Config(64, 1, 2, 4)).eval().requires_grad_(False)
    keys = tuple(model.state_dict())
    calls = []

    def compile_spy(fn, **kw):
        assert kw == dict(mode="default", backend="inductor", dynamic=False, fullgraph=True)

        def run(*args):
            calls.append(args[2].shape)
            return fn(*args)

        return run

    monkeypatch.setattr(torch, "compile", compile_spy)
    predictor = compile_kernel(model.velocity, "default")
    score = np.zeros((9, FEATURES), dtype=np.uint8)
    generate(model, score, torch.Generator(), steps=2, velocity_fn=predictor)
    assert calls == [(2, 4, 128)] * 12
    assert tuple(model.state_dict()) == keys
