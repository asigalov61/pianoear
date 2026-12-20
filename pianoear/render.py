"""Render solo piano MIDI with a PianoEAR EMA checkpoint and EAR_VAE2.

    from pianoear import PianoRenderer       # or: from render import PianoRenderer
    piano = PianoRenderer("piano_runs/full/best.pt")
    take = piano.render("10.mid", seed=42)
    print(take.audio.shape, take.sample_rate, take.stats)
    take.save("blue_bird.wav")

The Python API creates no output files by default. The CLI keeps the original WAV,
JSON, plots, held-out evaluation and optional .npy outputs.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO, ClassVar, Literal

import numpy as np
import soundfile as sf
import torch

import warnings

warnings.filterwarnings(
    "ignore",
    message=r"The length of signal is shorter than the length parameter.*",
    category=UserWarning,
)

if __package__:
    from . import MIDI, performance
    from .codec import DEFAULT_DEVICE, FPS, HOP, LATENT, RATE, SHA, Codec
    from .compile_utils import add_compile_args, compile_kernel, mode_from_args, normalize_mode
    from .flow import Config, PianoFlow, generate
else:  # Original flat training directory
    import MIDI
    import performance
    from codec import DEFAULT_DEVICE, FPS, HOP, LATENT, RATE, SHA, Codec
    from compile_utils import add_compile_args, compile_kernel, mode_from_args, normalize_mode
    from flow import Config, PianoFlow, generate

KEYS, WIDTH = performance.KEYS, performance.WIDTH
PathLike = str | os.PathLike[str]
MidiInput = PathLike | bytes | bytearray | memoryview | BinaryIO
_LOG = logging.getLogger(__name__)
__all__ = ["PianoRenderer", "RenderResult", "load_model", "main", "render_midi", "write_audio"]


def load_model(checkpoint, device=DEFAULT_DEVICE, flash=True):
    """Return (EMA model, mean, std, training step, cache ID) with strict weight loading.

    model.pedals records the training representation. Older checkpoints omit
    this field and use the original continuous CC features. The five return
    values and model configuration remain compatible with existing callers.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if state["codec"] != SHA:
        raise ValueError("EAR model mismatch")
    mu = np.asarray(state["mean"], np.float32)
    sd = np.asarray(state["std"], np.float32)
    if any(a.shape != (LATENT,) or not np.isfinite(a).all() for a in (mu, sd)) or (sd <= 0).any():
        raise ValueError("Invalid latent normalization statistics in checkpoint")
    model = PianoFlow(Config(**state["config"]), flash=flash)
    model.load_state_dict(state["ema"], strict=True)
    model.pedals = state.get("pedals", True)
    return model.eval().requires_grad_(False).to(device), mu, sd, state["step"], state["cache_id"]


def _wav_path(path):
    """Normalize a destination path and require a WAV extension."""
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError("Expected a .wav output path")
    return path


@contextmanager
def _atomic(path):
    """Only publish a finished file. Use unique staging names on the same volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / ("out" + path.suffix)
        yield tmp
        os.replace(tmp, path)


def _write_wav(path, blocks, samples):
    """Write exactly samples stereo frames as PCM-24, using RF64 for large files."""
    with (
        _atomic(path) as tmp,
        sf.SoundFile(
            tmp,
            "w",
            RATE,
            2,
            subtype="PCM_24",
            format="RF64" if samples * 6 >= 2**32 - 64 else "WAV",
        ) as out,
    ):
        for block in blocks:
            out.write(block)
        if out.tell() != samples:
            raise RuntimeError("Incomplete WAV write")


@dataclass(slots=True, eq=False)
class RenderResult:
    """48 kHz float32 stereo [samples, 2] and JSON-compatible render statistics.

    Audio is None in file-only mode. Optional latents are denormalized
    float32 EAR vectors [frames, 128]. Reference audio is for cache runs only.
    """

    audio: np.ndarray | None = field(repr=False)
    stats: dict
    path: Path | None = None
    latents: np.ndarray | None = field(default=None, repr=False)
    reference_audio: np.ndarray | None = field(default=None, repr=False)
    sample_rate: ClassVar[int] = RATE

    def _audio(self):
        """Return the waveform or explain how to retrieve a file-only result."""
        if self.audio is None:
            raise ValueError("File-only result. Read result.path or use return_audio=True.")
        return self.audio

    def save(self, path: PathLike) -> Path:
        """Save the in-memory waveform as stereo PCM-24 without any further gain or fade."""
        path = _wav_path(path)
        audio = self._audio()
        _write_wav(path, (audio,), len(audio))
        return path

    def wav_bytes(self) -> bytes:
        """Encode an in-memory PCM-24 WAV, e.g. for a web response."""
        buf = io.BytesIO()
        sf.write(buf, self._audio(), RATE, format="WAV", subtype="PCM_24")
        return buf.getvalue()


def _decode(codec, z, samples, block, path, return_audio):
    """One decoder pass, one end fade and one global peak guard for every mode."""
    if not 0 < samples <= len(z) * HOP:
        raise ValueError("Invalid sample count")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.empty((samples, 2), np.float32) if return_audio else None
    # For long file-only renders, spool float blocks before applying global gain.
    offset, peak = 0, 0.0
    fade = min(samples, RATE // 50)
    with nullcontext() if return_audio else TemporaryFile(dir=path.parent) as raw:
        for data in codec.decode_blocks(z, block=block):
            x = np.array(data[: samples - offset], dtype=np.float32, copy=True, order="C")
            if x.ndim != 2 or x.shape[1] != 2 or not len(x):
                raise RuntimeError("Decoder must yield nonempty stereo blocks")
            start = max(0, samples - fade - offset)
            if start < len(x):
                idx = np.arange(offset + start, offset + len(x))
                x[start:] *= ((samples - 1 - idx) / max(1, fade - 1))[:, None]
            maximum = float(np.abs(x).max())
            if not math.isfinite(maximum):
                raise FloatingPointError("Nonfinite decoder output")
            peak = max(peak, maximum)
            if audio is None:
                x.tofile(raw)
            else:
                audio[offset : offset + len(x)] = x
            offset += len(x)
            if offset == samples:
                break
        if offset != samples:
            raise RuntimeError(f"Only {offset} of {samples} samples were decoded")
        gain = min(1.0, 0.995 / max(peak, 1e-12))
        if audio is not None:
            if gain != 1.0:
                audio *= gain
            if path is not None:
                _write_wav(path, (audio,), samples)
        else:

            def blocks():
                raw.seek(0)
                while True:
                    part = np.fromfile(raw, np.float32, count=RATE * 2 * 10)
                    if not part.size:
                        return
                    yield part.reshape(-1, 2) * gain

            _write_wav(path, blocks(), samples)
    return audio, {"samples": samples, "seconds": samples / RATE, "raw_peak": peak, "gain": gain}


def write_audio(codec, z, path, samples, block=None):
    """Original bounded-memory decoder for denormalized EAR latents."""
    return _decode(codec, z, samples, block, _wav_path(path), False)[1]


def _midi_input(midi):
    """Return the source label, timed events and statistics for a MIDI path or byte stream."""
    if isinstance(midi, (str, os.PathLike)):
        return str(midi), *performance.read_midi(midi)
    raw = midi.read() if hasattr(midi, "read") else midi
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("Pass a MIDI path, MIDI bytes, a binary stream, or use render_score()")
    raw = bytes(raw)
    source = str(getattr(midi, "name", "<memory>"))
    if hasattr(performance, "read_midi_bytes"):
        return source, *performance.read_midi_bytes(raw, source)
    # Original performance.py accepts paths only. Reuse its exact training parser.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "input.mid"
        path.write_bytes(raw)
        return source, *performance.read_midi(path)


def _duration(samples, seconds):
    """Apply the optional duration cap and round up to a whole number of EAR frames."""
    if seconds is not None:
        samples = min(samples, round(seconds * RATE))
    if samples < 1:
        raise ValueError("Duration must contain at least one sample")
    return samples, (samples + HOP - 1) // HOP


def _cache_input(cache, identity, split, index, seconds, *, pedals=None):
    """Read a held-out prefix, resolving cached pedal holds on demand without disk writes."""
    root = Path(cache)
    doc = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if doc["schema"] != 1 or doc["codec"] != SHA or doc["id"] != identity:
        raise ValueError("Evaluation requires the cache used for this checkpoint")
    cached_pedals = doc.get("pedals", True)
    if pedals and not cached_pedals:
        raise ValueError("This cache has no pedal CCs. Use the original MIDI file for --pedals.")
    if split not in ("validation", "test"):
        raise ValueError("Expected split='validation' or 'test'")
    pieces = [p for p in doc["records"] if p["split"] == split]
    if not 0 <= index < len(pieces):
        raise IndexError(f"Available {split} pieces: {len(pieces)}")
    piece = pieces[index]
    samples, frames = _duration(piece["samples"], seconds)
    key = piece["key"]
    if not key or not key.isalnum():
        raise ValueError("Invalid cache key")
    m, z = (np.load(root / f"{key}.{s}.npy", mmap_mode="r", allow_pickle=False) for s in ("m", "z"))
    if (
        m.shape != (piece["frames"], performance.FEATURES)
        or m.dtype != np.uint8
        or z.shape != (len(m), LATENT)
        or z.dtype != np.float16
        or len(m) < frames
    ):
        raise ValueError("Invalid cached piano roll or EAR latents")
    roll = (
        performance.resolve_pedals(m[:frames])
        if cached_pedals and pedals is False
        else m[:frames].copy()
    )
    return piece["midi"], samples, roll, z[:frames].astype(np.float32)


class PianoRenderer:
    """Load a trained EMA and frozen EAR_VAE2 once for repeated renders.

    Use one instance per worker. Each call starts with empty audio history and
    a fresh local generator. Later chunks use the preceding generated chunk.
    Pass weights= for offline use. By default the official EAR weights are
    fetched through PyTorch Hub on first use and verified by SHA-256.
    Set pedals=False to fold sustain and sostenuto into durations. The default
    follows the checkpoint and can be overridden for individual renders.
    compile_mode defaults to "eager". An Inductor preset compiles the repeated
    velocity prediction on first use and reuses it across chunks and renders.
    """

    sample_rate = RATE

    def __init__(
        self,
        checkpoint: PathLike,
        *,
        device: str | torch.device | None = None,
        weights: PathLike | None = None,
        flash: bool = True,
        fp32: bool = False,
        pedals: bool | None = None,
        compile_mode: str = "eager",
    ):
        """Load the EMA checkpoint and codec once, with an optional pedal-mode override."""
        self.checkpoint = Path(checkpoint)
        self.compile_mode = normalize_mode(compile_mode)
        dev = torch.device(DEFAULT_DEVICE if device is None or device == "auto" else device)
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Use device='cpu' or install CUDA PyTorch.")
            if dev.index is None:
                dev = torch.device("cuda", torch.cuda.current_device())
        elif dev.type != "cpu":
            raise ValueError("Choose a CPU or CUDA device, e.g. 'cpu', 'cuda' or 'cuda:1'")
        self.device = dev
        # CPU module constructors initialize weights before loading trained state.
        # Keep this from changing the calling application's CPU RNG sequence.
        with self._device_context(), torch.random.fork_rng(devices=[]):
            self.bf16 = dev.type == "cuda" and not fp32 and torch.cuda.is_bf16_supported()
            self.model, self.mean, self.std, self.step, self.cache_id = load_model(
                self.checkpoint, dev, flash
            )
            self.pedals = self.model.pedals if pedals is None else pedals
            # generate() bypasses forward() and calls velocity many times.
            # Keep the original model, parameters and checkpoint layout intact.
            self._velocity = (
                None
                if self.compile_mode == "eager"
                else compile_kernel(self.model.velocity, self.compile_mode)
            )
            self.codec = Codec(dev, weights)

    def _device_context(self):
        """Select this renderer's CUDA device for the duration of a call."""
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def render_score(self, score: list, **options) -> RenderResult:
        """Render a MIDI.py score [ticks_per_quarter, track, ...] with absolute note times."""
        return self.render(MIDI.score2midi(score), **options)

    def render(
        self,
        midi: MidiInput | None = None,
        *,
        out: PathLike | None = None,
        seed: int = 42,
        steps: int = 20,
        guidance: float = 1.25,
        solver: Literal["midpoint", "euler"] = "midpoint",
        tail: float = 1.5,
        seconds: float | None = None,
        decode_block: int | None = None,
        return_audio: bool = True,
        return_latents: bool = False,
        progress: bool = False,
        plot: bool = False,
        save_json: bool = False,
        save_latents: bool = False,
        cache: PathLike | None = None,
        split: Literal["validation", "test"] = "validation",
        index: int = 0,
        pedals: bool | None = None,
    ) -> RenderResult:
        """Synthesize one performance without changing CLI state or global thread settings.

        midi accepts a path, Standard MIDI bytes or a stream at its current position.
        Alternatively pass cache= for a held-out MAESTRO pair. seconds caps total
        duration including the MIDI release tail. Cached audio has its own length.

        pedals=None uses the renderer default. False extends notes through
        sustain and sostenuto, moves releases and clears the three CC inputs.
        True uses the original explicit pedals and requires the original MIDI
        or a cache that retained the controllers. Overrides apply to this call only.

        out optionally writes a PCM-24 WAV. return_audio=False requires out and
        bounds host waveform memory. plot, save_json and save_latents opt into
        sibling PNG, JSON and NPY files. return_latents works without writing.
        """
        if (midi is None) == (cache is None):
            raise ValueError("Provide exactly one of midi or cache")
        path = _wav_path(out) if out is not None else None
        if path is None and (not return_audio or plot or save_json or save_latents):
            raise ValueError("Provide out='file.wav' for file-only rendering or sidecar files")
        if not math.isfinite(tail) or tail < 0:
            raise ValueError("tail must be finite and nonnegative")
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("seconds must be finite and positive")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if decode_block is not None and (
            not isinstance(decode_block, (int, np.integer)) or decode_block < 1
        ):
            raise ValueError("decode_block must be a positive integer")
        if solver not in ("midpoint", "euler") or not 0 <= guidance <= 5:
            raise ValueError("Use solver='midpoint' or 'euler' and guidance in [0, 5]")
        if not isinstance(seed, (int, np.integer)) or not -(2**63) <= int(seed) < 2**64:
            raise ValueError("seed must be an integer in [-2**63, 2**64 - 1]")
        seed, steps, guidance = int(seed), int(steps), float(guidance)
        if pedals is None:
            pedals = self.pedals
        ref = None
        if cache is not None:
            source, samples, m, ref = _cache_input(
                cache, self.cache_id, split, index, seconds, pedals=pedals
            )
        else:
            source, events, midi_stats = _midi_input(midi)
            if midi_stats["outside_88"]:
                _LOG.warning("Ignoring %d notes outside A0..C8", midi_stats["outside_88"])
            duration = midi_stats["midi_seconds"]
            samples, frames = _duration(round((duration + tail) * RATE), seconds)
            m = performance.make_roll(events, frames, duration, pedals=pedals)

        c = self.model.cfg.chunk
        chunks = math.ceil(len(m) / c)
        if progress:
            print(
                f"{source} | EMA step {self.step:,} | {len(m):,} frames | {chunks} chunks | seed {seed}"
            )

        ref_path = (
            path.with_name(path.stem + ".reference.wav") if ref is not None and path else None
        )
        reference_audio = None
        with self._device_context(), torch.inference_mode():
            rng = torch.Generator(device=self.device).manual_seed(seed)
            t = time.perf_counter()
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                normalized = (
                    generate(
                        self.model,
                        m,
                        rng,
                        steps,
                        guidance,
                        solver,
                        progress=progress,
                        velocity_fn=self._velocity,
                    )
                    .cpu()
                    .numpy()
                )
            z = normalized * self.std + self.mean
            seconds_flow = time.perf_counter() - t
            # Keep EAR's spectral operations in FP32 even under a caller's autocast.
            with torch.autocast(self.device.type, enabled=False):
                t = time.perf_counter()
                audio, info = _decode(self.codec, z, samples, decode_block, path, return_audio)
                seconds_decode = time.perf_counter() - t
                if ref is not None:
                    reference_audio, _ = _decode(
                        self.codec, ref, samples, decode_block, ref_path, return_audio
                    )

        info.update(
            source=source,
            checkpoint_step=self.step,
            seed=seed,
            solver=solver,
            steps=steps,
            guidance=guidance,
            frames=len(m),
            chunks=chunks,
            sample_rate=RATE,
            flow_seconds=seconds_flow,
            decode_seconds=seconds_decode,
            realtime_factor=(seconds_flow + seconds_decode) / info["seconds"],
            normalized_std=float(normalized.std()),
            normalized_abs_max=float(np.abs(normalized).max()),
        )
        if not pedals:
            info["pedals"] = False
        if self.compile_mode != "eager":
            info["compile_mode"] = self.compile_mode
        if len(m) > c:
            jumps = np.sqrt(np.square(np.diff(normalized, axis=0)).mean(1))
            info["join_rms_ratio"] = float(
                jumps[c - 1 :: c].mean() / max(1e-8, float(np.median(jumps)))
            )
        if save_latents:
            with _atomic(path.with_suffix(".npy")) as tmp:
                np.save(tmp, z, allow_pickle=False)
        if plot:
            info.update(diagnostic(path, m, c, ref_path, pedals=pedals))
        if save_json:
            with _atomic(path.with_suffix(".json")) as tmp:
                tmp.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        return RenderResult(audio, info, path, z if return_latents else None, reference_audio)


def render_midi(
    midi: MidiInput,
    checkpoint: PathLike,
    *,
    device: str | torch.device | None = None,
    weights: PathLike | None = None,
    flash: bool = True,
    fp32: bool = False,
    compile_mode: str = "eager",
    **options,
) -> RenderResult:
    """Render one MIDI to a RenderResult, forwarding options such as pedals=False.

    Set compile_mode to an Inductor preset for optional acceleration. Reuse
    PianoRenderer for multiple performances to share weights and compiled graphs.
    """
    piano = PianoRenderer(
        checkpoint,
        device=device,
        weights=weights,
        flash=flash,
        fp32=fp32,
        compile_mode=compile_mode,
    )
    return piano.render(midi, **options)


def spectrum(path, n):
    """Return 40 ms RMS levels and the stereo power spectrogram for up to n samples."""
    x, sr = sf.read(path, frames=n, dtype="float32", always_2d=True)
    if sr != RATE:
        raise ValueError("Expected a 48 kHz render")
    x = np.pad(x, ((0, (-len(x)) % HOP), (0, 0)))
    db = 10 * np.log10(1e-12 + np.square(x.reshape(-1, HOP, 2)).mean((1, 2)))
    # Average power across channels to avoid phase cancellation.
    nfft = 4096
    wav = torch.from_numpy(x.T.copy())
    s = torch.stft(
        wav, nfft, 480, window=torch.hann_window(nfft), return_complex=True, pad_mode="constant"
    )
    spec = 10 * torch.log10(1e-12 + s.abs().square().mean(0) / (nfft / 4) ** 2)
    return db, spec.numpy()


def diagnostic(path, midi, c, ref=None, *, pedals=True):
    """Plot a render's first 30 seconds and return optional reference comparison metrics."""
    from matplotlib.figure import Figure

    n = min(sf.info(path).frames, 30 * RATE)
    levels, spec = spectrum(path, n)
    m = midi[: len(levels)].reshape(-1, WIDTH)
    duration = n / RATE
    rows = 5 if ref else 4
    fig = Figure(figsize=(13, 2 * rows), layout="constrained")
    axes = fig.subplots(rows, 1, sharex=True)
    axes[0].imshow(
        m[:, 3 * KEYS : 4 * KEYS].T,
        extent=(0, duration, 20.5, 108.5),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=115,
    )
    axes[0].set_ylabel("MIDI key")
    axes[0].set_title("Piano performance   /   dashed lines mark generation boundaries", loc="left")
    if pedals:
        for j, name in enumerate(("Sustain", "Sostenuto", "Soft")):
            axes[1].plot(np.arange(len(m)) * 0.01, m[:, 4 * KEYS + j], label=name, lw=1.2)
        axes[1].legend(ncol=3, loc="upper right", fontsize=8)
        axes[1].set_ylabel("Pedal CC")
    else:
        held = np.count_nonzero(m[:, :KEYS], axis=1)
        axes[1].step(np.arange(len(m)) / performance.HZ, held, where="post", lw=1.2)
        axes[1].set_ylabel("Sounding keys")
    axes[2].plot(np.arange(len(levels)) / FPS, levels, label="Generated", color="#236984")
    axes[2].set_ylabel("RMS (dBFS)")
    data = [(spec, "Generated")]
    metrics = {}
    if ref:
        r, rs = spectrum(ref, n)
        axes[2].plot(np.arange(len(r)) / FPS, r, label="EAR reference", color="#c56728", alpha=0.8)
        axes[2].legend(fontsize=8)
        data.append((rs, "EAR reference"))
        metrics["log_spectral_mae_db"] = float(np.abs(spec.clip(-90, 0) - rs.clip(-90, 0)).mean())
        if min(r.std(), levels.std()) > 1e-5:
            metrics["rms_correlation"] = float(np.corrcoef(levels, r)[0, 1])
    for ax, (img, label) in zip(axes[3:], data):
        ax.imshow(
            img,
            origin="lower",
            aspect="auto",
            extent=(0, duration, 0, RATE / 2),
            interpolation="nearest",
            vmin=-90,
            vmax=-20,
            cmap="magma",
        )
        ax.set_yscale("log")
        ax.set_ylim(30, 12000)
        ax.set_ylabel(label + "\nHz")
    for ax in axes:
        for t in np.arange(c / FPS, duration, c / FPS):
            ax.axvline(t, color="#5fcbb6", lw=1, ls="--")
        ax.set_xlim(0, duration)
    axes[-1].set_xlabel("Seconds")
    with _atomic(path.with_suffix(".png")) as tmp:
        fig.savefig(tmp, dpi=140)
    fig.clear()
    metrics["diagnostic_seconds"] = duration
    return metrics


def render(a: argparse.Namespace) -> RenderResult:
    """Adapter for existing callers of render(argparse.Namespace(...))."""
    if a.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(a.threads)
    piano = PianoRenderer(
        a.checkpoint,
        device=a.device,
        weights=a.weights,
        flash=not a.no_flash,
        fp32=a.fp32,
        compile_mode=mode_from_args(a),
    )
    result = piano.render(
        a.midi,
        out=a.out,
        seed=a.seed,
        steps=a.steps,
        guidance=a.guidance,
        solver=a.solver,
        seconds=a.seconds,
        tail=a.tail,
        decode_block=a.decode_block,
        cache=a.cache,
        split=a.split,
        index=a.index,
        pedals=getattr(a, "pedals", None),
        progress=True,
        return_audio=False,
        plot=not a.no_plot,
        save_json=True,
        save_latents=a.save_latents,
    )
    print(json.dumps(result.stats, indent=2))
    print(f"Saved {result.path} | 48 kHz stereo PCM-24")
    return result


def main(argv=None) -> None:
    """Render a MIDI file or a cached evaluation pair from CLI arguments."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("midi", nargs="?", type=Path)
    ap.add_argument(
        "--cache", type=Path, help="Render a cached evaluation pair plus a separate EAR reference"
    )
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("piano.wav"))
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--weights")
    ap.add_argument(
        "--pedals",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the checkpoint setting by default. --no-pedals folds holds into note durations.",
    )
    ap.add_argument("--seconds", type=float, help="Optional maximum length including the tail")
    ap.add_argument("--tail", type=float, default=1.5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=1.25)
    ap.add_argument("--solver", choices=("midpoint", "euler"), default="midpoint")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--decode-block", type=int)
    add_compile_args(ap)
    for flag in ("no-plot", "no-flash", "fp32", "save-latents"):
        ap.add_argument("--" + flag, action="store_true")
    args = ap.parse_args(argv)
    if (args.midi is None) == (args.cache is None):
        ap.error("provide one MIDI path or --cache")
    if args.out.suffix.lower() != ".wav":
        ap.error("--out must be a WAV path")
    render(args)


if __name__ == "__main__":
    main()
