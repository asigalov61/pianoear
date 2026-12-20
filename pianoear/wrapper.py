# SPDX-License-Identifier: Apache-2.0
"""PianoEAR RC 1.0.0 inference and mastering wrapper for the 26.12.30 wheel.

Install PianoEAR first. Use Python 3.10+ (tested with 3.12).

Standalone
----------
Place wrapper.py beside your script or notebook. A separate local file named
pianoear.py can shadow the installed package. Move that old file out of the
import path and restart the kernel if it has already been imported.

>>> from wrapper import PianoEAR, synthesize, select_midi, master_audio

Package integration
-------------------
Place wrapper.py beside render.py inside the pianoear package. Import it with
the following statement. No changes to __init__.py are required.

>>> from pianoear.wrapper import PianoEAR, synthesize, select_midi, master_audio

Examples
--------
>>> result = synthesize()  # sample 0, enhanced, raw WAV and concert master
>>> print(result.raw_path, result.mastered_path, result.take.audio.shape)
>>> print(result.take.sample_rate, result.take.stats, result.master_stats)

>>> piano = PianoEAR("enhanced_no_pedals", device="auto", compile_mode="eager")
>>> result = piano.synthesize(select_midi("Two Minutes To Midnight"), output_dir="renders")
>>> preview = piano.render("solo.mid", seconds=10, progress=True, return_latents=True)
>>> wave_bytes = preview.wav_bytes()
>>> path = preview.save("preview.wav")
>>> wet, stats = master_audio(preview.audio, preview.sample_rate, return_stats=True)

>>> # Long performances: reuse a renderer and keep both waveforms off the heap.
>>> result = piano.synthesize("medley.mid", return_audio=False, disk=True)
>>> # Local-only inference: supply both checkpoints explicitly.
>>> piano = PianoEAR(checkpoint="best.pt", weights="ear_vae2.pt", device="cpu")
>>> take = piano.render_score([480, [["note", 0, 480, 0, 60, 92]]], seed=42)

The native APIs stay available, including download_models(), get_package_midis(),
PianoRenderer.render(), render_midi(), load_model(), write_audio(), master_audio()
and master_file(). Only the high-level synthesize() workflow chooses output names
and checks all intended outputs before rendering. No install, download, model
construction or render is triggered by importing this module.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
import torch
from pianoear import MIDI
from pianoear.compile_utils import compile_modes
from pianoear.helpers import (
    download_models,
    get_md5_hash,
    get_normalized_midi_md5_hash,
    get_package_midis,
    get_sha256_hash,
    install_apt_package,
    normalize_midi_file,
)
from pianoear.master import PRESETS, master_audio, master_file
from pianoear.render import (
    MidiInput,
    PathLike,
    PianoRenderer,
    RenderResult,
    load_model,
    render_midi,
    write_audio,
)

__all__ = [
    "MIDI",
    "MODELS",
    "PRESETS",
    "REPO_ID",
    "PianoEAR",
    "PianoRenderer",
    "RenderResult",
    "SynthesisResult",
    "compile_modes",
    "download_models",
    "get_md5_hash",
    "get_normalized_midi_md5_hash",
    "get_package_midis",
    "get_sha256_hash",
    "install_apt_package",
    "load_model",
    "master_audio",
    "master_file",
    "normalize_midi_file",
    "render_midi",
    "resolve_checkpoint",
    "select_midi",
    "synthesize",
    "write_audio",
]

REPO_ID = "projectlosangeles/pianoear"
MODELS = {
    "enhanced": "pianoear_enhanced_trained_model_100000_steps_0.6087_loss.pt",
    "enhanced_no_pedals": "pianoear_enhanced_no_pedals_trained_model_100000_steps_0.6145_loss.pt",
    "baseline": "pianoear_baseline_trained_model_50000_steps_0.6431_loss.pt",
}
Download = Literal["auto", "selected", "all", "never"]
Source = MidiInput | int | list | None


def _existing(path: PathLike) -> Path:
    """Resolve a user-supplied file without guessing a download location."""
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist or is not a regular file: {path}")
    return path


def resolve_checkpoint(
    model: PathLike = "enhanced",
    *,
    checkpoint: PathLike | None = None,
    repo_id: str = REPO_ID,
    revision: str = "main",
    local_dir: PathLike = "./pianoear",
    download: Download = "auto",
    hub_kwargs: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> Path:
    """Locate an EMA file, downloading through the wheel's helper if requested.

    model accepts a MODELS key, its full filename as a string or an existing local file.
    'no_pedals' and 'enhanced-no-pedals' are aliases. An explicit checkpoint
    is always local and takes priority. Pass a Path object for a strict local lookup.

    'auto' reuses the selected file in local_dir for the default repo/main.
    A custom repo, revision or Hub options cause a Hub lookup. 'selected' asks
    the Hub for this checkpoint, 'all' requests the notebook's full snapshot,
    and 'never' only checks disk. Pass token, cache_dir, force_download,
    local_files_only, max_workers, tqdm_class and other snapshot_download options
    via hub_kwargs. Your mapping is copied. For arbitrary filters or a dry run,
    call download_models(repo_id, revision, local_dir, verbose, **kwargs) directly.
    The EAR_VAE2 file is separate. Supply weights= to PianoEAR for offline use.
    """
    if download not in ("auto", "selected", "all", "never"):
        raise ValueError("download must be 'auto', 'selected', 'all' or 'never'")
    if checkpoint is not None:
        return _existing(checkpoint)
    if isinstance(model, os.PathLike):
        return _existing(model)
    name = os.fspath(model)
    key = name.lower().strip().replace("-", "_")
    if key == "no_pedals":
        key = "enhanced_no_pedals"
    if key in MODELS:
        filename = MODELS[key]
    elif name in MODELS.values():
        if (
            Path(name).is_file()
            and download in ("auto", "never")
            and repo_id == REPO_ID
            and revision == "main"
            and not hub_kwargs
        ):
            return _existing(name)
        filename = name
    elif Path(name).suffix or Path(name).parent != Path(".") or Path(name).expanduser().is_file():
        return _existing(model)
    else:
        raise ValueError(f"Unknown model {name!r}. Use one of {tuple(MODELS)} or a local checkpoint.")
    root = Path(local_dir).expanduser()
    path = root / filename
    if download == "never" or (
        download == "auto"
        and path.is_file()
        and repo_id == REPO_ID
        and revision == "main"
        and not hub_kwargs
    ):
        return _existing(path)
    kwargs = dict(hub_kwargs or {})
    if kwargs.get("dry_run"):
        raise ValueError("Use download_models(dry_run=True) to preview a download.")
    if download != "all":
        kwargs.setdefault("allow_patterns", [filename])
    if verbose:
        print(
            f"[PianoEAR] {repo_id} @ {revision} | {filename if download != 'all' else 'full snapshot'}"
        )
    folder = download_models(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(root),
        verbose=verbose and download == "all",
        **kwargs,
    )
    return _existing(Path(folder) / filename)


def select_midi(sample: int | str = 0) -> Path:
    """Return a bundled MIDI path by zero-based index, filename or title.

    Indices use the wheel's sorted get_package_midis() order. Names are exact
    apart from case and an optional .mid extension. No approximate matching.
    """
    samples = get_package_midis()
    if isinstance(sample, (int, np.integer)) and not isinstance(sample, bool):
        if not 0 <= sample < len(samples):
            raise IndexError(f"Sample {sample} is out of range for {len(samples)} bundled MIDIs.")
        return _existing(samples[int(sample)]["path"])
    if not isinstance(sample, str):
        raise TypeError("Select a sample by integer index or title.")
    wanted = sample.casefold()
    for item in samples:
        filename = item["midi"]
        if wanted in (filename.casefold(), Path(filename).stem.casefold()):
            return _existing(item["path"])
    raise FileNotFoundError(f"No bundled MIDI named {sample!r}. See get_package_midis().")


class PianoEAR(PianoRenderer):
    """One reusable PianoRenderer and EAR decoder per worker.

    See resolve_checkpoint() for the three models and Hub controls. device is
    'auto'/None, 'cpu', 'cuda', 'cuda:N' or a torch.device. weights is the
    verified local EAR_VAE2 file. The wheel otherwise uses its Torch Hub cache.
    flash toggles fused attention. fp32=True disables automatic CUDA BF16.
    pedals=None inherits the checkpoint, True uses CC64/66/67 and False folds
    pedal holds into note durations. compile_mode='eager' skips compilation.
    compile_modes() lists available Inductor presets.

    The inherited render() and render_score() return a native RenderResult.
    synthesize() adds sample selection, output naming, mastering and reporting.
    """

    def __init__(
        self,
        model: PathLike = "enhanced",
        *,
        checkpoint: PathLike | None = None,
        repo_id: str = REPO_ID,
        revision: str = "main",
        local_dir: PathLike = "./pianoear",
        download: Download = "auto",
        hub_kwargs: Mapping[str, Any] | None = None,
        device: str | torch.device | None = "auto",
        weights: PathLike | None = None,
        flash: bool = True,
        fp32: bool = False,
        pedals: bool | None = None,
        compile_mode: str = "eager",
        verbose: int = 1,
        debug: bool = False,
    ) -> None:
        """Resolve the model, then initialize the native renderer exactly once."""
        if verbose not in (0, 1, 2):
            raise ValueError("verbose must be 0, 1 or 2")
        self.verbose = 2 if debug else verbose
        self.debug = debug
        path = resolve_checkpoint(
            model,
            checkpoint=checkpoint,
            repo_id=repo_id,
            revision=revision,
            local_dir=local_dir,
            download=download,
            hub_kwargs=hub_kwargs,
            verbose=bool(self.verbose),
        )
        if self.verbose:
            print(f"[PianoEAR] Loading {path}", file=sys.stderr)
        super().__init__(
            path,
            device=device,
            weights=None if weights is None else _existing(weights),
            flash=flash,
            fp32=fp32,
            pedals=pedals,
            compile_mode=compile_mode,
        )
        if self.verbose:
            print(
                f"[PianoEAR] {self.device} | EMA {self.step:,} | "
                f"{'BF16' if self.bf16 else 'FP32'} | {self.compile_mode} | "
                f"pedals={self.pedals}",
                file=sys.stderr,
            )

    def synthesize(self, midi: Source = None, **options: Any) -> SynthesisResult:
        """Reuse this model. See wrapper.synthesize() for all keyword options.

        This method inherits verbose and debug from construction. Override
        pedals per call without changing the renderer's default.
        """
        options.setdefault("verbose", self.verbose)
        options.setdefault("debug", self.debug)
        return synthesize(midi, model=self, **options)


@dataclass(slots=True, eq=False)
class SynthesisResult:
    """A native raw take, optional mastered output and timings.

    take exposes .audio, .sample_rate, .stats, .latents, .reference_audio,
    .save(path) and .wav_bytes(). raw_path is the saved PCM-24 WAV if any.
    mastered_path holds a file-backed master. With save=False, mastered_audio
    holds float32 PCM instead. master_stats is None if mastering or the
    mastering stats were disabled. elapsed_seconds includes any model load.
    """

    take: RenderResult
    checkpoint: Path
    elapsed_seconds: float
    mastered_path: Path | None = None
    mastered_audio: np.ndarray | None = field(default=None, repr=False)
    master_stats: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def raw_path(self) -> Path | None:
        """Absolute output WAV path, or None for an in-memory result."""
        return self.take.path

    @property
    def stats(self) -> dict[str, Any]:
        """Return both reports plus total wall time without copying any PCM."""
        return {
            "render": self.take.stats,
            "master": self.master_stats,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def report(self) -> None:
        """Show the notebook's shape, sample rate, output paths and all statistics."""
        print(f"Checkpoint: {self.checkpoint}")
        if self.take.audio is not None:
            print(f"Audio shape: {self.take.audio.shape}")
        print(f"Sample rate: {self.take.sample_rate:,} Hz")
        for stage, values in (("Render", self.take.stats), ("Master", self.master_stats)):
            if values is not None:
                print(f"--- {stage} ---")
                for key, value in values.items():
                    print(f"{key.replace('_', ' ').title()}: {value}")
        if self.raw_path:
            print(f"Raw: {self.raw_path}")
        if self.mastered_path:
            print(f"Mastered: {self.mastered_path}")
        print(f"Elapsed: {self.elapsed_seconds:.3f} s")


def _source(
    midi: Source, cache: PathLike | None, split: str, index: int
) -> tuple[MidiInput | None, str]:
    """Normalize only the wrapper's extra inputs. Leave streams unread."""
    if cache is not None:
        if midi is not None:
            raise ValueError("Use either midi or cache, not both.")
        if split not in ("validation", "test") or not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError("Use a validation or test split with a nonnegative integer index.")
        return None, f"{split}_{index}"
    if midi is None or isinstance(midi, (int, np.integer)):
        midi = select_midi(0 if midi is None else midi)
    if isinstance(midi, list):
        return MIDI.score2midi(midi), "score"
    if isinstance(midi, (str, os.PathLike)):
        path = Path(midi).expanduser()
        if isinstance(midi, str) and path.name == midi and not path.exists():
            path = select_midi(midi)
        return _existing(path), path.stem
    if not isinstance(midi, (bytes, bytearray, memoryview)) and not callable(
        getattr(midi, "read", None)
    ):
        raise TypeError("Expected a path, bundled sample, MIDI bytes, binary stream or MIDI.py score.")
    name = getattr(midi, "name", None)
    stem = Path(name).stem if isinstance(name, (str, os.PathLike)) else ""
    return midi, stem or "piano"


def _check_outputs(paths: list[Path], protected: list[Path], overwrite: bool) -> None:
    """Check raw, master and sidecar names before doing expensive work."""
    seen = set()
    for path in paths:
        real = path.resolve()
        if real in seen:
            raise ValueError(f"Choose different output paths. Duplicate destination: {path}")
        seen.add(real)
        if path.is_dir():
            raise IsADirectoryError(path)
        for src in protected:
            if real == src.resolve() or (path.exists() and src.exists() and path.samefile(src)):
                raise ValueError(f"Refusing to replace input {src}")
        if not overwrite and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"{path} already exists. Choose a new name or set overwrite=True.")


def synthesize(
    midi: Source = None,
    *,
    # Model selection and renderer construction
    model: PathLike | PianoRenderer = "enhanced",
    checkpoint: PathLike | None = None,
    repo_id: str = REPO_ID,
    revision: str = "main",
    local_dir: PathLike = "./pianoear",
    download: Download = "auto",
    hub_kwargs: Mapping[str, Any] | None = None,
    device: str | torch.device | None = "auto",
    weights: PathLike | None = None,
    flash: bool = True,
    fp32: bool = False,
    default_pedals: bool | None = None,
    compile_mode: str = "eager",
    # Raw render and optional sidecar files
    out: PathLike | None = None,
    output_dir: PathLike = ".",
    save: bool = True,
    seed: int = 42,
    steps: int = 20,
    guidance: float = 1.25,
    solver: Literal["midpoint", "euler"] = "midpoint",
    tail: float = 1.5,
    seconds: float | None = None,
    decode_block: int | None = None,
    return_audio: bool = True,
    return_latents: bool = False,
    plot: bool = False,
    save_json: bool = False,
    save_latents: bool = False,
    cache: PathLike | None = None,
    split: Literal["validation", "test"] = "validation",
    index: int = 0,
    pedals: bool | None = None,
    # Mastering
    master: bool = True,
    mastered_out: PathLike | None = None,
    overwrite: bool = False,
    disk: bool = False,
    return_stats: bool = True,
    preset: str = "notebook",
    bass_db: float | None = None,
    bass_hz: float = 165.0,
    body_db: float | None = None,
    presence_db: float | None = None,
    air_db: float | None = None,
    mid_db: float | None = None,
    contrast_db: float | None = None,
    warmth: float | None = None,
    highpass_hz: float | None = None,
    width: float = 1.0,
    compression: float = 0.0,
    gain_db: float | None = None,
    ceiling_db: float = -1.0,
    limiter: bool = True,
    target_lufs: float | None = None,
    match_level: bool = True,
    workers: int = 0,
    # Diagnostics
    verbose: int = 1,
    debug: bool = False,
    progress: bool | None = None,
    master_verbose: int | None = None,
    master_debug: bool | None = None,
    master_progress: bool | None = None,
) -> SynthesisResult:
    """Run the inference notebook in one call, or reuse a loaded renderer.

    Input and model
    ---------------
    midi may be a MIDI file path, bytes, bytearray, memoryview, binary stream
    at the current position, MIDI.py score, or packaged sample index. Bare
    names prefer an existing local file and then a bundled title. Pass Path
    to require a local file. With no input the first bundled MIDI is selected.
    Alternatively supply cache, split and index to render an evaluation pair
    from the matching training cache. No MIDI is needed in that case.

    model can be a MODELS key, checkpoint path or existing PianoRenderer.
    See resolve_checkpoint() for checkpoint, repo_id, revision, local_dir,
    download and hub_kwargs. Use download='all' to fetch the full notebook
    snapshot. For a local-only run supply both checkpoint and weights.
    See PianoEAR for device, weights, flash, fp32, default_pedals (constructor
    pedals) and compile_mode. With a loaded model, set these when constructing
    it. The separate pedals keyword overrides the setting for one take.

    Rendering and files
    -------------------
    seed controls a local RNG. steps is a positive integration count, guidance
    is 0..5 and solver is midpoint or euler. tail adds release seconds to MIDI.
    seconds caps the whole result. decode_block is in 40 ms latent frames.
    save=True writes a 48 kHz stereo PCM-24 WAV to out or <title>.wav.
    Relative explicit paths are relative to output_dir. plot, save_json and
    save_latents add a diagnostic PNG, render statistics JSON and EAR NPY.
    A cached pair also writes <stem>.reference.wav. return_latents retains
    the [frames, 128] array in take. return_audio=False keeps PCM out of RAM
    after decoding. save=False returns arrays only and masters float32 PCM
    directly, skipping 24-bit quantization. It requires return_audio=True.
    Existing destinations are checked before rendering. Use overwrite=True
    to reproduce the notebook's replacement behavior. Use distinct paths
    for concurrent renders. The native renderer can replace a file created
    by another process after this preflight check.

    Mastering and diagnostics
    -------------------------
    master=False skips this stage. By default master_file reads the raw WAV
    and writes <stem>_mastered.wav or mastered_out (.wav or .flac). disk=True
    maps its working buffer to disk. return_stats controls master_stats only.
    preset='notebook' uses concert with bass_db=5, contrast_db=1, gain_db=-0.5.
    Explicit numbers including zero override these. Any native PRESETS key
    uses its own defaults. Pass 'concert' for the unmodified concert preset.

    bass_db at bass_hz, body_db, mid_db, presence_db and air_db control tone.
    warmth and compression are 0..1, highpass_hz is 0..100, width is 0..2,
    contrast_db is 0..4. match_level matches RMS unless target_lufs is set.
    gain_db follows matching. limiter is linked across channels and the 4x
    peak guard honors ceiling_db even with limiter=False. See master_audio
    for full DSP details. workers=0 chooses automatically, 1 is serial.
    verbose=0/1/2 selects quiet, summary or full report. debug adds diagnostic
    information. progress toggles native tqdm bars and defaults to enabled
    when verbose. master_verbose, master_debug and master_progress can override
    these independently. Import banners and separate model-download progress
    come from the underlying packages. For repeated calls use one PianoEAR
    instance and pass per-take arguments to its synthesize() method.

    Returns
    -------
    SynthesisResult
        The untouched RenderResult in .take plus output paths, any in-memory
        master, stage statistics and wall time. Call .report() to print them.
    """
    start = perf_counter()
    if verbose not in (0, 1, 2) or master_verbose not in (None, 0, 1, 2):
        raise ValueError("verbose and master_verbose must be 0, 1 or 2")
    if debug:
        verbose = 2
    if not save and (
        out is not None
        or mastered_out is not None
        or not return_audio
        or disk
        or plot
        or save_json
        or save_latents
    ):
        raise ValueError("save=False needs return_audio=True and no output paths, disk or sidecars.")
    if not master and (mastered_out is not None or disk):
        raise ValueError("mastered_out and disk require master=True.")
    if master and preset == "notebook":
        preset = "concert"
        bass_db = 5.0 if bass_db is None else bass_db
        contrast_db = 1.0 if contrast_db is None else contrast_db
        gain_db = -0.5 if gain_db is None else gain_db
    if master and preset not in PRESETS:
        raise ValueError(f"Use 'notebook' or one of {tuple(PRESETS)}.")
    if isinstance(model, PianoRenderer) and (
        checkpoint is not None
        or weights is not None
        or default_pedals is not None
        or repo_id != REPO_ID
        or revision != "main"
        or os.fspath(local_dir) != "./pianoear"
        or download != "auto"
        or hub_kwargs
        or device not in (None, "auto")
        or not flash
        or fp32
        or compile_mode != "eager"
    ):
        raise ValueError("Set loading options when constructing your renderer, or pass a model name.")

    source, stem = _source(midi, cache, split, index)
    raw = wet = None
    if save:
        root = Path(output_dir).expanduser().absolute()
        raw = root / (Path(out).expanduser() if out is not None else f"{stem}.wav")
        if raw.suffix.lower() != ".wav":
            raise ValueError("out must end in .wav")
        paths = [raw]
        for requested, suffix in ((plot, ".png"), (save_json, ".json"), (save_latents, ".npy")):
            if requested:
                paths.append(raw.with_suffix(suffix))
        if cache is not None:
            paths.append(raw.with_name(raw.stem + ".reference.wav"))
        if master:
            wet = (
                root / Path(mastered_out).expanduser()
                if mastered_out is not None
                else raw.with_name(raw.stem + "_mastered.wav")
            )
            if wet.suffix.lower() not in (".wav", ".flac"):
                raise ValueError("mastered_out must end in .wav or .flac")
            paths.append(wet)
        protected = [source] if isinstance(source, Path) else []
        if isinstance(model, PianoRenderer):
            protected.append(Path(model.checkpoint))
        elif checkpoint is None and Path(model).expanduser().is_file():
            protected.append(Path(model).expanduser())
        if cache is not None:
            protected.append(Path(cache) / "manifest.json")
        for local in (
            checkpoint,
            weights,
            getattr(source, "name", None) if not isinstance(source, Path) else None,
        ):
            if isinstance(local, (str, os.PathLike)):
                protected.append(Path(local).expanduser())
        _check_outputs(paths, protected, overwrite)

    piano = (
        model
        if isinstance(model, PianoRenderer)
        else PianoEAR(
            model,
            checkpoint=checkpoint,
            repo_id=repo_id,
            revision=revision,
            local_dir=local_dir,
            download=download,
            hub_kwargs=hub_kwargs,
            device=device,
            weights=weights,
            flash=flash,
            fp32=fp32,
            pedals=default_pedals,
            compile_mode=compile_mode,
            verbose=verbose,
            debug=debug,
        )
    )
    if verbose:
        print(f"[PianoEAR] Rendering {stem} | {piano.device} | seed {seed}", file=sys.stderr)
    if debug:
        print(
            f"[PianoEAR] {solver}, steps={steps}, guidance={guidance}, "
            f"pedals={piano.pedals if pedals is None else pedals}, "
            f"decode_block={decode_block}, out={raw}",
            file=sys.stderr,
        )
    take = piano.render(
        source,
        out=raw,
        seed=seed,
        steps=steps,
        guidance=guidance,
        solver=solver,
        tail=tail,
        seconds=seconds,
        decode_block=decode_block,
        return_audio=return_audio,
        return_latents=return_latents,
        progress=bool(verbose) if progress is None else progress,
        plot=plot,
        save_json=save_json,
        save_latents=save_latents,
        cache=cache,
        split=split,
        index=index,
        pedals=pedals,
    )

    mastered_audio = master_stats = None
    if master:
        settings = {
            "preset": preset,
            "bass_db": bass_db,
            "bass_hz": bass_hz,
            "body_db": body_db,
            "presence_db": presence_db,
            "air_db": air_db,
            "mid_db": mid_db,
            "contrast_db": contrast_db,
            "warmth": warmth,
            "highpass_hz": highpass_hz,
            "width": width,
            "compression": compression,
            "gain_db": gain_db,
            "ceiling_db": ceiling_db,
            "limiter": limiter,
            "target_lufs": target_lufs,
            "match_level": match_level,
            "workers": workers,
            "return_stats": return_stats,
            "verbose": verbose if master_verbose is None else master_verbose,
            "debug": debug if master_debug is None else master_debug,
            "progress": progress if master_progress is None else master_progress,
        }
        if save:
            output = master_file(raw, wet, overwrite=overwrite, disk=disk, **settings)
        else:
            output = master_audio(take.audio, take.sample_rate, **settings)
        if return_stats:
            output, master_stats = output
        if save:
            wet = output
        else:
            mastered_audio = output

    result = SynthesisResult(
        take=take,
        checkpoint=piano.checkpoint,
        elapsed_seconds=perf_counter() - start,
        mastered_path=wet,
        mastered_audio=mastered_audio,
        master_stats=master_stats,
    )
    if verbose == 2:
        result.report()
    elif verbose:
        shape = take.audio.shape if take.audio is not None else (take.stats["samples"], 2)
        print(
            f"[PianoEAR] {shape} @ {take.sample_rate:,} Hz | "
            f"render RTF {take.stats['realtime_factor']:.4f} | "
            f"total {result.elapsed_seconds:.2f} s",
            file=sys.stderr,
        )
        for path in (result.raw_path, result.mastered_path):
            if path is not None:
                print(f"[PianoEAR] Saved {path}", file=sys.stderr)
    return result
