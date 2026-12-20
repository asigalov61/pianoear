"""Offline piano mastering for mono or stereo audio, independent of PianoEAR and PyTorch.

    from master import master_audio, master_file
    audio = master_audio(take.audio, take.sample_rate, preset="concert")
    master_file("piano.wav", "piano.mastered.flac", preset="concert", contrast_db=0)

    python master.py piano.wav --preset balanced --debug
    python master.py piano.wav --out gentle.flac --preset concert --bass-db 4

Requires NumPy, SciPy and SoundFile. Install tqdm for progress bars.
Only target_lufs uses pyloudnorm. The CLI emits JSON on stdout and logs on stderr.
No added reverb, change of sample rate, leading delay or tail truncation.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

try:
    from tqdm import tqdm
except ImportError:  # Compatible with the original standalone dependencies.
    tqdm = None


__all__ = ["PRESETS", "main", "master_audio", "master_file"]

# Low shelf, body bell, presence bell and air shelf in dB, parallel saturation,
# subsonic cutoff in Hz. Keep the six-element layout for existing callers.
PRESETS = {
    "flat": (0.0, 0.0, 0.0, 0.0, 0.00, 0.0),
    "natural": (1.5, 0.4, 0.0, 0.3, 0.06, 16.0),
    "warm": (3.6, 1.1, -0.4, 0.6, 0.16, 18.0),
    "deep": (5.2, 1.6, -0.7, 0.5, 0.24, 18.0),
    "balanced": (5.0, -0.3, 0.0, 0.0, 0.00, 18.0),
    "concert": (6.0, -0.3, 0.0, 0.0, 0.00, 18.0),
}

# Midrange bell and maximum phrase gain swing in each direction, in dB.
_EXTRA = {"concert": (-1.2, 1.5), "balanced": (-1.2, 1.0)}
_BLOCK = 262144


class _Run:
    """Per-call diagnostics and one shared pool for independent NumPy work."""

    def __init__(self, verbose, debug, progress, workers):
        if not isinstance(workers, (int, np.integer)) or not 0 <= workers <= 64:
            raise ValueError("workers must be an integer in 0..64 (0 = automatic)")
        self.start = time.perf_counter()
        if not isinstance(verbose, (int, np.integer)):
            raise TypeError("verbose must be 0, 1 or 2")
        self.verbose = int(verbose)
        self.debug = bool(debug)
        if self.verbose not in (0, 1, 2):
            raise ValueError("verbose must be 0, 1 or 2")
        if self.debug:
            self.verbose = 2
        self.progress = self.verbose > 0 if progress is None else bool(progress)
        self.times = {}
        self.pool = None
        self.workers = int(workers) or min(6, getattr(os, "process_cpu_count", os.cpu_count)() or 1)
        self.tiles = self.checked = 0
        self.storage = "memory"

    def start_pool(self, stack):
        """Register workers last, so cancellation joins them before unmapping PCM."""
        if self.workers > 1:
            self.pool = stack.enter_context(
                ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="pianoear")
            )

    def log(self, message, level=1):
        """Keep user-facing messages separate from machine-readable output."""
        if self.verbose >= level:
            print(f"[master] {message}", file=sys.stderr, flush=True)

    def describe(self, n, sr, channels):
        """Select the useful worker count and announce the input format."""
        self.workers = min(self.workers, max(1, math.ceil(n / _BLOCK)))
        self.log(
            f"{n / sr:,.2f} s | {sr:,} Hz | {channels} ch | {self.workers} worker(s) | {self.storage}"
        )
        if self.debug:
            self.log(
                f"{n:,} frames | block {_BLOCK:,} | float64 PCM {n * channels * 8 / 2**20:,.1f} MiB"
            )
        if self.progress and tqdm is None:
            self.log("Install tqdm for live progress bars. Using stage messages.", 0)

    @contextmanager
    def stage(self, label, total=0, unit="fr"):
        """Send all live diagnostics to stderr so CLI stdout remains JSON."""
        start = time.perf_counter()
        bar = None
        if self.progress and tqdm is not None and total:
            bar = tqdm(
                total=total,
                desc=label,
                file=sys.stderr,
                unit=unit,
                unit_scale=True,
                mininterval=0.2,
                leave=self.verbose > 1 or not self.verbose,
                dynamic_ncols=True,
                ascii=True,
            )
        elif self.verbose:
            self.log(label + " ...", 1 if total or "loudness" in label else 2)
        try:
            yield bar.update if bar is not None else lambda n: None
        except BaseException:
            self.log(f"Interrupted during {label}")
            raise
        finally:
            if bar is not None:
                bar.close()
        elapsed = time.perf_counter() - start
        self.times[label] = self.times.get(label, 0.0) + elapsed
        self.log(f"{label}  {elapsed:.3f} s", 1 if total else 2)

    def blocks(self, label, n, fn, size=_BLOCK):
        """Run independent blocks with bounded scheduling and ordered results."""
        starts = range(0, n, size)
        results = []
        with self.stage(label, n) as tick:
            for i in range(0, len(starts), self.workers * 4):
                batch = starts[i : i + self.workers * 4]
                mapper = self.pool.map if self.pool is not None else map
                for a, result in zip(batch, mapper(fn, batch)):
                    results.append(result)
                    tick(min(size, n - a))
        return results

    def finish(self, stats, n, sr):
        """Add measured wall time and throughput to the audio statistics."""
        seconds = time.perf_counter() - self.start
        speed = n / sr / max(seconds, 1e-12)
        stats.update(
            seconds=n / sr,
            processing_seconds=seconds,
            realtime_factor=1 / speed,
            speed_x=speed,
            workers=self.workers,
            storage=self.storage,
            timings_seconds=self.times,
            peak_tiles=self.tiles,
            peak_tiles_checked=self.checked,
        )
        self.log(
            f"RMS {stats['input_rms_db']:.2f} -> {stats['output_rms_db']:.2f} dBFS | "
            f"4x peak {stats['peak_4x_db']:.2f} dB | limiter {stats['max_limiter_db']:.2f} dB"
        )
        self.log(f"Done in {seconds:.2f} s ({speed:.1f}x real time)")
        if self.debug:
            self.log(json.dumps(stats, allow_nan=False, sort_keys=True))


def _number(name, value, low, high):
    """Validate a finite scalar against an inclusive range."""
    value = float(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return value


def _db(amplitude):
    """Convert linear amplitude to dB with a finite floor for silence and JSON."""
    return 20.0 * np.log10(np.maximum(amplitude, 1e-12))


def _rms(x):
    """Compute one whole-program RMS across all channels."""
    return math.sqrt(np.einsum("ij,ij->", x, x, dtype=np.float64) / x.size)


def _biquad(kind, hz, db, sr, q=0.8):
    """Return one normalized minimum-phase bell or unity-slope shelving section."""
    a = 10 ** (db / 40)
    w = 2 * math.pi * min(hz, 0.44 * sr) / sr
    c, s = math.cos(w), math.sin(w)
    if kind == "bell":
        alpha = s / (2 * q)
        b = [1 + alpha * a, -2 * c, 1 - alpha * a]
        d = [1 + alpha / a, -2 * c, 1 - alpha / a]
    else:
        u, v, k = a + 1, a - 1, math.sqrt(2 * a) * s
        sign = 1 if kind == "high" else -1
        b = [a * (u + sign * v * c + k), -2 * a * (u * c + sign * v), a * (u + sign * v * c - k)]
        d = [u - sign * v * c + k, -2 * (u * c - sign * v), u - sign * v * c - k]
    return np.asarray(b + d) / d[0]


def _color(x, sr, bass, bass_hz, body, presence, air, warmth, hp, width, mid, run=None):
    """Process the EQ with persistent biquad state across all block boundaries."""
    if run is None:
        run = _Run(0, False, False, 1)
    sections = []
    if hp:
        sections.extend(signal.butter(2, hp, btype="highpass", fs=sr, output="sos"))
    for kind, hz, db, q in (
        ("low", bass_hz, bass, 0.8),
        ("bell", 210, body, 0.9),
        ("bell", 650, mid, 1.15),
        ("bell", 2350, presence, 0.85),
        ("high", 5100, air, 0.8),
    ):
        if db:
            sections.append(_biquad(kind, hz, db, sr, q))
    if sections:
        sos = np.asarray(sections)

        def channel(c, update=None):
            state = np.zeros((len(sos), 2))
            for start in range(0, len(x), _BLOCK):
                block = x[start : start + _BLOCK, c]
                block[:], state = signal.sosfilt(sos, block, zi=state)
                if update is not None:
                    update(len(block))

        with run.stage("Equalization", len(x)) as tick:
            if x.shape[1] == 2 and run.pool is not None:
                right = run.pool.submit(channel, 1)
                channel(0, tick)
                right.result()
            else:
                state = np.zeros((len(sos), 2, x.shape[1]))
                for start in range(0, len(x), _BLOCK):
                    block = x[start : start + _BLOCK]
                    block[:], state = signal.sosfilt(sos, block, axis=0, zi=state)
                    tick(len(block))
    if warmth:
        # Snapshot just the unmodified halos to parallelize the zero-phase
        # saturation without reading a neighbor that has already been changed.
        lp = signal.butter(2, 600, fs=sr, output="sos")
        pad = round(0.04 * sr)
        halos = {
            a: (x[max(0, a - pad) : a].copy(), x[a + _BLOCK : a + _BLOCK + pad].copy())
            for a in range(0, len(x), _BLOCK)
        }

        def saturate(a):
            left, right = halos[a]
            block = x[a : a + _BLOCK]
            window = np.concatenate((left, block, right))
            band = signal.sosfiltfilt(lp, window, axis=0, padlen=min(9, len(window) - 1))
            band = band[len(left) : len(left) + len(block)]
            block += warmth * (np.tanh(3.0 * band) / 3.0 - band)

        run.blocks("Warmth", len(x), saturate)
    if x.shape[1] == 2 and width != 1.0:

        def widen(a):
            block = x[a : a + _BLOCK]
            side = (block[:, 0] - block[:, 1]) * (0.5 * (width - 1))
            block[:, 0] += side
            block[:, 1] -= side

        run.blocks("Stereo width", len(x), widen)


def _apply_envelope(x, hop, boundaries, run, label, offset=0.0):
    """Interpolate local segments of the shared gain curve in independent blocks."""

    def apply(a):
        hi = min(len(x), a + _BLOCK)
        first = max(0, int((a - offset) // hop))
        last = min(len(boundaries), int((hi - offset) // hop) + 2)
        part = boundaries[first:last]
        if not part.any():
            return
        points = np.arange(first, last) * hop + offset
        db = np.interp(np.arange(a, hi), points, part)
        gain = np.exp2(db * (-math.log2(10.0) / 20))
        for channel in x[a:hi].T:
            channel *= gain

    run.blocks(label, len(x), apply)


def _hops(x, hop, run, peaks=False):
    """Reduce complete hops over flattened interleaved samples, including both channels."""
    width = hop * x.shape[1]
    step = max(1, _BLOCK // hop) * hop
    out = np.empty((len(x) + hop - 1) // hop)

    def reduce(a):
        data = x[a : a + step].ravel()
        positions = np.arange(0, len(data), width)
        dest = out[a // hop : a // hop + len(positions)]
        if peaks:
            np.maximum.reduceat(np.abs(data), positions, out=dest)
        else:
            np.add.reduceat(np.square(data), positions, out=dest)
            dest /= width

    run.blocks("Limiter detection" if peaks else "Power analysis", len(x), reduce, step)
    return out


def _phrasing(x, sr, amount, run):
    """Apply a bounded linked gain around the median level of active music."""
    if not amount or len(x) < sr:
        return 0.0, 0.0
    hop = round(sr * 0.02)
    power = _hops(x, hop, run)
    if len(x) % hop:
        power[-1] *= hop / (len(x) % hop)
    level = _db(np.sqrt(ndimage.gaussian_filter1d(power, 0.4 * sr / hop)))
    active = level[level > max(-70.0, level.max() - 32.0)]
    if not len(active):
        return 0.0, 0.0
    gain = amount * np.tanh((level - np.median(active)) / 3.5)
    _apply_envelope(x, hop, -gain, run, "Phrase contrast", offset=hop / 2)
    return float(gain.min()), float(gain.max())


def _release(curve, decay):
    """Compute max(x[i], decay * y[i-1]) via rescaled prefix maxima.

    Restart the scale every 2048 hops to keep the powers well-conditioned.
    The last value of each block seeds the next, including across long rests.
    """
    factors = decay ** np.arange(2048)
    carry = 0.0
    for start in range(0, len(curve), len(factors)):
        part = curve[start : start + len(factors)]
        part[0] = max(carry, part[0])
        scale = factors[: len(part)]
        np.maximum.accumulate(part / scale, out=part)
        part *= scale
        carry = float(part[-1]) * decay


def _dynamics(x, sr, amount, ceiling, limiter, run):
    """Optionally compress loud phrases and catch isolated peaks with linked gain."""
    hop = max(1, round(sr / 1000))
    if amount:
        power = _hops(x, hop, run)
        pole = math.exp(-hop / (0.045 * sr))
        power = signal.lfilter([1 - pole], [1, -pole], power)
        over = _db(np.sqrt(power)) + 18
        knee = np.where(over < 3, np.maximum(over + 3, 0) ** 2 / 12, over)
        reduction = amount * 0.5 * knee
        _apply_envelope(x, hop, np.r_[0.0, reduction], run, "Compression")
    if not limiter:
        return 0.0
    peaks = _hops(x, hop, run, peaks=True)
    if peaks.max() < 10 ** (ceiling / 20):
        return 0.0
    required = np.maximum(0.0, _db(peaks) - ceiling)
    curve = np.maximum(np.r_[0.0, required], np.r_[required, 0.0])
    for i in range(1, min(6, len(curve))):
        curve[:-i] = np.maximum(curve[:-i], curve[i:] * (1 - i / 6))
    _release(curve, math.exp(-hop / (0.120 * sr)))
    _apply_envelope(x, hop, curve, run, "Peak limiting")
    return float(required.max())


def _peak4(x, run):
    """Find the same 4x FIR peak while skipping tiles provably below a known peak.

    For each phase, split h into a linear interpolant (same two moments) and
    a residual. The residual has zero sum and first moment, so convolution
    with it equals convolution of the second differences of x with the twice
    accumulated residual. The L1 norms bound both terms. Use conservative
    margins and 24 samples of actual context on each side, including at
    thread boundaries. Surviving tiles use the original 193-tap FIR.
    """
    taps = signal.firwin(193, 0.25, window=("kaiser", 9.0))
    linear = curvature = 0.0
    for phase in range(4):
        h = taps[phase::4] * 4
        right = float(h @ (24 - np.arange(len(h))))
        left = h.sum() - right
        h[24] -= left
        h[23] -= right
        linear = max(linear, abs(left) + abs(right))
        curvature = max(curvature, np.abs(h.cumsum().cumsum()).sum())
    # More than the rounding error of the short float64 dot products.
    linear += 1e-10
    curvature += 1e-10
    tile = 256
    n, ch = x.shape

    def scan(a):
        b = min(a + _BLOCK, n)
        count = (b - a + tile - 1) // tile
        # Copies include real neighboring frames, even in the partial last tile.
        data = np.zeros((count * tile + 48, ch))
        lo, hi = max(0, a - 24), min(n, b + 24)
        data[lo - a + 24 : hi - a + 24] = x[lo:hi]
        samples = data[24:-24]
        peak = max(float(samples[: b - a].max()), float(-samples[: b - a].min()))
        if peak == 0.0 and not data.any():
            return 0.0, count, 0

        # Views overlap by 48 frames. Taking maxima across both channels
        # is conservative for each channel separately.
        def maxima(values):
            width = len(values) - (count - 1) * tile
            windows = np.lib.stride_tricks.sliding_window_view(np.abs(values).ravel(), width * ch)
            return windows[:: tile * ch].max(axis=1)

        upper = linear * maxima(data) + curvature * maxima(np.diff(data, n=2, axis=0))
        ids = np.flatnonzero(upper >= peak)
        if not len(ids):
            return peak, count, 0
        if len(ids) * 3 > count:
            # Dense material. Compute the same polyphase FIR one phase at a
            # time so no 4x stereo buffer is ever needed here.
            for channel in data.T:
                channel = np.ascontiguousarray(channel)
                for k in range(4):
                    h = taps[k::4] * 4
                    start = 49 - len(h)
                    y = np.convolve(channel[start:], h, mode="valid")[: b - a]
                    peak = max(peak, float(y.max()), float(-y.min()))
        else:
            # Each selected tile has a private 24-frame halo. Packing the
            # disjoint windows into one call keeps the sparse case fast.
            indices = ids[:, None] * tile + np.arange(tile + 48)
            packed = data[indices.ravel()]
            y = signal.resample_poly(packed, 4, 1, axis=0, window=taps)
            y = y.reshape(len(ids), -1, ch)[:, 96:-96]
            if ids[-1] == count - 1 and (b - a) % tile:
                y[-1, 4 * ((b - a) % tile) :] = 0.0
            peak = max(peak, float(y.max()), float(-y.min()))
        return peak, count, len(ids) if len(ids) * 3 <= count else count

    results = run.blocks("4x peak scan", n, scan)
    run.tiles = sum(r[1] for r in results)
    run.checked = sum(r[2] for r in results)
    if run.debug:
        run.log(f"FIR evaluated on {run.checked:,}/{run.tiles:,} tiles (remaining tiles bounded)")
    return max(r[0] for r in results)


def _load(audio, sample_rate, job, run, stack):
    """Read once and make one private float64 working copy in RAM or on disk."""
    if job is None:
        src = np.asarray(audio)
        if src.ndim not in (1, 2) or not len(src) or (src.ndim == 2 and src.shape[1] not in (1, 2)):
            raise ValueError("Expected nonempty mono or stereo audio with samples first")
        if src.dtype.kind != "f":
            raise ValueError("Expected floating-point PCM, nominally in [-1, 1]")
        sr = _rate(sample_rate)
        data = src.reshape(len(src), -1)
        run.describe(len(data), sr, data.shape[1])
        run.start_pool(stack)
        x = np.empty(data.shape, np.float64)

        def copy(a):
            part = data[a : a + _BLOCK]
            if not np.isfinite(part).all():
                raise ValueError("Expected finite floating-point PCM")
            x[a : a + _BLOCK] = part

        run.blocks("Copy input", len(x), copy)
        return x, sr, src.shape

    src, tmp, disk = job
    with sf.SoundFile(src) as f:
        n, ch, sr = len(f), f.channels, _rate(f.samplerate)
        if ch not in (1, 2) or not n:
            raise ValueError("Expected nonempty mono or stereo audio")
        run.storage = "disk" if disk else "memory"
        run.describe(n, sr, ch)
        if disk:
            free = shutil.disk_usage(tmp.parent).free
            needed = n * ch * 8
            run.log(f"Scratch {needed / 2**30:.2f} GiB | free {free / 2**30:.2f} GiB", 2)
            if free < needed:
                raise OSError("Insufficient free space for the working file on the output drive")
            spool = stack.enter_context(TemporaryFile(dir=tmp.parent))  # noqa: SIM115
        else:
            x = np.empty((n, ch), np.float64)
        pos = 0
        with run.stage("Read audio", n) as tick:
            for part in f.blocks(blocksize=_BLOCK, dtype="float32", always_2d=True):
                if not np.isfinite(part).all():
                    raise ValueError("Expected finite floating-point PCM")
                if disk:
                    # Allocate by writing before mapping, so a full disk raises an I/O error.
                    spool.write(part.astype(np.float64))
                else:
                    x[pos : pos + len(part)] = part
                pos += len(part)
                tick(len(part))
        if not pos:
            raise ValueError("Expected nonempty audio")
        if disk:
            spool.flush()
            buf = stack.enter_context(mmap.mmap(spool.fileno(), 0))
            x = np.ndarray((pos, ch), np.float64, buffer=buf)
        else:
            x = x[:pos]
        run.start_pool(stack)
        return x, sr, x.shape


def _rate(value):
    """Validate the sample rate for the filters and time constants."""
    sr = _number("sample_rate", value, 8000, 384000)
    if not sr.is_integer():
        raise ValueError("Expected an integer sample rate")
    return int(sr)


def _output(x, sr, shape, job, run, trim):
    """Fuse the last trim, finite check and float32 conversion into the output pass."""
    factor = 10 ** (-trim / 20)

    def convert(a):
        block = x[a : a + _BLOCK]
        if trim:
            block = block * factor
        if not np.isfinite(block).all():
            raise FloatingPointError("Nonfinite mastering result. Check the input scale.")
        return block.astype(np.float32)

    if job is None:
        y = np.empty(x.shape, np.float32)

        def finish(a):
            y[a : a + _BLOCK] = convert(a)

        run.blocks("Return audio", len(x), finish)
        return y.reshape(shape)
    tmp = job[1]
    fmt = "FLAC" if tmp.suffix == ".flac" else ("RF64" if x.size * 3 >= 2**32 - 64 else "WAV")
    with (
        run.stage("Write " + fmt, len(x)) as tick,
        sf.SoundFile(tmp, "w", sr, x.shape[1], subtype="PCM_24", format=fmt) as output,
    ):
        for a in range(0, len(x), _BLOCK):
            block = convert(a)
            output.write(block)
            tick(len(block))
    return None


def _publish(tmp, dst, overwrite, run):
    """Publish only a completed file, preserving exclusive output creation."""
    if overwrite:
        os.replace(tmp, dst)
        return
    try:
        os.link(tmp, dst)
    except FileExistsError:
        raise
    except OSError:
        # Removable or network drives may not support hard links.
        with (
            tmp.open("rb") as src,
            run.stage("Copy to destination", tmp.stat().st_size, "B") as tick,
        ):
            output = dst.open("xb")
            try:
                with output:
                    while True:
                        block = src.read(4 * 1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        tick(len(block))
            except BaseException:
                dst.unlink(missing_ok=True)
                raise


def master_audio(
    audio,
    sample_rate=48000,
    *,
    preset="warm",
    bass_db=None,
    bass_hz=165.0,
    body_db=None,
    presence_db=None,
    air_db=None,
    mid_db=None,
    contrast_db=None,
    warmth=None,
    highpass_hz=None,
    width=1.0,
    compression=0.0,
    gain_db=None,
    ceiling_db=-1.0,
    limiter=True,
    target_lufs=None,
    match_level=True,
    workers=0,
    verbose=1,
    debug=False,
    progress=None,
    return_stats=False,
):
    """Master floating-point PCM in memory. Return a new float32 array of the same shape.

    Pass [samples], [samples, 1] or [samples, 2] with nominal full scale ±1.
    The input is never modified. A preset supplies tone settings. Numeric overrides
    replace the corresponding preset values. Bass is a shelf, body and presence
    are bells at 210 and 2350 Hz, and air is a shelf near 5.1 kHz. Warmth blends
    low-band saturation from 0 to 1. Width 0 folds stereo to mono, 1 preserves it.
    The concert preset lifts the bass, gently reduces the 650 Hz region and
    expands existing phrase contrasts. mid_db controls the 650 Hz bell.
    contrast_db (0..4) bounds the slow gain adjustment in each direction,
    before global matching. It defaults to 1.5 for concert, 0 for
    legacy presets and 1 for balanced. Set it to zero for EQ alone. Clips
    under one second bypass it.
    Compression 0..1 controls a separate linked compressor, off by default.

    By default match dry RMS after EQ and phrasing, with at most 3 dB of makeup.
    Set match_level=False for direct EQ without compensation. A target_lufs
    request takes precedence over matching (requires pyloudnorm and at least
    400 ms). The loudness boost is capped at 18 dB. Gain in dB follows. The
    optional linked limiter and final 4x peak guard take priority over loudness.
    With limiter=False only a uniform attenuation protects the selected ceiling.
    The balanced preset uses a 5 dB shelf, 1 dB contrast and -0.5 dB gain.
    An explicit gain_db replaces the preset trim. All other presets default
    to 0 dB gain. Set return_stats=True for (waveform, JSON-compatible stats).

    workers=0 chooses up to six threads, 1 is serial. verbose is 0 (quiet),
    1 (summary) or 2 (timings). debug adds details and a full stats dump.
    progress defaults to on when verbose. Set it explicitly to control tqdm.
    All human-readable diagnostics go to stderr.
    """
    return _process(
        audio,
        sample_rate,
        preset=preset,
        bass_db=bass_db,
        bass_hz=bass_hz,
        body_db=body_db,
        mid_db=mid_db,
        presence_db=presence_db,
        air_db=air_db,
        warmth=warmth,
        highpass_hz=highpass_hz,
        width=width,
        contrast_db=contrast_db,
        compression=compression,
        gain_db=gain_db,
        ceiling_db=ceiling_db,
        limiter=limiter,
        target_lufs=target_lufs,
        match_level=match_level,
        workers=workers,
        verbose=verbose,
        progress=progress,
        debug=debug,
        return_stats=return_stats,
    )


def _process(
    audio,
    sample_rate,
    paths=None,
    *,
    preset="warm",
    bass_db=None,
    bass_hz=165.0,
    body_db=None,
    presence_db=None,
    air_db=None,
    mid_db=None,
    contrast_db=None,
    warmth=None,
    highpass_hz=None,
    width=1.0,
    compression=0.0,
    gain_db=None,
    ceiling_db=-1.0,
    limiter=True,
    target_lufs=None,
    match_level=True,
    workers=0,
    verbose=1,
    debug=False,
    progress=None,
    return_stats=True,
):
    """Validate settings and run the same DSP on a private array or mapped file."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {tuple(PRESETS)}")
    run = _Run(verbose, debug, progress, workers)
    params = (bass_db, body_db, presence_db, air_db, warmth, highpass_hz)
    bounds = [(-12, 12)] * 4 + [(0, 1), (0, 100)]
    tone = [
        _number(name, default if v is None else v, *limit)
        for name, v, default, limit in zip(
            ("bass_db", "body_db", "presence_db", "air_db", "warmth", "highpass_hz"),
            params,
            PRESETS[preset],
            bounds,
        )
    ]
    bass_hz = _number("bass_hz", bass_hz, 40, 350)
    mid, contrast = _EXTRA.get(preset, (0.0, 0.0))
    mid_db = _number("mid_db", mid if mid_db is None else mid_db, -12, 12)
    contrast_db = _number("contrast_db", contrast if contrast_db is None else contrast_db, 0, 4)
    width = _number("width", width, 0, 2)
    compression = _number("compression", compression, 0, 1)
    if gain_db is None:
        gain_db = -0.5 if preset == "balanced" else 0.0
    gain_db = _number("gain_db", gain_db, -60, 24)
    ceiling_db = _number("ceiling_db", ceiling_db, -24, 0)
    meter = None
    if target_lufs is not None:
        target_lufs = _number("target_lufs", target_lufs, -40, -6)
        try:
            import pyloudnorm
        except ImportError as exc:
            raise ImportError("For target_lufs, install pyloudnorm with pip") from exc
    run.log(
        f"PianoEAR | {preset} | bass {tone[0]:+g} dB | contrast {contrast_db:g} dB | gain {gain_db:+g} dB"
    )
    if run.debug:
        run.log(
            f"Tone {tone} | mid {mid_db:g} | width {width:g} | limiter {limiter} | ceiling {ceiling_db:g}"
        )
    if paths:
        src, dst, disk, overwrite = paths
        run.log(f"{src} -> {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        job = None
        if paths:
            folder = files.enter_context(TemporaryDirectory(dir=dst.parent))
            tmp = Path(folder) / ("master" + dst.suffix.lower())
            job = src, tmp, disk
        with ExitStack() as stack:
            x, sr, shape = _load(audio, sample_rate, job, run, stack)
            n, ch = x.shape
            if target_lufs is not None:
                if n < 0.4 * sr:
                    raise ValueError("Loudness measurement needs at least 400 ms of audio")
                meter = pyloudnorm.Meter(sr)
                if paths and disk:
                    run.log("LUFS metering also needs a full in-memory waveform.")
            with run.stage("Input level"):
                dry = _rms(x)
            _color(x, sr, tone[0], bass_hz, *tone[1:], width, mid_db, run)
            phrase_min, phrase_max = _phrasing(x, sr, contrast_db, run)
            with run.stage("Match loudness" if meter else "Match level"):
                match = 0.0
                if meter:
                    level = meter.integrated_loudness(x)
                    if math.isfinite(level):
                        match = min(18.0, target_lufs - float(level))
                elif match_level:
                    match = min(3.0, float(_db(dry) - _db(_rms(x))))
                scale = 10 ** ((match + gain_db) / 20)
                if scale != 1:
                    x *= scale
            limited = _dynamics(x, sr, compression, ceiling_db, limiter, run)
            peak = _peak4(x, run)
            trim = max(0.0, float(_db(peak)) - ceiling_db)
            with run.stage("Output loudness" if meter else "Output level"):
                if meter and trim:
                    x *= 10 ** (-trim / 20)
                output_rms = _rms(x) * (1 if meter else 10 ** (-trim / 20))
                if meter:
                    measured = meter.integrated_loudness(x)
            out = _output(x, sr, shape, job, run, 0.0 if meter else trim)
            del x
        if paths:
            _publish(tmp, dst, overwrite, run)
            out = dst
    stats = {
        "preset": preset,
        "sample_rate": sr,
        "samples": n,
        "channels": ch,
        "bass_db": tone[0],
        "bass_hz": bass_hz,
        "body_db": tone[1],
        "presence_db": tone[2],
        "air_db": tone[3],
        "warmth": tone[4],
        "highpass_hz": tone[5],
        "width": width,
        "compression": compression,
        "limiter": limiter,
        "input_rms_db": float(_db(dry)),
        "output_rms_db": float(_db(output_rms)),
        "match_db": match,
        "gain_db": gain_db,
        "max_limiter_db": limited,
        "uniform_trim_db": trim,
        "peak_4x_db": float(_db(peak)) - trim,
        "ceiling_db": ceiling_db,
    }
    if preset in _EXTRA or mid_db or contrast_db:
        stats.update(
            mid_db=mid_db,
            contrast_db=contrast_db,
            phrase_min_db=phrase_min,
            phrase_max_db=phrase_max,
        )
    if meter is not None:
        level = measured
        stats.update(
            target_lufs=target_lufs, output_lufs=float(level) if math.isfinite(level) else None
        )
    run.finish(stats, n, sr)
    return (out, stats) if return_stats else out


def master_file(source, out=None, *, overwrite=False, return_stats=False, disk=False, **options):
    """Write a separate 24-bit WAV or FLAC, preserving sample count, rate and channels.

    Read any format supported by the installed libsndfile, including typical MP3
    files. Return the output Path, or (path, stats) with return_stats=True. Never
    overwrite the source. An existing destination requires explicit overwrite=True.

    For long performances, disk=True uses a temporary float64 working file
    next to the destination (8 bytes per sample per channel). The OS manages
    the mapped pages. Gain envelopes still scale with duration. Optional LUFS
    targeting can allocate an additional full-length array in pyloudnorm.
    Other keywords are the same as for master_audio, including workers,
    verbose, debug and progress. Stats include stage timings, total elapsed
    time and throughput. The default prints progress and levels to stderr.
    """
    src = Path(source)
    dst = Path(out) if out is not None else src.with_name(src.stem + ".mastered.wav")
    if dst.suffix.lower() not in (".wav", ".flac"):
        raise ValueError("Choose a .wav or .flac destination")
    if src.resolve() == dst.resolve() or (dst.exists() and src.samefile(dst)):
        raise ValueError("Choose a separate destination to preserve the source")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"{dst} already exists. Use overwrite=True or --overwrite.")
    return _process(None, None, (src, dst, disk, overwrite), return_stats=return_stats, **options)


def main(argv=None):
    """Master one audio file, then print its output path and level report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path)
    ap.add_argument(
        "-o", "--out", type=Path, help="24-bit WAV or FLAC. Default <name>.mastered.wav"
    )
    ap.add_argument("--preset", choices=tuple(PRESETS), default="warm")
    for name, help_text in {
        "bass-db": "Low-shelf gain in dB",
        "bass-hz": "Shelf corner in Hz (165)",
        "body-db": "210 Hz body bell in dB",
        "mid-db": "650 Hz bell, -1.2 dB for concert and balanced",
        "contrast-db": "Phrase gain range each way, 0..4 dB (concert 1.5, balanced 1, others 0)",
        "presence-db": "2.35 kHz presence bell in dB",
        "air-db": "5.1 kHz high shelf in dB",
        "warmth": "Low-band saturation blend, 0..1",
        "highpass-hz": "Subsonic cutoff in Hz, 0 disables",
        "width": "Stereo width, 0..2 (1)",
        "compression": "Soft-knee compression, 0..1 (0)",
        "gain-db": "Output gain in dB (balanced -0.5, others 0)",
        "ceiling-db": "4x peak ceiling in dB (-1)",
        "target-lufs": "Optional integrated loudness target",
    }.items():
        ap.add_argument("--" + name, type=float, default=argparse.SUPPRESS, help=help_text)
    ap.add_argument(
        "--no-limiter",
        dest="limiter",
        action="store_false",
        help="Use uniform peak attenuation only",
    )
    ap.add_argument(
        "--no-match-level",
        dest="match_level",
        action="store_false",
        help="Skip automatic RMS compensation",
    )
    ap.add_argument("-j", "--workers", type=int, default=0, help="Worker threads, 0 auto, 1 serial")
    logs = ap.add_mutually_exclusive_group()
    logs.add_argument(
        "-q", "--quiet", dest="verbose", action="store_const", const=0, help="Only print JSON"
    )
    logs.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_const",
        const=2,
        help="Include stage timings",
    )
    logs.add_argument("--debug", action="store_true", help="Detailed diagnostics and tracebacks")
    ap.set_defaults(verbose=1)
    ap.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show tqdm progress on stderr (on unless quiet)",
    )
    ap.add_argument("--disk", action="store_true", help="Use disk-backed PCM for long files")
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing a separate output")
    args = ap.parse_args(argv)
    try:
        path, stats = master_file(**vars(args), return_stats=True)
    except (ValueError, OSError, RuntimeError, ImportError, FloatingPointError) as exc:
        if args.debug:
            raise
        ap.error(str(exc))
    print(json.dumps(dict(output=str(path), **stats), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
