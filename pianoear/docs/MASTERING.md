# PianoEAR mastering

Use `master.py` to make a separate 24-bit WAV or FLAC from a finished piano recording. For the cleanest result, start with the original render WAV or the floating-point waveform. Keep a dry copy for listening tests.

## Quick start

Copy `master.py` alongside your render script or into your package. It runs on the CPU without PianoEAR, PyTorch, a checkpoint or a GPU. The existing PianoEAR studio dependencies cover it. For standalone use, install NumPy, SciPy, SoundFile and tqdm. Without tqdm the module falls back to text status messages.

```bash
python -m pip install "numpy>=1.26" "scipy>=1.10" "soundfile>=0.13" "tqdm>=4.66"
python master.py piano.wav --preset balanced --verbose
```

The result is `piano.mastered.wav` next to the source. The command prints a JSON level report. Install `pyloudnorm` only if you use `--target-lufs`.

## Speed and diagnostics

The default run prints input details, stage progress with tqdm, timings, output levels and processing speed to stderr. CLI stdout contains a single JSON report. A notebook can call the Python API directly. Worker threads share one private working waveform, and no process launcher or multiprocessing guard is required.

| CLI | Python | Meaning |
| --- | --- | --- |
| `--workers 0` or `-j 0` | `workers=0` | Automatic, up to six CPU threads and the useful block count |
| `--workers 1` | `workers=1` | Serial processing, useful when other jobs are running |
| `--workers 4` | `workers=4` | Set the thread cap explicitly, from 1 to 64 |
| `--verbose` or `-v` | `verbose=2` | Retain completed bars and show extra stage timings |
| `--debug` | `debug=True` | Detailed settings, memory estimates, peak scan counts and final stats. The CLI also shows full tracebacks |
| `--no-progress` | `progress=False` | Text messages without bars |
| `--quiet` or `-q` | `verbose=0` | Suppress routine stderr messages and bars |
| `--progress` | `progress=True` | Force bars even when routine messages are off |
| `--disk` | `disk=True` | Use temporary disk storage for the working waveform |

Use a local SSD for large files. Start with the default RAM path when the entire working buffer fits comfortably. A stereo 48 kHz file needs about 0.77 MB per second for its working waveform. Leave room for OS, envelopes and thread buffers. For a two-hour piece, allow roughly 6 GiB of available memory plus room for other applications. Choose `--disk` if that would cause paging. Both paths read and write files in blocks and use the same filters and 4× peak check. Disk mode needs scratch space and additional I/O. Integrated LUFS targeting can consume additional RAM in either mode.

```bash
# Use automatic thread selection and save the JSON stats separately
python master.py concert.wav -o concert.mastered.wav --preset balanced --verbose > stats.json

# Inspect all decisions from a smaller machine, using a local scratch drive
python master.py concert.wav -o concert.debug.wav --preset balanced -j 4 --disk --debug
```

The report includes `processing_seconds`, `speed_x`, `realtime_factor`, `workers`, `storage` and `timings_seconds`. A speed of 20 means that 20 seconds of audio took one second to master. Timings cover the call, including file I/O where applicable, and exclude Python startup. Stage timings can include multiple passes of the same operation. A block counts toward `peak_tiles_checked` when it needs actual interpolation. The remaining blocks were bounded below a known maximum or silent.

## Choose a sound

| Preset | Bass shelf | 210 Hz | 650 Hz | Phrase contrast | Use |
| --- | ---: | ---: | ---: | ---: | --- |
| flat | 0 dB | 0 dB | 0 dB | Off | Level and peak control |
| natural | +1.5 dB | +0.4 dB | 0 dB | Off | Light reinforcement |
| warm | +3.6 dB | +1.1 dB | 0 dB | Off | Original default |
| deep | +5.2 dB | +1.6 dB | 0 dB | Off | Richer low mids and more saturation |
| balanced | +5.0 dB | −0.3 dB | −1.2 dB | ±1.0 dB | A moderate bass lift with −0.5 dB output gain |
| concert | +6.0 dB | −0.3 dB | −1.2 dB | ±1.5 dB | More bass weight and stronger phrase contrast |

The default remains `warm`. Try `balanced` first for a light piano or `concert` for a stronger effect. `balanced` exactly selects `preset="concert", bass_db=5, contrast_db=1, gain_db=-0.5` in one step. An explicit `gain_db` replaces the preset gain, including when set to zero. All other presets default to 0 dB output gain. The 165 Hz shelf rises gradually toward the low bass. The small midrange cuts reduce congestion, and an 18 Hz high-pass filter limits rumble. Concert leaves presence, air, width, saturation and compression at neutral settings. No preset adds reverb.

The slow gain adjustment in `concert` reinforces existing differences between softer and stronger passages. Both channels receive the same gain. The detector uses 20 ms power measurements smoothed over roughly a second, with the median active level as its reference. The adjustment is continuous and bounded. It bypasses clips shorter than one second. The processing cannot reconstruct missing pedal gestures, physical damper interactions, individual MIDI velocities or key-action noises.

## Examples

```bash
# Apply the tonal shaping with the phrase adjustment disabled
python master.py piano.wav -o piano.eq.flac --preset concert --contrast-db 0

# Use a gentler shelf if the bass already sounds substantial
python master.py piano.wav -o piano.light.wav --preset concert --bass-db 4

# Keep the older warm EQ and add a little contrast
python master.py piano.wav -o piano.warm.flac --preset warm --contrast-db 1

# Use a temporary working file for a long concert
python master.py concert.wav -o concert.mastered.flac --preset concert --disk

# Optional integrated loudness target
python master.py piano.wav -o piano.level.wav --preset concert --target-lufs -16
```

## Python

```python
from master import master_audio, master_file

path, stats = master_file(
    "piano.wav", "piano.balanced.flac", preset="balanced",
    workers=0, verbose=2, debug=False, progress=True, return_stats=True,
)
print(path, stats["peak_4x_db"], stats["speed_x"], stats["timings_seconds"])

# Given a PianoEAR render result with its audio in memory
audio, stats = master_audio(
    take.audio, take.sample_rate, preset="concert", contrast_db=1.0,
    gain_db=-0.5, return_stats=True,
)
```

For a packaged copy, import from your package's master module. Both functions accept the same tone and dynamics options. The file API additionally accepts `disk` and `overwrite`. Without `return_stats=True`, the file function returns a Path and the array function returns a new float32 array. Use floating-point PCM nominally within ±1, with shape `[samples]`, `[samples, 1]` or `[samples, 2]`. Sample count, rate and channel count stay unchanged.

## Controls

Command-line flags correspond to Python keywords with hyphens replaced by underscores. Numeric overrides replace preset values. Run `python master.py --help` for the full list.

| Control | Effect |
| --- | --- |
| `--bass-db`, `--bass-hz` | Shelf gain and corner frequency, default 165 Hz |
| `--body-db`, `--mid-db` | Bells at 210 and 650 Hz |
| `--presence-db`, `--air-db` | Bell at 2.35 kHz and shelf at 5.1 kHz |
| `--highpass-hz` | Rumble filter, 0 disables |
| `--warmth` | Blend low-band saturation from 0 to 1 |
| `--width` | 0 folds stereo to dual mono, 1 preserves width, 2 doubles the side signal |
| `--contrast-db` | Maximum slow phrase adjustment in each direction, 0–4 dB |
| `--compression` | Linked soft-knee compression from 0 to 1. Starts at 0 and can counteract contrast |
| `--gain-db` | Global gain after level matching and before compression and peak control |
| `--ceiling-db` | Estimated 4× peak ceiling, default −1 dB |
| `--no-match-level` | Disable RMS compensation with `match_level=False` |
| `--no-limiter` | Retain only the uniform peak trim with `limiter=False` |

The default matches whole-track RMS after tone and phrase processing, with makeup capped at +3 dB. `target_lufs` takes precedence and needs at least 400 ms. Its gain increase is capped at +18 dB. The limiter and final 4× peak check take priority, so output loudness can fall below the target. The JSON report includes the actual gain correction and peak estimate. For concert and balanced, `phrase_min_db` and `phrase_max_db` describe the slow gain curve before global matching and limiting.

## Long performances and output protection

Use `disk=True` on a 64-bit system for long files. It keeps the working waveform in a temporary file on the destination drive. The audio receives continuous filtering, a single level match and a shared gain curve across the entire performance. Allow 8 bytes per sample per channel for scratch space plus room for the output. Two hours at 48 kHz stereo need about 5.53 GB of scratch space plus 2.07 GB for a 24-bit WAV. Allow extra free space on filesystems without hard links. The OS caches mapped pages. Gain curves still use some RAM. For reduced memory use, leave `target_lufs` unset because pyloudnorm can copy the whole recording.

Input formats depend on libsndfile. Use WAV or FLAC for reliable interchange. Output always uses a separate path. An existing destination needs `--overwrite` or `overwrite=True`. Large WAV outputs automatically use RF64 when required.

## Verify the module

From the directory containing master.py, run the included tests. These require no audio downloads or model weights.

```bash
python -m pip install pytest pyloudnorm
python -m pytest -q tests/test_master.py tests/test_concert.py tests/test_fast.py
```

## Implementation notes

The EQ keeps one continuous filter state per channel. The stereo channels can run concurrently. The warmth filter snapshots neighboring samples before parallel processing. Gain control stays stereo-linked. The limiter release uses a rescaled running maximum. The final 4× peak scan uses a conservative upper bound derived from the 193-tap filter and the local second differences of the waveform. Batches that may contain the peak use the full filter. Dense passages use the equivalent four phase convolutions. The tests compare both paths with exhaustive oversampling.

The thread pool is local to a call and shuts down before the working file closes. This module only processes finished audio. It leaves model training, inference, pedal features and checkpoint files untouched.
