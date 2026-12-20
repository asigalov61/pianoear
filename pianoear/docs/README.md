# Piano EAR

Train a solo piano renderer from paired MAESTRO performances. It reads a Standard MIDI file, generates continuous audio latents in eight-second sections, then decodes them to 48 kHz stereo PCM-24 WAV.

**Already have a trained model?** Keep using your existing commands, checkpoints and original cache. No conversion or retraining is required. If you are starting from scratch, the automatically downloaded EAR_VAE2 weights reconstruct audio only. Train the MIDI-to-latent Transformer separately. A pilot run checks the pipeline and will sound noisy.

## Compile the Transformer

Both training and rendering default to **eager**. The original bare `--compile` switch selects the `default` compiler preset. Use `--compile-mode NAME` to choose a specific mode, or `--no-compile` to turn it off. Training and inference settings are independent. No checkpoint conversion is needed.

```bash
python train.py --cache /local/ear-cache --run runs/maestro --compile-mode default
python render.py runs/maestro/best.pt solo.mid --compile-mode reduce-overhead --out solo.wav
```

```python
from render import PianoRenderer, render_midi

piano = PianoRenderer("runs/maestro/best.pt", compile_mode="default")
take = piano.render("solo.mid", seed=42)
another = piano.render("encore.mid", seed=42, pedals=False)
# One-shot use is also supported
preview = render_midi("solo.mid", "runs/maestro/best.pt", compile_mode="eager", seconds=10)
```

| Mode | When to use it |
|---|---|
| `eager` | Default. Also accepts `disabled` or `off`. Useful for short jobs and debugging. |
| `default` | First preset to benchmark for repeated training or rendering. |
| `reduce-overhead` | Try for repeated small CUDA batches where Python overhead matters. CUDA graphs may require extra VRAM. |
| `max-autotune` | Allow more initial tuning for a long run. Can use CUDA graphs. |
| `max-autotune-no-cudagraphs` | Try autotuning without CUDA graphs. |
| `lite` | Additional preset on builds that expose it. |

The CLI lists presets from the installed PyTorch build. Run `python render.py --help` or call `compile_utils.compile_modes()` to see the available choices. See [PyTorch's mode documentation](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).

Training compiles the trainable PianoFlow call and its backward pass. Validation, EMA rollouts, optimizer updates and serialization use the original modules. Inference compiles `model.velocity`, the repeated Transformer call inside the solver. MIDI projection runs once per chunk. The solver, RNG, file handling and frozen EAR_VAE2 codec stay eager. Time enters the compiled function as a tensor. Changing the number of integration steps does not unroll the loop into a larger graph.

**Measure after warm-up.** The first call includes compilation. Reuse one Python renderer for a batch of songs. Different training batch sizes or switching between guidance 1 and guided rendering can require another graph. Automatic batch calibration probes several shapes. For a controlled comparison use the same fixed batch size and compare later logged updates. Compilation can be slower for short runs.

```bash
# Compare with the same command using --compile-mode eager
python train.py --cache /local/ear-cache --benchmark --batch 32 --steps 25 --log-every 5 --compile-mode default

# Tiny numerical checks without data or downloaded model weights
python check_compile.py --mode default
python check_compile.py --mode all --device cuda --bf16
python check_compile.py --mode all --device cuda --bf16 --no-flash
```

The check uses nonzero output weights, compares training loss and gradients, and exercises guided midpoint and unguided Euler sampling over multiple chunks. Full-graph capture exposes unsupported operations. Compiler errors propagate. On systems lacking a working C++ compiler or compatible CUDA/Triton installation, use `--no-compile`. You may resume with the same cache and run using a different compile mode. Small floating-point differences are possible.

## Master a finished performance

[master.py](master.py) works as a standalone script and as a Python module. It needs no checkpoints or GPU. The main installation includes its dependencies. For standalone use, install `numpy scipy soundfile` and optionally `pyloudnorm` for loudness targeting. Master the original WAV when available to avoid another lossy conversion.

```bash
# Default warm sound, writes solo.mastered.wav next to the original
python master.py solo.wav

# Fuller left hand and a little less output gain
python master.py solo.wav -o solo.deep.flac --preset deep --gain-db -0.5

# Custom bass shelf and restrained dynamics
python master.py solo.wav -o solo.custom.wav --bass-db 4 --body-db 1 --compression 0.15 --target-lufs -16

# Transparent gain change with a uniform peak guard
python master.py solo.wav -o solo.quieter.wav --preset flat --gain-db -3 --no-limiter
```

```python
from master import master_audio, master_file
import soundfile as sf

# Use the in-memory RenderResult from piano.render(...)
audio, levels = master_audio(take.audio, take.sample_rate, preset="warm", return_stats=True)
sf.write("solo.warm.wav", audio, take.sample_rate, subtype="PCM_24")
print(levels)

# File-only renders can be mastered separately
path = master_file("solo.wav", "solo.deep.flac", preset="deep", gain_db=-0.5)
```

| Preset | Low shelf, 165 Hz corner | Body at 210 Hz | Purpose |
|---|---:|---:|---|
| `flat` | 0 dB | 0 dB | Gain and peak control alone |
| `natural` | +1.5 dB | +0.4 dB | Light reinforcement |
| `warm` | +3.6 dB | +1.1 dB | Default for a rounded bass and a clear melody |
| `deep` | +5.2 dB | +1.6 dB | More weight for a thin lower register |

**Controls.** CLI flags map to Python keywords by replacing hyphens with underscores and dropping the leading dashes. Numeric tone settings replace preset values. Use `--bass-hz` and `--bass-db` to place the low shelf, `--body-db` for low mids, `--presence-db` for hammer definition, and `--air-db` for the upper shelf. `--warmth` blends gentle saturation of the low band. `--highpass-hz 0` disables rumble filtering. No preset adds reverb. The default width of 1 leaves stereo width alone. `--width 0` folds stereo to dual mono. Optional stereo-linked `--compression` runs from 0 (off) to 1.

**Levels.** The default matches whole-track RMS after tone shaping, with a maximum 3 dB makeup gain. Use `--no-match-level` or `match_level=False` for direct EQ. `--target-lufs` replaces RMS matching with a single integrated loudness adjustment, with up to 18 dB boost. It needs at least 400 ms of audio. `--gain-db` applies your final trim before dynamics. A linked lookahead limiter catches peaks, then a 4× oversampled estimate sets a uniform safety trim if needed. The default ceiling is −1 dB. `--no-limiter` or `limiter=False` keeps just the safety trim. Peak protection and compression can lower the achieved loudness. Check the printed JSON for the actual result.

**Files and memory.** The module processes the whole recording in RAM. Pass floating-point PCM with samples first, shaped `[N]`, `[N, 1]` or `[N, 2]`. The returned float32 array keeps the input shape. File input uses SoundFile, including MP3 where libsndfile supports it. Output is a separate 24-bit WAV or FLAC with the same sample rate, channel count and frame count. Use `--overwrite` for an existing destination. The source file is always protected.

## Pedals, dataset splits and alignment

### Render with an existing checkpoint

```bash
# Original behavior with an existing checkpoint
python render.py runs/maestro/best.pt solo.mid --out original.wav

# Use the same checkpoint and seed with pedal holds written into note durations
python render.py runs/maestro/best.pt solo.mid --no-pedals --out resolved.wav
```

```python
from render import PianoRenderer

piano = PianoRenderer("runs/maestro/best.pt")
original = piano.render("solo.mid", seed=42)
resolved = piano.render("solo.mid", seed=42, pedals=False)
resolved.save("resolved.wav")
```

Passing `pedals=False` also works with `PianoRenderer(..., pedals=False)`, `render_score` and `render_midi`. A per-call choice overrides the instance default for that call only. An old checkpoint defaults to pedals on. New runs save the disabled setting in both checkpoints, so inference can follow it automatically. Changing the mode at inference changes the conditioning and may change the sound of a trained model.

### Train with pedals disabled

To use **an existing pedal-aware cache**, start a new run. The cache stays read-only and the audio encoder is never called.

```bash
python train.py --cache /local/ear-cache --run runs/resolved --no-pedals
python render.py runs/resolved/best.pt solo.mid --out resolved.wav
python render.py runs/resolved/best.pt --cache /local/ear-cache --split validation --out compare.wav
```

To **prepare a new cache** with the holds resolved once and a 90/5/5 split, use a separate directory.

```bash
python prepare.py /data/piano --cache /local/ear-resolved --no-pedals --split-ratios 90 5 5
python train.py --cache /local/ear-resolved --run runs/resolved-90
python render.py runs/resolved-90/best.pt solo.mid --out resolved-90.wav
```

| Stage | With no pedal flag | With `--no-pedals` |
|---|---|---|
| Preparation | Store the original pedal-aware piano roll | Resolve holds before saving |
| Fresh training | Follow the cache | Use resolved rolls for training and validation, converting legacy data in memory |
| Resumed training | Follow the saved run | Allowed when the run already used resolved rolls |
| MIDI or cached rendering | Follow the checkpoint | Resolve holds before generation |

You can request explicit CCs with `--pedals`. A resolved cache cannot recover the original pedal positions or physical releases. Use the source MIDI or a pedal-aware cache for that. A resume checks both representation and cache identity. Use a fresh `--run` when changing either.

The layout remains **1,420 inputs per 40 ms frame** in both modes. With pedals disabled, the existing 100 Hz sounding-key state supplies the new key durations. Sustain (CC64) holds released notes. Sostenuto (CC66) captures only keys down when it engages. The threshold is 64. Releases move to the end of the hold or the next strike of the same pitch. Attack times and velocities stay intact. Soft pedal (CC67) affects timbre and has no duration equivalent, so its value is dropped without scaling velocities. All three CC slots are zero in each of the four subframes. The diagnostic plot shows the number of sounding keys in place of the pedal traces.

### Set split ratios

Omitting `--split-ratios` preserves MAESTRO metadata, directory labels and the original deterministic fallback, including its small-dataset behavior. Supply three values in **train, validation, test** order. Both `90 5 5` and `0.90 0.05 0.05` work. Use `98 1 1` for 1% each in validation and test.

**An explicit override replaces all existing split assignments**, including MAESTRO labels. It hashes the relative MIDI paths for repeatable per-performance ordering. Different performances of the same composition can cross splits. Omit the override to preserve official evaluation splits.

Counts use largest-remainder rounding with at least one piece per positive share. Training must have a positive share and there must be enough pairs for the requested splits. Use `95 5 0` to omit test or `100 0 0` to train without validation. A zero validation share produces `last.pt` only. Use that file for rendering. Assignment precedes limits and mismatch filtering, so final counts may differ. Check assignments with `--scan-only` and see retained counts in the preparation summary.

### Keep mismatched recordings with a warning

```bash
python prepare.py /data/piano --cache /local/ear-keep --tolerance 3.0 --ignore-alignment-threshold
```

By default the preprocessor warns and skips a pair when the absolute duration difference exceeds `--tolerance` in seconds. The override (also `--ignore-tolerance`) warns and keeps it, including on cache hits. The warning and the manifest's `delta` use audio duration minus MIDI duration. This check measures length only. There is no realignment or tempo correction.

Audio determines the number of cached frames. Extra MIDI beyond those frames is truncated. If the MIDI ends early, the remaining input is silent. If all attacks occur beyond the available frames, the override logs a separate warning and marks the record with `attacks_outside_audio`. Unreadable MIDI, invalid audio and silent recordings still fail validation.

**Protect existing runs.** Each preparation writes the selection to `manifest.json` in the chosen cache. Keep a separate `--cache` when experimenting with a different selection, alignment policy or pedal representation. The notebook does this automatically for the new options. Default cache keys and manifest IDs remain unchanged. The additional cache keys distinguish relaxed alignment and resolved pedal data.

## Quick start on one GH200

Use Python 3.11 or 3.12 on Linux with a CUDA-enabled PyTorch installation for your ARM64 environment. Run from this directory on a local SSD. The commands below assume the existing PyTorch build can use your GPU.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
python -m pip install -r requirements.txt
python codec.py
python prepare.py /data/maestro-v3.0.0 --cache /local/ear-cache
python train.py --cache /local/ear-cache --run runs/maestro --auto-batch
python render.py runs/maestro/best.pt my_performance.mid --out piano.wav
```

Replace the dataset, cache and MIDI paths with your own. The parent of a nested MAESTRO folder works too. You can also open **PianoEAR.ipynb** from this directory. Edit the first cell and switch from the pilot to the full run after testing.

The first codec call uses the PyTorch Hub cache and fetches the official [earlab/EAR_VAE2 weights](https://huggingface.co/earlab/EAR_VAE2/tree/main/weights) once and checks their SHA-256. For offline use, pass `--weights /models/ear_vae2.pt` to codec.py, prepare.py and render.py. The pinned release is recorded in codec.py. No vocoder or original WAV files are needed while training. If libsndfile cannot load on ARM, install the system's libsndfile runtime. Python-soxr handles resampling.

### Check a small run first

```bash
python prepare.py /data/maestro-v3.0.0 --cache /local/pilot --limit-per-split 1
python train.py --cache /local/pilot --run runs/pilot --preset tiny --steps 100 --val-batches 3
python render.py runs/pilot/best.pt --cache /local/pilot --seconds 5 --out pilot.wav
```

Use a low monitoring volume for early checkpoints. The tiny model uses two layers, width 64, and 1.28-second chunks. It exists for testing. A full run uses the defaults in the first example. Keeping a separate pilot cache preserves its exact validation manifest.

## The data path

1. **Pairing.** Prefer [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro). Its CSV or JSON names each audio/MIDI pair and supplies composition-disjoint splits. The scanner descends through year folders and resolves paths relative to the metadata. Use `--metadata path/to/maestro-v3.0.0.csv` when multiple releases coexist. The full v3 release has 962 train, 137 validation and 177 test recordings.
2. **Fallback.** With no metadata, the scanner matches sibling WAV/FLAC and MID/MIDI files by stem, case-insensitively. It honors train, validation, val, valid and test directory names. Otherwise it assigns a stable per-performance split. Different performances of the same work may cross those fallback splits. Use official metadata for comparable evaluation.
3. **Timing.** Peter Billam's MIDI.py reads format 0/1 PPQ events. An integer tempo map merges all tracks before quantization. Key states, attack velocities, releases, pedal-held keys and continuous CC64/66/67 are sampled at 100 Hz. The damper and sostenuto state logic uses a threshold of 64. Raw pedal values retain intermediate positions. Four ordered slices make one 25 Hz input vector. Non-drum channels share one piano. Programs, pitch bends, channel 10 and pitches outside A0–C8 are ignored.
4. **Audio.** Stereo stays stereo. Mono is duplicated, and 44.1 kHz is resampled to 48 kHz. No per-piece amplitude normalization or onset trimming is applied. The encoder uses deterministic posterior means. Codec blocks include neighboring context on both sides and keep only their center. The final partial 1,920-sample frame is right-padded.
5. **Cache.** Each piece has a uint8 MIDI array, an FP16 latent array and a JSON completion record. The cache key includes source paths, sizes, modification times, codec identity, schema, block length and duration tolerance. Repeating prepare.py reuses completed items. `--verify` checks cached values, `--force` rebuilds, and `--scan-only` checks pairing. The default 3-second length tolerance catches gross mismatches. It cannot establish onset alignment. Use `--debug` to inspect per-piece statistics. Only use `--allow-missing` for an intentional subset.
6. **Statistics.** Per-channel latent means and standard deviations use train frames exclusively. The manifest stores sample counts, split membership, MIDI durations, peak, RMS and file keys. dataset.png plots recording lengths, timing differences, levels and latent scales. A changed manifest starts a new training run.

Each 40 ms frame costs 1,420 bytes of MIDI plus 256 bytes of latents. Expect roughly 30 GB of cache for v3, with about 27 GB for train and validation combined. Reserve additional space for the dataset, weights, temporary files and training checkpoints. Keep one writer per cache or run directory.

## How the model continues across sections

Each training example has a preceding block of 200 frames and a target block of 200. The previous block carries its MIDI and normalized EAR latents. The current block receives its aligned MIDI, a noisy latent interpolation and a flow time. A bidirectional x-transformers Encoder predicts the current velocity field. Only valid current frames contribute to loss.

For target latents z and Gaussian noise e, the input at time t is (1 − t)e + tz. The regression target is z − e. Most training times are logit-normal, with a uniform component for endpoint coverage. Attacks and the first 320 ms receive mild extra weight. Distinct roles separate padding, known audio, missing audio, current frames and absent MIDI. A real silent passage retains its own conditioning.

At inference the first history is empty. Each later block receives the **entire previous generated block**, held fixed at every solver step. Generation never reads the paired audio. Rendering a new piece resets history. The model has eight seconds of direct audio context, with older information carried indirectly. The concatenated latent sequence is decoded with overlapping context across generation boundaries. One gain reduction protects peaks across the entire file. A 20 ms fade applies only at the end.

Training usually uses clean or slightly perturbed preceding audio. History dropout and score dropout are independent. Starting at update 5,000 in the full preset, every 16th update uses six Euler steps from the EMA model to generate prior audio from its own MIDI for up to a quarter of the first microbatch. This exposes the model to generation errors. `--rollout-every 0` disables this extra training pass. Inference always uses generated history.

## GH200 starting configuration

| Setting | Default or recommended value |
|---|---|
| Model | 93,069,952 parameters, width 768, 12 layers, 12 heads of 64 |
| Attention | Rotary positions, adaptive RMSNorm, gated feedforward, PyTorch SDPA through x-transformers |
| Precision | BF16 autocast on supported CUDA GPUs, FP32 weights, optimizer and flow arithmetic |
| Batch | 64 examples per update, 12,800 nominal target frames |
| Optimizer | Fused CUDA AdamW, betas 0.9/0.95, weight decay 0.02, gradient clip 1.0 |
| Schedule | 50,000 updates, 1,500 warm-up, cosine decay from 0.0002 to 0.00002 |
| EMA | Decay ramps to 0.9995 |
| CPU | Three prefetched recordings, eight PyTorch threads. Training samples directly on GPU when possible |
| Validation | Fixed windows and noise, 16 batches every 500 updates, plus the first and final updates |

**Use `--auto-batch` on the first GH200 run.** It times real forward, backward and optimizer work at zero learning rate for batches 8, 16, 32 and 64 with matching accumulation. It clears optimizer state before training and selects the fastest measured candidate within an estimated 88% memory budget. The effective batch stays at 64. This measures throughput on your machine. It does not search learning rates or establish a quality optimum.

The default `--store auto` uploads compact training and validation arrays if together they fit within 35% of free GPU memory. The other path uses memory maps with bounded open files. A single GPU gathers contiguous windows directly from resident arrays, so adding 64 loader processes would duplicate work. During preprocessing, increase `--prefetch` only if I/O is limiting and host RAM is available. Reduce `--batch` or `--block` on prepare.py to lower encoder memory. These settings are independent of the training batch.

```bash
# Measure steady-state updates without writing checkpoints
python train.py --cache /local/ear-cache --benchmark --steps 25 --log-every 5 --batch 64

# Preserve the effective batch with smaller microbatches on a fresh run
python train.py --cache /local/ear-cache --run runs/smaller --store mmap --batch 32 --accum 2

# Resume an interrupted run with its saved optimizer, EMA and RNG states
python train.py --cache /local/ear-cache --run runs/maestro --auto-batch --resume
```

Keep the original run options when resuming. The auto-batch choice is restored. The step count is a total. Changing it also changes the remaining cosine schedule. For exact continuation keep the schedule, store and device consistent. Bitwise reproducibility across GPU kernels and PyTorch builds is not guaranteed.

For compiler settings see [Compile the Transformer](#compile-the-transformer). Use `--debug`, `--fp32` or `--no-flash` to isolate numerical and backend issues. Separate flash-attn installation is unnecessary.

## Evaluate and listen

```bash
# Compare generated audio with the corresponding EAR reconstruction
python render.py runs/maestro/best.pt --cache /local/ear-cache --split validation --index 0 --seconds 24 --out compare.wav

# Fast MIDI preview with a cheaper solver
python render.py runs/maestro/best.pt my_performance.mid --out preview.wav --seconds 16 --steps 10 --solver euler --guidance 1

# Full performance with a reproducible seed
python render.py runs/maestro/best.pt my_performance.mid --out solo.wav --steps 20 --solver midpoint --guidance 1.25 --seed 42 --tail 1.5 --save-latents
```

The default midpoint solver uses two evaluations per step. Guidance 1 runs one conditional branch. Higher guidance combines conditional and MIDI-absent predictions with the same audio history. Compare 1.0 and 1.25 at the same seed. Excessive guidance can introduce artifacts. `--decode-block 64` reduces decoder peak memory. For held-out runs use `--split test` only after choosing the final settings.

| Output | How to use it |
|---|---|
| run.json and metrics.jsonl | Inspect actual settings, per-step loss, gradient norm, learning rate, nominal frames/s and peak allocated GB |
| training.png | Follow weighted training loss, uniform EMA validation loss, input ablations, speed and memory |
| last.pt | Resume training. Includes optimizer, both models and random states |
| best.pt | Portable EMA renderer with embedded latent statistics. Chosen by lowest validation flow loss |
| solo.wav, solo.png, solo.json | Stereo audio, first 30 seconds of piano roll/pedals/loudness/spectrum, timing, gain and boundary statistics |
| compare.reference.wav | Held-out recording reconstructed from cached EAR means. It is decoded independently of generation |
| solo.npy | Optional unnormalized EAR latents shaped [frames, 128] |

**Interpret the curves.** The two losses use different sampling weights. Compare each with its own history. The first four validation batches also rerun with either the MIDI or the previous audio removed, holding all noise and times fixed. A positive delta means that input reduced loss. Persistent zero or negative MIDI deltas deserve investigation even if training loss falls. The generated-to-reference RMS correlation and spectral error describe the plotted excerpt. The join ratio compares latent changes at chunk boundaries to typical frame changes. None of these establishes perceptual quality. Listen across multiple joins, soft sustained passages, repeated notes and dense pedal changes.

## Tests and provenance

```bash
python -m pip install pytest
python -m pytest -q
```

The tests run offline on CPU. They cover tempo changes, pedals, stereo conversion, official and fallback pairing, padding, score dropout, attention modes, generated history, codec block stitching and exact sample length. Run `python codec.py` for a separate real-weight test. The upstream inverse STFT can report padding of the tail. EAR requests extra samples internally and crops them. The wrapper checks each decoded length.

The package pins [lucidrains x-transformers 2.35.1](https://pypi.org/project/x-transformers/2.35.1/). It includes unmodified [Peter Billam MIDI.py](https://peterbillam.gitlab.io/miditools/free/MIDI.py) and [EAR_VAE2](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2) inference sources. See THIRD_PARTY.md for attribution and the pinned source revision. MAESTRO is distributed separately under the terms on its [dataset page](https://magenta.tensorflow.org/datasets/maestro).

See [checks/COMPILE_AND_MASTER.md](checks/COMPILE_AND_MASTER.md) for compiler and audio verification, [checks/REFINEMENTS.md](checks/REFINEMENTS.md) for the compatibility comparisons and [checks/TESTING.md](checks/TESTING.md) for the original pilot and example plot.
