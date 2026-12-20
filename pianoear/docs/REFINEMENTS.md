# Compatibility checks for the optional pedal mode

The original source archive supplied the baseline. The checks below ran on Linux x86-64 with Python 3.12, PyTorch 2.16.0 CPU, x-transformers 2.35.1 and the pinned EAR_VAE2 weights. No trained PianoEAR checkpoint was included in the source archive. A tiny checkpoint created by the original training script was used for the cross-version checks.

| Check | Result |
|---|---|
| Offline suite | 35 tests passed, including all 13 original tests. Run `python -m pytest -q` from the extracted directory with the requirements and pytest installed. |
| Default MIDI features | 250 seeded randomized event sequences produced exactly the original packed arrays. Converting twice gave the same result as converting once. |
| Default preparation | Six synthetic MIDI/audio pairs at 44.1 or 48 kHz produced identical per-piece arrays, completion records and manifest bytes in both versions. |
| Old checkpoint resume | Both trainers resumed copies of the same step-2 checkpoint through step 3. Model, EMA, optimizer, RNG state and losses matched exactly. Timing measurements were excluded. |
| Old checkpoint render | With the same MIDI, seed 42, two midpoint steps and 0.25 s of tail, the output latent file and 72,000-sample stereo PCM-24 WAV were byte-identical. |
| Training without explicit pedals | Resolving the original cache at training time and preparing a resolved cache up front produced equal weights and losses through step 3. The held-out generation, reference WAV and generated latents matched byte for byte. |
| Mismatch policy | A 0.75 s difference with a 0.10 s threshold was retained with a warning on a fresh run and a verified cache hit. A strict run in the same directory skipped that pair. |
| Empty validation share | A 100/0/0 run trained and resumed with last.pt only. An accidental change of pedal mode on resume was rejected. |
| Notebook | Notebook schema validated, Python cells compiled, and the default, resolved and train-only settings selected the intended paths and checkpoints. |

The integration checks used a two-layer model, width 64, batch size 2 and eight-frame chunks. These checks establish behavior on CPU with small fixtures. They do not measure the quality of a trained piano renderer or exercise CUDA, the GPU-resident dataset path or a full MAESTRO training run. The files in TESTING.md, metrics.jsonl and training.png describe the earlier pilot supplied in the original archive.
