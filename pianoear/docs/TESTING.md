# Verification notes

These measurements describe a CPU integration test. The GH200 settings are a proposed starting configuration. No full-dataset audio training, CUDA throughput measurement, GPU memory measurement or listening-quality benchmark was performed.

| Check | Observed result |
|---|---|
| Environment | Linux x86-64, Python 3.12, PyTorch 2.15.0 CPU, x-transformers 2.35.1, MIDI.py 6.7 |
| MAESTRO v3 MIDI archive | All 1,276 files parsed, 7,040,164 note attacks, zero out-of-range attacks |
| Paired subset | One genuine training, one validation and one test pair, each resampled from stereo 44.1 kHz |
| Cache | 1,130 training, 1,155 validation and 1,679 test frames. Repeat verification found three cache hits |
| EAR_VAE2 | Official pinned download passed SHA-256. Strict load matched all keys. One-second stereo round trip gave 25 × 128 latents and 48,000 stereo samples |
| Default model | 93,069,952 parameters. Two CPU optimizer steps at batch 1 with 200-frame targets and 200-frame histories. A separate CPU BF16 forward and backward pass completed |
| Small pilot | Width 64, two layers, 32-frame chunks. Ran 250 optimizer steps with auto-batch, then resumed to 252 |
| Held-out render | Four generated blocks, 4.31 seconds, 206,880 samples per channel, PCM-24. The EAR reference was decoded separately |
| Long latent generation | A 66.21875-second MIDI produced 1,656 finite frames across 52 small-model chunks |
| Unit tests | 13 CPU tests passed, including a direct check of the history supplied to each subsequent chunk |
| Notebook | Schema validated and all Python cells compiled. The underlying CLI commands were tested separately |

The two inputs are wired into the model. The small pilot had only one training performance. Its EMA validation loss improved from 2.00156 to 1.96768 at update 125, then rose to 1.99889 at update 252. At the best checkpoint, removing MIDI changed loss by −0.0090 and removing previous audio changed it by +0.0032 on the ablation batches. It did not demonstrate reliable MIDI following. A fully trained model needs evaluation on many held-out works, including long performances. No pilot checkpoint is supplied.

The adjacent training.png and metrics.jsonl are from this pilot. Its throughput is specific to this CPU, and its GPU memory readings are zero. Run the recommended auto-batch command on the target machine to measure suitable microbatches.
