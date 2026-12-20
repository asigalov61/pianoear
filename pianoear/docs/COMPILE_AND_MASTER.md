# Compiler and mastering verification

The checks used Python 3.12, Linux x86-64, PyTorch 2.16.0 CPU and x-transformers 2.35.1. The original checkpoint used in compatibility tests was created with the supplied training code and a tiny synthetic dataset. The full-size check used synthetic tensors with a nonzero output projection. The musician's production checkpoint was unavailable. No CUDA hardware was available for CUDA graphs, Triton, GH200 throughput or VRAM measurements.

## Numerical checks

All 57 offline tests passed. The separate Inductor checks compiled real training and solver calls with full-graph capture. The tiny test used two layers, width 64, two heads and eight-frame chunks. It compared losses and gradients on two backward passes, then compared repeated generations with guidance 1.25 and midpoint integration and with guidance 1 and Euler integration. The last chunk included right padding.

| Mode | SDPA enabled, largest absolute latent difference | SDPA disabled, largest absolute latent difference |
|---|---:|---:|
| default | 4.77e-7 | 2.38e-7 |
| lite | 0 | 0 |
| reduce-overhead | 4.77e-7 | 2.38e-7 |
| max-autotune | 4.77e-7 | 2.38e-7 |
| max-autotune-no-cudagraphs | 4.77e-7 | 2.38e-7 |

In FP32, the largest relative gradient error across these runs was 1.55e-7. A separate CPU BF16 autocast check with the default preset and SDPA gave a relative gradient error of 0.00673 and a largest absolute latent difference of 0.00488. The normal renderer uses FP32 on CPU.

The full **93,069,952-parameter** configuration used 12 layers, width 768, 12 heads and 200-frame chunks. At batch size one with the default preset, both versions produced the same FP32 loss (2.0686157). The relative norm error on a fixed sample of the gradients was about 2.30e-7. A 203-frame guided generation using two chunks differed from eager by at most 7.16e-7.

A two-update compiled run resumed in eager mode. An earlier eager run resumed in compiled mode. Both best and latest checkpoints loaded strictly. A 1.5-second MIDI render using the pinned EAR_VAE2 weights produced the exact previous WAV and latent file with compilation disabled. Compiling the same render changed individual WAV samples by at most one PCM-24 step and latent values by at most 5.97e-8. A held-out pair also rendered with resolved pedals and the reduce-overhead preset.

Run the following in your target environment. The checks do not need audio, a dataset or pretrained weights.

```bash
python -m pytest -q
python check_compile.py --mode all
python check_compile.py --mode all --no-flash
python check_compile.py --mode default --device cuda --bf16
```

## Mastering reference

The input was a 141.28125-second stereo 48 kHz MP3. Both presets kept all 6,781,500 frames. The separately copied module reproduced the two FLAC masters sample for sample without importing PyTorch. FFmpeg's EBU R128 meter provided the independent loudness and peak readings. Band changes were measured by integrating stereo-average Welch power from 90 to 125 Hz.

| Measurement | Input | Warm | Deep |
|---|---:|---:|---:|
| Integrated loudness | −15.1 LUFS | −15.2 LUFS | −15.2 LUFS |
| Loudness range | 3.6 LU | 3.6 LU | 3.6 LU |
| Estimated true peak | ≈0.0 dBTP | −1.0 dBTP | −1.0 dBTP |
| 90–125 Hz change | 0 dB | +2.5 dB | +3.6 dB |

The processing used the presets alone with no added reverb, no compression and unchanged width. The original mastering source was already lossy. Saving to 24-bit FLAC preserves the processed samples without a second lossy encode. For new performances, master the renderer's in-memory waveform or original WAV directly.

## Warm CPU timings

These are medians of five interleaved FP32 measurements per path, after one warm-up each. They use the full model with four CPU threads. Runtime varied on the shared machine. The training measurement includes the flow objective and backward pass, excluding data loading and optimizer updates. Generation uses 203 MIDI frames padded into two 200-frame chunks, one guided Euler step per chunk and guidance 1.25. It excludes EAR decoding and file I/O.

| Workload | Eager | Compiled, default | Ratio of medians |
|---|---:|---:|---:|
| Training calculation, batch 1 | 2.974 s | 2.071 s | 1.44× |
| Latent generation | 2.225 s | 1.974 s | 1.13× |

The initial compiled calls in the separate numerical check took about 77 seconds for training and 59 seconds for latent generation, including compilation and execution. Short jobs may finish faster in eager mode. These timings do not predict throughput on a GPU.
