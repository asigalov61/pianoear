# PianoEAR
## First-of-its-kind, SOTA, HQ, Hi-Fi stereo neural piano MIDI synthesizer

<img width="1254" height="1254" alt="pianoear" src="https://github.com/user-attachments/assets/b3f55145-39b9-4f53-ba42-b741fac66a7f" />

***

<p align="center">
  <a href="https://github.com/asigalov61/pianoear"><img src="https://badgen.net/badge/GitHub/PianoEAR/7254C8?icon=github" alt="PianoEAR on GitHub"></a>
  <a href="https://huggingface.co/projectlosangeles/pianoear"><img src="https://badgen.net/badge/Hugging%20Face/Models/B76A09?icon=huggingface" alt="PianoEAR models on Hugging Face"></a>
  <a href="https://huggingface.co/spaces/projectlosangeles/PianoEAR"><img src="https://badgen.net/badge/Hugging%20Face/Space/8fce00?icon=huggingface" alt="PianoEAR demo on Hugging Face"></a>
  <a href="https://soundcloud.com/aleksandr-sigalov-61/sets/pianoear"><img src="https://badgen.net/badge/SoundCloud/Mastered/D54B12?icon=soundcloud" alt="Listen to mastered PianoEAR samples"></a>
  <a href="https://soundcloud.com/aleksandr-sigalov-61/sets/pianoear-enhanced"><img src="https://badgen.net/badge/SoundCloud/Raw/C53765?icon=soundcloud" alt="Listen to raw PianoEAR samples"></a>
  <br>
  <a href="https://github.com/asigalov61/z-transformers"><img src="https://badgen.net/badge/Encoder/z-transformers/5846BD?icon=pytorch" alt="z-transformers on GitHub"></a>
  <a href="https://github.com/Eps-Acoustic-Revolution-Lab"><img src="https://badgen.net/badge/EAR%20Lab/EAR_VAE2/266CB2?icon=github" alt="EAR Lab, creators of EAR_VAE2"></a>
  <a href="https://huggingface.co/datasets/projectlosangeles/maestro-v3.0.0"><img src="https://badgen.net/badge/MAESTRO/v3.0.0/077E79?icon=huggingface" alt="MAESTRO v3.0.0 dataset"></a>
  <a href="https://peterbillam.gitlab.io/miditools/free/MIDI.py"><img src="https://badgen.net/badge/Peter%20Billam/MIDI.py/3568A0?icon=python" alt="Peter Billam’s MIDI.py"></a>
</p>


***

## Please check out PianoEAR output samples on SoundCloud:

* [PianoEAR Enhanced Model Mastered Output Samples](https://soundcloud.com/aleksandr-sigalov-61/sets/pianoear)
* [PianoEAR Enhanced Model Raw Output Samples](https://soundcloud.com/aleksandr-sigalov-61/sets/pianoear-enhanced)

***

## Installation

Easy install via pip:

```sh
!pip install -U pianoear
```

Alternativelly, install from source:

```sh
!git clone https://github.com/asigalov61/pianoear

%cd pianoear
!pip install -r requirements.txt
%cd ~
```

***

## Quick Start

```python
# Import modules
from pianoear import PianoEAR, synthesize, select_midi, master_audio
```

```python
# One-line synthesis
result = synthesize()  # sample 0, enhanced, raw WAV and concert master
print(result.raw_path, result.mastered_path, result.take.audio.shape)
print(result.take.sample_rate, result.take.stats, result.master_stats)

# Full-featured synthesis
piano = PianoEAR("enhanced_no_pedals", device="auto", compile_mode="eager")
result = piano.synthesize(select_midi("Two Minutes To Midnight"), output_dir="renders")
preview = piano.render("solo.mid", seconds=10, progress=True, return_latents=True)
wave_bytes = preview.wav_bytes()
path = preview.save("preview.wav")
wet, stats = master_audio(preview.audio, preview.sample_rate, return_stats=True)

# Long performances: reuse a renderer and keep both waveforms off the heap.
result = piano.synthesize("medley.mid", return_audio=False, disk=True)

# Local-only inference: supply both checkpoints explicitly.
piano = PianoEAR(checkpoint="best.pt", weights="ear_vae2.pt", device="cpu")
take = piano.render_score([480, [["note", 0, 480, 0, 60, 92]]], seed=42)
```

***

## Training and Inference Notebooks

* [PianoEAR Training Notebook](https://huggingface.co/projectlosangeles/pianoear/blob/main/notebooks/PianoEAR_Training_Notebook.ipynb)
* [PianoEAR Inference Notebook](https://huggingface.co/projectlosangeles/pianoear/blob/main/notebooks/PianoEAR_Inference_Notebook.ipynb)

***

## Training datasets

* [MAESTRO](https://huggingface.co/datasets/projectlosangeles/maestro-v3.0.0)
* [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1)
* [SMD](https://zenodo.org/records/24585449)

***

## Attribution

Huge thanks go out to [EAR LAB](https://github.com/Eps-Acoustic-Revolution-Lab) for their amazing SOTA εar VAE2 music vocoder!

* [εar VAE2 on Hugging Face](https://huggingface.co/earlab/EAR_VAE2)
* [εar VAE2 on GitHub](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2)

PianoEAR was passionatelly vibe-coded with utmost intergrity using OpenAI Astra 6.3 AI model

* [OpenAI](https://chatgpt.com/)

***

### Project Los Angeles
### Tegridy Code 2026
