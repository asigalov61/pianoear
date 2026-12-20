"""Frozen EAR_VAE2. Public tensors use time first. Only the codec sees [B,C,T]."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parametrize

if __package__:
    from .ear_vae2 import EarVAE2
    
else:
    from ear_vae2 import EarVAE2

RATE, HOP, FPS, LATENT = 48000, 1920, 25, 128
REVISION = "b6556e5b28c5a9806c64fdb9d9c00787af5f8473"
SHA = "c87215f857c909156c11159ff8e3aa05a15522d6963a4d9eceb7493aa8c14840"
CONFIG = Path(__file__).resolve().parent / "ear_vae2.json"
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def weights_path(path=None):
    """Return the verified EAR_VAE2 checkpoint path, downloading only when no path is supplied."""
    if path is None:
        directory = Path(torch.hub.get_dir()) / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"ear_vae2-{SHA[:12]}.pt"
        if not path.exists():
            url = f"https://huggingface.co/earlab/EAR_VAE2/resolve/{REVISION}/weights/ear_vae2.pt"
            print(f"Downloading the official EAR_VAE2 checkpoint to {path}", flush=True)
            torch.hub.download_url_to_file(url, str(path), hash_prefix=SHA)
            return path
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA:
        raise ValueError(
            f"Unexpected EAR weights SHA256 for {path}. Use the official checkpoint at {REVISION}."
        )
    return Path(path)


class Codec:
    """Run the frozen EAR_VAE2 on a CPU or CUDA device using verified weights.

    Public arrays are time-major. One 128-dimensional latent corresponds
    to 1,920 stereo samples at 48 kHz. Pass weights to work offline.
    """

    def __init__(self, device=DEFAULT_DEVICE, weights=None):
        """Verify the checkpoint and prepare the frozen network for inference on device."""
        self.device = torch.device(device)
        state = torch.load(weights_path(weights), weights_only=True, map_location="cpu", mmap=True)
        cfg = json.loads(CONFIG.read_text())["model"]["gen"]["config"]
        model = EarVAE2(cfg)
        model.load_state_dict(state["gen"], strict=True)
        self.net = model.eval().requires_grad_(False).to(self.device)
        # Fold weight normalization once for the frozen convolution kernels.
        for module in list(model.modules()):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
        if model.samples_per_latent != HOP:
            raise RuntimeError("Unexpected codec hop size")
        self.cuda = self.device.type == "cuda"

    @torch.inference_mode()
    def encode(self, audio, batch=4, block=256, guard=32):
        """Encode [samples, 2] stereo into deterministic float32 means [frames, 128].

        block and guard count 40 ms frames. Pad only the final partial hop.
        Process equal-sized interior blocks together. At the two real edges
        keep the codec's own padding. Never concatenate different songs.
        """
        if audio.ndim != 2 or audio.shape[1] != 2 or not len(audio):
            raise ValueError("Expected non-empty stereo audio [samples, 2]")
        if min(block, batch) < 1 or guard < 0:
            raise ValueError("Invalid codec batch, block or context")
        n = (len(audio) + HOP - 1) // HOP
        if len(audio) < n * HOP:
            audio = np.pad(audio, ((0, n * HOP - len(audio)), (0, 0)))
        result = np.empty((n, LATENT), np.float32)
        groups = {}
        for i in range(0, n, block):
            lo, hi = max(0, i - guard), min(n, i + block + guard)
            groups.setdefault(hi - lo, []).append((i, lo, hi))
        for size, spans in groups.items():
            for j in range(0, len(spans), batch):
                group = spans[j : j + batch]
                data = np.stack([audio[lo * HOP : hi * HOP].T for _, lo, hi in group])
                x = torch.as_tensor(data, dtype=torch.float32, device=self.device).contiguous()
                z = self.net.encode_audio(x, chunked=False, deterministic=True)
                if z.shape != (len(group), LATENT, size):
                    raise RuntimeError(f"Unexpected EAR latent shape {z.shape}")
                z = z.transpose(1, 2).float().cpu().numpy()
                for (i, lo, _), piece in zip(group, z):
                    k = min(block, n - i)
                    result[i : i + k] = piece[i - lo : i - lo + k]
        if not np.isfinite(result).all() or np.abs(result).max() > 65504:
            raise ValueError("Invalid EAR means before FP16 caching")
        return result

    def decode_blocks(self, z, block=None, guard=48):
        """Yield float32 stereo blocks from denormalized [frames, 128] latents.

        block and guard count latent frames. Discard the two-sided context
        after decoding. Trim the last block to the original sample count if needed.
        """
        if len(z) < 1 or z.shape[1:] != (LATENT,):
            raise ValueError("Expected [frames,128] latents")
        block = block if block is not None else (256 if self.cuda else 32)
        if block < 1 or guard < 0:
            raise ValueError("Invalid decode block or context")
        for i in range(0, len(z), block):
            end = min(i + block, len(z))
            lo, hi = max(0, i - guard), min(len(z), end + guard)
            with torch.inference_mode():
                x = torch.as_tensor(z[lo:hi], device=self.device, dtype=torch.float32)
                y = self.net.decode_audio(x.T[None].contiguous(), chunked=False)
                if y.shape != (1, 2, (hi - lo) * HOP):
                    raise RuntimeError(f"Unexpected EAR audio shape {y.shape}")
                out = y[0, :, (i - lo) * HOP : (end - lo) * HOP].T.contiguous().cpu().numpy()
                if not np.isfinite(out).all():
                    raise FloatingPointError(
                        "Nonfinite audio. Check the training loss and sampler settings."
                    )
            yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify the official EAR weights and run a stereo round trip"
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--weights")
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    codec = Codec(args.device, args.weights)
    t = np.arange(RATE, dtype=np.float32) / RATE
    a = np.stack([0.1 * np.sin(2 * np.pi * f * t) for f in (220, 330)], axis=1)
    z = codec.encode(a)
    y = np.concatenate(list(codec.decode_blocks(z)))
    if y.shape != a.shape or np.std(y) < 1e-6:
        raise RuntimeError("Round trip failed")
    print(f"EAR_VAE2 OK | {a.shape} -> {z.shape} -> {y.shape} | RMS {np.mean(y * y) ** 0.5:.5f}")
