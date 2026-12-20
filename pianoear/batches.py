"""GPU-resident or disk-backed sampling. No cross-piece windows."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

if __package__:
    from .codec import LATENT, SHA
    from .performance import FEATURES, resolve_pedals
    from .prepare import SCHEMA, song_arrays
    
else:
    from codec import LATENT, SHA
    from performance import FEATURES, resolve_pedals
    from prepare import SCHEMA, song_arrays    


def manifest(cache):
    """Read a prepared dataset, checking its schema and frozen codec identity."""
    doc = json.loads((Path(cache) / "manifest.json").read_text())
    if doc["schema"] != SCHEMA or doc["codec"] != SHA:
        raise ValueError("Incompatible cache. Rebuild with prepare.py.")
    return doc


def choose_store(requested, device, doc):
    """Select GPU storage when requested or when the automatic memory budget permits."""
    if requested != "auto":
        return requested
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        needed = sum(p["frames"] for p in doc["records"] if p["split"] != "test") * (
            FEATURES + 2 * LATENT
        )
        if needed < free * 0.35:
            return "gpu"
    return "mmap"


class Windows:
    """Sample independent two-chunk windows from one split of a prepared cache.

    pedals=None inherits the cache setting. False can resolve a legacy roll
    without modifying the cache. GPU storage converts once per piece, whereas
    mmap converts just the current window plus one frame of left context.
    """

    def __init__(self, cache, doc, split, device, mode="mmap", *, pedals=None):
        """Index one manifest split and optionally preload its arrays onto the GPU."""
        self.cache = Path(cache)
        cached_pedals = doc.get("pedals", True)
        self.pedals = cached_pedals if pedals is None else pedals
        if self.pedals and not cached_pedals:
            raise ValueError("This cache has no pedal CCs. Use a pedal-enabled cache for --pedals.")
        self.resolve = cached_pedals and not self.pedals
        self.arrays = lru_cache(maxsize=96)(self._arrays)
        self.pieces = [p for p in doc["records"] if p["split"] == split]
        if not self.pieces:
            raise ValueError(f"No {split} recordings. Check metadata and subset selection.")
        self.device = torch.device(device)
        self.gpu = mode == "gpu"
        if self.gpu and self.device.type != "cuda":
            raise ValueError("--store gpu requires CUDA")
        self.where = self.device if self.gpu else torch.device("cpu")
        self.mu = torch.tensor(doc["mean"], device=device)
        self.std = torch.tensor(doc["std"], device=device)
        self.total = sum(p["frames"] for p in self.pieces)
        sizes = [p["frames"] for p in self.pieces]
        self.sizes = torch.tensor(sizes, device=self.where)
        self.ends = self.sizes.cumsum(0)
        if self.gpu:
            self.m = torch.empty((self.total, FEATURES), device=device, dtype=torch.uint8)
            self.z = torch.empty((self.total, LATENT), device=device, dtype=torch.float16)
            offset = 0
            for i, k in enumerate(tqdm(sizes, desc=f"Loading {split} to GPU")):
                m, z = self.arrays(i)
                roll = resolve_pedals(m) if self.resolve else m.copy()
                self.m[offset : offset + k].copy_(torch.from_numpy(roll))
                del roll
                self.z[offset : offset + k].copy_(torch.from_numpy(z.copy()))
                offset += k
            self.arrays.cache_clear()

    def _arrays(self, i):
        """Open a piece's memory maps by its index within this split."""
        return song_arrays(self.cache, self.pieces[i]["key"])

    def get(self, ids, starts, c):
        """Return MIDI, normalized latents and a validity mask for [start-c, start+c).

        Each start is the first frame to predict in its song. Out-of-bounds
        frames are zero-padded and never borrowed from neighboring pieces.
        """
        lengths = self.sizes[ids]
        rel = starts[:, None] + torch.arange(-c, c, device=self.where)
        valid = (rel >= 0) & (rel < lengths[:, None])
        b = len(ids)
        if self.gpu:
            offsets = self.ends[ids] - lengths
            # Redirect padding to a valid index before gather. Mask it below.
            idx = (offsets[:, None] + rel.masked_fill(~valid, 0)).flatten()
            m = self.m.index_select(0, idx).view(b, 2 * c, FEATURES)
            raw = self.z.index_select(0, idx).view(b, 2 * c, LATENT)
        else:
            m = np.zeros((b, 2 * c, FEATURES), np.uint8)
            raw = np.zeros((b, 2 * c, LATENT), np.float16)
            for j, (i, start, n) in enumerate(zip(ids.tolist(), starts.tolist(), lengths.tolist())):
                src, tgt = self.arrays(i)
                lo, hi = max(start - c, 0), min(start + c, n)
                dst = lo - (start - c)
                if self.resolve:
                    left = max(0, lo - 1)
                    m[j, dst : dst + hi - lo] = resolve_pedals(src[left:hi])[lo - left :]
                else:
                    m[j, dst : dst + hi - lo] = src[lo:hi]
                raw[j, dst : dst + hi - lo] = tgt[lo:hi]
            m = torch.from_numpy(m).to(self.device)
            raw = torch.from_numpy(raw).to(self.device)
            valid = valid.to(self.device)
        m = m * valid[:, :, None]
        z = ((raw.float() - self.mu) / self.std) * valid[:, :, None]
        return m, z, valid

    def draw(self, b, c, rng):
        """Draw b duration-weighted windows with c history and c target frames each."""
        # Weight by duration and explicitly train cold starts and short tails.
        pos = torch.randint(self.total, (b,), device=self.where, generator=rng)
        ids = torch.bucketize(pos, self.ends, right=True)
        length = self.sizes[ids]
        u = torch.rand((2, b), device=self.where, generator=rng)
        starts = (u[0] * (length - c + 1).clamp_min(1)).long()
        starts = torch.where(u[1] < 0.04, 0, starts)
        starts = torch.where(u[1] > 0.95, (length - 1 - (u[0] * c).long()).clamp_min(0), starts)
        return self.get(ids, starts, c)
