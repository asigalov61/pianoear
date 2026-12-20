"""Chunk-conditional rectified flow in normalized EAR_VAE2 latent space."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from z_transformers import Encoder

if __package__:
    from .codec import LATENT
    from .performance import FEATURES, KEYS, SUB, WIDTH
    
else:
    from codec import LATENT
    from performance import FEATURES, KEYS, SUB, WIDTH    


@dataclass(frozen=True)
class Config:
    """Model width, layer count, attention heads and target chunk length in 25 Hz frames."""

    dim: int = 768
    depth: int = 12
    heads: int = 12
    chunk: int = 200

    def __post_init__(self):
        """Validate positive dimensions, chunk size and per-head width."""
        if (
            min(self.dim, self.depth, self.heads, self.chunk) < 1
            or self.dim % self.heads
            or self.dim // self.heads < 32
        ):
            raise ValueError(
                "Use a positive depth and chunk, with at least 32 channels per head and divisible width"
            )


class PianoFlow(nn.Module):
    """Bidirectional inside a chunk. Autoregressive between chunks.

    The first C positions always hold previous audio, and the final C hold
    a noisy interpolation at time t. Only the final C velocities are predicted.
    """

    def __init__(self, cfg, flash=True):
        """Build the score projection and velocity network described by cfg."""
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.midi = nn.Linear(FEATURES, d, bias=False)
        self.local = nn.Conv1d(d, d, 3, padding=1, bias=False)
        self.audio = nn.Linear(LATENT, d, bias=False)
        # The upper four roles designate classifier-free score dropout. A real
        # rest must be distinguishable from an absent MIDI condition.
        self.kind = nn.Embedding(8, d)  # padding, known past, current, MIDI-only past + null versions
        nn.init.normal_(self.kind.weight, std=0.1)
        self.register_buffer("freq", 2 * math.pi * torch.logspace(-0.5, 2, 64))
        self.time = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.net = Encoder(
            dim=d,
            depth=cfg.depth,
            heads=cfg.heads,
            rotary_pos_emb=True,
            attn_dim_head=d // cfg.heads,
            attn_flash=flash,
            use_adaptive_rmsnorm=True,
            dim_condition=256,
            ff_glu=True,
            ff_swish=True,
            ff_mult=8 / 3,
            verbose=False,
        )
        self.out = nn.Linear(d, LATENT)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def score_features(self, midi):
        """Project packed [batch, 2 * chunk, FEATURES] piano rolls and mix adjacent frames."""
        # Each column of the four ordered subframes has its own learned weight.
        h = self.midi(midi.float() * (4.0 / 127.0))
        return h + self.local(h.transpose(1, 2)).transpose(1, 2)

    def velocity(self, score, history, x, t, roles):
        """Predict float32 target velocities from projected MIDI, past latents and noisy x.

        history and x each span one chunk. t is a flow time per example, and
        roles labels the combined history and target positions.
        """
        u = t[:, None] * self.freq[None]
        cond = self.time(torch.cat((u.cos(), u.sin()), dim=-1))
        h = self.audio(torch.cat((history, x), dim=1))
        h = h + score + self.kind(roles).to(h.dtype)
        # Padding has a learned role and no access to other pieces. Keeping
        # fixed shapes and no attention mask permits the fused SDPA path.
        h = self.net(h, condition=cond)
        return self.out(h[:, self.cfg.chunk :]).float()

    def forward(self, midi, history, x, t, roles):
        """Predict one velocity vector per target frame from packed MIDI and audio inputs."""
        return self.velocity(self.score_features(midi), history, x, t, roles)


def roles_for(valid, chunk, no_audio=None):
    """Label padding, known past, target and MIDI-only past for a batch of windows."""
    left = valid[:, :chunk].long()
    if no_audio is not None:
        left = left * (1 + 2 * no_audio[:, None].long())
    return torch.cat((left, 2 * valid[:, chunk:].long()), dim=1)


def objective(model, batch, generator, training=True, remove_history=False, remove_midi=False):
    """Return the scalar flow-matching loss on valid target frames.

    batch holds packed MIDI, normalized latents and a validity mask for two
    chunks. Training perturbs history, drops conditions and weights onsets and
    joins. For validation, reuse generator state to compare input ablations.
    """
    midi, z, valid = batch
    b, n, _ = z.shape
    c = n // 2
    dev = z.device

    def uniform(*shape):
        return torch.rand(*shape, device=dev, generator=generator)

    def normal(*shape):
        return torch.randn(*shape, device=dev, generator=generator)

    past, goal = z.split(c, dim=1)
    mask = valid[:, c:]
    t = uniform(b)
    drop = None
    if training:
        # A uniform component covers both ODE endpoints.
        t = torch.where(uniform(b) < 0.75, normal(b).sigmoid(), t)
        drop = uniform(b) < 0.1
        past = (past + normal(*past.shape) * (0.12 * uniform(b, 1, 1))) * (
            valid[:, :c] & ~drop[:, None]
        )[:, :, None]
        keep_score = uniform(b, 1, 1) >= 0.1
        score = midi * keep_score
    else:
        score = midi
    if remove_history:
        past = torch.zeros_like(past)
        drop = torch.ones(b, device=dev, dtype=torch.bool)
    roles = roles_for(valid, c, drop)
    if training:
        roles = roles + 4 * (~keep_score.squeeze(-1)).long()
    elif remove_midi:
        score = torch.zeros_like(midi)
        roles = roles + 4
    noise = normal(*goal.shape)
    noisy = torch.lerp(noise, goal, t[:, None, None]) * mask[:, :, None]
    pred = model(score, past, noisy, t, roles)
    err = (pred - (goal - noise)).square().mean(-1)
    weight = mask.float()
    if training:
        onset = midi[:, c:].reshape(b, c, SUB, WIDTH)[:, :, :, KEYS : KEYS * 2].amax((2, 3)) > 0
        # A small emphasis on attacks and the first 320 ms after each join.
        boundary = (torch.arange(c, device=dev) < 8)[None]
        weight = weight * (1.0 + 0.25 * onset + 0.25 * boundary)
    return (err * weight).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def sample_chunk(
    model,
    midi,
    history,
    valid,
    generator,
    steps=20,
    guidance=1.25,
    solver="midpoint",
    *,
    velocity_fn=None,
):
    """Integrate noise into one normalized latent chunk using Euler or midpoint steps.

    Keep the supplied history fixed. Guidance 1 uses only the conditioned
    branch. Other values scale the effect of MIDI relative to audio history.
    velocity_fn may be a compiled model.velocity. Score projection runs once
    per chunk. Only the repeated Transformer call is inside the compiled graph.
    """
    if steps < 1 or solver not in ("midpoint", "euler") or not 0 <= guidance <= 5:
        raise ValueError("Invalid solver, integration steps or guidance")
    c = history.shape[1]
    roles = roles_for(valid, c)
    score = model.score_features(midi)
    history = history * valid[:, :c, None]
    mask = valid[:, c:, None]
    x = (
        torch.randn(history.shape, device=history.device, generator=generator, dtype=torch.float32)
        * mask
    )
    if guidance != 1:
        # Drop only the MIDI in the unconditional branch, retaining identical history.
        score = torch.cat((score, torch.zeros_like(score)))
        roles = torch.cat((roles, roles + 4))
        history = torch.cat((history, history))

    predict = model.velocity if velocity_fn is None else velocity_fn

    def velocity(y, t):
        if guidance != 1:
            y = torch.cat((y, y))
        times = torch.full((y.shape[0],), t, device=y.device, dtype=torch.float32)
        v = predict(score, history, y, times, roles)
        if guidance != 1:
            cond, uncond = v.chunk(2)
            v = uncond + guidance * (cond - uncond)
        # Materialize outside the compiled call. Later CUDA graph replays can
        # reuse their output storage without overwriting a retained solver state.
        return v * mask

    dt = 1.0 / steps
    for i in range(steps):
        v = velocity(x, i * dt)
        if solver == "midpoint":
            v = velocity(x + v * (dt / 2), (i + 0.5) * dt)
        x = x + v * dt
    return x


@torch.no_grad()
def generated_history(ema, batch, generator, steps=6):
    """Replace up to 1/4 of a batch's clean histories by actual EMA rollouts."""
    midi, z, valid = batch
    c = z.shape[1] // 2
    n = max(1, z.shape[0] // 4)
    # Generate JUST the preceding chunk from its MIDI, starting without audio.
    m = midi[:n, :c]
    v = valid[:n, :c]
    synthetic = sample_chunk(
        ema,
        torch.cat((torch.zeros_like(m), m), 1),
        torch.zeros_like(z[:n, :c]),
        torch.cat((torch.zeros_like(v), v), 1),
        generator,
        steps=steps,
        guidance=1,
        solver="euler",
    )
    use = v.all(1) & torch.isfinite(synthetic).all((1, 2))
    z[:n, :c] = torch.where(use[:, None, None], synthetic, z[:n, :c])


@torch.inference_mode()
def generate(
    model,
    midi,
    generator,
    steps=20,
    guidance=1.25,
    solver="midpoint",
    progress=False,
    *,
    velocity_fn=None,
):
    """Generate normalized [frames, 128] latents from one packed [frames, FEATURES] roll.

    Use the previous generated chunk as history, then trim right padding.
    The caller selects the pedal representation before invoking this sampler.
    Supply a precompiled velocity_fn to reuse one graph across solver steps
    and songs. Pass None for the original eager inference path.
    """
    c = model.cfg.chunk
    device = next(model.parameters()).device
    m = torch.as_tensor(midi, dtype=torch.uint8, device=device)
    if m.ndim != 2 or m.shape[1] != FEATURES or not len(m):
        raise ValueError("Expected a nonempty packed piano roll")
    n = len(m)
    right = (-n) % c
    m = nn.functional.pad(m, (0, 0, c, right))
    valid = torch.arange(len(m), device=device) - c
    valid = (valid >= 0) & (valid < n)
    history = torch.zeros(1, c, LATENT, device=device)
    chunks = []
    positions = range(0, n, c)
    if progress:
        from tqdm import tqdm

        positions = tqdm(positions, desc="Generating with previous audio", unit="chunk")
    for start in positions:
        # Reuse the final generated normalized latent block verbatim.
        history = sample_chunk(
            model,
            m[None, start : start + 2 * c],
            history,
            valid[None, start : start + 2 * c],
            generator,
            steps,
            guidance,
            solver,
            velocity_fn=velocity_fn,
        )
        chunks.append(history[0])
    z = torch.cat(chunks)[:n]
    if not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite generation. Check checkpoint, guidance and solver.")
    return z
