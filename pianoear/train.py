"""Single-GPU training. All model checkpoints are independent of the dataset at inference."""

import argparse
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch
from tqdm import tqdm

if __package__:
    from .batches import Windows, choose_store, manifest
    from .codec import DEFAULT_DEVICE, FPS, SHA
    from .compile_utils import add_compile_args, compile_kernel, mode_from_args
    from .flow import Config, PianoFlow, generated_history, objective
    from .prepare import atomic, save_json
    
else:
    from batches import Windows, choose_store, manifest
    from codec import DEFAULT_DEVICE, FPS, SHA
    from compile_utils import add_compile_args, compile_kernel, mode_from_args
    from flow import Config, PianoFlow, generated_history, objective
    from prepare import atomic, save_json


def lr_at(step, steps, warmup, peak):
    """Return the learning rate for a one-based update, with warmup and cosine decay."""
    if step <= warmup:
        return peak * step / max(1, warmup)
    u = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * u)))


def sync(device):
    """Wait for pending CUDA operations before taking a timing measurement."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rng(device, seed):
    """Return a locally seeded generator for sampling or flow noise on device."""
    return torch.Generator(device=device).manual_seed(seed)


def autocast(device, bf16):
    """Return a BF16 autocast context, disabled for full-precision runs."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16)


def calibrate(a, network, optim, dataset, cfg, bf16):
    """Try real updates at lr=0. Keep effective batch invariant and leave optimizer state empty."""
    device = dataset.device
    gpu = device.type == "cuda"
    total = a.batch * a.accum

    def measure(b):
        if gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        dr = rng(dataset.where, 701)
        nr = rng(device, 702)
        for group in optim.param_groups:
            group["lr"] = 0.0
        # One warm-up update, then three timed ones.
        for i in range(4):
            if i == 1:
                sync(device)
                start = time.perf_counter()
            optim.zero_grad(set_to_none=True)
            for _ in range(total // b):
                batch = dataset.draw(b, cfg.chunk, dr)
                with autocast(device, bf16):
                    loss = objective(network, batch, nr) * (b / total)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        sync(device)
        speed = 3 * total * cfg.chunk / (time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated(device) if gpu else 0
        return speed, peak

    scores = []
    if gpu:
        budget = 0.88 * (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device))
    else:
        budget = float("inf")
    for b in sorted({a.batch // d for d in (1, 2, 4, 8) if a.batch % d == 0}):
        try:
            speed, peak = measure(b)
        except torch.cuda.OutOfMemoryError:
            print(f"Batch {b} exceeded CUDA memory. Keeping smaller candidates.", flush=True)
            break
        finally:
            optim.zero_grad(set_to_none=True)
            optim.state.clear()
        print(
            f"Batch probe {b} x {total // b} | {speed:,.0f} frames/s | peak {peak / 1e9:.2f} GB",
            flush=True,
        )
        if peak > budget:
            break
        scores.append((speed, b))
    if gpu:
        torch.cuda.empty_cache()
    if not scores:
        raise RuntimeError("Insufficient headroom. Try --store mmap or a smaller --batch.")
    _, a.batch = max(scores)
    a.accum = total // a.batch
    print(f"Selected {a.batch} x {a.accum} for {total} examples/update", flush=True)


def plot(path, metrics):
    """Write loss, optimization, throughput, ablation and memory curves to a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for ax, cols, title in zip(
        axes.flat,
        [
            ["train", "validation"],
            ["lr"],
            ["grad"],
            ["frames_s"],
            ["midi_delta", "history_delta"],
            ["peak_gb"],
        ],
        [
            "Flow MSE (train weighted, validation EMA)",
            "Learning rate",
            "Gradient norm before clipping",
            "Target frames per second",
            "Validation loss increase when removed",
            "Peak allocated GPU memory (GB)",
        ],
    ):
        for name in cols:
            vals = [(m["step"], m[name]) for m in metrics if name in m]
            if vals:
                x, y = zip(*vals)
                ax.plot(x, y, label=name, lw=1.25, marker="." if len(vals) < 50 else None)
        ax.set_title(title)
        ax.grid(alpha=0.18)
        ax.set_xlabel("Optimizer step")
        if len(cols) > 1 and ax.lines:
            ax.legend()
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def validate(ema, data, a, c, bf16):
    """Measure EMA flow loss and MIDI/history ablations on fixed windows and noise."""
    # Recreate both generators so all validations use the same windows, t and noise.
    r1 = rng(data.where, a.seed + 101)
    r2 = rng(data.device, a.seed + 102)
    losses = []
    changes = []
    with autocast(data.device, bf16):
        for i in range(a.val_batches):
            batch = data.draw(a.batch, c, r1)
            # Keep the noise and interpolation times identical for each comparison.
            if i < 4:
                state = r2.get_state()
            baseline = objective(ema, batch, r2, False)
            losses.append(baseline)
            if i < 4:
                r2.set_state(state)
                silent = objective(ema, batch, r2, False, remove_midi=True)
                r2.set_state(state)
                nopast = objective(ema, batch, r2, False, remove_history=True)
                changes.append(torch.stack((silent - baseline, nopast - baseline)))
    midi, history = torch.stack(changes).mean(0).tolist()
    return dict(validation=torch.stack(losses).mean().item(), midi_delta=midi, history_delta=history)


def train(a):
    """Train or resume PianoFlow using a prepared cache and CLI-style options.

    A new run inherits the cache's pedal mode. Pass pedals=False to resolve
    pedal-aware rolls in memory. Resumes keep the checkpoint's representation
    and require the same manifest. Legacy checkpoints use explicit pedal CCs.
    A custom zero validation share saves last.pt without selecting a best.pt.
    compile_mode selects an Inductor preset for the trainable forward and
    its backward pass. Optimizer and EMA state always use the original modules.
    """
    device = torch.device(a.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    bf16 = gpu and torch.cuda.is_bf16_supported() and not a.fp32
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    cfg = Config(64, 2, 2, a.chunk or 32) if a.preset == "tiny" else Config(chunk=a.chunk or 200)
    if a.batch is None:
        a.batch = 4 if a.preset == "tiny" else 64
    if a.warmup is None:
        a.warmup = min(1500, max(1, a.steps // 15))
    if a.rollout_start is None:
        a.rollout_start = max(a.warmup, min(5000, a.steps // 10))
    if (
        min(a.steps, a.batch, a.accum, a.val_batches, a.save_every, a.log_every, a.val_every) < 1
        or not 0 <= a.warmup <= a.steps
    ):
        raise ValueError("Invalid counts or warmup")
    if a.lr <= 0 or not 0 <= a.ema < 1 or a.rollout_every < 0 or a.rollout_start < 0 or a.chunk == 0:
        raise ValueError("Invalid learning rate, EMA, chunk or rollout parameters")
    doc = manifest(a.cache)
    mode = choose_store(a.store, device, doc)
    c = cfg.chunk
    if a.benchmark and a.resume:
        raise ValueError("Run benchmarks independently of checkpoint resumes")
    run = a.run
    latest = run / "last.pt"
    if not a.benchmark:
        run.mkdir(parents=True, exist_ok=True)
        if not a.resume and any(
            (run / f).exists() for f in ("last.pt", "metrics.jsonl", "best.pt", "run.json")
        ):
            raise FileExistsError(f"{run} already contains a run. Use --resume or a new --run.")
    pedals = getattr(a, "pedals", None)
    if a.resume:
        last = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
        if last["config"] != asdict(cfg) or last["cache_id"] != doc["id"]:
            raise ValueError("Model configuration or cache differs from the saved run")
        saved_pedals = last.get("pedals", True)
        if pedals is not None and pedals != saved_pedals:
            raise ValueError("Cannot change pedal mode on resume. Start a new --run.")
        pedals = saved_pedals
    if pedals is None:
        pedals = doc.get("pedals", True)
    # Only an explicit zero share disables validation. An unexpectedly empty
    # validation set (e.g. after filtering) still raises the original error.
    use_validation = not a.benchmark and ("split_ratios" not in doc or doc["split_ratios"][1] > 0)
    if not pedals:
        print("Pedals disabled | holds resolved into note durations", flush=True)
    if not a.benchmark and not use_validation:
        print("Zero validation share | saving last.pt only", flush=True)
    print(
        f"{platform.machine()} | {torch.cuda.get_device_name(device) if gpu else 'CPU'} | PyTorch {torch.__version__} | BF16 {bf16} | store {mode}",
        flush=True,
    )
    train_set = Windows(a.cache, doc, "train", device, mode, pedals=pedals)
    val_set = (
        Windows(a.cache, doc, "validation", device, mode, pedals=pedals) if use_validation else None
    )
    model = PianoFlow(cfg, flash=not a.no_flash).to(device)
    ema = PianoFlow(cfg, flash=not a.no_flash).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    count = sum(p.numel() for p in model.parameters())
    print(
        f"{count:,} model parameters | {c / FPS:.2f} s generated + {c / FPS:.2f} s history | batch {a.batch} x {a.accum} | {a.batch * a.accum * c:,} target frames/update",
        flush=True,
    )
    groups = [
        dict(
            params=[p for p in model.parameters() if (p.ndim >= 2) == decay],
            weight_decay=0.02 if decay else 0.0,
        )
        for decay in (True, False)
    ]
    optim = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=gpu)
    draw_rng = rng(train_set.where, a.seed + 1)
    noise_rng = rng(device, a.seed + 2)
    metrics = []
    best = float("inf") if use_validation else None
    start = 0
    compile_mode = mode_from_args(a)
    if compile_mode != "eager":
        print(f"Compiling PianoFlow training | {compile_mode} | first update may take time", flush=True)
    network = compile_kernel(model, compile_mode)
    if a.auto_batch and not a.resume:
        calibrate(a, network, optim, train_set, cfg, bf16)
    hp = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if compile_mode == "eager":
        hp.pop("compile_mode", None)
    else:
        hp.update(compile=True, compile_mode=compile_mode)
    if pedals and hp.get("pedals") is None:
        hp.pop("pedals", None)  # Preserve the default run.json and checkpoint arguments.
    else:
        hp["pedals"] = pedals
    if a.resume:
        if last["where"] != str(train_set.where) or last["device_type"] != device.type:
            raise ValueError("Resume using the original store mode and device type")
        if a.auto_batch:
            a.batch = hp["batch"] = last["args"]["batch"]
            a.accum = hp["accum"] = last["args"]["accum"]
            print(f"Restored {a.batch} x {a.accum} examples/update")
        for key in ("seed", "batch", "accum", "lr", "ema", "rollout_every"):
            if last["args"][key] != hp[key]:
                raise ValueError(f"Resume with the original --{key.replace('_', '-')} setting")
        model.load_state_dict(last["model"])
        ema.load_state_dict(last["ema"])
        optim.load_state_dict(last["optimizer"])
        draw_rng.set_state(last["draw_rng"])
        noise_rng.set_state(last["noise_rng"])
        torch.set_rng_state(last["cpu_rng"])
        if gpu:
            torch.cuda.set_rng_state(last["cuda_rng"], device)
        start, best, metrics = last["step"], last["best"], last["metrics"]
        del last
        if start >= a.steps:
            print("Already complete.")
            return
        if use_validation and not (run / "best.pt").exists():
            raise FileNotFoundError("Resume in the original run directory containing best.pt")
        print(
            f"Resuming after step {start}"
            + (f" | best EMA validation {best:.6f}" if use_validation else "")
        )
        # Discard metrics beyond the last fully committed training checkpoint.
        atomic(
            run / "metrics.jsonl",
            lambda f: f.write("".join(json.dumps(v) + "\n" for v in metrics).encode()),
        )
    if not a.benchmark:
        save_json(run / "run.json", dict(args=hp, config=asdict(cfg), cache_id=doc["id"], params=count))
    if a.debug:
        torch.autograd.set_detect_anomaly(True)
    ema_params = list(ema.parameters())
    params = [p.detach() for p in model.parameters()]
    accum = torch.zeros(2, device=device)
    logged = start
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    t0 = time.perf_counter()
    bar = tqdm(
        range(start + 1, a.steps + 1), initial=start, total=a.steps, desc="Training", mininterval=2
    )
    for step in bar:
        lr = lr_at(step, a.steps, a.warmup, a.lr)
        for pg in optim.param_groups:
            pg["lr"] = lr
        optim.zero_grad(set_to_none=True)
        for micro in range(a.accum):
            batch = train_set.draw(a.batch, c, draw_rng)
            with autocast(device, bf16):
                if (
                    micro == 0
                    and a.rollout_every
                    and step >= a.rollout_start
                    and step % a.rollout_every == 0
                ):
                    generated_history(ema, batch, noise_rng)
                loss = objective(network, batch, noise_rng) / a.accum
            loss.backward()
            accum[0] += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        accum[1] += norm.detach()
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, params, 1 - min(a.ema, (1 + step) / (10 + step)))
        final = step == a.steps
        evaluate = use_validation and (final or step % a.val_every == 0 or step == 1)
        save = not a.benchmark and (final or step % a.save_every == 0 or step == 1)
        if step == 1 or step % a.log_every == 0 or evaluate or save or final:
            avg, grad = (accum / (step - logged)).tolist()
            sync(device)
            seconds = max(time.perf_counter() - t0, 1e-8)
            fps = (step - logged) * c * a.batch * a.accum / seconds
            row = dict(
                step=step,
                train=avg,
                grad=grad,
                lr=lr,
                frames_s=fps,
                audio_s_per_s=fps / FPS,
                peak_gb=torch.cuda.max_memory_allocated(device) / 1e9 if gpu else 0.0,
            )
            if evaluate:
                row.update(validate(ema, val_set, a, c, bf16))
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError(f"Nonfinite metrics at step {step}")
            bar.write(
                f"step {step:6d} | loss {avg:.5f} | grad {grad:.3f} | lr {lr:.2e} | {fps:,.0f} frames/s | peak {row['peak_gb']:.2f} GB"
                + (
                    f" | val {row['validation']:.5f} | MIDI Δ {row['midi_delta']:+.4f} | history Δ {row['history_delta']:+.4f}"
                    if evaluate
                    else ""
                )
            )
            metrics.append(row)
            if not a.benchmark:
                with (run / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
            if evaluate or save:
                common = dict(
                    config=asdict(cfg),
                    codec=SHA,
                    cache_id=doc["id"],
                    mean=doc["mean"],
                    std=doc["std"],
                    step=step,
                    ema=ema.state_dict(),
                )
                if not pedals:
                    common["pedals"] = False
                if evaluate and row["validation"] < best:
                    save = True
                    best = row["validation"]
                    atomic(run / "best.pt", lambda f: torch.save(dict(**common, best=best), f))
                if evaluate or not use_validation:
                    plot(run / "training.png", metrics)
                if save:
                    snapshot = dict(
                        **common,
                        model=model.state_dict(),
                        optimizer=optim.state_dict(),
                        args=hp,
                        draw_rng=draw_rng.get_state(),
                        noise_rng=noise_rng.get_state(),
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if gpu else None,
                        where=str(train_set.where),
                        device_type=device.type,
                        metrics=metrics,
                        best=best,
                    )
                    atomic(latest, lambda f: torch.save(snapshot, f))
            accum.zero_()
            logged = step
            sync(device)
            t0 = time.perf_counter()
    if a.benchmark:
        print(
            "Benchmark only. No files saved. Compare steady-state frames/s and peak GB across batch sizes."
        )
    elif use_validation:
        print(f"Best EMA validation {best:.6f} | {run / 'best.pt'}")
    else:
        print(f"Training complete without validation | {latest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--run", type=Path, default=Path("runs/piano"))
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--preset", choices=["gh200", "tiny"], default="gh200")
    ap.add_argument("--store", choices=["auto", "gpu", "mmap"], default="auto")
    ap.add_argument(
        "--pedals",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Inherit the cache or resumed run by default. --no-pedals also works on old caches.",
    )
    for flag, default in dict(
        batch=None,
        chunk=None,
        steps=50000,
        warmup=None,
        accum=1,
        log_every=50,
        val_every=500,
        val_batches=16,
        save_every=500,
        rollout_every=16,
        rollout_start=None,
        seed=42,
        threads=8,
    ).items():
        ap.add_argument("--" + flag.replace("_", "-"), type=int, default=default)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    add_compile_args(ap)
    for flag in ("auto-batch", "no-flash", "fp32", "resume", "debug", "benchmark"):
        ap.add_argument("--" + flag, action="store_true")
    train(ap.parse_args())
