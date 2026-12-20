"""Exercise real Inductor compilation and compare PianoFlow to eager on synthetic data."""

import argparse
import time

import torch

if __package__:
    from .codec import DEFAULT_DEVICE, LATENT
    from .compile_utils import compile_kernel, compile_modes
    from .flow import Config, PianoFlow, generate, objective
    from .performance import FEATURES
    
else:
    from codec import DEFAULT_DEVICE, LATENT
    from compile_utils import compile_kernel, compile_modes
    from flow import Config, PianoFlow, generate, objective
    from performance import FEATURES    


def check(mode, device, flash=True, bf16=False):
    """Check full-graph training gradients and closed-loop generation for one preset.

    The nonzero readout makes changes in attention visible on the first step.
    No codec weights, dataset, optimizer state or trained checkpoint are needed.
    """
    torch.compiler.reset()
    torch.manual_seed(197)
    cfg = Config(64, 2, 2, 8)
    model = PianoFlow(cfg, flash=flash).to(device)
    torch.nn.init.normal_(model.out.weight, std=0.02)
    batch = (
        torch.randint(128, (2, 16, FEATURES), device=device, dtype=torch.uint8),
        torch.randn(2, 16, LATENT, device=device),
        torch.ones(2, 16, device=device, dtype=torch.bool),
    )
    batch[2][0, :2] = False
    batch[2][1, -2:] = False

    def train_step(network):
        model.zero_grad(set_to_none=True)
        gen = torch.Generator(device=device).manual_seed(4)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = objective(network, batch, gen)
        loss.backward()
        grads = torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None])
        assert torch.isfinite(loss) and torch.isfinite(grads).all() and grads.norm() > 0
        return loss.detach().clone(), grads

    start = time.perf_counter()
    loss, grad = train_step(model)
    network = compile_kernel(model, mode)
    for _ in range(2):
        actual_loss, actual_grad = train_step(network)
        torch.testing.assert_close(actual_loss, loss, atol=0.01 if bf16 else 1e-5, rtol=0.001)
        grad_error = ((grad - actual_grad).norm() / grad.norm()).item()
        if grad_error > (0.05 if bf16 else 0.001):
            raise AssertionError(f"Gradient relative error {grad_error:g}")
    print(
        f"  training loss {actual_loss.item():.7f} | relative gradient error {grad_error:.3g}",
        flush=True,
    )
    model.eval().requires_grad_(False)
    midi = torch.randint(128, (19, FEATURES), device=device, dtype=torch.uint8)
    velocity = compile_kernel(model.velocity, mode)
    max_error = 0.0
    for guidance, solver in ((1.25, "midpoint"), (1.0, "euler")):

        def synth(predict):
            gen = torch.Generator(device=device).manual_seed(90)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                return generate(
                    model, midi, gen, steps=2, guidance=guidance, solver=solver, velocity_fn=predict
                )

        reference = synth(None)
        for _ in range(2):
            actual = synth(velocity)
            torch.testing.assert_close(
                actual, reference, atol=0.05 if bf16 else 0.0005, rtol=0.02 if bf16 else 0.0005
            )
            max_error = max(max_error, (actual - reference).abs().max().item())
    print(
        f"  {mode} passed | max latent error {max_error:.3g} | "
        f"{time.perf_counter() - start:.1f}s including compilation",
        flush=True,
    )


def main(argv=None):
    """Test one mode or all locally available modes on CPU or a CUDA device."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--mode", choices=("all", *compile_modes()), default="default")
    ap.add_argument("--no-flash", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="Test BF16 autocast on supported hardware")
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev.index or 0)
        if args.bf16 and not torch.cuda.is_bf16_supported():
            ap.error("This CUDA device does not support BF16")
    torch.set_num_threads(2)
    print(f"PyTorch {torch.__version__} | {dev} | flash={not args.no_flash} | BF16={args.bf16}")
    for mode in compile_modes() if args.mode == "all" else (args.mode,):
        print(f"Testing {mode}", flush=True)
        check(mode, dev, not args.no_flash, args.bf16)


if __name__ == "__main__":
    main()
