"""Optional Inductor acceleration shared by the training and rendering entry points."""

import torch


def compile_modes():
    """Return the Inductor presets supported by this PyTorch build, including newer modes."""
    try:
        from torch._inductor import list_mode_options
    except ImportError:
        return ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
    return tuple(list_mode_options())


def normalize_mode(mode):
    """Map legacy booleans and disabled spellings to an explicit execution mode."""
    if mode is False or mode is None or mode in ("eager", "disabled", "off"):
        return "eager"
    if mode is True:
        return "default"
    modes = compile_modes()
    if mode not in modes:
        raise ValueError(f"Unknown compile mode {mode!r}. Use eager or one of {', '.join(modes)}.")
    return mode


def add_compile_args(parser):
    """Share execution options and keep the original argument-free --compile switch."""
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--compile-mode",
        choices=("eager", "disabled", "off", *compile_modes()),
        help="Use a torch.compile preset. Default is eager (no compilation).",
    )
    options.add_argument("--compile", action="store_true", help="Alias for --compile-mode default")
    options.add_argument(
        "--no-compile",
        dest="compile_mode",
        action="store_const",
        const="eager",
        help="Explicitly disable compilation",
    )


def mode_from_args(args):
    """Resolve a CLI namespace, including older programmatic callers with only args.compile."""
    mode = getattr(args, "compile_mode", None)
    return normalize_mode(getattr(args, "compile", False) if mode is None else mode)


def compile_kernel(fn, mode="eager"):
    """Compile a fixed-shape tensor kernel once. Eager mode returns the original callable.

    Inductor traces on first use. Full-graph capture makes unsupported operations
    visible instead of silently splitting the expensive Transformer into subgraphs.
    Always save the original module's state_dict, never the optimized wrapper.
    """
    mode = normalize_mode(mode)
    if mode == "eager":
        return fn
    return torch.compile(fn, backend="inductor", mode=mode, dynamic=False, fullgraph=True)
