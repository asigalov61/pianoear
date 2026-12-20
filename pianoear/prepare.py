"""Scan MAESTRO, prefetch audio on CPU, run frozen EAR once and cache by piece."""

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from tqdm import tqdm

if __package__:
    from .codec import DEFAULT_DEVICE, HOP, LATENT, RATE, SHA, Codec
    from .performance import FEATURES, attacks, make_roll, read_midi
    
else:
    from codec import DEFAULT_DEVICE, HOP, LATENT, RATE, SHA, Codec
    from performance import FEATURES, attacks, make_roll, read_midi    

SCHEMA = 1
SPLITS = ("train", "validation", "test")


def metadata_rows(file):
    """Read MAESTRO CSV, JSON records or column-oriented JSON into row dictionaries."""
    with file.open(encoding="utf-8-sig", newline="") as fp:
        if file.suffix.lower() == ".csv":
            return list(csv.DictReader(fp))
        obj = json.load(fp)
    if isinstance(obj, list):
        return obj
    keys = obj["midi_filename"]
    return [
        {col: values[k] for col, values in obj.items()}
        for k in (keys if isinstance(keys, dict) else range(len(keys)))
    ]


def split_counts(size, ratios):
    """Return train, validation and test counts for fractions or percentages.

    Allocate whole pieces by largest remainder. Reserve at least one piece
    for every requested nonzero split, borrowing from the most overrepresented
    eligible split if necessary. Zero-weight splits stay empty.
    """
    if len(ratios) != 3 or any(not math.isfinite(r) or r < 0 for r in ratios) or ratios[0] <= 0:
        raise ValueError("Expected three nonnegative split ratios with a positive train share")
    total = sum(ratios)
    if not (math.isclose(total, 1) or math.isclose(total, 100)):
        raise ValueError("Split ratios must sum to 1 or 100 (train, validation, test)")
    if size < sum(r > 0 for r in ratios):
        raise ValueError("Too few pairs for the requested splits. Use zero for an unused split.")
    quotas = [size * r / total for r in ratios]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(3), key=lambda i: quotas[i] - counts[i], reverse=True)
    for i in order[: size - sum(counts)]:
        counts[i] += 1
    for i, r in enumerate(ratios):
        if r and not counts[i]:
            donors = (j for j in range(3) if counts[j] > 1)
            donor = max(donors, key=lambda j: counts[j] - quotas[j])
            counts[donor] -= 1
            counts[i] += 1
    return tuple(counts)


def discover(root, *, allow_missing=False, metadata=None, split_ratios=None):
    """Find pairs and return root-relative MIDI/audio paths and split names.

    By default, preserve metadata, directory labels or the original hash split,
    in that order. Supplying (train, validation, test) fractions or percentages
    explicitly reassigns all pairs by the SHA-256 of the relative MIDI path.
    Ratios apply before per-split limits and duration filtering. Set allow_missing
    only when deliberately working with a subset.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(f for f in root.rglob("*") if f.is_file())
    if metadata is None:
        metas = [
            f
            for f in files
            if f.stem.lower().startswith("maestro") and f.suffix.lower() in (".csv", ".json")
        ]
        if len({f.with_suffix("") for f in metas}) > 1:
            raise ValueError("Multiple MAESTRO metadata files. Select one with --metadata.")
        if metas:
            metadata = metas[0]  # CSV first
    by_rel = {f.relative_to(root).as_posix().lower(): f for f in files}
    rows, missing, pairs = [], [], []
    if metadata:
        meta = Path(metadata).resolve()
        if split_ratios is None:
            logging.info("Using official split assignments from %s", meta)
        else:
            logging.info("Reading pair metadata from %s", meta)
        for row in metadata_rows(meta):
            rel = [row[k].replace("\\", "/") for k in ("midi_filename", "audio_filename")]
            paths = []
            for name in rel:
                f = (meta.parent / name).resolve()
                if not f.is_file():
                    f = by_rel.get(name.lower(), f)
                if not f.is_relative_to(root):
                    raise ValueError(f"Metadata path outside dataset: {f}")
                paths.append(f)
            m, a = paths
            if not a.is_file() or not m.is_file():
                missing.append(rel[0])
                continue
            split = row["split"].strip().lower() if split_ratios is None else None
            rows.append((m, a, split))
    else:
        logging.warning(
            "No MAESTRO metadata. Matching sibling stems. Directory splits or a deterministic performance split will be used. Composition isolation is not guaranteed."
        )
        audio = {}
        for f in files:
            if f.suffix.lower() in (".wav", ".flac"):
                key = str(f.with_suffix("")).lower()
                if key in audio:
                    raise ValueError(f"Ambiguous audio pair: {f}")
                audio[key] = f
        for m in files:
            if m.suffix.lower() not in (".midi", ".mid"):
                continue
            a = audio.get(str(m.with_suffix("")).lower())
            if a is None:
                missing.append(str(m))
                continue
            dirs = [p.lower() for p in m.relative_to(root).parts[:-1]]
            split = next((s for s in dirs if s in (*SPLITS, "val", "valid")), None)
            rows.append((m, a, "validation" if split in ("val", "valid") else split))
    if split_ratios is not None:
        logging.warning(
            "Custom split ratios override metadata and directory assignments. "
            "Different performances of one composition may cross splits."
        )
    if split_ratios is not None or any(row[-1] is None for row in rows):
        if split_ratios is None and any(row[-1] is not None for row in rows):
            raise ValueError("Mixed split directories and unsplit files. Supply --metadata.")
        rows.sort(key=lambda r: hashlib.sha256(r[0].relative_to(root).as_posix().encode()).digest())
        if split_ratios is None:
            v = max(1, len(rows) // 10) if len(rows) > 1 else 0
            h = v if len(rows) > 2 else 0
        else:
            _, v, h = split_counts(len(rows), split_ratios)
        rows = [
            (m, a, "validation" if i < v else "test" if i < v + h else "train")
            for i, (m, a, _) in enumerate(rows)
        ]
    if missing:
        msg = f"{len(missing)} missing pairs, first: {missing[0]}"
        if not allow_missing:
            raise ValueError(msg + ". For a deliberate subset use --allow-missing.")
        logging.warning(msg)
    seen = set()
    for m, a, split in rows:
        if split not in SPLITS or m in seen or a in seen:
            raise ValueError(f"Invalid split or duplicate pair {split} {m} {a}")
        seen.update((m, a))
        pairs.append(
            dict(midi=m.relative_to(root).as_posix(), audio=a.relative_to(root).as_posix(), split=split)
        )
    if not pairs:
        raise ValueError("No valid MIDI/audio pairs found")
    return pairs


def atomic(path, writer):
    """Call writer with a binary stream and replace path only after a successful write."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        writer(f)
    os.replace(tmp, path)


def save_json(path, value):
    """Atomically save a JSON document, rejecting NaNs and infinities."""
    atomic(path, lambda f: f.write(json.dumps(value, indent=2, allow_nan=False).encode()))


def fingerprint(root, p, options):
    """Identify a pair by file metadata, codec revision, schema and processing options."""
    info = [SCHEMA, SHA, options]
    for field in ("midi", "audio"):
        f = root / p[field]
        st = f.stat()
        info.append([p[field], st.st_size, st.st_mtime_ns])
    return hashlib.sha256(json.dumps(info).encode()).hexdigest()[:24]


def _warn_alignment(p, delta, tolerance, keep):
    """Report a signed duration mismatch consistently on fresh reads and cache hits."""
    logging.warning(
        "%s %s and %s | audio minus MIDI = %+.6fs | tolerance = %.6fs",
        "Keeping" if keep else "Skipping",
        p["midi"],
        p["audio"],
        delta,
        tolerance,
    )


def load_pair(root, p, tolerance, *, pedals=True, ignore_alignment_threshold=False):
    """Read one pair and return (48 kHz stereo audio, packed roll, metadata).

    Return None when the absolute duration difference exceeds tolerance in
    seconds. With ignore_alignment_threshold=True, warn and retain the pair
    at the audio length. This does not shift or stretch either input. If all
    notes fall beyond the audio, the override retains the pair with a warning
    and marks the record. Invalid audio and MIDI files still fail.
    Set pedals=False to fold sustain and sostenuto into note durations.
    """
    events, info = read_midi(root / p["midi"])
    x, sr = sf.read(root / p["audio"], dtype="float32", always_2d=True)
    if len(x) == 0 or x.shape[1] not in (1, 2) or not np.isfinite(x).all():
        raise ValueError(f"Invalid audio in {p['audio']}")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if sr != RATE:
        x = soxr.resample(x, sr, RATE, quality="HQ")
    delta = len(x) / RATE - info["midi_seconds"]
    if abs(delta) > tolerance:
        _warn_alignment(p, delta, tolerance, ignore_alignment_threshold)
        if not ignore_alignment_threshold:
            return None
    frames = (len(x) + HOP - 1) // HOP
    m = make_roll(events, frames, info["midi_seconds"], pedals=pedals)
    if not attacks(m).any():
        if not ignore_alignment_threshold:
            raise ValueError(f"No MIDI attacks inside {p['audio']}")
        # read_midi already requires at least one valid piano note. A short
        # recording can end before the first one, even within the tolerance.
        info["attacks_outside_audio"] = True
        logging.warning("Keeping %s with no MIDI attacks inside %s", p["midi"], p["audio"])
    # Summarize levels and retain the recording's original dynamics.
    peak = float(max(x.max(), -x.min()))
    if peak < 1e-6:
        raise ValueError(f"Silent audio in {p['audio']}")
    rms = np.sqrt(np.einsum("ij,ij->", x, x, dtype=np.float64) / x.size)
    info.update(
        samples=len(x),
        frames=frames,
        source_rate=sr,
        seconds=len(x) / RATE,
        delta=delta,
        peak=peak,
        rms_db=float(20 * np.log10(rms)),
        codec=SHA,
    )
    return x, m, info


def song_arrays(cache, key):
    """Open the packed MIDI and latent arrays as read-only memory maps."""
    return tuple(
        np.load(cache / f"{key}.{suffix}.npy", mmap_mode="r", allow_pickle=False)
        for suffix in ("m", "z")
    )


def ready(cache, key, verify=False):
    """Return a complete cache entry's metadata or None. Optionally scan array values."""
    try:
        info = json.loads((cache / f"{key}.json").read_text())
        m, z = song_arrays(cache, key)
        if (
            m.shape != (info["frames"], FEATURES)
            or m.dtype != np.uint8
            or z.shape != (len(m), LATENT)
            or z.dtype != np.float16
            or info["codec"] != SHA
        ):
            return None
        if verify:
            expect_attacks = not info.get("attacks_outside_audio", False)
            if not np.isfinite(z).all() or attacks(m).any() != expect_attacks or m.max() > 127:
                return None
        return info
    except (OSError, ValueError, KeyError, EOFError):
        return None


def report(cache, records, *, pedals=True, split_ratios=None):
    """Fit train-only latent statistics, save the manifest and plot dataset diagnostics.

    The default schema-1 document is unchanged. Only explicit overrides add
    fields to the hashed document, so existing cache IDs remain reproducible.
    """
    tr = [p for p in records if p["split"] == "train"]
    if not tr:
        raise ValueError("Training split is empty. Include training pairs to fit latent statistics.")
    total = np.zeros(LATENT, np.float64)
    squares = total.copy()
    count = 0
    for p in tqdm(tr, desc="Train-only latent statistics"):
        _, z = song_arrays(cache, p["key"])
        data = z.astype(np.float32)
        if not np.isfinite(data).all():
            raise ValueError(f"Corrupt {p['key']}. Rerun prepare with --verify.")
        total += data.sum(0, dtype=np.float64)
        squares += np.square(data).sum(0, dtype=np.float64)
        count += len(data)
    mu = total / count
    sd = np.sqrt(np.maximum(squares / count - mu**2, 1e-8))
    if np.median(sd) < 1e-4:
        raise ValueError("Degenerate train latents")
    doc = dict(schema=SCHEMA, codec=SHA, mean=mu.tolist(), std=sd.tolist(), records=records)
    if not pedals:
        doc["pedals"] = False
    if split_ratios is not None:
        doc["split_ratios"] = list(split_ratios)
    doc["id"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    save_json(cache / "manifest.json", doc)
    for split in SPLITS:
        r = [p for p in records if p["split"] == split]
        print(
            f"{split:>10} | {len(r):4} pieces | {sum(p['seconds'] for p in r) / 3600:7.3f} h | {sum(p['notes'] for p in r):,} strikes"
        )
    print(
        f"Latent standard deviations {sd.min():.4f} .. {sd.max():.4f} | cache {sum(p['frames'] for p in records) * (FEATURES + LATENT * 2) / 1e9:.3f} GB"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for a, (field, title) in zip(
        ax.flat,
        [("seconds", "Duration (s)"), ("delta", "Audio − MIDI (s)"), ("rms_db", "Stereo RMS (dBFS)")],
    ):
        a.hist([p[field] for p in records], bins=min(40, len(records)), color="#286d89")
        a.set_title(title)
    ax[1, 1].plot(sd, color="#b34a30")
    ax[1, 1].set_title("Training latent standard deviation by channel")
    fig.savefig(cache / "dataset.png", dpi=140)
    plt.close(fig)


def main(a):
    """Prepare the selected pairs from an argparse namespace, reusing completed entries."""
    root, cache = a.root.resolve(), a.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    pedals = getattr(a, "pedals", True)
    ratios = getattr(a, "split_ratios", None)
    ignore = getattr(a, "ignore_alignment_threshold", False)
    pairs = discover(root, allow_missing=a.allow_missing, metadata=a.metadata, split_ratios=ratios)
    if a.limit_per_split:
        counts = Counter()
        keep = []
        for p in pairs:
            if counts[p["split"]] < a.limit_per_split:
                keep.append(p)
                counts[p["split"]] += 1
        pairs = keep
    print(f"Found {len(pairs)} pairs | {dict(Counter(p['split'] for p in pairs))}", flush=True)
    if a.scan_only:
        return
    if min(a.prefetch, a.block, a.batch) < 1 or a.tolerance < 0:
        raise ValueError("Check prefetch, block, batch and duration tolerance")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    todo = []
    # Keep legacy keys exactly. A relaxed run must never admit a mismatched
    # recording into a subsequent strict run through a cached completion file.
    options = [a.block, a.tolerance]
    if not pedals:
        options.append("no-pedals")
    if ignore:
        options.append("ignore-alignment-threshold")
    for p in pairs:
        p["key"] = fingerprint(root, p, options)
        info = None if a.force else ready(cache, p["key"], a.verify)
        if info:
            if ignore and abs(info["delta"]) > a.tolerance:
                _warn_alignment(p, info["delta"], a.tolerance, True)
            if ignore and info.get("attacks_outside_audio"):
                logging.warning("Keeping %s with no MIDI attacks inside %s", p["midi"], p["audio"])
            p.update(info)
        else:
            todo.append(p)
    logging.info("%d cache hits, %d to encode", len(pairs) - len(todo), len(todo))
    if todo:
        skipped = set()
        codec = Codec(a.device, a.weights)
        t0 = time.perf_counter()
        done = 0
        with ThreadPoolExecutor(a.prefetch) as pool:
            remaining = iter(todo)
            queue = deque()

            def submit():
                p = next(remaining, None)
                if p is not None:
                    future = pool.submit(
                        load_pair,
                        root,
                        p,
                        a.tolerance,
                        pedals=pedals,
                        ignore_alignment_threshold=ignore,
                    )
                    queue.append((p, future))

            for _ in range(a.prefetch):
                submit()
            for _ in (bar := tqdm(range(len(todo)), desc="Caching EAR means")):
                p, future = queue.popleft()
                result = future.result()
                submit()
                if result is None:
                    skipped.add(p["key"])
                    continue
                x, m, info = result
                del result
                z = codec.encode(x, a.batch, a.block).astype(np.float16)
                key = p["key"]
                for suffix, val in (("m", m), ("z", z)):
                    atomic(cache / f"{key}.{suffix}.npy", lambda f: np.save(f, val, allow_pickle=False))
                save_json(cache / f"{key}.json", info)
                p.update(info)
                done += p["seconds"]
                bar.set_postfix(x_realtime=f"{done / (time.perf_counter() - t0):.1f}", frames=len(z))
                logging.debug("%s | %s", p["midi"], info)
                del x, m, z, future, val
        if skipped:
            pairs = [p for p in pairs if p["key"] not in skipped]
            logging.info(
                "Skipped %d pairs outside duration tolerance. Kept %d.", len(skipped), len(pairs)
            )
    report(cache, pairs, pedals=pedals, split_ratios=ratios)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--weights", help="Local official ear_vae2.pt, otherwise use Hugging Face")
    ap.add_argument("--metadata", type=Path)
    ap.add_argument(
        "--pedals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep CC64/66/67 (default). --no-pedals folds holds into durations.",
    )
    ap.add_argument(
        "--split-ratios",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VAL", "TEST"),
        help="Reassign all pairs, including labeled ones, e.g. 90 5 5 or 0.9 0.05 0.05.",
    )
    ap.add_argument(
        "--prefetch", type=int, default=3, help="Number of full recordings prepared concurrently"
    )
    ap.add_argument("--batch", type=int, default=4 if DEFAULT_DEVICE == "cuda" else 1)
    ap.add_argument("--block", type=int, default=256 if DEFAULT_DEVICE == "cuda" else 64)
    ap.add_argument(
        "--tolerance",
        type=float,
        default=3.0,
        help="Duration difference threshold in seconds (default 3). Skip larger mismatches.",
    )
    ap.add_argument(
        "--ignore-alignment-threshold",
        "--ignore-tolerance",
        action="store_true",
        help="Warn but keep pairs outside --tolerance. Other data checks still apply.",
    )
    ap.add_argument("--limit-per-split", type=int)
    for flag in ("allow-missing", "force", "debug", "verify", "scan-only"):
        ap.add_argument("--" + flag, action="store_true")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO, format="%(levelname)s | %(message)s"
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    main(args)
