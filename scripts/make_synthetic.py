import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Preset:
    n_rows: int
    field_sizes: tuple[int, ...]
    n_pairs: int


PRESETS = {
    "small": Preset(
        n_rows=500_000,
        field_sizes=(4, 8, 16, 32, 64, 128, 256, 1_000),
        n_pairs=5,
    ),
    "long_tail": Preset(
        n_rows=500_000,
        field_sizes=(4, 8, 16, 50, 200, 1_000, 5_000, 20_000),
        n_pairs=5,
    ),
    "large": Preset(
        n_rows=10_000_000,
        field_sizes=(
            4,
            8,
            10,
            16,
            20,
            30,
            50,
            80,
            100,
            200,
            300,
            500,
            1_000,
            2_000,
            5_000,
            10_000,
            20_000,
            50_000,
            100_000,
            200_000,
            300_000,
            500_000,
            700_000,
            1_000_000,
            1_000_000,
            1_000_000,
        ),
        n_pairs=10,
    ),
}


def zipf_probs(size: int, exponent: float) -> np.ndarray:
    weights = 1.0 / np.arange(1, size + 1) ** exponent
    return weights / weights.sum()


def plant_pairs(
    rng: np.random.Generator,
    field_sizes: tuple[int, ...],
    offsets: np.ndarray,
    n_pairs: int,
    top_k: int,
) -> list[dict]:
    pairs: list[dict] = []
    used: set[int] = set()
    while len(pairs) < n_pairs:
        f1, f2 = sorted(rng.choice(len(field_sizes), size=2, replace=False))
        v1 = int(rng.integers(0, min(top_k, field_sizes[f1])))
        v2 = int(rng.integers(0, min(top_k, field_sizes[f2])))
        a, b = int(offsets[f1] + v1), int(offsets[f2] + v2)
        if a in used or b in used:
            continue
        used.update((a, b))
        effect = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 2.0))
        pairs.append(
            {
                "name": f"f{f1}={v1} x f{f2}={v2}",
                "field_a": int(f1),
                "value_a": v1,
                "field_b": int(f2),
                "value_b": v2,
                "a": a,
                "b": b,
                "effect": round(effect, 3),
            }
        )
    return pairs


def make(
    preset: Preset,
    exponent: float,
    bias: float,
    top_k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    sizes = np.array(preset.field_sizes)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])

    X = np.empty((preset.n_rows, len(sizes)), dtype=np.int64)
    for f, size in enumerate(sizes):
        X[:, f] = offsets[f] + rng.choice(
            size, size=preset.n_rows, p=zipf_probs(size, exponent)
        )

    w = rng.normal(0.0, 0.5, sizes.sum()).astype(np.float32)
    logit = bias + w[X].sum(axis=1)
    pairs = plant_pairs(rng, preset.field_sizes, offsets, preset.n_pairs, top_k)
    for p in pairs:
        both = (X[:, p["field_a"]] == p["a"]) & (X[:, p["field_b"]] == p["b"])
        logit += p["effect"] * both
    y = (rng.random(preset.n_rows) < 1 / (1 + np.exp(-logit))).astype(np.float32)

    meta = {
        "fields": {f"f{f}": int(size) for f, size in enumerate(sizes)},
        "offsets": offsets.tolist(),
        "n_values": int(sizes.sum()),
        "n_rows": preset.n_rows,
        "zipf_exponent": exponent,
        "bias": bias,
        "seed": seed,
        "top_k": top_k,
        "planted_pairs": pairs,
    }
    return X, y, meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Categorical click data with Zipf value frequencies and planted pairs."
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--zipf", type=float, default=1.1)
    parser.add_argument("--bias", type=float, default=-2.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    X, y, meta = make(PRESETS[args.preset], args.zipf, args.bias, args.top_k, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "synthetic.npz", X=X, y=y)
    (args.out_dir / "synthetic_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"preset={args.preset} rows={meta['n_rows']:,} fields={len(meta['fields'])} "
        f"n_values={meta['n_values']:,} positive_rate={y.mean():.3f} "
        f"size={X.nbytes / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
