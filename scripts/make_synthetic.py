import logging
import argparse
import json
from pathlib import Path

import numpy as np

from recsys.data.synthetic import PRESETS, make

logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).resolve().parents[1] / "data"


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
    logger.info(
        f"preset={args.preset} rows={meta['n_rows']:,} fields={len(meta['fields'])} "
        f"n_values={meta['n_values']:,} positive_rate={y.mean():.3f} "
        f"size={X.nbytes / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    main()
