import logging
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from recsys.data.tabular import prepare_avazu

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the Avazu click data to field indices and labels. "
        "Download Avazu_x4.zip first from "
        "https://huggingface.co/datasets/reczoo/Avazu_x4 "
        "(train.gz from the Kaggle competition also works)."
    )
    parser.add_argument("--input", type=Path, default=DATA_DIR / "Avazu_x4.zip")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument(
        "--n-rows",
        type=int,
        help="keep only this many random rows, and write avazu_sample instead of avazu",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"{args.input} not found, see --help for the download page")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    options = {"min_count": args.min_count, "n_rows": args.n_rows, "seed": args.seed}
    stem = "avazu" if args.n_rows is None else "avazu_sample"

    if args.input.suffix == ".zip":
        with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
            with zipfile.ZipFile(args.input) as archive:
                archive.extractall(tmp)
            X, y, meta = prepare_avazu(sorted(Path(tmp).glob("*.csv")), **options)
    else:
        X, y, meta = prepare_avazu([args.input], **options)
    np.savez(args.out_dir / f"{stem}.npz", X=X, y=y)
    (args.out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))

    logger.info(
        f"rows={meta['n_rows']:,} fields={len(meta['fields'])} "
        f"n_values={meta['n_values']:,} size={X.nbytes / 1e9:.2f} GB"
    )
    for name, (start, stop) in meta["splits"].items():
        logger.info(
            f"{name:<5} rows={stop - start:>12,} "
            f"positive_rate={y[start:stop].mean(dtype=np.float64):.3f}"
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    main()
