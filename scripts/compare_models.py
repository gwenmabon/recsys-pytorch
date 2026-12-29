import logging
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from recsys.data.datasets import TensorBatches
from recsys.evaluation.metrics import compute_metrics
from recsys.models.deep import DeepFMSeparate, DeepOnly
from recsys.models.deepfm import DeepFM, DeepFMConfig
from recsys.models.fm import FactorizationMachine
from recsys.models.logistic import LogisticRegression
from recsys.serving.scoring import score_rows
from recsys.training.device import get_device
from recsys.training.loop import fit
from recsys.training.optim import build_param_groups

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "Logistic regression": lambda c: LogisticRegression(c.n_values),
    "FM": lambda c: FactorizationMachine(c.n_values, c.dim),
    "Deep only": lambda c: DeepOnly(c),
    "DeepFM": lambda c: DeepFM(c),
}
# Each one changes a single thing in the DeepFM above (dim 8, layers 64-32).
ABLATIONS = {
    "Embedding size 4": lambda c: DeepFM(replace(c, dim=4)),
    "Embedding size 16": lambda c: DeepFM(replace(c, dim=16)),
    "Separate embeddings": lambda c: DeepFMSeparate(c),
    "1 layer (64)": lambda c: DeepFM(replace(c, hidden=(64,))),
    "3 layers (64-32-16)": lambda c: DeepFM(replace(c, hidden=(64, 32, 16))),
}


def markdown_table(results: pl.DataFrame) -> str:
    lines = [
        "| Model | AUC | Log loss | Calibration error | Params | Train time |",
        "|---|---|---|---|---|---|",
    ]
    for name in results["model"].unique(maintain_order=True):
        runs = results.filter(pl.col("model") == name)
        cells = [
            f"{runs[col].mean():.4f} ± {runs[col].std() or 0:.4f}"
            for col in ("auc", "log_loss", "calibration_error")
        ]
        cells += [f"{runs['params'][0]:,}", f"{runs['seconds'].mean():.0f} s"]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the models on the test day.")
    parser.add_argument("--data", default="avazu", help="avazu or avazu_sample")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument(
        "--ablations", action="store_true", help="run the DeepFM variants instead"
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    args = parser.parse_args()

    device = get_device()
    data = np.load(ROOT / "data" / f"{args.data}.npz")
    meta = json.loads((ROOT / "data" / f"{args.data}_meta.json").read_text())
    X = torch.from_numpy(data["X"]).to(device)  # int32
    y = torch.from_numpy(data["y"]).to(device)
    train, val, test = (slice(*meta["splits"][s]) for s in ("train", "val", "test"))
    config = DeepFMConfig(meta["n_values"], len(meta["fields"]), args.dim)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    builders = {name: MODELS[name] for name in args.models}
    stem = f"results_{args.data}"
    if args.ablations:
        builders = ABLATIONS
        stem = f"ablations_{args.data}"

    rows = []
    calibration = {}
    for seed in range(args.seeds):
        for name, build in builders.items():
            logger.info(f"{name}, seed {seed}")
            torch.manual_seed(seed)
            model = build(config).to(device)
            optimizer = torch.optim.AdamW(
                build_param_groups(model, args.weight_decay), lr=args.lr
            )
            start = time.perf_counter()
            losses = fit(
                model,
                TensorBatches(
                    X[train],
                    y[train],
                    args.batch_size,
                    torch.Generator().manual_seed(seed),
                ),
                TensorBatches(X[val], y[val], 65536),
                optimizer,
                torch.nn.BCEWithLogitsLoss(),
                device,
                max_epochs=args.max_epochs,
                patience=1,
                min_delta=0.0,
            )
            seconds = time.perf_counter() - start
            train_loss, val_loss = min(losses, key=lambda loss: loss[1])
            metrics = compute_metrics(score_rows(model, X[test], 65536), y[test])
            if seed == 0:
                calibration[name] = {k: metrics[k] for k in ("predicted", "observed")}
                file_name = f"{name.lower().replace(' ', '_')}_{args.data}.pt"
                torch.save(model.state_dict(), ROOT / "data" / file_name)
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "auc": metrics["auc"],
                    "log_loss": metrics["log_loss"],
                    "calibration_error": metrics["calibration_error"],
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "epochs": len(losses),
                    "params": sum(p.numel() for p in model.parameters()),
                    "seconds": seconds,
                }
            )
            # Written after each run, so a crash does not lose the previous ones.
            results = pl.DataFrame(rows)
            results.write_csv(args.out_dir / f"{stem}.csv")
            table = markdown_table(results)
            (args.out_dir / f"{stem}.md").write_text(table)
            (args.out_dir / f"{stem}_calibration.json").write_text(
                json.dumps(calibration, indent=2)
            )
    logger.info("\n" + table)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    main()
