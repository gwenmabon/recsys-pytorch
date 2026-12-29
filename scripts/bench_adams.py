import logging
from torch import nn
import torch
from torch.optim import Adam, AdamW
from collections.abc import Callable

import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, random_split

from recsys.data.datasets import FMDataset
from recsys.training.device import get_device
from recsys.training.optim import build_param_groups
from recsys.training.loop import fit
from recsys.models.deepfm import DeepFM, DeepFMConfig

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def tensor_example():
    p = nn.Parameter(torch.tensor([1.0]))
    p.grad = torch.zeros_like(p)
    opt_A = Adam([p], lr=0.1, weight_decay=0.1)
    for i in range(10):
        opt_A.step()
        if i % 5:
            logger.info(p.item())
    logger.info("----------------------")
    p = nn.Parameter(torch.tensor([1.0]))
    p.grad = torch.zeros_like(p)
    opt_AW = AdamW([p], lr=0.1, weight_decay=0.1)
    for i in range(10):
        opt_AW.step()
        if i % 5:
            logger.info(p.item())


def run(
    make_optimizer: Callable[[nn.Module], torch.optim.Optimizer],
    n_epochs: int = 5,
) -> dict[str, float]:
    """Train a fresh DeepFM on small with fit, then summarize.

    Same seed for every run.
    fit(..., max_epochs=n_epochs, patience=n_epochs): no early stop.
    From fit's list: best val loss and its epoch.
    Returns those two, fm.v.weight.norm().item(), fm.bias.item().
    """
    gen = torch.manual_seed(0)
    device = get_device()
    data = np.load(DATA_DIR / "synthetic.npz")
    X, y = data["X"], data["y"]
    meta = json.loads((DATA_DIR / "synthetic_meta.json").read_text())
    n_values = meta["n_values"]

    dataset = FMDataset(X, y)
    dataset_train, dataset_eval = random_split(
        dataset, [int(len(y) * 0.8), int(len(y) * 0.2)], generator=gen
    )
    loader_train = DataLoader(dataset_train, batch_size=1024, shuffle=True)
    loader_eval = DataLoader(dataset_eval, batch_size=1024, shuffle=False)
    config = DeepFMConfig(n_values=n_values, n_fields=len(meta["fields"]))
    model = DeepFM(config).to(device)
    optimizer = make_optimizer(model)
    loss_fn = nn.BCEWithLogitsLoss()

    losses = fit(
        model,
        loader_train,
        loader_eval,
        optimizer,
        loss_fn,
        device,
        max_epochs=n_epochs,
        # checkpoint_path=DATA_DIR / "fm.ckpt",
    )
    return {"norm": model.fm.v.weight.norm().item(), "bias": model.fm.bias.item()}


def main() -> None:
    """Call run twice and print one table row per optimizer.

    Adam:  Adam(model.parameters(), lr=1e-2, weight_decay=1e-2)
    AdamW: AdamW(build_param_groups(model, 1e-2), lr=1e-2)
    """
    adam_opt = lambda x: Adam(x.parameters(), lr=1e-2, weight_decay=1e-2)
    adamW_opt = lambda x: AdamW(build_param_groups(x, 1e-2), lr=1e-2, weight_decay=1e-2)
    res = run(adam_opt)
    logger.info(res)
    ans = run(adamW_opt)
    logger.info(ans)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    main()
