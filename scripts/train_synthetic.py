import logging
import json
from pathlib import Path

import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from recsys.data.datasets import FMDataset, TensorBatches
from recsys.models.fm import FactorizationMachine
from recsys.training.loop import train_one_epoch, fit
from recsys.models.deepfm import DeepFM, DeepFMConfig
from recsys.training.checkpoints import checkpoint_path
from recsys.training.device import get_device, synchronize

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main(max_epochs=3, seed=0) -> None:
    """Train the FM on the synthetic data and print the loss for each epoch.

    Loads data/synthetic.npz (X, y) and data/synthetic_meta.json (n_values),
    builds the dataset and a shuffled loader with batches of 1024 rows,
    creates the model on the device, and trains
    it for 5 epochs with Adam (lr=1e-2) and BCEWithLogitsLoss.

    Prints one line for each epoch: the epoch number and the mean loss.
    The loss must go down from epoch 1 to epoch 5.
    """
    gen = torch.manual_seed(seed)
    device = get_device()
    data = np.load(DATA_DIR / "synthetic.npz")
    X, y = data["X"], data["y"]
    meta = json.loads((DATA_DIR / "synthetic_meta.json").read_text())
    n_values = meta["n_values"]
    # ------------
    dataset = FMDataset(X, y)
    dataset_train, dataset_eval = random_split(
        dataset, [int(len(y) * 0.8), int(len(y) * 0.2)], generator=gen
    )
    loader_train = DataLoader(dataset_train, batch_size=1024, shuffle=True)
    loader_eval = DataLoader(dataset_eval, batch_size=1024, shuffle=False)
    # model = FactorizationMachine(n_values, dim=8)
    config = DeepFMConfig(n_values=n_values, n_fields=len(meta["fields"]))
    model = DeepFM(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    # for ep in range(epoch):
    #     loss = train_one_epoch(
    #         model,
    #         loader_train,
    #         optimizer,
    #         loss_fn,
    #         device,
    #     )
    #     logger.info(f"Epoch {ep}: training loss {loss}")
    #     eval_loss = evaluate(
    #         model,
    #         loader_eval,
    #         loss_fn,
    #         device,
    #     )
    #     logger.info(f"Epoch {ep}: evaluation loss {eval_loss}")
    #####

    start = time.perf_counter()
    train_one_epoch(model, loader_train, optimizer, loss_fn, device)
    synchronize(device)  # wait until the GPU has finished
    seconds = time.perf_counter() - start

    n_rows = len(loader_train.dataset)
    logger.info(f"DataLoader loop: {n_rows / seconds:,.0f} rows/s ({seconds:.1f} s)")
    # DataLoader loop: 106,623 rows/s (3.8 s)
    #####
    losses = fit(
        model,
        loader_train,
        loader_eval,
        optimizer,
        loss_fn,
        device,
        # max_epochs= max_epochs,
        checkpoint_path=checkpoint_path(DATA_DIR, "deepfm", "synthetic", seed),
    )
    logger.info("Training is over")
    # print_planted_pairs(model, meta)


def measure(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
    nrows: int,
):
    start = time.perf_counter()
    batches = TensorBatches(X, y, batch_size, generator)
    train_one_epoch(model, batches, optimizer, loss_fn, device)
    synchronize(device)  # wait until the GPU has finished
    seconds = time.perf_counter() - start

    logger.info(f"TensorBatches loop: {nrows / seconds:,.0f} rows/s ({seconds:.1f} s)")


def pair_contrasts(block: np.ndarray) -> np.ndarray:
    """Double difference of each cell against the other rows and columns of the block.

    I[i, j] = D[i, j] - mean D[i, j'] - mean D[i', j] + mean D[i', j'], with i' != i
    and j' != j. Any main effect (a term that depends on i only or on j only)
    cancels, so only the pair effect is left.
    """
    k_a, k_b = block.shape
    row_sum = block.sum(axis=1, keepdims=True)
    col_sum = block.sum(axis=0, keepdims=True)
    total = block.sum()
    mean_row = (row_sum - block) / (k_b - 1)
    mean_col = (col_sum - block) / (k_a - 1)
    mean_rest = (total - row_sum - col_sum + block) / ((k_a - 1) * (k_b - 1))
    return block - mean_row - mean_col + mean_rest


def print_planted_pairs(model: FactorizationMachine, meta: dict) -> None:
    """Print the pairs with the largest learned pair effect, next to the planted effects.

    The pairs are planted among the top_k most frequent values of each field, so
    only these candidates are compared: the table stays small at any vocabulary
    size. The learned pair effect is the double difference of the dot products
    (see pair_contrasts), because a raw dot product also holds main effects.
    All planted pairs must be at the top, with the correct sign.
    """
    V = model.v.weight.detach().cpu().numpy()
    sizes = list(meta["fields"].values())
    offsets = meta["offsets"]
    top = [min(meta["top_k"], size) for size in sizes]
    planted = {(p["a"], p["b"]): p["effect"] for p in meta["planted_pairs"]}

    pairs = []
    for fa in range(len(sizes)):
        for fb in range(fa + 1, len(sizes)):
            if top[fa] < 2 or top[fb] < 2:
                continue
            rows_a = np.arange(top[fa]) + offsets[fa]
            rows_b = np.arange(top[fb]) + offsets[fb]
            contrast = pair_contrasts(V[rows_a] @ V[rows_b].T)
            for i, a in enumerate(rows_a):
                for j, b in enumerate(rows_b):
                    name = f"f{fa}={i} x f{fb}={j}"
                    pairs.append((name, float(contrast[i, j]), planted.get((a, b))))
    pairs.sort(key=lambda p: abs(p[1]), reverse=True)

    logger.info(f"\n{'pair':<20} | {'learned':>8} | {'planted':>8}")
    for name, effect_hat, effect in pairs[: len(planted) + 3]:
        shown = f"{effect:>8.2f}" if effect is not None else f"{'-':>8}"
        logger.info(f"{name:<20} | {effect_hat:>8.2f} | {shown}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    # main()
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
    # loader_eval = DataLoader(dataset_eval, batch_size=1024, shuffle=False)
    config = DeepFMConfig(n_values=n_values, n_fields=len(meta["fields"]))
    model = DeepFM(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    measure(
        model.to(device),
        torch.from_numpy(X).to(device),
        torch.from_numpy(y).to(device),
        optimizer,
        loss_fn,
        batch_size=4096,
        generator=gen,
        device=get_device(),
        nrows=len(X),
    )

    # cpu cpu
    # DataLoader loop: 237,453 rows/s (1.7 s)
