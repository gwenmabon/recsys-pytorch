import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from recsys.data.datasets import FMDataset
from recsys.models.fm import FactorizationMachine
from recsys.training.loop import train_one_epoch


def test_one_epoch_on_tiny_data_trains() -> None:
    """One epoch of 2 batches on tiny random data, on the cpu.

    The mean loss is a finite number, and the weights of v changed
    (this catches a missing optimizer step or a broken backward).
    """
    # seeds for numpy and torch
    np.random.seed(0)
    torch.manual_seed(0)
    # X: random integers in [0, 10), shape (8, 3), int64
    rng = np.random.default_rng(0)
    arr_X = rng.integers(0, 10, size=(8, 3), dtype=np.int64)
    X = torch.from_numpy(arr_X).long()
    # y: random 0.0 / 1.0, shape (8,), float32
    arr_y = rng.integers(0, 2, size=(8,), dtype=np.int64)
    y = torch.from_numpy(arr_y).float()
    # FMDataset, then DataLoader with batch_size=4 -> 2 batches
    fm_dataset = FMDataset(arr_X, arr_y)
    loader = DataLoader(fm_dataset, batch_size=4)
    # model (n_values=10, dim=4), Adam (lr=1e-2), BCEWithLogitsLoss, device cpu
    model = FactorizationMachine(n_values=10, dim=4)  # n_valesu = vocab size
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    device = "cpu"
    # copy of model.v.weight before training (.detach().clone())
    weights_before_training = model.v.weight.detach().clone()
    # loss = train_one_epoch(...)
    loss = train_one_epoch(model, loader, optimizer, loss_fn, device)
    # assert the loss is finite (math.isfinite)
    assert math.isfinite(loss)
    # assert v.weight is not equal to the copy (torch.equal)
    assert not torch.equal(weights_before_training, model.v.weight)
