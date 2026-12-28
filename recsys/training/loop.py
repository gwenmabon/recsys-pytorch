from __future__ import annotations

import torch
from torch import nn
import numpy as np
from torch.utils.data import DataLoader
import copy
from recsys.training.checkpoints import save_checkpoint, load_checkpoint
from pathlib import Path


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """Train the model for one pass over all the batches of the loader.

    For each batch: move the indices and labels to the device, compute the
    logits, compute the loss, compute the gradients, and update the weights.

    Args:
        model: the model to train. Its weights must already be on the device.
        loader: gives batches (idx, y). idx: integer tensor (batch, n_fields).
            y: float tensor (batch,), 1.0 for an install, else 0.0.
        optimizer: updates the model weights from the gradients.
        loss_fn: takes (logits, y) and returns the mean loss of the batch.
        device: where the computation runs (mps or cpu).

    Returns:
        Mean loss for each row over the whole epoch. Each batch counts by its
        number of rows, so a smaller last batch does not count too much.
    """
    model.train()
    total = 0.0
    n_rows = 0
    for idx, y in loader:
        idx_device = idx.to(device)
        y_device = y.to(device)
        optimizer.zero_grad()
        logits = model(idx_device)
        loss = loss_fn(logits, y_device)
        loss.backward()
        optimizer.step()
        total += loss.item() * y.shape[0]
        n_rows += y.shape[0]
    return total / n_rows


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """Mean loss for each row over the loader, with no training.

    Puts the model in eval mode, computes no gradients, and changes no weights.
    Same row-weighted mean as train_one_epoch.
    """
    # model in eval mode
    model.eval()
    total, n_rows = 0.0, 0
    for idx, y in loader:
        idx_device = idx.to(device)
        y_device = y.to(device)
        logits = model(idx_device)
        loss = loss_fn(logits, y_device)
        total += loss.item() * y.shape[0]
        n_rows += y.shape[0]
    return total / n_rows


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    max_epochs: int = 50,
    patience: int = 2,
    min_delta: float = 1e-4,
    checkpoint_path: Path | None = None,
) -> list[tuple[float, float]]:
    """Train with early stop on the validation loss, then load the best weights.

    Each epoch: one train_one_epoch, then evaluate on val_loader. An epoch is a
    new best only if its validation loss is lower than the best so far by more
    than min_delta. At each new best, keep a deep copy of model.state_dict().
    Stop when `patience` epochs in a row are not a new best, or after
    max_epochs. Before returning, load the best weights into the model, so the
    model is the best one, not the last one.

    Args:
        model: the model to train. Its weights must already be on the device.
        train_loader: shuffled batches (idx, y) for training.
        val_loader: batches (idx, y) for the validation loss. Not shuffled.
        optimizer: updates the model weights from the gradients.
        loss_fn: takes (logits, y) and returns the mean loss of the batch.
        device: where the computation runs (mps or cpu).
        max_epochs: hard limit on the number of epochs.
        patience: number of epochs in a row with no new best before stopping.
        min_delta: smallest decrease of the validation loss that counts as
            a new best.

    Returns:
        One (train_loss, val_loss) tuple for each epoch that ran.
    """
    best_state = copy.deepcopy(model.state_dict())
    best_loss = np.inf
    wait = 0
    res = []
    start_epoch = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        start_epoch, early_stop = load_checkpoint(checkpoint_path, model, optimizer)
        best_state = early_stop["best_state"]
        best_loss = early_stop["best_loss"]
        wait = early_stop["wait"]
        res = early_stop["res"]

    for epoch in range(start_epoch, max_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        eval_loss = evaluate(model, val_loader, loss_fn, device)
        res.append((train_loss, eval_loss))
        wait += 1

        print(f"Epoch {epoch}: training loss {train_loss}")
        print(f"Epoch {epoch}: evaluation loss {eval_loss}")

        if best_loss - eval_loss >= min_delta:
            best_state = copy.deepcopy(model.state_dict())
            best_loss = eval_loss
            wait = 0
            print("Updating best state")

        if checkpoint_path is not None:
            early_stop = {
                "best_loss": best_loss,
                "best_state": best_state,
                "wait": wait,
                "res": res,
            }
            save_checkpoint(checkpoint_path, model, optimizer, epoch, early_stop)

        if wait == patience:
            print(f"{patience} epochs in a row did not improve the loss")
            model.load_state_dict(best_state)
            return res
    model.load_state_dict(best_state)
    return res


def train_one_epoch_tensors(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> float:
    """Train one epoch on data that is already in tensors, without a DataLoader.

    X: (n_rows, n_fields) long. y: (n_rows,) float are already on the device
    Returns the mean training loss over the epoch.
    """
    model.train()
    n_rows = X.shape[0]
    order = torch.randperm(n_rows, generator=generator).to(device)
    total = 0.0
    for idx in range(0, n_rows, batch_size):
        X_idx = X[order[idx : idx + batch_size]]
        y_idx = y[order[idx : idx + batch_size]]
        optimizer.zero_grad()
        logits = model(X_idx)
        loss = loss_fn(logits, y_idx)
        loss.backward()
        optimizer.step()
        total += loss.item() * y_idx.shape[0]
    return total / n_rows
