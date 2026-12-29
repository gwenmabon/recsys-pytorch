from pathlib import Path
from torch import nn
import torch


def checkpoint_path(directory: Path, model: str, dataset: str, seed: int) -> Path:
    return directory / f"{model}_{dataset}_seed{seed}.ckpt"


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    early_stop: dict,
) -> None:
    """Save everything needed to continue training exactly where it stopped.

    One file (torch.save) with:
        - the model weights (model.state_dict())
        - the optimizer state (optimizer.state_dict()): Adam keeps a running
          mean and variance for each weight, so without it the next steps differ
        - the number of the last finished epoch
        - the early stop state: best validation loss, best weights, number of
          epochs in a row with no new best
        - the RNG states: torch (torch.get_rng_state()) and mps if used. The
          DataLoader shuffle uses the torch RNG, so without it the batch order
          after resume differs

    Write to a temporary file first, then rename it to `path`, so a crash
    during the write never leaves a broken checkpoint.
    """
    checkpoint = {
        "epoch": epoch,
        "early_stop": early_stop,
        "optimizer_state_dict": optimizer.state_dict(),
        "model_state_dict": model.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        checkpoint["mps_rng_state"] = torch.mps.get_rng_state()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[int, dict]:
    """Load a checkpoint written by save_checkpoint into model and optimizer.

    Loads the model and optimizer states in place, and sets the RNG states back.
    The model and optimizer must be built the same way as before the stop
    (same n_values, dim, lr), and the model must already be on its device.

    Returns:
        The next epoch to run (last finished epoch + 1), and the early stop
        state to give back to fit.
    """
    checkpoint = torch.load(path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    if "mps_rng_state" in checkpoint and torch.backends.mps.is_available():
        torch.mps.set_rng_state(checkpoint["mps_rng_state"])
    return checkpoint["epoch"] + 1, checkpoint["early_stop"]
