from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset


class FMDataset(Dataset):
    """Rows of field indices X with their labels y."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.y = torch.from_numpy(y).float()
        self.X = torch.from_numpy(X).long()

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


class TensorBatches:
    """Gives batches (X, y) from tensors already on the device.

    Replaces the DataLoader, which is slow because it takes the rows one by one.
    Shuffles at each epoch if a generator is given.
    """

    def __init__(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> None:
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.generator = generator

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n_rows = len(self.y)
        if self.generator is None:
            order = torch.arange(n_rows, device=self.X.device)
        else:
            order = torch.randperm(n_rows, generator=self.generator).to(self.X.device)
        for start in range(0, n_rows, self.batch_size):
            rows = order[start : start + self.batch_size]
            yield self.X[rows], self.y[rows]
