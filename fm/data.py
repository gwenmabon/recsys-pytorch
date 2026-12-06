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
