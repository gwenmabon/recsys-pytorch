import torch
from torch import nn


class LogisticRegression(nn.Module):
    """Bias + one weight for each field value. The FM without the pair term."""

    def __init__(self, n_values: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(n_values, 1)
        nn.init.zeros_(self.w.weight)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (batch, n_fields). Returns logits: (batch,)."""
        return self.bias + self.w(idx).sum(dim=(1, 2))
