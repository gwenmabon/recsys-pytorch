import torch
from torch import nn


class FactorizationMachine(nn.Module):
    def __init__(self, n_values: int, dim: int = 8) -> None:
        super().__init__()
        # bias, one trainable number
        self.bias = nn.Parameter(torch.zeros(1))
        # w, table of n_values rows, 1 number per row
        self.w = nn.Embedding(n_values, 1)
        nn.init.zeros_(self.w.weight)
        #  v, table of n_values rows, dim numbers per row
        self.v = nn.Embedding(n_values, dim)
        nn.init.normal_(self.v.weight, std=0.01)

    def pairs(self, idx: torch.Tensor) -> torch.Tensor:
        """Sum of the pair effects for each request.

        For each request, take the vector of each field value from the table v,
        compute the dot product of every pair of vectors, and add them.
        Uses the shortcut 0.5 * ((sum of vectors)^2 - sum of (vectors^2)),
        which gives the same result as the loop over all pairs.

        Args:
            idx: integer tensor of shape (batch, n_fields). Each cell is the
                row number of a field value in the table v.

        Returns:
            Float tensor of shape (batch,): one pair score for each request.
        """
        # idx: (batch, n_fields), integer
        vecs = self.v(idx)  # (batch, n_fields, dim)
        return 0.5 * (vecs.sum(axis=1) ** 2 - (vecs**2).sum(axis=1)).sum(axis=1)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Logit of an install for each request.

        The logit is the bias, plus the single weight w of each field value,
        plus the pair score from pairs(). Apply a sigmoid to the logit to get
        the probability. Training does not apply it: BCEWithLogitsLoss
        applies it internally.

        Args:
            idx: integer tensor of shape (batch, n_fields). Each cell is the
                row number of a field value in the tables w and v.

        Returns:
            Float tensor of shape (batch,): one logit for each request.
        """
        logits = self.bias + self.w(idx).sum(dim=(1, 2)) + self.pairs(idx)
        return logits
