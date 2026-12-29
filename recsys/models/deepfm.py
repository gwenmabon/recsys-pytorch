from dataclasses import dataclass

import torch
from torch import nn

from recsys.models.fm import FactorizationMachine


@dataclass(frozen=True)
class DeepFMConfig:
    """All the settings needed to build a DeepFM.

    n_values: vocabulary size (sum over fields).
    n_fields: number of fields in each row (columns of idx).
    dim: size of each embedding vector.
    hidden: sizes of the MLP hidden layers, for example (64, 32).
    dropout: dropout rate after each hidden layer.
    """

    n_values: int
    n_fields: int
    dim: int = 8
    hidden: tuple[int, ...] = (64, 32)
    dropout: float = 0.1


def make_mlp(config: DeepFMConfig) -> nn.Sequential:
    layers = []
    in_dim = config.n_fields * config.dim
    for hidden_dim in config.hidden:
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(config.dropout))
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


class DeepFM(nn.Module):
    """FM + MLP on the same embeddings. Returns one logit for each row.

    The FM part is a FactorizationMachine (bias, w, pair term). The MLP takes
    the embeddings of all the fields of a row, put side by side in one vector,
    and returns one number. The logit is the FM logit + the MLP output.

    The MLP must use the FM embeddings (self.fm.v), not new ones: one table,
    trained by both parts.
    """

    def __init__(self, config: DeepFMConfig) -> None:
        super().__init__()
        self.fm = FactorizationMachine(config.n_values, config.dim)
        self.mlp = make_mlp(config)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (batch, n_fields) int64. Returns logits: (batch,)."""
        logits = self.fm(idx)  # (batch,)
        embs = self.fm.v(idx)  # (batch, n_fields, dim)
        inputs = embs.flatten(
            start_dim=1
        )  # flatten outputs emb (batch, n_fields * dim)
        outputs = self.mlp(inputs)  # (batch, 1)
        return logits + outputs.squeeze(-1)
