import torch
from torch import nn

from recsys.models.deepfm import DeepFMConfig, make_mlp
from recsys.models.fm import FactorizationMachine


class DeepOnly(nn.Module):
    """MLP on the embeddings. The DeepFM without the FM part."""

    def __init__(self, config: DeepFMConfig) -> None:
        super().__init__()
        self.v = nn.Embedding(config.n_values, config.dim)
        nn.init.normal_(self.v.weight, std=0.01)
        self.mlp = make_mlp(config)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (batch, n_fields). Returns logits: (batch,)."""
        return self.mlp(self.v(idx).flatten(start_dim=1)).squeeze(-1)


class DeepFMSeparate(nn.Module):
    """DeepFM where the FM and the MLP each have their own embeddings."""

    def __init__(self, config: DeepFMConfig) -> None:
        super().__init__()
        self.fm = FactorizationMachine(config.n_values, config.dim)
        self.deep = DeepOnly(config)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (batch, n_fields). Returns logits: (batch,)."""
        return self.fm(idx) + self.deep(idx)
