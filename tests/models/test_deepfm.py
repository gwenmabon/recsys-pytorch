import torch

from recsys.models.deepfm import DeepFM, DeepFMConfig

CONFIG = DeepFMConfig(n_values=50, n_fields=4, dim=3, hidden=(16, 8), dropout=0.0)


def test_forward_returns_one_logit_per_row() -> None:
    torch.manual_seed(0)
    model = DeepFM(CONFIG)
    idx = torch.randint(0, CONFIG.n_values, (5, CONFIG.n_fields))

    assert model(idx).shape == (5,)


def test_embedding_table_is_shared_by_fm_and_mlp() -> None:
    model = DeepFM(CONFIG)
    n, f, d = CONFIG.n_values, CONFIG.n_fields, CONFIG.dim
    fm_params = 1 + n + n * d
    mlp_params = (f * d * 16 + 16) + (16 * 8 + 8) + (8 * 1 + 1)

    n_params = sum(p.numel() for p in model.parameters())

    assert n_params == fm_params + mlp_params
