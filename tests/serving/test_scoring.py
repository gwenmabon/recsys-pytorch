import numpy as np
import pytest
import torch

from recsys.models.deepfm import DeepFM, DeepFMConfig
from recsys.serving.scoring import score_parallel, score_rows

CONFIG = DeepFMConfig(n_values=50, n_fields=4, dim=3, hidden=(16, 8), dropout=0.0)
N_ROWS = 10_000


@pytest.mark.parametrize("n_workers", [2, 4])
def test_parallel_matches_single_process(n_workers: int) -> None:
    torch.manual_seed(0)
    model = DeepFM(CONFIG)
    rng = np.random.default_rng(0)
    X = rng.integers(0, CONFIG.n_values, size=(N_ROWS, CONFIG.n_fields), dtype=np.int64)

    expected = score_rows(model, torch.from_numpy(X), batch_size=1024).numpy()
    got = score_parallel(CONFIG, model.state_dict(), X, n_workers, batch_size=1024)

    assert got.shape == (N_ROWS,)
    # Rows must score differently, or a wrong shard order would go unnoticed.
    assert np.unique(expected).size > N_ROWS // 2
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)
