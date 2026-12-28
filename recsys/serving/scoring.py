from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import torch
from torch import nn

from recsys.models.deepfm import DeepFM, DeepFMConfig


def score_rows(
    model: nn.Module,
    X: torch.Tensor,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Return 1D float32 logits of shape (X.shape[0],) on CPU."""
    # check where is the model
    device = next(model.parameters()).device
    model.eval()
    n_rows = X.shape[0]
    ans = []
    with torch.no_grad():
        for chunk in range(0, n_rows, batch_size):
            logits = model(X[chunk : chunk + batch_size].to(device))
            ans.append(logits.cpu())
    return torch.cat(ans)


_WORKER_MODEL: nn.Module | None = None


def _init_worker(
    config: DeepFMConfig,
    state_dict: dict[str, torch.Tensor],
    threads_per_worker: int,
) -> None:
    global _WORKER_MODEL
    torch.set_num_threads(threads_per_worker)
    model = DeepFM(config)
    model.load_state_dict(state_dict)
    model.eval()
    _WORKER_MODEL = model


def _score_shard(X_shard: np.ndarray, batch_size: int) -> np.ndarray:
    if _WORKER_MODEL is None:
        raise RuntimeError("call _init_worker")
    X = torch.from_numpy(X_shard).long()
    scores = score_rows(_WORKER_MODEL, X, batch_size)  # (X nrows,)
    return scores.numpy()


def score_parallel(
    config: DeepFMConfig,
    state_dict: dict[str, torch.Tensor],
    X: np.ndarray,
    n_workers: int,
    batch_size: int = 4096,
    threads_per_worker: int = 1,
) -> np.ndarray:
    cpu_state = {k: v.cpu() for k, v in state_dict.items()}
    shards = np.array_split(X, n_workers)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(config, cpu_state, threads_per_worker),
    ) as executor:
        results = executor.map(_score_shard, shards, [batch_size] * len(shards))

    return np.concatenate(list(results))
