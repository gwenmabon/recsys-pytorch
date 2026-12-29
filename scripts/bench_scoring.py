import logging
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from recsys.models.deepfm import DeepFM, DeepFMConfig
from recsys.serving.scoring import (
    _init_worker,
    _score_shard,
    score_parallel,
    score_rows,
)

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def print_row(
    name: str, workers: int, threads: int, seconds: float, n_rows: int, diff: float
) -> None:
    logger.info(
        f"| {name:<34} | {workers:>7} | {threads:>7} | {seconds:>8.2f} | {n_rows / seconds:>12,.0f} | {diff:>12.2e} |"
    )


def main() -> None:
    torch.manual_seed(0)
    data = np.load(DATA_DIR / "synthetic.npz")
    X = data["X"]
    meta = json.loads((DATA_DIR / "synthetic_meta.json").read_text())

    config = DeepFMConfig(n_values=meta["n_values"], n_fields=len(meta["fields"]))
    model = DeepFM(config)
    state_dict = model.state_dict()
    default_threads = torch.get_num_threads()
    n_rows = len(X)

    logger.info(f"{n_rows:,} rows, default threads: {default_threads}\n")
    logger.info(
        f"| {'Setup':<34} | {'Workers':>7} | {'Threads':>7} | {'Time (s)':>8} | {'rows/s':>12} | {'Max abs diff':>12} |"
    )
    logger.info(
        f"|{'-' * 36}|{'-' * 9}:|{'-' * 9}:|{'-' * 10}:|{'-' * 14}:|{'-' * 14}:|"
    )

    # 1 process, default threads: the reference scores.
    start = time.perf_counter()
    ref = score_rows(model, torch.from_numpy(X)).numpy()
    seconds = time.perf_counter() - start
    print_row(
        "Single process (default threads)", 1, default_threads, seconds, n_rows, 0.0
    )

    # 1 process, 1 thread. Restore the default after.
    torch.set_num_threads(1)
    start = time.perf_counter()
    scores = score_rows(model, torch.from_numpy(X)).numpy()
    seconds = time.perf_counter() - start
    torch.set_num_threads(default_threads)
    print_row(
        "Single process (1 thread)", 1, 1, seconds, n_rows, np.abs(scores - ref).max()
    )

    # Workers with spawn. The time includes starting the workers.
    for n_workers, threads, name in [
        (2, 1, "Parallel (spawn)"),
        (4, 1, "Parallel (spawn)"),
        (4, default_threads, "Parallel (spawn, oversubscribed)"),
    ]:
        start = time.perf_counter()
        scores = score_parallel(
            config, state_dict, X, n_workers, threads_per_worker=threads
        )
        seconds = time.perf_counter() - start
        print_row(name, n_workers, threads, seconds, n_rows, np.abs(scores - ref).max())

    # Same workers, but started before the clock: scoring time only.
    logger.info("")
    for n_workers, threads, name in [
        (2, 1, "Warm pool"),
        (4, 1, "Warm pool"),
        (4, default_threads, "Warm pool, oversubscribed"),
    ]:
        seconds, scores = score_warm_pool(config, state_dict, X, n_workers, threads)
        print_row(name, n_workers, threads, seconds, n_rows, np.abs(scores - ref).max())


def score_warm_pool(
    config: DeepFMConfig,
    state_dict: dict[str, torch.Tensor],
    X: np.ndarray,
    n_workers: int,
    threads: int,
    batch_size: int = 4096,
) -> tuple[float, np.ndarray]:
    """Score X twice with the same pool and time only the second pass.

    The first pass starts every worker and builds its model, so the second
    pass measures the scoring alone.
    """
    shards = np.array_split(X, n_workers)
    batch_sizes = [batch_size] * len(shards)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(config, state_dict, threads),
    ) as executor:
        list(executor.map(_score_shard, shards, batch_sizes))  # warmup
        start = time.perf_counter()
        results = list(executor.map(_score_shard, shards, batch_sizes))
        seconds = time.perf_counter() - start
    return seconds, np.concatenate(results)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    main()
