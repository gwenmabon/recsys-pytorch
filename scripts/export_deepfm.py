import json
import logging
from pathlib import Path

import numpy as np
import torch

from recsys.models.deepfm import DeepFM, DeepFMConfig
from recsys.serving.export_onnx import export_onnx, max_difference

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    """Export the trained DeepFM, then compare it with PyTorch on test rows."""
    meta = json.loads((DATA_DIR / "avazu_meta.json").read_text())
    config = DeepFMConfig(meta["n_values"], len(meta["fields"]))
    model = DeepFM(config)
    model.load_state_dict(torch.load(DATA_DIR / "deepfm_avazu.pt", map_location="cpu"))

    path = DATA_DIR / "deepfm.onnx"
    export_onnx(model, config.n_fields, path)

    start, stop = meta["splits"]["test"]
    X = np.load(DATA_DIR / "avazu.npz")["X"][start:stop]
    for batch_size in (1, 2, 1000):
        diff = max_difference(model, path, X[:batch_size].astype(np.int64))
        logger.info(f"batch size {batch_size}: max difference {diff:.1e}")
        if diff > 1e-5:
            raise ValueError("the ONNX outputs do not match PyTorch")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    main()
