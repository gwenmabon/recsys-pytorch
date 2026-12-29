from pathlib import Path

import numpy as np
import torch
from torch import nn
import onnxruntime as ort


def export_onnx(model: nn.Module, n_fields: int, path: Path) -> None:
    """Export the model to one ONNX file that accepts any batch size.

    Input "idx": (batch, n_fields) int64. Output "logits": (batch,) float32.
    """
    model.to("cpu")
    model.eval()
    input_example = torch.zeros((2, n_fields), dtype=torch.int64)
    onnx_model = torch.onnx.export(
        model,
        (input_example,),
        dynamo=True,
        input_names=["idx"],
        output_names=["logits"],
        dynamic_shapes={"idx": {0: torch.export.Dim("batch")}},
    )
    onnx_model.save(path)


def max_difference(model: nn.Module, path: Path, X: np.ndarray) -> float:
    """Largest absolute difference between the PyTorch and ONNX logits on X.

    X: (n_rows, n_fields) int64. The model is on cpu, in eval mode.
    """
    with torch.no_grad():
        logits = model(torch.from_numpy(X)).numpy()

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"idx": X})[0]
    if logits.shape != (len(X),) or onnx_logits.shape != (len(X),):
        raise ValueError(f"wrong shapes: {logits.shape} and {onnx_logits.shape}")
    return float(np.abs(logits - onnx_logits).max())
