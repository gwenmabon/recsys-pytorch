import numpy as np
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits


def compute_metrics(logits: torch.Tensor, y: torch.Tensor, n_bins: int = 10) -> dict:
    """AUC, log loss and calibration of a binary classifier.

    Args:
        logits: (n_rows,) model outputs before the sigmoid.
        y: (n_rows,) labels, 0 or 1.
        n_bins: number of calibration bins, 10 for deciles of the score.

    Returns:
        Dict with auc, log_loss, predicted and observed (mean rates of each bin,
        from the lowest to the highest scores), and calibration_error (mean gap
        between the two).
    """
    logits, y = logits.detach().cpu().double(), y.detach().cpu().double()
    probs = torch.sigmoid(logits).numpy()
    observed, predicted = calibration_curve(
        y.numpy(), probs, n_bins=n_bins, strategy="quantile"
    )
    return {
        "auc": float(roc_auc_score(y.numpy(), logits.numpy())),
        "log_loss": binary_cross_entropy_with_logits(logits, y).item(),
        "calibration_error": float(np.abs(predicted - observed).mean()),
        "predicted": predicted.tolist(),
        "observed": observed.tolist(),
    }
