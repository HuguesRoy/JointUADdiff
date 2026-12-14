import torch
from sklearn.metrics import average_precision_score
from skimage.metrics import structural_similarity as ssim
from multiprocessing import Pool
import numpy as np
from functools import partial
import logging
from dataclasses import dataclass, field
from typing import Any
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class MetricResult:
    """
    Generic output returned by a metric.

    Parameters
    ----------
    value:
        Scalar value used by MetricHandler.compute().

    scalars:
        Additional scalar values stored in the per-sample CSV.

    tables:
        Named tabular outputs. Each table is saved in a separate CSV file.
        Accepted values are pandas DataFrames or NumPy arrays.
    """

    value: float
    scalars: dict[str, float] = field(default_factory=dict)
    tables: dict[str, Any] = field(default_factory=dict)



def compute_dice(preds: np.ndarray, targets: np.ndarray) -> float:
    """
    Computes the Sorensen-Dice coefficient:

    dice = 2 * TP / (2 * TP + FP + FN)

    :param preds: An array of predicted anomaly scores.
    :param targets: An array of ground truth labels.
    """
    preds, targets = np.array(preds), np.array(targets)

    # Check if predictions and targets are binary
    if not np.all(np.logical_or(preds == 0, preds == 1)):
        raise ValueError("Predictions must be binary")
    if not np.all(np.logical_or(targets == 0, targets == 1)):
        raise ValueError("Targets must be binary")

    # Compute Dice
    pred_sum = preds.sum()
    target_sum = targets.sum()

    # Case 1: both empty → perfect match
    if pred_sum == 0 and target_sum == 0:
        return 1.0

    # Case 2: one empty → total mismatch
    if pred_sum == 0 or target_sum == 0:
        return 0.0

    # Case 3: normal Dice
    intersection = preds[targets == 1].sum()
    return 2.0 * intersection / (pred_sum + target_sum)
    
def _dice_multiprocessing(
    preds: np.ndarray, targets: np.ndarray, threshold: float
) -> float:
    return compute_dice(np.where(preds > threshold, 1, 0), targets)



class AveragePrecision:
    def __init__(self):
        self.name = "average_precision"
        self.prediction = "anomaly_map"
        self.target = "seg_mask"

    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()

        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        pred = np.asarray(pred).ravel()
        target = np.asarray(target).ravel()

        # Remove non-finite values.
        valid_mask = np.isfinite(pred) & np.isfinite(target)
        pred = pred[valid_mask]
        target = target[valid_mask]

        # No valid pixels.
        if pred.size == 0:
            return float("nan")

        target = (target > 0).astype(np.uint8)

        # AP is undefined when the ground truth contains no positive pixels.
        if target.sum() == 0:
            return float("nan")

        ap = average_precision_score(target, pred)

        return float(ap)

class BestDiceIntensity:
    def __init__(
        self,
        n_threshold: int = 500,
        num_processes: int | None = None,
    ):
        self.name = "best_dice_intensity"
        self.prediction = "anomaly_map"
        self.target = "seg_mask"

        if n_threshold < 2:
            raise ValueError("n_threshold must be at least 2.")

        self.n_threshold = n_threshold
        self.num_processes = num_processes

    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()

        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        preds = np.asarray(pred, dtype=np.float64)
        targets = np.asarray(target)

        if preds.shape != targets.shape:
            raise ValueError(
                "Prediction and target must have the same shape, "
                f"but received {preds.shape} and {targets.shape}."
            )

        if not np.all(np.isfinite(targets)):
            raise ValueError("The segmentation target contains NaN or Inf values.")

        targets = (targets > 0).astype(np.uint8)

        finite_mask = np.isfinite(preds)
        finite_values = preds[finite_mask]

        if finite_values.size == 0:
            raise ValueError("The anomaly map contains no finite values.")

        pred_min = float(finite_values.min())
        pred_max = float(finite_values.max())

        # Non-finite predictions are treated as non-anomalous.
        safe_preds = np.where(finite_mask, preds, -np.inf)

        scale = max(1.0, abs(pred_min), abs(pred_max))
        epsilon = np.finfo(np.float64).eps * scale

        # Always produces n_threshold values.
        # The first threshold gives an empty prediction.
        # The last threshold gives a full prediction over finite pixels.
        thresholds = np.linspace(
            pred_max + epsilon,
            pred_min - epsilon,
            self.n_threshold,
            dtype=np.float64,
        )

        # For 100 thresholds, local NumPy evaluation is generally faster than
        # creating a process pool for every sample.
        dice_scores = np.asarray(
            [
                compute_dice(
                    (safe_preds > threshold).astype(np.uint8),
                    targets,
                )
                for threshold in thresholds
            ],
            dtype=np.float64,
        )

        best_index = int(np.argmax(dice_scores))

        threshold_curve = pd.DataFrame(
            {
                "threshold_index": np.arange(
                    self.n_threshold,
                    dtype=np.int64,
                ),
                "threshold": thresholds,
                "dice": dice_scores,
            }
        )

        return MetricResult(
            value=float(dice_scores[best_index]),
            scalars={
                "best_threshold": float(thresholds[best_index]),
                "best_threshold_index": float(best_index),
            },
            tables={
                "threshold_curve": threshold_curve,
            },
        )

class DiceScore:
    def __init__(self):
        self.name = "dice"
        self.prediction = "anomaly_seg"
        self.target = "seg_mask"

    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        
        if pred.dtype == np.bool_:
            pred = pred.astype(np.float32)

        intersection = np.sum(pred[target == 1])
        den = np.sum(pred) + np.sum(target)

        if den == 0:
            dice = 1.0   # both empty
        else:
            dice = 2 * intersection / den

        return dice

class MSE:
    def __init__(self):
        self.name = "mse"
        self.prediction = "reconstruction"
        self.target = "x"

    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()

        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)

        if pred.shape != target.shape:
            raise ValueError(
                "Prediction and target must have the same shape, "
                f"but received {pred.shape} and {target.shape}."
            )

        valid_mask = np.isfinite(pred) & np.isfinite(target)

        if not np.any(valid_mask):
            return float("nan")

        return float(
            np.mean(
                (pred[valid_mask] - target[valid_mask]) ** 2
            )
        )

class SSIM:
    def __init__(
        self,
        win_size: int = 7,
        data_range: float = 2.0,
        gradient: bool = False,
        channel_axis: int | None = None,
    ):
        self.name = "ssim"
        self.prediction = "reconstruction"
        self.target = "x"

        self.win_size = win_size
        self.data_range = data_range
        self.gradient = gradient
        self.channel_axis = channel_axis

    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()

        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        pred = np.asarray(pred)
        target = np.asarray(target)

        if pred.shape != target.shape:
            raise ValueError(
                "Prediction and target must have the same shape, "
                f"but received {pred.shape} and {target.shape}."
            )

        # Convert a single-channel image from (1, H, W) to (H, W).
        channel_axis = self.channel_axis

        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]
            target = target[0]
            channel_axis = None

        result = ssim(
            target,
            pred,
            win_size=self.win_size,
            data_range=self.data_range,
            gradient=self.gradient,
            channel_axis=channel_axis,
        )

        if not self.gradient:
            return float(result)

        ssim_value, gradient_array = result

        return MetricResult(
            value=float(ssim_value),
            tables={
                "gradient": np.asarray(gradient_array),
            },
        )


class PSNR:
    def __init__(self, data_range: float = 2.0):
        """
        Peak signal-to-noise ratio.

        Parameters
        ----------
        data_range:
            Difference between the maximum and minimum possible image values.
            Use 2.0 for images in [-1, 1] and 1.0 for images in [0, 1].
        """
        self.name = "psnr"
        self.prediction = "reconstruction"
        self.target = "x"
        self.data_range = data_range

    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)

        valid_mask = np.isfinite(pred) & np.isfinite(target)
        if not np.any(valid_mask):
            return np.nan

        mse = np.mean((pred[valid_mask] - target[valid_mask]) ** 2)

        if mse == 0:
            return float("inf")

        psnr = 10.0 * np.log10(self.data_range**2 / mse)
        return float(psnr)