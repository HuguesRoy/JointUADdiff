from __future__ import annotations

from collections.abc import Mapping
from numbers import Number
from typing import Any, Dict, Optional

import numpy as np
import torch


STANDARD_OUTPUT_KEYS = {
    "loss",
    "pred",
    "target",
    "reconstruction",
    "anomaly_map",
    "anomaly_score",
    "anomaly_seg",
    "image",
    "x",
    "seg",
    "seg_mask",
    "label",
    "metadata",
    "extras",
}


def _to_dict(output: Any, *, context: str) -> Dict[str, Any]:
    if isinstance(output, Mapping):
        return dict(output)
    if torch.is_tensor(output) or isinstance(output, Number):
        return {"loss": output}
    raise TypeError(
        f"{context} must return a scalar tensor/number or a dict-like output, "
        f"got {type(output).__name__}."
    )


def _batch_reduce_mean(value: Any):
    if torch.is_tensor(value):
        if value.ndim <= 1:
            return value
        dims = tuple(range(1, value.ndim))
        return value.mean(dim=dims, keepdim=True)
    if isinstance(value, np.ndarray):
        if value.ndim <= 1:
            return value
        axes = tuple(range(1, value.ndim))
        return value.mean(axis=axes, keepdims=True)
    return None


def _metadata_from_batch(batch: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if batch is None:
        return {}

    metadata = {}
    for key in ("index", "participant_id", "session_id"):
        if key in batch and batch[key] is not None:
            metadata[key] = batch[key]
    return metadata


def normalize_step_output(
    output: Any,
    *,
    loss_key: str = "loss",
    context: str = "step",
) -> Dict[str, Any]:
    normalized = _to_dict(output, context=context)

    if "loss" not in normalized and loss_key in normalized:
        normalized["loss"] = normalized[loss_key]

    if "loss" not in normalized:
        available = ", ".join(sorted(normalized.keys()))
        raise KeyError(
            f"{context} output must contain a 'loss' key or '{loss_key}'. "
            f"Available keys: {available}"
        )

    extras = dict(normalized.get("extras") or {})
    for key, value in normalized.items():
        if key not in STANDARD_OUTPUT_KEYS:
            extras[key] = value
    normalized["extras"] = extras
    return normalized


def normalize_prediction_output(
    output: Any,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    context: str = "prediction",
) -> Dict[str, Any]:
    normalized = _to_dict(output, context=context)

    if "reconstruction" not in normalized:
        for alias in ("x_rec", "rec", "recon"):
            if alias in normalized:
                normalized["reconstruction"] = normalized[alias]
                break

    if "pred" not in normalized:
        for alias in ("prediction", "output"):
            if alias in normalized:
                normalized["pred"] = normalized[alias]
                break

    if batch is not None:
        if "image" in batch and "image" not in normalized:
            normalized["image"] = batch["image"]
        if "image" in batch and "x" not in normalized:
            normalized["x"] = batch["image"]
        for key in ("seg", "seg_mask", "label"):
            if key in batch and key not in normalized:
                normalized[key] = batch[key]
        if "target" not in normalized:
            if batch.get("seg_mask") is not None:
                normalized["target"] = batch["seg_mask"]
            elif batch.get("label") is not None:
                normalized["target"] = batch["label"]

    if "anomaly_score" not in normalized and normalized.get("anomaly_map") is not None:
        anomaly_score = _batch_reduce_mean(normalized["anomaly_map"])
        if anomaly_score is not None:
            normalized["anomaly_score"] = anomaly_score

    metadata = _metadata_from_batch(batch)
    metadata.update(normalized.get("metadata") or {})
    normalized["metadata"] = metadata

    extras = dict(normalized.get("extras") or {})
    for key, value in normalized.items():
        if key not in STANDARD_OUTPUT_KEYS:
            extras[key] = value
    normalized["extras"] = extras
    return normalized
