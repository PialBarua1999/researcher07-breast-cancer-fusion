"""Prediction-only late fusion with explicit single-modality fallback."""
from __future__ import annotations
import numpy as np
from researcher07.contracts.schema import FusionDataset


def late_fusion(data: FusionDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return weighted mean probabilities, valid cases, and modality weights."""
    data.validate()
    im = data.image_pred_mask.astype(bool)
    cm = data.clinical_pred_mask.astype(bool)
    denominator = im.astype(int) + cm.astype(int)
    valid = denominator > 0
    prob = np.full(len(im), np.nan, dtype=float)
    prob[valid] = ((data.image_probability[valid] * im[valid] +
                    data.clinical_probability[valid] * cm[valid]) / denominator[valid])
    gates = np.zeros((len(im), 2), dtype=float)
    gates[valid, 0] = im[valid] / denominator[valid]
    gates[valid, 1] = cm[valid] / denominator[valid]
    return prob, valid, gates
