"""Validation-only operating point selection; no clinical thresholds are claimed."""
from __future__ import annotations

import numpy as np


def select_validation_threshold(labels: np.ndarray, probabilities: np.ndarray,
                                target_sensitivity: float) -> dict:
    """Highest threshold satisfying validation sensitivity target.

    Higher thresholds yield no more false positives on the fixed validation
    cohort. A mathematically feasible choice can still be very unstable when
    there are few positive examples; counts/warnings must be reported.
    """
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape:
        raise ValueError("Labels and scores must be aligned 1D arrays")
    valid = np.isin(y, [0, 1]) & np.isfinite(p)
    if ((p[valid] < 0) | (p[valid] > 1)).any():
        raise ValueError("Probabilities must be in [0,1]")
    truth, score = y[valid].astype(int), p[valid]
    n_pos = int(np.sum(truth == 1))
    n_neg = int(np.sum(truth == 0))
    result = {"threshold": None, "n_val": int(valid.sum()),
              "positive_val": n_pos, "negative_val": n_neg,
              "target_sensitivity": float(target_sensitivity),
              "achieved_val_sensitivity": None, "achieved_val_specificity": None,
              "warning": None}
    if n_pos == 0 or n_neg == 0:
        result["warning"] = "undefined: validation requires both classes"
        return result
    # Candidate set contains all distinct prediction values; classify >= threshold.
    candidates = np.unique(np.concatenate(([0.0], score)))
    feasible = []
    for threshold in candidates:
        sens = float(np.mean(score[truth == 1] >= threshold))
        spec = float(np.mean(score[truth == 0] < threshold))
        if sens + 1e-12 >= target_sensitivity:
            feasible.append((spec, float(threshold), sens))
    if not feasible:
        result["warning"] = "no threshold meets sensitivity target"
        return result
    # Max specificity, then highest threshold for explicit tie behavior.
    specificity, threshold, sensitivity = max(feasible, key=lambda row: (row[0], row[1]))
    result.update(threshold=threshold, achieved_val_sensitivity=sensitivity,
                  achieved_val_specificity=specificity)
    if n_pos < 20:
        result["warning"] = "few positive validation cases; threshold unstable"
    return result


def evaluate_at_threshold(labels: np.ndarray, probabilities: np.ndarray,
                          threshold: float | None) -> dict:
    """Held-out confusion counts at a threshold chosen independently on val."""
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("Labels and probabilities must have equal 1D shape")
    valid = np.isin(y, [0, 1]) & np.isfinite(p)
    out = {"test_evaluated": int(valid.sum()), "test_total": int(np.isin(y, [0, 1]).sum()),
           "test_coverage": float(valid.sum() / np.isin(y, [0, 1]).sum())
           if np.isin(y, [0, 1]).any() else None,
           "test_sensitivity": None, "test_specificity": None,
           "test_false_negatives": None, "test_false_positives": None}
    if threshold is None or not valid.any():
        return out
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    truth = y[valid].astype(int)
    pred = (p[valid] >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (truth == 1)))
    tn = int(np.sum((pred == 0) & (truth == 0)))
    fp = int(np.sum((pred == 1) & (truth == 0)))
    fn = int(np.sum((pred == 0) & (truth == 1)))
    out.update(test_false_negatives=fn, test_false_positives=fp,
               test_sensitivity=tp / (tp + fn) if tp + fn else None,
               test_specificity=tn / (tn + fp) if tn + fp else None)
    return out
