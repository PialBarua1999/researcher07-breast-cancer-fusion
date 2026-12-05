"""Research metrics, safe undefined-score reporting and selective decisions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from researcher07.evaluation.calibration import RiskAwareDecision


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray,
                               bins: int = 10) -> float | None:
    """Equal-width ECE using nonempty bins; undefined for zero valid samples."""
    y, p = np.asarray(labels), np.asarray(probs)
    if len(y) == 0:
        return None
    total = float(len(y))
    ece = 0.0
    for i in range(bins):
        lower, upper = i / bins, (i + 1) / bins
        selected = (p >= lower) & ((p < upper) if i < bins - 1 else (p <= upper))
        if selected.any():
            ece += (selected.sum() / total) * abs(float(y[selected].mean()) - float(p[selected].mean()))
    return float(ece)


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray,
                   low: float = 0.4, high: float = 0.6) -> dict:
    """Evaluate predictions on observed labeled cases, track abstention/coverage.

    Undefined AUROC/AUPRC are reported as null, never fabricated.
    Ordinary confusion scores use a predetermined 0.5 operating threshold.
    Abstention-aware selective accuracy is separate from ordinary accuracy.
    """
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("labels and probabilities must be aligned 1D arrays")
    labeled = np.isin(y, [0, 1])
    eligible = labeled & np.isfinite(p)
    if ((p[eligible] < 0) | (p[eligible] > 1)).any():
        raise ValueError("Predictions must be probabilities in [0,1]")
    n_total = int(labeled.sum())
    n = int(eligible.sum())
    report = {"total_labeled": n_total, "n_evaluated": n,
              "coverage": float(n / n_total) if n_total else None,
              "auroc": None, "auprc": None, "accuracy": None,
              "balanced_accuracy": None, "sensitivity": None,
              "specificity": None, "precision": None, "f1": None,
              "brier": None, "log_loss": None, "ece": None,
              "true_positive": None, "false_negative": None,
              "true_negative": None, "false_positive": None,
              "selective_coverage": None, "selective_accuracy": None,
              "selective_false_negative": None}
    if n == 0:
        return report
    truth, scores = y[eligible], p[eligible]
    predicted = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    report.update(accuracy=float((predicted == truth).mean()),
                  balanced_accuracy=float(balanced_accuracy_score(truth, predicted))
                  if len(np.unique(truth)) == 2 else None,
                  sensitivity=float(tp / (tp + fn)) if (tp + fn) > 0 else None,
                  specificity=float(tn / (tn + fp)) if (tn + fp) > 0 else None,
                  precision=float(precision_score(truth, predicted, zero_division=0)),
                  f1=float(f1_score(truth, predicted, zero_division=0)),
                  brier=float(brier_score_loss(truth, scores)),
                  log_loss=float(log_loss(truth, np.clip(scores, 1e-7, 1 - 1e-7),
                                          labels=[0, 1])),
                  ece=expected_calibration_error(truth, scores),
                  true_positive=int(tp), false_negative=int(fn),
                  true_negative=int(tn), false_positive=int(fp))
    if len(np.unique(truth)) == 2:
        report["auroc"] = float(roc_auc_score(truth, scores))
        report["auprc"] = float(average_precision_score(truth, scores))
    decided = RiskAwareDecision(low, high).decide(scores)
    selected = decided >= 0
    report["selective_coverage"] = float(selected.mean())
    report["selective_accuracy"] = (float((decided[selected] == truth[selected]).mean())
                                    if selected.any() else None)
    report["selective_false_negative"] = int(np.sum((decided == 0) & (truth == 1)))
    return report


def missingness_metrics(labels: np.ndarray, probs: np.ndarray,
                        imask: np.ndarray, cmask: np.ndarray,
                        low: float, high: float) -> dict[str, dict]:
    """Performance conditional on observed feature missingness patterns."""
    im, cm = np.asarray(imask).astype(bool), np.asarray(cmask).astype(bool)
    if len(labels) != len(im) or len(labels) != len(cm):
        raise ValueError("Masks and labels differ in length")
    patterns = {"both_available": im & cm, "image_only": im & ~cm,
                "clinical_only": ~im & cm, "neither_available": ~im & ~cm}
    return {name: binary_metrics(labels[select], probs[select], low, high)
            for name, select in patterns.items()}
