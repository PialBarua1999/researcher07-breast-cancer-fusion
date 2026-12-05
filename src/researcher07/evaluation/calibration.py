"""Reference post-hoc temperature scaling on a separate calibration split."""
from __future__ import annotations

import numpy as np
import torch


def logit(p: np.ndarray) -> np.ndarray:
    """Stable probability-to-logit transformation."""
    clipped = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


class TemperatureCalibrator:
    """Reference calibrator only; researcher 06 may replace this adapter."""
    def __init__(self) -> None:
        self.temperature = 1.0
        self.fitted = False

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "TemperatureCalibrator":
        """Optimize one positive temperature; requires two observed classes."""
        p = np.asarray(probabilities, dtype=float)
        y = np.asarray(labels, dtype=int)
        valid = np.isfinite(p) & ((y == 0) | (y == 1))
        if valid.sum() < 8 or len(np.unique(y[valid])) != 2:
            raise ValueError("Calibration needs >=8 valid samples and both classes")
        if ((p[valid] < 0) | (p[valid] > 1)).any():
            raise ValueError("Calibration probabilities must be in [0,1]")
        z = torch.tensor(logit(p[valid]), dtype=torch.float64)
        target = torch.tensor(y[valid].astype(float), dtype=torch.float64)
        log_t = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        optimizer = torch.optim.LBFGS([log_t], lr=0.20, max_iter=75, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(torch.clamp(log_t, -3.0, 3.0))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z / temp, target)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(torch.exp(torch.clamp(log_t.detach(), -3, 3)).item())
        self.fitted = True
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        """Preserve NaN abstentions; return probabilities only for valid scores."""
        if not self.fitted:
            raise RuntimeError("Calibrator must be fitted on calibration data")
        arr = np.asarray(probabilities, dtype=float)
        output = np.full_like(arr, np.nan, dtype=float)
        valid = np.isfinite(arr)
        if ((arr[valid] < 0) | (arr[valid] > 1)).any():
            raise ValueError("Probabilities outside [0,1]")
        z = logit(arr[valid]) / self.temperature
        output[valid] = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return output


class RiskAwareDecision:
    """Research-only selective classification; thresholds are not medical policy."""
    def __init__(self, low: float = 0.4, high: float = 0.6):
        if not 0 <= low < high <= 1:
            raise ValueError("Require 0 <= low < high <= 1")
        self.low, self.high = low, high

    def decide(self, probabilities: np.ndarray) -> np.ndarray:
        """Return 0,1 or -1 for low/high confidence or abstention."""
        p = np.asarray(probabilities, dtype=float)
        output = np.full(p.shape, -1, dtype=int)
        valid = np.isfinite(p)
        if ((p[valid] < 0) | (p[valid] > 1)).any():
            raise ValueError("Probabilities outside [0,1]")
        output[valid & (p <= self.low)] = 0
        output[valid & (p >= self.high)] = 1
        return output
