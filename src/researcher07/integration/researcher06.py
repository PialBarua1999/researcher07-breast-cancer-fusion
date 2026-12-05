"""Explicit module boundary for future researcher 06 calibration/risk implementation.

The provided internal reference calibrator is *not* researcher 06's model.
"""
from __future__ import annotations
from typing import Protocol
import numpy as np


class CalibrationAdapter(Protocol):
    """External researcher 06 implementations must provide these methods."""
    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> object:
        raise NotImplementedError("Researcher 06 must implement fit")
    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Researcher 06 must implement transform")


class DecisionAdapter(Protocol):
    """External researcher 06 module must expose abstention-aware decisions."""
    def decide(self, probabilities: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Researcher 06 must implement decide")


def verify_calibration_adapter(adapter: CalibrationAdapter) -> None:
    """Fail fast if a collaborator's adapter omits required callable methods."""
    for method in ("fit", "transform"):
        if not callable(getattr(adapter, method, None)):
            raise TypeError(f"Calibration adapter missing {method}()")


def verify_decision_adapter(adapter: DecisionAdapter) -> None:
    """Fail fast if a collaborator's decision interface is incomplete."""
    if not callable(getattr(adapter, "decide", None)):
        raise TypeError("Decision adapter missing decide()")
