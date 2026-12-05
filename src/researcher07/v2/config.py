"""Fully validated V2 configurations with independent sources of randomness."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import math
import yaml

from researcher07.config import ExperimentConfig


@dataclass(frozen=True)
class V2Config(ExperimentConfig):
    """Fixed dataset/split with `seeds` used *only* as training seeds.

    The retained `seeds` field is intentionally compatible with V1 configuration
    naming, but it has different, explicitly documented V2 meaning.
    """

    dataset_seed: int = 13
    split_seed: int = 1013
    stress_seed: int = 2013
    stress_rates: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    target_sensitivity: float = 0.90

    def __post_init__(self) -> None:
        super().__post_init__()
        for field in ("dataset_seed", "split_seed", "stress_seed"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if not self.stress_rates or any(
            isinstance(rate, bool) or not isinstance(rate, (int, float))
            or not math.isfinite(rate) or not (0 <= rate <= 1)
            for rate in self.stress_rates
        ):
            raise ValueError("stress_rates must be a nonempty sequence of finite values in [0,1]")
        if len(set(self.stress_rates)) != len(self.stress_rates):
            raise ValueError("Duplicate stress_rates")
        if not isinstance(self.target_sensitivity, (int, float)) or isinstance(
            self.target_sensitivity, bool
        ) or not math.isfinite(self.target_sensitivity) or not (0 < self.target_sensitivity <= 1):
            raise ValueError("target_sensitivity must be finite and in (0,1]")


def load_v2_config(source: str | Path) -> V2Config:
    """Read exactly one `experiment_v2` section; reject unknown keys."""
    with Path(source).open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict) or set(document) != {"experiment_v2"}:
        raise ValueError("V2 YAML requires exactly one 'experiment_v2' mapping")
    options = document["experiment_v2"]
    if not isinstance(options, dict):
        raise ValueError("'experiment_v2' must be a mapping")
    unknown = set(options) - {f.name for f in fields(V2Config)}
    if unknown:
        raise ValueError(f"Unknown V2 parameters: {sorted(unknown)}")
    options = options.copy()
    for key in ("seeds", "stress_rates"):
        if key in options:
            if not isinstance(options[key], list):
                raise ValueError(f"{key} must be a YAML list")
            options[key] = tuple(options[key])
    return V2Config(**options)
