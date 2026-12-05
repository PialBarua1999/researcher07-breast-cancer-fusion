"""Strict, documented experiment configuration and validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    """CPU-oriented experiment defaults; patient-level splits are fixed in code."""

    n_patients: int = 360
    image_dim: int = 16
    clinical_dim: int = 8
    missing_image_rate: float = 0.10
    missing_clinical_rate: float = 0.25
    hidden_dim: int = 24
    epochs: int = 10
    patience: int = 4
    batch_size: int = 64
    learning_rate: float = 0.003
    modality_dropout_rate: float = 0.15
    seeds: tuple[int, ...] = (13, 29)
    threads: int = 2
    decision_low: float = 0.40
    decision_high: float = 0.60

    def __post_init__(self) -> None:
        for name in ("n_patients", "image_dim", "clinical_dim", "hidden_dim",
                     "epochs", "patience", "batch_size", "threads"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_patients < 40:
            raise ValueError("n_patients must be >= 40 for the four patient-level splits")
        for name in ("missing_image_rate", "missing_clinical_rate", "modality_dropout_rate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if not 0 < self.learning_rate < 1:
            raise ValueError("learning_rate must be in (0,1)")
        if not 0 <= self.decision_low < self.decision_high <= 1:
            raise ValueError("decision thresholds must satisfy 0 <= low < high <= 1")
        if not self.seeds or any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("seeds must contain one or more nonnegative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable configuration."""
        result = asdict(self)
        result["seeds"] = list(self.seeds)
        return result


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML config, reject unknown keys and malformed sections."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Config not found: {source}")
    with source.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict) or set(document) != {"experiment"}:
        raise ValueError("YAML must contain only an 'experiment' mapping")
    options = document["experiment"]
    if not isinstance(options, dict):
        raise ValueError("'experiment' must be a mapping")
    allowed = {f.name for f in fields(ExperimentConfig)}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {sorted(unknown)}")
    if "seeds" in options:
        if not isinstance(options["seeds"], list):
            raise ValueError("seeds must be a YAML list")
        options["seeds"] = tuple(options["seeds"])
    return ExperimentConfig(**options)
