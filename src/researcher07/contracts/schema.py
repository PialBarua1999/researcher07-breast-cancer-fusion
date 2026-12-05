"""Versioned dataset contract with explicit feature and prediction availability."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

SCHEMA_VERSION = "1.0"


@dataclass
class FusionDataset:
    """Aligned case-level multimodal array bundle.

    image_mask/clinical_mask indicate feature availability (not merely model
    predictions). image_pred_mask/clinical_pred_mask indicate probability
    availability. Labels of -1 are permitted for inference but not training.
    All absent feature/probability values are represented by zeros + masks.
    """

    case_ids: np.ndarray
    patient_ids: np.ndarray
    labels: np.ndarray
    image_features: np.ndarray
    clinical_features: np.ndarray
    image_mask: np.ndarray
    clinical_mask: np.ndarray
    image_probability: np.ndarray
    clinical_probability: np.ndarray
    image_pred_mask: np.ndarray
    clinical_pred_mask: np.ndarray

    def validate(self) -> "FusionDataset":
        """Validate array alignment, safe data types, values and invariants."""
        n = len(self.case_ids)
        if n == 0:
            raise ValueError("Dataset is empty")
        if self.image_features.ndim != 2 or self.clinical_features.ndim != 2:
            raise ValueError("Feature arrays must be 2D")
        if self.image_features.shape[1] == 0 or self.clinical_features.shape[1] == 0:
            raise ValueError("Both feature dimensions must be positive")
        for name in ("case_ids", "patient_ids", "labels", "image_mask", "clinical_mask",
                     "image_probability", "clinical_probability", "image_pred_mask",
                     "clinical_pred_mask"):
            value = getattr(self, name)
            if value.ndim != 1 or len(value) != n:
                raise ValueError(f"{name} must have shape ({n},)")
        for name in ("image_features", "clinical_features"):
            value = getattr(self, name)
            if value.shape[0] != n or not np.issubdtype(value.dtype, np.number):
                raise ValueError(f"{name} must be a numeric array with {n} rows")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} has NaN/Inf")
        if len(set(map(str, self.case_ids))) != n:
            raise ValueError("Duplicate case IDs")
        if any(not str(x).strip() for x in self.case_ids):
            raise ValueError("Empty case ID")
        if any(not str(x).strip() for x in self.patient_ids):
            raise ValueError("Empty patient ID")
        if not np.isin(self.labels, [-1, 0, 1]).all():
            raise ValueError("Labels must be -1 (unknown), 0 (benign), or 1 (malignant)")
        for name in ("image_mask", "clinical_mask", "image_pred_mask", "clinical_pred_mask"):
            arr = getattr(self, name)
            if not np.isin(arr, [0, 1]).all():
                raise ValueError(f"{name} must be binary")
        for name, mask_name in (("image_probability", "image_pred_mask"),
                                ("clinical_probability", "clinical_pred_mask")):
            arr = getattr(self, name)
            if not np.isfinite(arr).all() or ((arr < 0) | (arr > 1)).any():
                raise ValueError(f"{name} must contain finite probabilities in [0,1]")
            if np.any(arr[getattr(self, mask_name) == 0] != 0):
                raise ValueError(f"{name} must be zero when its prediction mask is zero")
        for name, mask_name in (("image_features", "image_mask"),
                                ("clinical_features", "clinical_mask")):
            if np.any(getattr(self, name)[getattr(self, mask_name) == 0] != 0):
                raise ValueError(f"{name} must be zero when feature mask is zero")
        return self

    def subset(self, idx: np.ndarray) -> "FusionDataset":
        """Select case indices while retaining every aligned field."""
        if np.asarray(idx).dtype == bool and len(idx) != len(self.labels):
            raise ValueError("Boolean subset mask length does not match dataset")
        return FusionDataset(**{name: getattr(self, name)[idx]
                                for name in self.__dataclass_fields__}).validate()

    def save(self, path: str | Path) -> None:
        """Store as non-pickle NPZ for safe, portable offline use."""
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, schema_version=np.array(SCHEMA_VERSION),
                            **{key: getattr(self, key) for key in self.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> "FusionDataset":
        """Load NPZ without pickle execution and enforce schema version."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Dataset not found: {source}")
        with np.load(source, allow_pickle=False) as archive:
            if str(archive["schema_version"].item()) != SCHEMA_VERSION:
                raise ValueError("Incompatible dataset schema_version")
            missing = set(cls.__dataclass_fields__) - set(archive.files)
            if missing:
                raise ValueError(f"Missing fields in NPZ: {sorted(missing)}")
            result = cls(**{key: archive[key].copy() for key in cls.__dataclass_fields__})
        return result.validate()
