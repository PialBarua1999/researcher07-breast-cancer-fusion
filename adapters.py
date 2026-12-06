"""CSV adapter for anonymous real-world researcher outputs.

CSV columns: case_id,patient_id,label,image_available,clinical_available,
image_features,clinical_features,image_probability,clinical_probability,
image_model_version,clinical_model_version. Features are JSON numeric lists.
A modality can offer a feature, a prediction, or both. Blank label => -1.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import numpy as np
from researcher07.contracts.schema import FusionDataset

_REQUIRED = {"case_id", "patient_id", "label", "image_available", "clinical_available",
             "image_features", "clinical_features", "image_probability", "clinical_probability",
             "image_model_version", "clinical_model_version"}


def _flag(raw: str, field: str, line: int) -> bool:
    normalized = raw.strip().lower()
    if normalized not in ("0", "1", "true", "false"):
        raise ValueError(f"CSV line {line}: {field} must be 0/1/true/false")
    return normalized in ("1", "true")


def _vector(value: str, dimension: int, field: str, line: int) -> tuple[list[float], int]:
    if not value.strip():
        return [0.0] * dimension, 0
    try:
        items = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"CSV line {line}: invalid JSON in {field}") from exc
    if not isinstance(items, list) or len(items) != dimension:
        raise ValueError(f"CSV line {line}: {field} must have {dimension} elements")
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
           for v in items):
        raise ValueError(f"CSV line {line}: {field} contains nonfinite or nonnumeric values")
    return [float(v) for v in items], 1


def _prob(value: str, field: str, line: int) -> tuple[float, int]:
    if not value.strip():
        return 0.0, 0
    try:
        score = float(value)
    except ValueError as exc:
        raise ValueError(f"CSV line {line}: invalid {field}") from exc
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"CSV line {line}: {field} must be in [0,1]")
    return score, 1


def read_external_csv(path: str | Path, image_dim: int, clinical_dim: int) -> FusionDataset:
    """Safely convert aligned, pseudonymous CSV output into a validated NPZ-ready dataset."""
    if not isinstance(image_dim, int) or not isinstance(clinical_dim, int) or min(image_dim, clinical_dim) <= 0:
        raise ValueError("Both feature dimensions must be positive integers")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV not found: {source}")
    fields = list(FusionDataset.__dataclass_fields__)
    rows: dict[str, list] = {name: [] for name in fields}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not _REQUIRED.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must include: {sorted(_REQUIRED)}")
        for line, record in enumerate(reader, start=2):
            case = (record.get("case_id") or "").strip()
            patient = (record.get("patient_id") or "").strip()
            if not case or not patient:
                raise ValueError(f"CSV line {line}: case_id and patient_id are mandatory")
            i_ok = _flag(record["image_available"] or "", "image_available", line)
            c_ok = _flag(record["clinical_available"] or "", "clinical_available", line)
            iv, im = _vector(record["image_features"] or "", image_dim, "image_features", line)
            cv, cm = _vector(record["clinical_features"] or "", clinical_dim, "clinical_features", line)
            ip, ipm = _prob(record["image_probability"] or "", "image_probability", line)
            cp, cpm = _prob(record["clinical_probability"] or "", "clinical_probability", line)
            if i_ok != bool(im or ipm) or c_ok != bool(cm or cpm):
                raise ValueError(f"CSV line {line}: availability contradicts feature/prediction fields")
            if i_ok and not (record["image_model_version"] or "").strip():
                raise ValueError(f"CSV line {line}: image_model_version required")
            if c_ok and not (record["clinical_model_version"] or "").strip():
                raise ValueError(f"CSV line {line}: clinical_model_version required")
            label_str = (record["label"] or "").strip()
            if label_str not in ("", "0", "1"):
                raise ValueError(f"CSV line {line}: label must be 0, 1 or empty")
            parsed = dict(case_ids=case, patient_ids=patient,
                          labels=-1 if label_str == "" else int(label_str),
                          image_features=iv, clinical_features=cv,
                          image_mask=im, clinical_mask=cm,
                          image_probability=ip, clinical_probability=cp,
                          image_pred_mask=ipm, clinical_pred_mask=cpm)
            for name in fields:
                rows[name].append(parsed[name])
    if not rows["labels"]:
        raise ValueError("External CSV has no records")
    kwargs = {name: np.array(values, dtype=("float32" if "features" in name or
                    "probability" in name else "int8" if name.endswith("mask") or name == "labels"
                    else str)) for name, values in rows.items()}
    return FusionDataset(**kwargs).validate()
