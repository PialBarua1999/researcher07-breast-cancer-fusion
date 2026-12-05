"""Fixed synthetic cohort and controlled, explicitly masked data perturbations."""
from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np

from researcher07.contracts.schema import FusionDataset
from researcher07.data.synthetic import generate_synthetic
from researcher07.v2.config import V2Config


def cohort_fingerprint(dataset: FusionDataset) -> str:
    """SHA-256 over exact aligned array values, dtypes, shapes, and field names.

    A fingerprint verifies identity; it is *not* privacy protection for real data.
    """
    dataset.validate()
    digest = hashlib.sha256()
    for name in dataset.__dataclass_fields__:
        array = np.ascontiguousarray(getattr(dataset, name))
        digest.update(name.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def apply_availability(dataset: FusionDataset, image_mask: np.ndarray,
                       clinical_mask: np.ndarray) -> FusionDataset:
    """Additional masking only: cannot restore a truly absent real modality.

    Apply feature and prediction masks consistently and zero all removed values.
    """
    dataset.validate()
    n = len(dataset.labels)
    im = np.asarray(image_mask)
    cm = np.asarray(clinical_mask)
    if im.shape != (n,) or cm.shape != (n,):
        raise ValueError("Availability arrays must match the case count")
    if not np.isin(im, [0, 1]).all() or not np.isin(cm, [0, 1]).all():
        raise ValueError("Availability arrays must be binary")
    im = (im.astype(bool) & dataset.image_mask.astype(bool)).astype("int8")
    cm = (cm.astype(bool) & dataset.clinical_mask.astype(bool)).astype("int8")
    kwargs = {key: getattr(dataset, key).copy() for key in dataset.__dataclass_fields__}
    kwargs["image_mask"] = im
    kwargs["clinical_mask"] = cm
    kwargs["image_pred_mask"] = (
        dataset.image_pred_mask.astype(bool) & np.asarray(image_mask).astype(bool)
    ).astype("int8")
    kwargs["clinical_pred_mask"] = (
        dataset.clinical_pred_mask.astype(bool) & np.asarray(clinical_mask).astype(bool)
    ).astype("int8")
    for feature, mask in (("image_features", im), ("clinical_features", cm)):
        kwargs[feature][mask == 0] = 0
    for probability, mask in (("image_probability", kwargs["image_pred_mask"]),
                              ("clinical_probability", kwargs["clinical_pred_mask"])):
        kwargs[probability][mask == 0] = 0
    return FusionDataset(**kwargs).validate()


def fixed_synthetic_pair(config: V2Config) -> tuple[FusionDataset, FusionDataset]:
    """Build one underlying complete synthetic cohort, then one observed cohort.

    The complete cohort is a SYNTHETIC counterfactual for controlled stress only.
    Neither-available samples are preserved (never artificially reinstated).
    """
    complete_cfg = replace(config, missing_image_rate=0.0, missing_clinical_rate=0.0)
    complete = generate_synthetic(complete_cfg, config.dataset_seed)
    rng = np.random.default_rng(config.dataset_seed + 10_001)
    n = len(complete.labels)
    im = rng.random(n) >= config.missing_image_rate
    cm = rng.random(n) >= config.missing_clinical_rate
    observed = apply_availability(complete, im.astype("int8"), cm.astype("int8"))
    return complete, observed


def stress_cases(reference: FusionDataset, seed: int,
                 rates: tuple[float, ...]) -> dict[str, FusionDataset]:
    """Create all patterns on IDENTICAL cases, plus nested clinical dropout rates.

    Real-data reference never regains naturally absent features. For synthetic
    tests, pass the complete cohort as a controlled counterfactual reference.
    """
    reference.validate()
    n = len(reference.labels)
    ones = np.ones(n, dtype="int8")
    zero = np.zeros(n, dtype="int8")
    output = {
        "available_reference": apply_availability(reference, ones, ones),
        "image_only_forced": apply_availability(reference, ones, zero),
        "clinical_only_forced": apply_availability(reference, zero, ones),
        "neither_available_forced": apply_availability(reference, zero, zero),
    }
    rng = np.random.default_rng(seed)
    # Reuse one set of random draws so the dropped subsets are nested by rate.
    u = rng.random(n)
    for rate in rates:
        tag = f"clinical_drop_{round(float(rate) * 100):03d}pct"
        output[tag] = apply_availability(reference, ones, (u >= rate).astype("int8"))
    return output


def assert_split_integrity(dataset: FusionDataset, splits: dict[str, np.ndarray]) -> None:
    """Reject overlapping patient/case assignments, unassigned records, empty sets."""
    required = ("train", "val", "cal", "test")
    if set(splits) != set(required):
        raise ValueError("Four train/val/cal/test partitions required")
    cases_seen: set[str] = set()
    patients_seen: set[str] = set()
    for name in required:
        idx = np.asarray(splits[name])
        if idx.ndim != 1 or len(idx) == 0 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"Invalid or empty partition: {name}")
        if (idx < 0).any() or (idx >= len(dataset.labels)).any():
            raise ValueError(f"Out of range partition: {name}")
        cases = set(map(str, dataset.case_ids[idx]))
        patients = set(map(str, dataset.patient_ids[idx]))
        if len(cases) != len(idx) or cases_seen & cases:
            raise ValueError(f"Duplicate or overlapping cases in {name}")
        if patients_seen & patients:
            raise ValueError(f"Patient leakage into {name}")
        cases_seen.update(cases)
        patients_seen.update(patients)
    if len(cases_seen) != len(dataset.labels):
        raise ValueError("Split does not cover all cases exactly once")
