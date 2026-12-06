"""Clearly labeled engineering-only data: never evidence of clinical efficacy."""
from __future__ import annotations

import numpy as np
from researcher07.config import ExperimentConfig
from researcher07.contracts.schema import FusionDataset


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def generate_synthetic(config: ExperimentConfig, seed: int) -> FusionDataset:
    """Create paired synthetic features and predictions from noisy latent signal.

    Predictions are functions of *observed features*, not copied from labels.
    This is a controlled engineering fixture, not a biomedical data simulator.
    """
    rng = np.random.default_rng(seed)
    n = config.n_patients
    labels_patient = rng.binomial(1, 0.40, size=n)
    if len(np.unique(labels_patient)) != 2:
        raise ValueError("Synthetic sample lacks both labels; increase n_patients")
    rep = rng.choice([1, 2], size=n, p=[0.7, 0.3])
    patient_indices = np.repeat(np.arange(n), rep)
    case_local = np.concatenate([np.arange(k) for k in rep])
    size = len(patient_indices)
    y = labels_patient[patient_indices]
    latent = (2 * labels_patient - 1) + rng.normal(0, 0.55, n)
    signals = latent[patient_indices]
    wi = np.zeros(config.image_dim, dtype=float)
    wc = np.zeros(config.clinical_dim, dtype=float)
    wi[:min(4, len(wi))] = np.linspace(1.0, 0.55, min(4, len(wi)))
    wc[:min(3, len(wc))] = np.linspace(0.75, 0.35, min(3, len(wc)))
    image = (signals[:, None] * wi + rng.normal(0, 1.0, (size, len(wi)))).astype("float32")
    clinical = (signals[:, None] * wc + rng.normal(0, 1.25, (size, len(wc)))).astype("float32")
    # A score from noisy features: no direct access to the ground-truth label.
    i_scores = (image @ wi / max(float(wi @ wi), 1e-8) +
                rng.normal(0, 0.45, size)).astype("float32")
    c_scores = (clinical @ wc / max(float(wc @ wc), 1e-8) +
                rng.normal(0, 0.65, size)).astype("float32")
    ip = _sigmoid(i_scores).astype("float32")
    cp = _sigmoid(c_scores).astype("float32")
    im = (rng.random(size) >= config.missing_image_rate).astype("int8")
    cm = (rng.random(size) >= config.missing_clinical_rate).astype("int8")
    # A valid single-modality fallback is retained in the default test fixture.
    both_absent = (im == 0) & (cm == 0)
    im[both_absent] = 1
    image[im == 0] = 0
    clinical[cm == 0] = 0
    ip[im == 0] = 0
    cp[cm == 0] = 0
    return FusionDataset(
        case_ids=np.array([f"SYN-{seed}-{i:05d}-{j}" for i, j in zip(patient_indices, case_local)]),
        patient_ids=np.array([f"SYN-P-{seed}-{i:05d}" for i in patient_indices]),
        labels=y.astype("int8"), image_features=image,
        clinical_features=clinical, image_mask=im, clinical_mask=cm,
        image_probability=ip, clinical_probability=cp,
        image_pred_mask=im.copy(), clinical_pred_mask=cm.copy(),
    ).validate()


def patient_splits(dataset: FusionDataset, seed: int) -> dict[str, np.ndarray]:
    """Reproducible *patient-disjoint*, patient-label stratified 65/15/10/10 split.

    A patient with multiple lesion labels is stratified by the presence of
    malignancy, while all that patient's cases stay in the same split.
    """
    dataset.validate()
    if (dataset.labels < 0).any():
        raise ValueError("Ground truth is required to construct supervised splits")
    unique, inverse = np.unique(dataset.patient_ids, return_inverse=True)
    patient_y = np.zeros(len(unique), dtype=int)
    for i in range(len(unique)):
        values = np.unique(dataset.labels[inverse == i])
        patient_y[i] = int(values.max())
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {name: [] for name in ("train", "val", "cal", "test")}
    for cls in (0, 1):
        inds = np.where(patient_y == cls)[0]
        if len(inds) < 8:
            raise ValueError(f"Need >=8 unique patients of class {cls} for four-way stratification")
        rng.shuffle(inds)
        a = int(0.65 * len(inds))
        b = int(0.80 * len(inds))
        c = int(0.90 * len(inds))
        for name, segment in zip(groups, (inds[:a], inds[a:b], inds[b:c], inds[c:])):
            groups[name].extend(segment.tolist())
    result = {name: np.where(np.isin(inverse, values))[0] for name, values in groups.items()}
    patient_sets = {name: set(dataset.patient_ids[idx]) for name, idx in result.items()}
    for a in patient_sets:
        for b in patient_sets:
            if a != b and patient_sets[a] & patient_sets[b]:
                raise AssertionError("Patient-level data leakage detected")
    if sum(map(len, result.values())) != len(dataset.labels):
        raise AssertionError("Unassigned cases in split")
    if any(len(idx) == 0 for idx in result.values()):
        raise ValueError("Empty split: increase sample size")
    return result
