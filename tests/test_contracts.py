"""Contracts, leakage boundaries and deliberately invalid inputs."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest
from researcher07.config import ExperimentConfig
from researcher07.contracts.schema import FusionDataset
from researcher07.data.synthetic import generate_synthetic, patient_splits
from researcher07.training.preprocessing import ModalityNormalizer


def cfg() -> ExperimentConfig:
    return ExperimentConfig(n_patients=100, image_dim=8, clinical_dim=6,
                            seeds=(13,), epochs=2, hidden_dim=12)


def test_deterministic_generator_and_safe_roundtrip(tmp_path):
    a, b = generate_synthetic(cfg(), 13), generate_synthetic(cfg(), 13)
    np.testing.assert_array_equal(a.image_features, b.image_features)
    path = tmp_path / "sample.npz"
    a.save(path)
    x = FusionDataset.load(path)
    np.testing.assert_array_equal(a.labels, x.labels)
    assert len(np.unique(x.patient_ids)) == 100


def test_patient_splits_have_no_overlap():
    ds = generate_synthetic(cfg(), 13)
    splits = patient_splits(ds, 13)
    patient_sets = {k: set(ds.patient_ids[v]) for k, v in splits.items()}
    assert all(not patient_sets[a] & patient_sets[b]
               for a in patient_sets for b in patient_sets if a != b)
    assert sum(len(x) for x in splits.values()) == len(ds.labels)
    assert all(len(np.unique(ds.labels[v])) == 2 for v in splits.values())


def test_validation_rejects_nonfinite_features():
    ds = generate_synthetic(cfg(), 13)
    ds.image_features[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        ds.validate()


def test_validation_rejects_case_id_duplicate():
    ds = generate_synthetic(cfg(), 13)
    ds.case_ids[1] = ds.case_ids[0]
    with pytest.raises(ValueError, match="Duplicate"):
        ds.validate()


def test_train_only_normalizer_and_masked_zero():
    ds = generate_synthetic(cfg(), 13)
    splits = patient_splits(ds, 13)
    norm = ModalityNormalizer.fit(ds.subset(splits["train"]))
    validation = norm.transform(ds.subset(splits["val"]))
    assert np.all(validation.clinical_features[validation.clinical_mask == 0] == 0)
    assert np.all(validation.image_features[validation.image_mask == 0] == 0)
    assert np.isfinite(validation.image_features).all()


def test_missingness_config_invalid():
    with pytest.raises(ValueError, match="missing_image_rate"):
        replace(cfg(), missing_image_rate=1.0)


def test_mixed_lesions_from_same_patient_stay_together():
    ds = generate_synthetic(cfg(), 13)
    patient, counts = np.unique(ds.patient_ids, return_counts=True)
    mixed = patient[np.where(counts > 1)[0][0]]
    indices = np.where(ds.patient_ids == mixed)[0]
    ds.labels[indices[0]] = 0
    ds.labels[indices[1]] = 1
    splits = patient_splits(ds, 13)
    matching = [name for name, idx in splits.items() if set(indices).issubset(set(idx))]
    assert len(matching) == 1
