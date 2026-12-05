"""V2 independent-seed, missingness, threshold, fairness and integration tests."""
from __future__ import annotations

from dataclasses import replace
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from researcher07.data.synthetic import patient_splits
from researcher07.models.fusion import FusionNet
from researcher07.training.trainer import predict_model, set_seed
from researcher07.v2.config import V2Config, load_v2_config
from researcher07.v2.data import (
    apply_availability, assert_split_integrity, cohort_fingerprint,
    fixed_synthetic_pair, stress_cases,
)
from researcher07.v2.run import run_v2
from researcher07.v2.threshold import evaluate_at_threshold, select_validation_threshold


@pytest.fixture
def cfg():
    return V2Config(n_patients=100, image_dim=8, clinical_dim=6, hidden_dim=12,
                    epochs=2, patience=2, batch_size=32, seeds=(13, 29),
                    dataset_seed=7, split_seed=1013, threads=2)


def test_fixed_cohort_independent_of_training_seed(cfg):
    full, observed = fixed_synthetic_pair(cfg)
    assert cohort_fingerprint(full) != cohort_fingerprint(observed)
    alternate = replace(cfg, seeds=(101, 102, 103))
    full2, observed2 = fixed_synthetic_pair(alternate)
    assert cohort_fingerprint(full) == cohort_fingerprint(full2)
    assert cohort_fingerprint(observed) == cohort_fingerprint(observed2)
    a = patient_splits(observed, cfg.split_seed)
    b = patient_splits(observed2, alternate.split_seed)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert_split_integrity(observed, a)


def test_masking_keeps_both_absent_and_never_invents_data(cfg):
    complete, observed = fixed_synthetic_pair(cfg)
    n = len(observed.labels)
    none = apply_availability(observed, np.zeros(n), np.zeros(n))
    assert (none.image_mask == 0).all() and (none.clinical_mask == 0).all()
    assert np.count_nonzero(none.image_features) == 0
    assert np.count_nonzero(none.clinical_features) == 0
    assert np.count_nonzero(none.image_probability) == 0
    assert np.count_nonzero(none.clinical_probability) == 0
    model = FusionNet(cfg.image_dim, cfg.clinical_dim, cfg.hidden_dim, "proposed")
    p, valid, gates = predict_model(model, none)
    assert valid.sum() == 0 and np.isnan(p).all() and not gates.any()
    # Trying to force every modality present must NOT unmask missing input.
    attempted_restore = apply_availability(observed, np.ones(n), np.ones(n))
    np.testing.assert_array_equal(attempted_restore.image_mask, observed.image_mask)
    np.testing.assert_array_equal(attempted_restore.clinical_mask, observed.clinical_mask)
    assert np.any((complete.image_mask == 1) & (observed.image_mask == 0))


def test_masking_validates_shape_and_binary(cfg):
    _, observed = fixed_synthetic_pair(cfg)
    n = len(observed.labels)
    with pytest.raises(ValueError, match="must match"):
        apply_availability(observed, np.zeros(n - 1), np.zeros(n))
    with pytest.raises(ValueError, match="binary"):
        apply_availability(observed, np.full(n, 2), np.ones(n))


def test_stress_cases_same_identifiers_nested_dropouts(cfg):
    full, _ = fixed_synthetic_pair(cfg)
    stress = stress_cases(full, cfg.stress_seed, cfg.stress_rates)
    for data in stress.values():
        np.testing.assert_array_equal(data.case_ids, full.case_ids)
        np.testing.assert_array_equal(data.labels, full.labels)
        assert len(data.labels) == len(full.labels)
    assert np.count_nonzero(stress["neither_available_forced"].clinical_mask) == 0
    assert np.count_nonzero(stress["neither_available_forced"].image_mask) == 0
    assert np.count_nonzero(stress["clinical_drop_100pct"].clinical_mask) == 0
    assert np.count_nonzero(stress["clinical_drop_000pct"].clinical_mask) == len(full.labels)
    a = stress["clinical_drop_025pct"].clinical_mask
    b = stress["clinical_drop_050pct"].clinical_mask
    assert not np.any((a == 0) & (b == 1))


def test_patient_overlap_is_rejected(cfg):
    _, observed = fixed_synthetic_pair(cfg)
    splits = patient_splits(observed, cfg.split_seed)
    assert_split_integrity(observed, splits)
    compromised = {key: value.copy() for key, value in splits.items()}
    compromised["test"][0] = compromised["train"][0]
    with pytest.raises(ValueError):
        assert_split_integrity(observed, compromised)


def test_model_initialization_reproducible_and_shared_between_gates(cfg):
    set_seed(13, threads=2)
    gated = FusionNet(cfg.image_dim, cfg.clinical_dim, cfg.hidden_dim, "gated")
    set_seed(13, threads=2)
    proposed = FusionNet(cfg.image_dim, cfg.clinical_dim, cfg.hidden_dim, "proposed")
    assert gated.state_dict().keys() == proposed.state_dict().keys()
    for key in gated.state_dict():
        torch.testing.assert_close(gated.state_dict()[key], proposed.state_dict()[key])


def test_validation_threshold_never_needs_test_labels():
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.6, 0.4, 0.7, 0.3, 0.2, 0.1])
    threshold = select_validation_threshold(truth, prob, 0.75)
    assert threshold["achieved_val_sensitivity"] >= 0.75
    assert threshold["threshold"] == pytest.approx(0.6)
    result = evaluate_at_threshold(truth, prob, threshold["threshold"])
    assert result["test_false_negatives"] == 1
    assert result["test_false_positives"] == 1


def test_threshold_undefined_with_single_class():
    threshold = select_validation_threshold(np.array([0, 0]), np.array([0.2, 0.3]), .9)
    assert threshold["threshold"] is None
    assert "both classes" in threshold["warning"]


def test_v2_configuration_rejects_bad_settings(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("experiment_v2:\n  unexpected: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        load_v2_config(path)
    with pytest.raises(ValueError, match="stress_rates"):
        V2Config(stress_rates=(0.2, 1.1))
    with pytest.raises(ValueError, match="split_seed"):
        V2Config(split_seed=-1)


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_v2_end_to_end_fairness_stress_reports(tmp_path, cfg):
    destination = tmp_path / "v2"
    result = run_v2(cfg, destination)
    assert result["clinical_validated"] is False
    assert result["test_rows"] == 28
    assert result["stress_rows"] == 7 * 2 * 10
    with (destination / "protocol_manifest.json").open(encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["training_seed_reset_before_each_model"] is True
    assert manifest["test_set_used_for_selection"] is False
    assert manifest["observed_dataset_sha256"] == result["dataset_sha256"]
    splits = json.loads((destination / "splits_fixed.json").read_text())
    patient_sets = [set(splits[s]["patient_ids"]) for s in ("train", "val", "cal", "test")]
    assert sum(map(len, patient_sets)) == len(set.union(*patient_sets))
    paired = _read(destination / "reports" / "paired_complete_case_metrics.csv")
    assert len(paired) == 14
    assert len({row["total_labeled"] for row in paired}) == 1
    assert all(row["coverage"] == "1.0" for row in paired)
    stress = _read(destination / "reports" / "stress_metrics.csv")
    neither = [r for r in stress if r["stress_condition"] == "neither_available_forced"]
    assert len(neither) == 14 and all(r["coverage"] == "0.0" for r in neither)
    assert all(r["n_evaluated"] == "0" for r in neither)
    ablation = _read(destination / "reports" / "gated_dropout_ablation.csv")
    assert len(ablation) == 4
    assert len(_read(destination / "reports" / "validation_threshold_metrics.csv")) == 14
    for seed in cfg.seeds:
        assert (destination / "checkpoints" / f"seed_{seed}" / "proposed.pt").exists()
    assert (destination / "figures" / "v2_stress_coverage.png").stat().st_size > 1000
    with pytest.raises(FileExistsError):
        run_v2(cfg, destination)
