"""Fusion, gate arithmetic, missingness and calibration invariants."""
from __future__ import annotations
import numpy as np
import pytest
import torch
from researcher07.config import ExperimentConfig
from researcher07.data.synthetic import generate_synthetic
from researcher07.models.fusion import FusionNet
from researcher07.models.late import late_fusion
from researcher07.training.trainer import eligible, modality_dropout, predict_model
from researcher07.evaluation.calibration import TemperatureCalibrator, RiskAwareDecision
from researcher07.evaluation.metrics import binary_metrics


def fixture_data():
    return generate_synthetic(ExperimentConfig(n_patients=100, image_dim=8,
        clinical_dim=6, seeds=(13,), epochs=2), 13)


def test_gated_weights_sum_and_masking():
    model = FusionNet(8, 6, 12, "proposed")
    image = torch.randn(4, 8)
    clinical = torch.randn(4, 6)
    im = torch.tensor([1., 1., 0., 0.])
    cm = torch.tensor([1., 0., 1., 0.])
    out, gate = model(image, clinical, im, cm)
    assert out.shape == (4,)
    torch.testing.assert_close(gate[:3].sum(dim=1), torch.ones(3))
    assert gate[1].tolist() == [1.0, 0.0]
    assert gate[2].tolist() == [0.0, 1.0]
    assert gate[3].tolist() == [0.0, 0.0]


def test_late_modality_fallback_and_both_missing():
    ds = fixture_data()
    ds.image_pred_mask[:3] = [1, 0, 0]
    ds.clinical_pred_mask[:3] = [0, 1, 0]
    ds.image_probability[1:3] = 0
    ds.clinical_probability[0] = 0
    ds.clinical_probability[2] = 0
    p, valid, gates = late_fusion(ds)
    assert valid[:3].tolist() == [True, True, False]
    assert np.isnan(p[2])
    assert gates[0].tolist() == [1., 0.]
    assert gates[1].tolist() == [0., 1.]


def test_dropout_cannot_invent_missing_and_preserves_one():
    generator = torch.Generator().manual_seed(99)
    im, cm = torch.tensor([1., 1., 0.]), torch.tensor([1., 0., 1.])
    for _ in range(20):
        ai, ac = modality_dropout(im, cm, 0.9, generator)
        assert ((ai + ac) > 0).all()
        assert ai[2] == 0 and ac[1] == 0


def test_baselines_abstain_on_missing_features():
    ds = fixture_data()
    ds.image_features[0] = 0
    ds.image_mask[0] = 0
    assert not eligible(ds, "image_only")[0]
    net = FusionNet(8, 6, 12, "image_only")
    scores, valid, gate = predict_model(net, ds)
    assert np.isnan(scores[0]) and not valid[0]


def test_calibration_and_risk_decision():
    scores = np.array([0.1, 0.2, 0.7, 0.8, 0.11, 0.89, 0.3, 0.65, np.nan])
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1, -1])
    cal = TemperatureCalibrator().fit(scores, labels)
    out = cal.transform(scores)
    assert np.isnan(out[-1])
    assert 0 < cal.temperature < 21
    assert out[0] < out[3]
    decisions = RiskAwareDecision().decide(np.array([0.1, 0.5, 0.9, np.nan]))
    assert decisions.tolist() == [0, -1, 1, -1]


def test_metrics_undefined_auc_and_coverage():
    report = binary_metrics(np.array([0, 0, 0]), np.array([0.1, np.nan, 0.2]))
    assert report["auroc"] is None
    assert report["n_evaluated"] == 2
    assert report["coverage"] == pytest.approx(2 / 3)
