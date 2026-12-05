"""Real-file interoperability including prediction-only case rows."""
from __future__ import annotations
import csv
import pytest
from researcher07.data.adapters import read_external_csv

HEAD = ["case_id", "patient_id", "label", "image_available", "clinical_available",
        "image_features", "clinical_features", "image_probability", "clinical_probability",
        "image_model_version", "clinical_model_version"]


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEAD)
        w.writeheader()
        w.writerow(data)


def basic():
    return {"case_id": "CASE-01", "patient_id": "PAT-01", "label": "1",
            "image_available": "1", "clinical_available": "1",
            "image_features": "[0.3,0.4]", "clinical_features": "[0.9,0.2]",
            "image_probability": "0.9", "clinical_probability": "0.8",
            "image_model_version": "5a", "clinical_model_version": "5b"}


def test_dual_features_and_predictions(tmp_path):
    p = tmp_path / "input.csv"
    write(p, basic())
    obj = read_external_csv(p, 2, 2)
    assert obj.image_mask.tolist() == [1]
    assert obj.clinical_pred_mask.tolist() == [1]
    assert obj.labels.tolist() == [1]


def test_prediction_only_is_valid_for_late_fusion(tmp_path):
    p = tmp_path / "prediction_only.csv"
    row = basic()
    row["image_features"] = ""
    row["clinical_features"] = ""
    write(p, row)
    obj = read_external_csv(p, 2, 2)
    assert obj.image_mask.tolist() == [0]
    assert obj.image_pred_mask.tolist() == [1]


def test_reject_fake_availability(tmp_path):
    p = tmp_path / "bad.csv"
    row = basic()
    row["image_available"] = "0"
    write(p, row)
    with pytest.raises(ValueError, match="availability contradicts"):
        read_external_csv(p, 2, 2)


def test_reject_infinite_probability(tmp_path):
    p = tmp_path / "bad.csv"
    row = basic()
    row["clinical_probability"] = "inf"
    write(p, row)
    with pytest.raises(ValueError, match="must be in"):
        read_external_csv(p, 2, 2)
