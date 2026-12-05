"""Tiny but complete end-to-end run: baseline -> model -> report -> inference."""
from __future__ import annotations
import csv
import json
import numpy as np
import pytest
from researcher07.config import ExperimentConfig
from researcher07.contracts.schema import FusionDataset
from researcher07.training.experiment import run_experiment
from researcher07.cli import predict_checkpoint


def test_end_to_end_synthetic_report_and_checkpoint(tmp_path):
    cfg = ExperimentConfig(n_patients=100, image_dim=8, clinical_dim=6,
        seeds=(13,), epochs=2, patience=2, hidden_dim=12, threads=2)
    target = tmp_path / "output"
    summary = run_experiment(cfg, target)
    assert summary["clinical_validated"] is False
    assert len(summary["models"]) == 7
    assert (target / "reports" / "test_metrics.csv").exists()
    assert (target / "reports" / "missingness_metrics.csv").exists()
    for filename in ("roc.png", "pr.png", "calibration.png", "ablation_auroc.png",
                     "model_coverage.png", "gate_weights.png"):
        assert (target / "figures" / filename).stat().st_size > 1000
    dataset = FusionDataset.load(target / "synthetic_data.npz")
    checkpoint = target / "checkpoints" / "seed_13" / "proposed.json"
    result = predict_checkpoint(checkpoint, dataset, tmp_path / "predictions.csv")
    assert result["records"] == len(dataset.labels)
    assert result["scored"] <= result["records"]
    with (tmp_path / "predictions.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(dataset.labels)
    with (target / "reports" / "validation_disclaimer.json").open() as f:
        disclaimer = json.load(f)
    assert disclaimer["clinical_validated"] is False
