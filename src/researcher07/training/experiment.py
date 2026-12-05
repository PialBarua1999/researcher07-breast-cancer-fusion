"""End-to-end baseline, ablation, calibration, missingness, artifact pipeline."""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
from researcher07.config import ExperimentConfig
from researcher07.contracts.schema import FusionDataset
from researcher07.data.synthetic import generate_synthetic, patient_splits
from researcher07.evaluation.calibration import TemperatureCalibrator
from researcher07.evaluation.metrics import binary_metrics, missingness_metrics
from researcher07.evaluation.plots import comparison_plot, gate_plot, probability_plots
from researcher07.models.fusion import FusionNet, MODEL_NAMES
from researcher07.models.late import late_fusion
from researcher07.training.preprocessing import ModalityNormalizer
from researcher07.training.trainer import fit_model, predict_model, set_seed

ALL_MODELS = ("late",) + MODEL_NAMES


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write empty metric CSV")
    keys = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def patient_bootstrap_ci(dataset: FusionDataset, scores: np.ndarray, seed: int,
                         iterations: int = 150) -> dict:
    """95% patient-cluster bootstrap AUROC interval on the held-out test set.

    A bootstrap interval on tiny synthetic samples is illustrative only.
    """
    from sklearn.metrics import roc_auc_score
    unique = np.unique(dataset.patient_ids)
    rng = np.random.default_rng(seed + 10_000)
    indexes = {pid: np.flatnonzero(dataset.patient_ids == pid) for pid in unique}
    estimates = []
    for _ in range(iterations):
        selected_patients = rng.choice(unique, size=len(unique), replace=True)
        selected_cases = np.concatenate([indexes[p] for p in selected_patients])
        valid = np.isfinite(scores[selected_cases]) & (dataset.labels[selected_cases] >= 0)
        y = dataset.labels[selected_cases][valid]
        p = scores[selected_cases][valid]
        if len(np.unique(y)) == 2:
            estimates.append(float(roc_auc_score(y, p)))
    if len(estimates) < 20:
        return {"auroc_ci_low": None, "auroc_ci_high": None,
                "valid_bootstrap_draws": len(estimates)}
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {"auroc_ci_low": float(low), "auroc_ci_high": float(high),
            "valid_bootstrap_draws": len(estimates)}


def run_experiment(config: ExperimentConfig, out: str | Path,
                   dataset_path: str | Path | None = None) -> dict:
    """Execute every research phase with disjoint train/val/cal/test partitions.

    Real data must first be aligned/exported through the validated CSV adapter.
    Synthetic data are explicitly labeled as engineering tests, not evidence.
    """
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    source = "SYNTHETIC ENGINEERING TEST" if dataset_path is None else "EXTERNAL DATA - VALIDATION REQUIRED"
    _json(root / "config_resolved.json", config.to_dict())
    environment = {"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "platform": platform.platform(),
                   "source": source, "researcher06": "reference calibrator only; external model not supplied"}
    _json(root / "environment.json", environment)
    rows: list[dict] = []
    missing_rows: list[dict] = []
    training_rows: list[dict] = []
    first_seed_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    first_seed_gates: tuple[np.ndarray, np.ndarray] | None = None
    first_test_labels: np.ndarray | None = None
    for seed_idx, seed in enumerate(config.seeds):
        set_seed(seed, config.threads)
        data = (generate_synthetic(config, seed) if dataset_path is None
                else FusionDataset.load(dataset_path))
        if (data.labels < 0).any():
            raise ValueError("Training/evaluation requires all case labels; -1 only for inference")
        if seed_idx == 0 and dataset_path is None:
            data.save(root / "synthetic_data.npz")
        indexes = patient_splits(data, seed)
        _json(root / f"splits_seed_{seed}.json",
              {name: {"case_ids": data.case_ids[idx].tolist(),
                      "patient_ids": sorted(set(data.patient_ids[idx]))}
               for name, idx in indexes.items()})
        raw = {name: data.subset(idx) for name, idx in indexes.items()}
        normalizer = ModalityNormalizer.fit(raw["train"])
        path = root / "checkpoints" / f"seed_{seed}"
        normalizer.save(path / "normalizer.npz")
        parts = {name: normalizer.transform(piece) for name, piece in raw.items()}
        if first_test_labels is None:
            first_test_labels = raw["test"].labels.copy()
        for mode in ALL_MODELS:
            if mode == "late":
                cal_p, cal_valid, _ = late_fusion(raw["cal"])
                test_p, test_valid, test_gates = late_fusion(raw["test"])
                start_inference = time.perf_counter()
                for _ in range(5):
                    late_fusion(raw["test"])
                test_elapsed_ms = 1000 * (time.perf_counter() - start_inference) / 5
                train_stats: dict = {"best_epoch": None, "val_loss": None,
                                     "train_eligible": None, "val_eligible": None}
            else:
                model = FusionNet(data.image_features.shape[1],
                                  data.clinical_features.shape[1], config.hidden_dim, mode)
                train_stats = fit_model(model, parts["train"], parts["val"], config, seed)
                cal_p, cal_valid, _ = predict_model(model, parts["cal"])
                test_p, test_valid, test_gates = predict_model(model, parts["test"])
                start_inference = time.perf_counter()
                for _ in range(5):
                    predict_model(model, parts["test"])
                test_elapsed_ms = 1000 * (time.perf_counter() - start_inference) / 5
                checkpoint = path / f"{mode}.pt"
                torch.save(model.state_dict(), checkpoint)
            calibration: TemperatureCalibrator | None = None
            calibration_error: str | None = None
            try:
                calibration = TemperatureCalibrator().fit(cal_p, raw["cal"].labels)
            except ValueError as exc:
                calibration_error = str(exc)
            if mode != "late":
                _json(path / f"{mode}.json", {"mode": mode,
                    "image_dim": int(data.image_features.shape[1]),
                    "clinical_dim": int(data.clinical_features.shape[1]),
                    "hidden_dim": config.hidden_dim,
                    "calibration_temperature": calibration.temperature if calibration else None,
                    "calibration_status": "fitted" if calibration else calibration_error,
                    "decision_low": config.decision_low, "decision_high": config.decision_high,
                    "normalizer": "normalizer.npz", "seed": seed,
                    "training": train_stats,
                    "schema_version": "1.0"})
            training_rows.append({"seed": seed, "model": mode,
                                  **train_stats,
                                  "mean_test_pass_ms": test_elapsed_ms,
                                  "mean_test_pass_ms_per_case": test_elapsed_ms / len(raw["test"].labels),
                                  "calibration":
                                  "fitted" if calibration else f"skipped: {calibration_error}"})
            predictions = {"raw": test_p}
            if calibration is not None:
                predictions["calibrated"] = calibration.transform(test_p)
            for stage, p in predictions.items():
                report = binary_metrics(raw["test"].labels, p,
                                        config.decision_low, config.decision_high)
                ci = patient_bootstrap_ci(raw["test"], p, seed)
                rows.append({"seed": seed, "model": mode, "stage": stage,
                             **report, **ci})
                subgroup = missingness_metrics(raw["test"].labels, p,
                    raw["test"].image_mask if mode != "late" else raw["test"].image_pred_mask,
                    raw["test"].clinical_mask if mode != "late" else raw["test"].clinical_pred_mask,
                    config.decision_low, config.decision_high)
                for pattern, subreport in subgroup.items():
                    missing_rows.append({"seed": seed, "model": mode,
                                         "stage": stage, "missingness_pattern": pattern,
                                         **subreport})
            if seed_idx == 0:
                first_seed_predictions[mode] = (test_p, test_valid)
                if mode == "proposed":
                    first_seed_gates = (test_gates, test_valid)
        _json(root / "reports" / f"dataset_counts_seed_{seed}.json",
              {"total_cases": len(data.labels), "total_patients": len(np.unique(data.patient_ids)),
               "splits": {name: {"cases": len(idx),
                                 "patients": len(np.unique(data.patient_ids[idx]))}
                          for name, idx in indexes.items()}})
    _csv(root / "reports" / "test_metrics.csv", rows)
    _csv(root / "reports" / "missingness_metrics.csv", missing_rows)
    _csv(root / "reports" / "training_metrics.csv", training_rows)
    summary = []
    for mode in ALL_MODELS:
        for stage in ("raw", "calibrated"):
            matches = [r for r in rows if r["model"] == mode and r["stage"] == stage]
            if not matches:
                continue
            item: dict = {"model": mode, "stage": stage, "seeds": len(matches)}
            for metric in ("auroc", "auprc", "sensitivity", "specificity", "brier", "ece",
                           "coverage", "selective_coverage"):
                vals = [r[metric] for r in matches if r[metric] is not None]
                item[f"{metric}_mean"] = float(np.mean(vals)) if vals else None
                item[f"{metric}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            summary.append(item)
    _csv(root / "reports" / "comparison_summary.csv", summary)
    _json(root / "reports" / "comparison_summary.json", summary)
    _json(root / "reports" / "validation_disclaimer.json", {
        "source": source,
        "clinical_validated": False,
        "external_researcher05_model_loaded": False,
        "external_researcher06_model_loaded": False,
        "note": "Upstream predictions/features are imported, not original upstream weights. "
                "Internal reference calibration is not researcher 06's implementation. "
                "External data still require provenance, consent and protocol audit."
    })
    figdir = root / "figures"
    comparison_plot(rows, figdir, source)
    if first_test_labels is not None:
        probability_plots(first_seed_predictions, first_test_labels, figdir, source)
    if first_seed_gates is not None:
        gate_plot(*first_seed_gates, figdir, source)
    return {"source": source, "results": len(rows), "models": list(ALL_MODELS),
            "seeds": list(config.seeds), "output": str(root),
            "clinical_validated": False}
