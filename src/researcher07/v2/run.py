"""V2 pipeline: fixed cases, split, per-model reset, held-out audit and stress.

Runs only synthetic engineering experiments by default. With `dataset_path`,
the supplied cohort is kept fixed but no claim of clinical approval is made.
"""
from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np
import torch

from researcher07.contracts.schema import FusionDataset
from researcher07.data.synthetic import patient_splits
from researcher07.evaluation.calibration import TemperatureCalibrator
from researcher07.evaluation.metrics import binary_metrics, missingness_metrics
from researcher07.evaluation.plots import comparison_plot, gate_plot, probability_plots
from researcher07.models.fusion import FusionNet
from researcher07.models.late import late_fusion
from researcher07.training.experiment import (
    ALL_MODELS, _csv, _json, patient_bootstrap_ci,
)
from researcher07.training.preprocessing import ModalityNormalizer
from researcher07.training.trainer import fit_model, predict_model, set_seed
from researcher07.v2.config import V2Config
from researcher07.v2.data import (
    assert_split_integrity, cohort_fingerprint, fixed_synthetic_pair, stress_cases,
)
from researcher07.v2.threshold import evaluate_at_threshold, select_validation_threshold


def _predict(mode: str, model: FusionNet | None, data: FusionDataset):
    """Predict raw probabilities using exactly one supported evaluation interface."""
    if mode == "late":
        return late_fusion(data)
    if model is None:
        raise RuntimeError(f"Missing fitted model for {mode}")
    return predict_model(model, data)


def _mean_sd(rows: list[dict]) -> list[dict]:
    """Unweighted, across-training-seed mean/sd; not a patient confidence interval."""
    output = []
    for mode in ALL_MODELS:
        for stage in ("raw", "calibrated"):
            group = [row for row in rows if row["model"] == mode and row["stage"] == stage]
            if not group:
                continue
            item = {"model": mode, "stage": stage, "training_seeds": len(group)}
            for metric in ("auroc", "auprc", "sensitivity", "specificity", "brier",
                           "ece", "coverage", "selective_coverage"):
                values = [float(row[metric]) for row in group if row[metric] is not None]
                item[f"{metric}_mean"] = float(np.mean(values)) if values else None
                item[f"{metric}_sd"] = (float(np.std(values, ddof=1))
                                        if len(values) > 1 else None)
            output.append(item)
    return output


def _ablations(rows: list[dict]) -> list[dict]:
    """Paired training seeds and exactly identical test cohort/masks."""
    result = []
    for seed in sorted({int(r["training_seed"]) for r in rows}):
        candidates = {(r["model"], r["stage"]): r for r in rows
                      if r["training_seed"] == seed}
        for stage in ("raw", "calibrated"):
            proposed = candidates.get(("proposed", stage))
            gated = candidates.get(("gated", stage))
            if proposed is None or gated is None:
                continue
            item = {"training_seed": seed, "stage": stage,
                    "comparison": "proposed_dropout_minus_gated_no_dropout"}
            for key in ("auroc", "auprc", "brier", "sensitivity", "specificity",
                        "coverage", "false_negative"):
                a, b = proposed.get(key), gated.get(key)
                item[f"delta_{key}"] = (float(a) - float(b)
                                        if a is not None and b is not None else None)
            result.append(item)
    return result


def run_v2(config: V2Config, out: str | Path,
           dataset_path: str | Path | None = None) -> dict:
    """Execute fixed-cohort seven-arm experiment without altering V1 outputs.

    One cohort and one patient-disjoint split are generated (or loaded) exactly
    once. Each training seed changes only initialization, minibatch order, and
    training-time modality dropout. Every trainable mode re-seeds before
    construction so training order does not leak RNG state across models.

    Stress evaluation is always on the same held-out test case IDs. A complete
    synthetic reference lets controlled patterns make the SAME modality present
    when needed; external inputs never regain an unavailable modality.
    """
    config.__post_init__()
    root = Path(out)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty experiment directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    synthetic = dataset_path is None
    source = ("SYNTHETIC ENGINEERING TEST - FIXED COHORT"
              if synthetic else "EXTERNAL DATA - PROVENANCE AND CLINICAL VALIDATION NOT VERIFIED")
    if synthetic:
        reference, observed = fixed_synthetic_pair(config)
        observed.save(root / "synthetic_observed.npz")
        reference.save(root / "synthetic_complete_reference.npz")
    else:
        observed = FusionDataset.load(dataset_path)
        reference = observed
    if np.any(observed.labels < 0):
        raise ValueError("Every V2 supervised case requires an available label")
    if not np.array_equal(reference.case_ids, observed.case_ids):
        raise AssertionError("Stress reference case alignment failed")
    fingerprint = cohort_fingerprint(observed)
    reference_fingerprint = cohort_fingerprint(reference)
    splits = patient_splits(observed, config.split_seed)
    assert_split_integrity(observed, splits)
    raw = {name: observed.subset(idx) for name, idx in splits.items()}
    test_reference = reference.subset(splits["test"])
    base_test = raw["test"]
    if not np.array_equal(base_test.case_ids, test_reference.case_ids):
        raise AssertionError("Held-out reference and observed cases differ")
    summary_splits = {name: {"case_ids": observed.case_ids[idx].tolist(),
                             "patient_ids": sorted(set(observed.patient_ids[idx]))}
                      for name, idx in splits.items()}
    _json(root / "splits_fixed.json", summary_splits)
    _json(root / "reports" / "dataset_counts.json", {
        "total_cases": int(len(observed.labels)),
        "total_patients": int(len(np.unique(observed.patient_ids))),
        "splits": {name: {"cases": int(len(idx)),
                          "patients": int(len(np.unique(observed.patient_ids[idx]))),
                          "both_absent": int(np.sum((observed.image_mask[idx] == 0)
                                                    & (observed.clinical_mask[idx] == 0)))}
                   for name, idx in splits.items()},
    })
    _json(root / "config_resolved.json", config.to_dict())
    _json(root / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "platform": platform.platform(), "source": source,
    })
    _json(root / "protocol_manifest.json", {
        "protocol_version": "2.0", "source": source,
        "dataset_seed": config.dataset_seed if synthetic else None,
        "split_seed": config.split_seed, "training_seeds": list(config.seeds),
        "stress_seed": config.stress_seed, "observed_dataset_sha256": fingerprint,
        "stress_reference_sha256": reference_fingerprint,
        "fixed_test_case_ids_sha256": __import__("hashlib").sha256(
            "\n".join(map(str, base_test.case_ids)).encode("utf-8")
        ).hexdigest(),
        "normalization_fit": "train only", "threshold_fit": "val only",
        "calibration_fit": "cal only", "all_model_tests": "same held-out test cases",
        "training_seed_reset_before_each_model": True,
        "test_set_used_for_selection": False,
        "reference_is_complete_counterfactual": synthetic,
        "no_clinical_validation": True,
    })
    normalizer = ModalityNormalizer.fit(raw["train"])
    parts = {name: normalizer.transform(piece) for name, piece in raw.items()}
    n_both = (base_test.image_mask == 1) & (base_test.clinical_mask == 1)
    complete_case_idx = np.flatnonzero(n_both)
    if not len(complete_case_idx):
        raise ValueError("Test split contains no both-available cases for paired comparison")
    paired_test = base_test.subset(complete_case_idx)
    paired_features = parts["test"].subset(complete_case_idx)
    stress = stress_cases(test_reference, config.stress_seed, config.stress_rates)
    # Add the naturally observed test cohort explicitly: no synthetic restoration.
    stress["observed_test"] = base_test
    stress_parts = {key: normalizer.transform(value) for key, value in stress.items()}

    test_rows: list[dict] = []
    paired_rows: list[dict] = []
    missing_rows: list[dict] = []
    stress_rows: list[dict] = []
    threshold_rows: list[dict] = []
    training_rows: list[dict] = []
    first_seed_preds = {}
    first_seed_gates = None
    first_seed = config.seeds[0]

    for seed in config.seeds:
        ckpt_dir = root / "checkpoints" / f"seed_{seed}"
        normalizer.save(ckpt_dir / "normalizer.npz")
        for mode in ALL_MODELS:
            # Independent per-model initialization and train RNG, including
            # gated/proposed identical starting weights for controlled ablation.
            set_seed(seed, config.threads)
            model = None
            train_stats = {"best_epoch": None, "val_loss": None,
                           "train_eligible": None, "val_eligible": None}
            if mode != "late":
                model = FusionNet(observed.image_features.shape[1],
                                  observed.clinical_features.shape[1],
                                  config.hidden_dim, mode)
                train_stats = fit_model(model, parts["train"], parts["val"], config, seed)
                torch.save(model.state_dict(), ckpt_dir / f"{mode}.pt")
            cal_scores, _, _ = _predict(mode, model, raw["cal"] if mode == "late" else parts["cal"])
            val_scores, _, _ = _predict(mode, model, raw["val"] if mode == "late" else parts["val"])
            test_scores, _, test_gates = _predict(
                mode, model, base_test if mode == "late" else parts["test"]
            )
            cal = None
            cal_error = None
            try:
                cal = TemperatureCalibrator().fit(cal_scores, raw["cal"].labels)
            except ValueError as exc:
                cal_error = str(exc)
            if mode != "late":
                _json(ckpt_dir / f"{mode}.json", {
                    "mode": mode,
                    "image_dim": int(observed.image_features.shape[1]),
                    "clinical_dim": int(observed.clinical_features.shape[1]),
                    "hidden_dim": config.hidden_dim,
                    "calibration_temperature": cal.temperature if cal else None,
                    "calibration_status": "fitted" if cal else cal_error,
                    "decision_low": config.decision_low,
                    "decision_high": config.decision_high,
                    "normalizer": "normalizer.npz",
                    "seed": seed, "training": train_stats,
                    "schema_version": "1.0", "protocol_version": "2.0",
                    "cohort_fingerprint": fingerprint,
                    "split_seed": config.split_seed,
                })
            training_rows.append({"training_seed": seed, "model": mode, **train_stats,
                                  "calibration_status": "fitted" if cal else str(cal_error)})
            threshold = select_validation_threshold(
                raw["val"].labels, val_scores, config.target_sensitivity,
            )
            op_metrics = evaluate_at_threshold(raw["test"].labels,
                                               test_scores, threshold["threshold"])
            threshold_rows.append({"training_seed": seed, "model": mode,
                                   **threshold, **op_metrics})
            for stage, scores in (("raw", test_scores),
                                  ("calibrated", cal.transform(test_scores) if cal else None)):
                if scores is None:
                    continue
                metrics = binary_metrics(raw["test"].labels, scores,
                                         config.decision_low, config.decision_high)
                ci = patient_bootstrap_ci(raw["test"], scores, seed, iterations=150)
                test_rows.append({"training_seed": seed, "seed": seed,
                                  "model": mode, "stage": stage, **metrics, **ci})
                # Unlike headline metrics, these describe which modality was
                # naturally observed at evaluation, not counterfactual stress.
                patterns = missingness_metrics(raw["test"].labels, scores,
                    raw["test"].image_pred_mask if mode == "late" else raw["test"].image_mask,
                    raw["test"].clinical_pred_mask if mode == "late" else raw["test"].clinical_mask,
                    config.decision_low, config.decision_high)
                for pattern, result in patterns.items():
                    missing_rows.append({"training_seed": seed, "model": mode,
                                         "stage": stage, "missingness_pattern": pattern,
                                         **result})
            # Same exact complete-case indices for every arm regardless of mode.
            paired_scores, _, _ = _predict(
                mode, model, paired_test if mode == "late" else paired_features
            )
            paired_rows.append({"training_seed": seed, "model": mode,
                                "selection": "same_observed_both_available_test_case_ids",
                                **binary_metrics(paired_test.labels, paired_scores,
                                                 config.decision_low, config.decision_high)})
            for condition, stress_data in stress.items():
                scores, valid, _ = _predict(mode, model,
                    stress_data if mode == "late" else stress_parts[condition])
                metrics = binary_metrics(stress_data.labels, scores,
                                         config.decision_low, config.decision_high)
                stress_rows.append({"training_seed": seed, "model": mode,
                                    "stress_condition": condition,
                                    "n_cases_same_test_population": len(base_test.labels),
                                    "source_population": "complete_synthetic_counterfactual"
                                    if synthetic and condition != "observed_test"
                                    else "naturally_observed_test",
                                    **metrics})
            if seed == first_seed:
                first_seed_preds[mode] = (test_scores, np.isfinite(test_scores))
                if mode == "proposed":
                    first_seed_gates = (test_gates, np.isfinite(test_scores))

    _csv(root / "reports" / "test_metrics.csv", test_rows)
    _csv(root / "reports" / "paired_complete_case_metrics.csv", paired_rows)
    _csv(root / "reports" / "missingness_metrics.csv", missing_rows)
    _csv(root / "reports" / "stress_metrics.csv", stress_rows)
    _csv(root / "reports" / "validation_threshold_metrics.csv", threshold_rows)
    _csv(root / "reports" / "training_metrics.csv", training_rows)
    summary_rows = _mean_sd(test_rows)
    _csv(root / "reports" / "comparison_summary.csv", summary_rows)
    _json(root / "reports" / "comparison_summary.json", summary_rows)
    _csv(root / "reports" / "gated_dropout_ablation.csv", _ablations(test_rows))
    _json(root / "reports" / "validation_disclaimer.json", {
        "source": source,
        "clinical_validated": False,
        "researcher05_actual_models_loaded": False,
        "researcher06_actual_calibration_loaded": False,
        "model_superiority_established": False,
        "note": "Same fixed cases and splits across training seeds. Synthetic counterfactual "
                "stress conditions are engineering tests only. Thresholds selected on validation; "
                "reference temperature scaling fitted on calibration. Never choose a model on test "
                "performance and then report the same test as independent confirmation.",
    })
    figdir = root / "figures"
    comparison_plot(test_rows, figdir, source)
    probability_plots(first_seed_preds, base_test.labels, figdir, source)
    if first_seed_gates is not None:
        gate_plot(*first_seed_gates, figdir, source)
    from researcher07.v2.visualize import plot_stress
    plot_stress(stress_rows, figdir, source, first_seed)
    return {"source": source, "protocol": "2.0",
            "dataset_cases": len(observed.labels),
            "test_cases_per_seed": len(base_test.labels),
            "observed_both_absent_cases": int(np.sum(
                (observed.image_mask == 0) & (observed.clinical_mask == 0))),
            "training_seeds": list(config.seeds),
            "models": list(ALL_MODELS), "test_rows": len(test_rows),
            "stress_rows": len(stress_rows),
            "dataset_sha256": fingerprint, "output": str(root),
            "clinical_validated": False}
