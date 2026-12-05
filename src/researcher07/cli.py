"""Strict Windows Python 3.15.2 + PyTorch 2.15.0 research CLI."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path
import numpy as np
import torch
from researcher07.config import load_config
from researcher07.contracts.schema import FusionDataset
from researcher07.data.adapters import read_external_csv
from researcher07.data.synthetic import generate_synthetic
from researcher07.evaluation.calibration import RiskAwareDecision, TemperatureCalibrator
from researcher07.models.fusion import FusionNet
from researcher07.models.late import late_fusion
from researcher07.training.experiment import run_experiment
from researcher07.training.preprocessing import ModalityNormalizer
from researcher07.training.trainer import predict_model


TARGET_PYTHON = (3, 15, 2)
TARGET_TORCH = "2.15.0"


def verify_environment() -> dict:
    """Reject wrong host/runtime versions; do not silently relax strict requirements."""
    observed_python = tuple(sys.version_info[:3])
    observed_torch = torch.__version__.split("+")[0]
    if observed_python != TARGET_PYTHON:
        raise RuntimeError(f"Python 3.15.2 required, found {platform.python_version()}")
    if observed_torch != TARGET_TORCH:
        raise RuntimeError(f"PyTorch 2.15.0 required, found {torch.__version__}")
    if sys.platform != "win32":
        raise RuntimeError(f"Windows required for this approved deployment, found {sys.platform}")
    if platform.architecture()[0] != "64bit":
        raise RuntimeError("Windows x86-64 Python required")
    tensor = torch.tensor([2.0], requires_grad=True)
    (tensor.square().sum()).backward()
    if tensor.grad is None or not torch.isfinite(tensor.grad).all():
        raise RuntimeError("PyTorch CPU autograd smoke test failed")
    return {"python": platform.python_version(), "torch": torch.__version__,
            "os": platform.platform(), "cpu_autograd": "PASS"}


def predict_checkpoint(checkpoint: str | Path, dataset: FusionDataset,
                       output: str | Path) -> dict:
    """Load trusted local checkpoint; infer on feature or probability input."""
    from researcher07.contracts.schema import SCHEMA_VERSION
    check = Path(checkpoint)
    if not check.is_file() or check.suffix != ".json":
        raise FileNotFoundError("Expected trained-model metadata .json checkpoint")
    metadata = json.loads(check.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Incompatible checkpoint schema_version")
    mode = metadata["mode"]
    if (dataset.image_features.shape[1], dataset.clinical_features.shape[1]) != (
        metadata["image_dim"], metadata["clinical_dim"]):
        raise ValueError("External feature dimensions do not match trained checkpoint")
    normalizer = ModalityNormalizer.load(check.parent / metadata["normalizer"])
    clean = normalizer.transform(dataset)
    model = FusionNet(metadata["image_dim"], metadata["clinical_dim"],
                      metadata["hidden_dim"], mode)
    # Only load local trusted files. weights_only prevents arbitrary pickle objects.
    state = torch.load(check.with_suffix(".pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    probabilities, valid, gates = predict_model(model, clean)
    temperature = metadata.get("calibration_temperature")
    if temperature is not None:
        cal = TemperatureCalibrator()
        cal.temperature = float(temperature)
        cal.fitted = True
        probabilities = cal.transform(probabilities)
    decision = RiskAwareDecision(metadata["decision_low"], metadata["decision_high"])
    outcomes = decision.decide(probabilities)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "patient_id", "probability_malignant",
                         "research_only_decision", "image_gate", "clinical_gate"])
        for i, case in enumerate(dataset.case_ids):
            writer.writerow([case, dataset.patient_ids[i],
                             f"{probabilities[i]:.8f}" if valid[i] else "",
                             int(outcomes[i]), f"{gates[i, 0]:.8f}", f"{gates[i, 1]:.8f}"])
    return {"records": len(probabilities), "scored": int(valid.sum()),
            "abstained": int(np.sum(outcomes == -1)), "output": str(output_path),
            "clinical_validated": False}


def build_parser() -> argparse.ArgumentParser:
    """Provide user-facing reproducible Windows CLI commands."""
    parser = argparse.ArgumentParser(description="Researcher 07 research-only fusion toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Strict runtime and CPU autograd check")
    gen = sub.add_parser("generate", help="Generate synthetic engineering dataset")
    gen.add_argument("--config", default="configs/synthetic.yaml")
    gen.add_argument("--seed", type=int, default=13)
    gen.add_argument("--out", default="outputs/synthetic_data.npz")
    ing = sub.add_parser("ingest", help="Validate external paired CSV and create NPZ")
    ing.add_argument("--csv", required=True)
    ing.add_argument("--image-dim", required=True, type=int)
    ing.add_argument("--clinical-dim", required=True, type=int)
    ing.add_argument("--out", default="outputs/external_data.npz")
    run = sub.add_parser("run-all", help="All baselines, training, calibration and ablation")
    run.add_argument("--config", default="configs/synthetic.yaml")
    run.add_argument("--out", default="outputs/experiment")
    run.add_argument("--dataset", help="Optional labeled aligned NPZ (else synthetic)")
    v2 = sub.add_parser("run-v2", help="Fixed-cohort, independently seeded V2 research protocol")
    v2.add_argument("--config", default="configs/v2_quick.yaml")
    v2.add_argument("--out", default="outputs/v2_quick")
    v2.add_argument("--dataset", help="Optional consented and aligned labeled NPZ")
    pred = sub.add_parser("predict", help="Score aligned NPZ with trusted local checkpoint")
    pred.add_argument("--checkpoint", required=True, help="Model JSON metadata path")
    pred.add_argument("--dataset", required=True)
    pred.add_argument("--out", default="outputs/predictions.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Enforce strict runtime then dispatch CLI action with explicit error handling."""
    try:
        args = build_parser().parse_args(argv)
        environment = verify_environment()
        if args.command == "verify":
            result = environment
        elif args.command == "generate":
            dataset = generate_synthetic(load_config(args.config), args.seed)
            dataset.save(args.out)
            result = {"cases": len(dataset.labels), "patients": len(set(dataset.patient_ids)),
                      "output": args.out, "source": "SYNTHETIC ENGINEERING TEST"}
        elif args.command == "ingest":
            dataset = read_external_csv(args.csv, args.image_dim, args.clinical_dim)
            dataset.save(args.out)
            result = {"cases": len(dataset.labels), "output": args.out,
                      "labels_available": int((dataset.labels >= 0).sum())}
        elif args.command == "run-all":
            result = run_experiment(load_config(args.config), args.out, args.dataset)
        elif args.command == "run-v2":
            from researcher07.v2.config import load_v2_config
            from researcher07.v2.run import run_v2
            result = run_v2(load_v2_config(args.config), args.out, args.dataset)
        elif args.command == "predict":
            result = predict_checkpoint(args.checkpoint, FusionDataset.load(args.dataset), args.out)
        else:
            raise RuntimeError("Unrecognized command")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        print(f"RESEARCHER07 ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
