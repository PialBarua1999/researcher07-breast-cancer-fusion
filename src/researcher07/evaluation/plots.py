"""Publication-oriented non-interactive plots; always labeled synthetic/real."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=175, bbox_inches="tight")
    plt.close(fig)


def comparison_plot(rows: list[dict], directory: Path, source: str) -> None:
    """Plot test AUROC and data coverage for every model on the first seed."""
    if not rows:
        return
    selected = [r for r in rows if r["seed"] == rows[0]["seed"] and r["stage"] == "raw"]
    models = [r["model"] for r in selected]
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    aucs = [float(r["auroc"]) if r["auroc"] is not None else 0 for r in selected]
    ax.bar(models, aucs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC (undefined displayed as 0)")
    ax.set_title(f"Researcher 07: Ablation AUROC | {source}")
    ax.tick_params(axis="x", rotation=38)
    _save(fig, directory / "ablation_auroc.png")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.bar(models, [r["coverage"] if r["coverage"] is not None else 0 for r in selected])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Evaluable fraction of test cases")
    ax.set_title(f"Model Coverage | {source}")
    ax.tick_params(axis="x", rotation=38)
    _save(fig, directory / "model_coverage.png")


def probability_plots(predictions: dict[str, tuple[np.ndarray, np.ndarray]],
                      labels: np.ndarray, directory: Path, source: str) -> None:
    """ROC, PR and reliability plots from held-out test predictions."""
    for graph in ("roc", "pr", "calibration"):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        plotted = 0
        for name, (p, valid) in predictions.items():
            mask = valid & np.isin(labels, [0, 1]) & np.isfinite(p)
            y = labels[mask]
            scores = p[mask]
            if len(y) < 3:
                continue
            if graph == "roc":
                if len(np.unique(y)) != 2:
                    continue
                x, z, _ = roc_curve(y, scores)
                ax.plot(x, z, label=name, lw=1.5)
            elif graph == "pr":
                if len(np.unique(y)) != 2:
                    continue
                z, x, _ = precision_recall_curve(y, scores)
                ax.plot(x, z, label=name, lw=1.5)
            else:
                bins = np.linspace(0, 1, 9)
                inds = np.digitize(scores, bins[1:-1])
                xs, ys = [], []
                for i in range(8):
                    sub = inds == i
                    if sub.any():
                        xs.append(float(scores[sub].mean()))
                        ys.append(float(y[sub].mean()))
                ax.plot(xs, ys, marker="o", markersize=3, lw=1.5, label=name)
            plotted += 1
        if graph == "roc":
            ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
        elif graph == "pr":
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
        else:
            ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
            ax.set_xlabel("Mean predicted malignancy probability")
            ax.set_ylabel("Observed malignancy frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{graph.upper()} — Held-out Test | {source}")
        if plotted:
            ax.legend(fontsize="small")
        _save(fig, directory / f"{graph}.png")


def gate_plot(gates: np.ndarray, valid: np.ndarray, directory: Path, source: str) -> None:
    """Distribution of image gate weights; these are not medical explanations."""
    selected = np.asarray(gates)[np.asarray(valid).astype(bool), 0]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if len(selected):
        ax.hist(selected, bins=np.linspace(0, 1, 16))
    ax.set_xlabel("Image branch gate weight")
    ax.set_ylabel("Test cases")
    ax.set_title(f"Gated Fusion Weights (not importance) | {source}")
    _save(fig, directory / "gate_weights.png")
