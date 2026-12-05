"""One compact plot for same-case controlled modality stress."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_stress(rows: list[dict], figdir: Path, source: str, seed: int) -> None:
    """Plot coverage versus forced clinical missingness rate, first seed only."""
    figdir.mkdir(parents=True, exist_ok=True)
    filtered = [r for r in rows if r["training_seed"] == seed
                and r["stress_condition"].startswith("clinical_drop_")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model in ("late", "image_only", "clinical_only", "concat",
                  "missing_concat", "gated", "proposed"):
        series = sorted([r for r in filtered if r["model"] == model],
                        key=lambda r: r["stress_condition"])
        if not series:
            continue
        x = [int(r["stress_condition"].split("_")[2].removesuffix("pct"))
             for r in series]
        y = [float(r["coverage"]) if r["coverage"] is not None else float("nan")
             for r in series]
        ax.plot(x, y, marker="o", label=model)
    ax.set(xlabel="Clinical modality forcibly removed (%)", ylabel="Evaluated fraction",
           ylim=(-0.03, 1.05), title="Fixed cases: clinical missingness coverage")
    ax.legend(fontsize=8, ncol=2)
    fig.text(0.02, 0.01, f"{source} | Engineering-only; not clinical efficacy", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figdir / "v2_stress_coverage.png", dpi=160)
    plt.close(fig)
