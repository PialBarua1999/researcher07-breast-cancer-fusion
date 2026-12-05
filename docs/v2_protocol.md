# Researcher 07 — Version 2 Fixed-Cohort Evaluation Protocol

**Research purpose:** A reproducible, CPU-first engineering evaluation protocol for multimodal fusion of paired breast-ultrasound *embeddings/predictions* and clinical *embeddings/predictions*. This is **not** a validated clinical decision-support system. No actual patient data or partner models ship with this repository.

## A. What changes in Version 2

The original `run-all` command, original configuration files and all V1 modules remain supported. Use the new `run-v2` CLI and `configs/v2_*.yaml` for experiments with fixed test cases. The key changes are:

1. **Separate random seeds:** `dataset_seed` generates a synthetic cohort exactly once; `split_seed` creates one patient-disjoint train/val/cal/test split; `seeds` are *training seeds only*; `stress_seed` controls the deterministic stress patterns. The same patients, cases, outcomes and naturally observed masks are held fixed across training seeds.
2. **Correctly preserved absence:** Synthetic observations may contain neither modality. Zero-filled features and prediction values are always accompanied by explicit masks. No fake image availability is inserted. Both-missing model outputs are `NaN` (no score); risk-aware decisions abstain.
3. **Fair model comparisons:** `reports/test_metrics.csv` records the observed held-out split; `reports/paired_complete_case_metrics.csv` gives all seven models the exact same both-available *case IDs*, avoiding misleading comparison of differently covered populations. Keep coverage alongside every AUROC/AUPRC claim.
4. **Controlled missingness stress:** Synthetic engineering tests have a separate, complete **synthetic-only counterfactual reference**. Stress conditions force observed image-only, clinical-only, both-present and neither-present patterns on identical test cases. Clinical dropout 0/25/50/75/100% uses nested masks. With external data, **no missing data are restored**; stress can only remove observed inputs.
5. **Controlled ablations:** Both `gated` (no training-time modality dropout) and `proposed` (modality dropout) have the same architecture, exactly identical starting parameters for the same training seed and the same train/test IDs. This isolates the *training-time dropout difference*, not a wholly novel architecture. `missing_concat` also uses dropout as a separate baseline.
6. **Data-partition discipline:** Feature normalization fits on train only, checkpoint selection uses validation, the reference temperature calibrator fits on cal, and a binary operating threshold for a stated sensitivity target is selected on validation only. The untouched test set is used to report metrics, not to select the threshold.

## B. CLI: Windows 11, CPython 3.15.2, PyTorch 2.15.0 CPU

The official environment has been tested on the user's Windows 11 laptop for Version 1. The supplied V2 changes were developed/tested in a *different* available container environment; V2 must be independently rechecked on the approved Windows installation. **Version pins remain strict:** `requires-python ==3.15.2` and `torch==2.15.0`.

Extract the ZIP, open the folder containing `pyproject.toml` in VS Code, and use **Git Bash**:

```bash
py -3.15 --version
py -3.15 -m venv .venv
./.venv/Scripts/python.exe -m pip install --upgrade pip
./.venv/Scripts/python.exe -m pip install -e '.[dev]'
./.venv/Scripts/python.exe -m researcher07 verify
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m researcher07 run-v2 --config configs/v2_quick.yaml --out outputs/v2_quick
./.venv/Scripts/python.exe -m researcher07 run-v2 --config configs/v2_full.yaml --out outputs/v2_full
```

If using the existing V1 parent-folder `.venv` and working *inside* a V2 subfolder, replace `./.venv` with `../.venv`. Do not run bare Python assignments or `for` statements directly in Bash. All commands above are complete Bash commands. The CLI refuses nonempty output directories; choose a new `--out` for each rerun to avoid destroying prior experiments.

To use an approved aligned, labeled NPZ for experiments (never commit it to GitHub):

```bash
./.venv/Scripts/python.exe -m researcher07 run-v2 --config configs/v2_full.yaml --dataset outputs/approved_external.npz --out outputs/v2_external_run01
```

Use the existing `researcher07 ingest` command and `docs/data_contract.md` to create that NPZ. Actual embedding dimensions must match the exported data; the synthetic configurations' 16 and 8 merely describe the synthetic fixture. Feature-model training cannot be done using prediction probabilities alone. A source or model-version audit, approvals and patient linkage verification are required before real-data studies.

**V2 checkpoint scoring (engineering check only):**

```bash
./.venv/Scripts/python.exe -m researcher07 predict --checkpoint outputs/v2_quick/checkpoints/seed_13/proposed.json --dataset outputs/v2_quick/synthetic_observed.npz --out outputs/v2_quick/synthetic_predictions.csv
```

Do **not** report accuracy from scoring this entire NPZ: it includes train/val/cal/test. Only the held-out test rows of V2 reports are test metrics. The existing `predict` command uses a fixed *research-only* selective decision band and the checkpoint's reference calibration when fitted.

## C. Outputs and interpretation

| Artifact | Interpretation |
|---|---|
| `protocol_manifest.json` | Cohort fingerprint, fixed case hash, all seed roles, provenance and split discipline |
| `splits_fixed.json` | Exactly one case/patient mapping, shared by every training seed |
| `synthetic_observed.npz` | Synthetic features with actually simulated missingness; not real patient data |
| `synthetic_complete_reference.npz` | Synthetic-only complete counterfactual: use for stress, never as real observed patient data |
| `reports/test_metrics.csv` | Same held-out case IDs across training seeds; ordinary 0.5 classification threshold plus coverage |
| `reports/paired_complete_case_metrics.csv` | All seven models evaluated on a common both-observed subset |
| `reports/missingness_metrics.csv` | Naturally observed subgroup metrics; small groups may yield undefined AUROC |
| `reports/stress_metrics.csv` | Fixed-case forced-missingness counterfactual results with coverage and false negatives |
| `reports/validation_threshold_metrics.csv` | Val-selected sensitivity-target threshold and independently assessed test metrics; not clinical cutoffs |
| `reports/gated_dropout_ablation.csv` | Proposed minus gated for common training seed and observed test cohort; sign alone does not establish statistical significance |
| `reports/comparison_summary.csv` | Means and SDs across training seeds; SD is not a confidence interval and cannot make the cohort more independent |
| `figures/*.png` | ROC/PR, AUROC, calibration, gate and fixed-case stress coverage; always labeled engineering only |
| `checkpoints/seed_*/` | Local model weights, normalization and metadata; `.pt` files must be from trusted sources |

The models evaluate a binary `0=benign, 1=malignant` label as encoded in the data contract. Missing feature masks and probability masks are separate. The late baseline uses probability availability; feature models use feature availability. Never infer medical significance from a gate weight.

## D. Required interpretations and limitations

- **No clinical efficacy claims:** Synthetic labels are correlated with synthetic features by construction; there is no ultrasound-image encoder, original clinical model, actual breast cancer patient dataset, independent medical external validation, or supplied Researcher 06 calibration implementation.
- **No proof of novelty/superiority:** The `proposed` versus `gated` comparison isolates a training-time modality dropout policy; a favorable result on simulated data is not a publication-level biomedical performance result.
- **No unavailable-value reconstruction on real data:** The external-data stress protocol masks inputs further; it never fabricates missing clinical records or images. Only synthetic complete counterfactual features support forced all-present testing.
- **Repeated patient cases:** Cross-case dependencies within patient are controlled through patient-disjoint splits and illustrative patient-clustered AUROC bootstrapping. Inter-run repeated results on one fixed test cohort are not independent patients.
- **Calibration/threshold variance:** Cal and val subsets are small in the default synthetic config. A threshold targeting sensitivity 0.9 on validation does not guarantee test sensitivity 0.9. The separate calibrator is a reference only, not Researcher 06's actual module.
- **Limitations of fixed simulation:** Fixed-cohort studies compare training stochasticity, while multiple-cohort simulations must be carried out separately with different `dataset_seed` values and appropriately identified as independent simulation replications.
- **Real clinical data:** De-identification, consent/permissions, site-held-out validation, scanner/vendor shift, label quality, patient leakage, confidence intervals, net benefit and clinician oversight need new study protocols. Do not publish medical identifiers or restricted model artifacts.

## E. Version 2 acceptance gate

1. Exact Python/PyTorch Windows check returns 3.15.2 / 2.15.0+cpu and CPU autograd PASS.
2. All Version 1 + Version 2 pytest tests pass.
3. `run-v2` reports 7 modes, a fixed cohort fingerprint, identical test-case count for every training seed, and a **nonzero both-missing stress group** with zero scoring coverage.
4. Paired complete-case file shows the same denominators for all 7 models (for data where every both-available feature record also has its late-fusion predictions).
5. `protocol_manifest.json` reports `test_set_used_for_selection: false` and fixed patient IDs across seeds.
6. Stress and ablation reports, checkpoint files, and PNG plots exist.
7. Researcher 05/06 actual model integration and clinical validation remain **not done** until they supply real, audited artifacts.

## F. Contributors and citation

- Researcher 05: image/clinical model outputs and provenance (not supplied in this ZIP).
- Researcher 06: clinical calibration/risk policy (not supplied in this ZIP).
- Researcher 07: multimodal fusion, adapters, experiment protocol, missingness evaluation, ablations, software tests and reports.

For research writing, describe the code as a *research-only reproducible engineering prototype* and cite the exact repository commit/tag and evaluation protocol version. Before submission, replace the generic contributor identifiers with the team's authenticated names and add a DOI when an archival release exists. Do not invent clinical citations or a study DOI.
