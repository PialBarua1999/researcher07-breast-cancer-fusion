# Researcher 07 — Fixed-Cohort Multimodal Fusion V2

**Scope:** Research-only Python 3.15.2 / PyTorch 2.15.0 CPU-ready fusion experiments.
The original Version 1 files and commands remain available; Version 2 adds a new
**`run-v2`** workflow with fixed cohort/splits, independent training seeds,
controlled missingness, same-case comparisons and validated threshold selection.

**Start with the complete [V2 methodology and Git Bash execution guide](docs/v2_protocol.md).**
For a newly extracted ZIP whose root contains `pyproject.toml`, open that root in
VS Code and run:

```bash
py -3.15 -m venv .venv
./.venv/Scripts/python.exe -m pip install -e '.[dev]'
./.venv/Scripts/python.exe -m researcher07 verify
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m researcher07 run-v2 --config configs/v2_quick.yaml --out outputs/v2_quick
```

The extended experiment is:

```bash
./.venv/Scripts/python.exe -m researcher07 run-v2 --config configs/v2_full.yaml --out outputs/v2_full
```

**Not clinically validated.** Synthetic data, virtual missingness and internal
reference calibration are not evidence of breast cancer diagnostic accuracy.

---

## Archived Version 1 README (retained for backwards compatibility)

# Researcher 07: Missingness-Aware Multimodal Breast Cancer Classification (Research Toolkit)

**Research project:** *Machine Learning Approaches for Accurate Breast Cancer Classification*  
**Team work package:** Researcher 07 — Multimodal Fusion, Missingness-Aware and Gated Fusion, Model Integration and Ablation Studies  
**Release:** 0.1.0 (December 2026)  
**Target:** **Windows 11 x86-64, CPython 3.15.2, PyTorch 2.15.0, CPU-first**  
**Status:** Engineering research prototype. **Not a medical device, diagnostic test, validated clinical tool, or clinical decision-support product.**

## 1. Overview and research objective

Breast ultrasound features and structured clinical features provide distinct but potentially complementary inputs to binary *benign (0)* versus *malignant (1)* classification. This package studies whether a gated, explicitly missingness-aware feature-fusion method improves discrimination, calibration, case coverage, and robustness when one data modality is unavailable. It establishes reproducible unimodal and multimodal ablations and a stable interoperability interface for the outputs of researchers 05 and 06.

**The included synthetic dataset only tests software correctness and experimentally controlled learning behavior. Synthetic figures and performance estimates cannot establish clinical validity, safety, generalization, or superiority.** Real-world use requires governance, truly paired/approved data, external assessment and clinician involvement.

### Responsibility boundaries

- **Researcher 05**: Owns image and clinical upstream models, feature extraction, model output provenance. This toolkit imports those outputs; it does not pretend to reproduce those networks.
- **Researcher 07**: Owns schema, patient-level partitioning, normalization, late fusion, feature fusion, missingness strategies, gated fusion, training, inference, ablations, reports and tests.
- **Researcher 06**: Owns the final, independently designed calibration and risk-aware decision component. This package supplies formal integration protocols and a clearly labeled **reference-only temperature-scaling and selective-decision implementation**. Integration with the actual researcher 06 model remains pending receipt of its implementation.

## 2. Algorithms and ablation arms

| Model name | Input | Missingness behavior | Trained by this package? |
|---|---|---|---|
| `late` | Researcher 05 malignancy probabilities | Average present probabilities; fallback to present branch | No, fixed 0.5/0.5 averaging |
| `image_only` | Image embeddings | No score when image features absent | Yes |
| `clinical_only` | Clinical embeddings | No score when clinical features absent | Yes |
| `concat` | Both embeddings | Complete cases only | Yes |
| `missing_concat` | One/both embeddings + availability bits | Explicit masks and training modality dropout | Yes |
| `gated` | One/both embeddings | Masked-softmax learnable modality weights; no dropout | Yes |
| `proposed` | One/both embeddings | Masked-softmax weighting plus training modality dropout | Yes |

The gated models project two variable-dimensional embeddings into the same learnable hidden dimension. For availability indicators `m_image`, `m_clinical`, the masked gate softmax assigns exactly zero weight to missing modalities and redistributes available weight to sum to one; missing cases never receive a fabricated score. Input-dimension changes require training a new model. **Gating weights do not demonstrate explanation, causality, or clinical feature importance.** The `proposed` arm is a hypothesis, not a pre-established winner.

## 3. Installation — Windows 11 PowerShell, strict approved versions

1. Install **CPython 3.15.2 64-bit** via the official [Python 3.15.2 release](https://www.python.org/downloads/release/python-3152/) and ensure the Windows Python Launcher is installed.
2. Extract this ZIP and open its top-level folder in **Visual Studio Code** (File > Open Folder).
3. In **Terminal > New Terminal**, choose PowerShell. Run from the repository root:

```powershell
py -3.15 --version
# The output MUST be: Python 3.15.2
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m researcher07 verify
.\.venv\Scripts\python.exe -m pytest -q
```

The `pyproject.toml` enforces **Python ==3.15.2** and **torch ==2.15.0**. The CLI additionally checks Python 3.15.2, torch 2.15.0, Windows and 64-bit architecture, and runs a CPU autograd test. It will **stop**, rather than quietly substitute another version. No PowerShell activation is necessary, avoiding execution-policy problems. Confirm `torch.__version__` resolves to 2.15.0 (a build suffix is allowed).

**Official platform evidence:** [Python 3.15.2](https://www.python.org/downloads/release/python-3152/); [PyTorch 2.15 release](https://pytorch.org/blog/pytorch-2-15-release-blog/); [PyPI torch 2.15.0](https://pypi.org/project/torch/2.15.0/). The PyPI release includes a Windows x86-64 CPython 3.15 wheel. Individual transitive-dependency and hardware compatibility must still be tested on the actual laptop; online package metadata alone do not prove successful installation.

### Common installation errors

- **`Requested Python version not installed`**: install 3.15.2 x86-64 and verify `py -0p` and `py -3.15 --version`.
- **`No matching distribution found`**: check 64-bit CPython 3.15.2, pip updates, DNS/network, and package release availability; do **not** downgrade the strict pins silently.
- **`ImportError: DLL load failed`**: confirm the 64-bit interpreter, Windows updates, and the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
- **VS Code selects another Python**: use **Python: Select Interpreter** and choose `.venv\Scripts\python.exe`.
- **Insufficient RAM / slow laptop**: run the quick config, lower `n_patients`, `hidden_dim`, `batch_size`, or epochs. Do not confuse short engineering runs with credible efficacy experiments.

## 4. Exact execution guide

### Phase 01 — runtime, schema and integration

```powershell
.\.venv\Scripts\python.exe -m researcher07 verify
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: JSON showing Python 3.15.2, torch 2.15.0, Windows, `cpu_autograd: PASS`; then all tests pass.

### Phase 02 — synthetic data generator and baselines

```powershell
.\.venv\Scripts\python.exe -m researcher07 generate --config configs/quick.yaml --seed 13 --out outputs/synthetic_data.npz
```

The generated arrays are *not* patient records. `outputs/synthetic_data.npz` stores features, probabilities, masks, labels and pseudonymous synthetic IDs.

### Phases 03–05 — all six trainable arms, late fusion, independent calibration, risk-aware decisions, ablations, robustness strata

First run a minimal CPU smoke test:

```powershell
.\.venv\Scripts\python.exe -m researcher07 run-all --config configs/quick.yaml --out outputs/quick
```

Then use the larger two-seed configuration:

```powershell
.\.venv\Scripts\python.exe -m researcher07 run-all --config configs/synthetic.yaml --out outputs/full
```

Each seed uses **patient-disjoint training (approximately 65%), early-stopping validation (15%), calibration (10%), and untouched test (10%)** splits, with patient-level malignant-presence stratification. Multiple cases from the same patient always remain in one split. Missing modalities are masked. Training-fit normalizers are applied without looking at other splits. The same split is reused across the ablation models within each seed. Probability temperature calibration fits on `cal`, not `test`.

### Phase 06 — checkpoint inference and audit artifacts

```powershell
.\.venv\Scripts\python.exe -m researcher07 predict --checkpoint outputs/quick/checkpoints/seed_13/proposed.json --dataset outputs/quick/synthetic_data.npz --out outputs/quick/predictions.csv
```

This scores synthetic data solely to verify the inference interface. **It must not be presented as independent test-set model performance** because the synthetic NPZ includes the training data. The out-of-sample metrics are in the `reports/test_metrics.csv` generated by `run-all`.

## 5. External dataset and model output integration

**Raw ultrasound pixels and heterogeneous raw clinical databases are not directly accepted.** Researcher 05 must export *aligned case-level* embedding vectors and/or probabilities; the feature length is fixed within an experiment. The two upstream models must refer to the **same case and patient**, not an artificially matched image and unrelated clinical record. Patients may have multiple cases and even different lesion labels; all their cases remain in the same partition. The real dataset must have appropriate research approvals and pseudonymous IDs.

CSV required headers:

```text
case_id,patient_id,label,image_available,clinical_available,image_features,clinical_features,image_probability,clinical_probability,image_model_version,clinical_model_version
```

- `label`: `0` benign, `1` malignant, or blank for inference only.
- `image_available`/`clinical_available`: 1 or 0; must correspond to an actual embedding vector and/or probability.
- `image_features`/`clinical_features`: JSON arrays (CSV-quoted), e.g., `[0.1,0.2,0.3]`; blank if not supplied.
- `image_probability`/`clinical_probability`: optional finite floating-point **malignant probabilities** in `[0,1]`; never supply raw logits in these columns.
- `image_model_version`/`clinical_model_version`: required for available model outputs.
- If only predictions are present, `late` can process them; feature-model training requires valid feature embeddings. A missing feature never gets fabricated by an adapter.

A minimal `examples/external_schema_sample.csv` demonstrates the schema with **2 image features and 2 clinical features**:

```powershell
.\.venv\Scripts\python.exe -m researcher07 ingest --csv examples/external_schema_sample.csv --image-dim 2 --clinical-dim 2 --out outputs/schema_example.npz
```

The sample is intentionally too small for supervised training. For *real* training, provide sufficient labeled cases and at least eight patient groups per patient-stratification class, then:

```powershell
.\.venv\Scripts\python.exe -m researcher07 ingest --csv YOUR_APPROVED_PSEUDONYMOUS_CSV.csv --image-dim 16 --clinical-dim 8 --out outputs/approved_external.npz
.\.venv\Scripts\python.exe -m researcher07 run-all --config configs/synthetic.yaml --dataset outputs/approved_external.npz --out outputs/external_experiment
```

In the example above, **16 and 8 are *illustrative* and must be replaced by the actual researcher-05 embedding dimensions**. An existing trained checkpoint only supports its trained dimensions. For independent inference, replace `--dataset` with a compatible external NPZ and use its matching checkpoint. A dataset cannot be declared clinically suitable merely because its CSV passes the schema validator.

For the actual researcher 06 component, implement the `CalibrationAdapter.fit/transform` and `DecisionAdapter.decide` contracts in `src/researcher07/integration/researcher06.py`. Obtain explicit validation of preprocessing, fitted-state serialization and threshold provenance before accepting collaborator outputs. The shipped temperature calibrator is a reference and *not* the researcher's claimed module.

## 6. Expected artifacts and validation

| Path under `outputs/<run>/` | Meaning |
|---|---|
| `config_resolved.json` | Exact experiment configuration |
| `environment.json` | Actual runtime versions and data-source status |
| `synthetic_data.npz` | First-seed synthetic engineering fixture, **synthetic runs only** |
| `splits_seed_<seed>.json` | Patient-disjoint split manifests |
| `checkpoints/seed_<seed>/*.pt` | Researcher 07 neural network weights |
| `checkpoints/seed_<seed>/*.json` | Model dimensions, status, thresholds, seed |
| `checkpoints/seed_<seed>/normalizer.npz` | Train-only embedding normalization statistics |
| `reports/test_metrics.csv` | Raw and calibrated held-out test metrics |
| `reports/comparison_summary.csv` | Per-model cross-seed mean and SD, if multiple seeds |
| `reports/missingness_metrics.csv` | Both/only-image/only-clinical/neither subgroup scores |
| `reports/training_metrics.csv` | Eligible sample counts, best epoch, validation loss and local single-pass test timing (not a portable benchmark) |
| `reports/dataset_counts_seed_<seed>.json` | Case and patient sample counts per split |
| `reports/validation_disclaimer.json` | Explicit nonclinical status and interface limitations |
| `figures/roc.png`, `pr.png`, `calibration.png` | Held-out test diagnostic curves |
| `figures/ablation_auroc.png` | Ablation comparison (first seed) |
| `figures/model_coverage.png` | Coverage/abstention comparison (first seed) |
| `figures/gate_weights.png` | Gated weights; **not clinical explanations** |

Metrics include AUROC, AUPRC, sensitivity, specificity, precision, F1, balanced accuracy, Brier score, log-loss, ECE, test-case coverage, selective coverage, selective accuracy and abstention-aware false negatives. A **patient-cluster bootstrap 95% AUROC interval** is computed when enough bootstrap draws contain both classes; otherwise the interval is `null`. Undefined AUROC metrics for single-class slices are `null`, not invented. Raw metrics are at a prespecified 0.5 cut-off. Risk-aware reference decisions use `low=0.40`, `high=0.60` and otherwise abstain; **these are arbitrary engineering thresholds, not clinical risk guidance**.

Only `calibration` measurements calibrated on a separate `cal` split are reported as calibrated. If the split is too small, calibration is explicitly marked `skipped` rather than treating uncalibrated scores as calibrated. When comparing models, inspect **coverage and subgroup case counts** as well as AUROC, because complete-case models abstain on missing cases. A high metric with low coverage is not evidence of general superiority.

### Verification checklist

- [ ] Strict interpreter and torch pins verified on **Windows 11**.
- [ ] The actual Windows wheel imports and CPU autograd passes.
- [ ] `pytest -q` passes all tests without exceptions.
- [ ] Invalid values / duplicated case IDs / dimensional mismatches fail.
- [ ] At least one valid modality supports fallback; no modality causes abstention.
- [ ] No patient crosses train, val, cal or test.
- [ ] A model checkpoint can be used for separate `predict` command.
- [ ] Metrics, plots, and missingness reports appear under output directory.
- [ ] Synthetic outputs are clearly marked as engineering-only.

## 7. Research limitations and future scope

1. **No real clinical dataset is bundled.** No clinical sensitivity, generalization, fairness, statistical significance or model superiority is asserted.
2. **Upstream architecture unverified.** Researcher 05 models are not shipped; feature and probability exports are integration interfaces, not evidence of independently reproduced upstream models.
3. **Researcher 06 integration pending.** The reference temperature-scaling implementation is included for testing. The team's final calibration/risk module must be supplied, reviewed and benchmarked separately.
4. **Missingness shift:** Engineering fixture masks modality availability mostly at random. Actual missingness may be MNAR, correlated with disease severity, cost, demographics, center, and workflow. Assess these using approved data rather than assuming missing-at-random.
5. **Sample sizes and thresholding:** Default short runs are testing fixtures only; small strata can produce undefined or wide-interval metrics. Clinical action thresholds require specialist oversight, validation and harm analysis.
6. **Unpaired inputs:** Images and tabular data from unrelated patients cannot be combined into a valid patient-specific multimodal outcome.
7. **Real-world shifts:** Add external hospitals, device manufacturers, ultrasound quality stratification, time-period splits, site-aware evaluation and genuine deployment monitoring before clinical inference.
8. **Interpretability:** Gating weights do not establish causality. Additional explainability studies and clinician assessment would be needed.
9. **CPU timing and deployment:** Real-time constraints, RAM use, cybersecurity, signed model provenance, audit trails, data-governance processes and regulatory review are *not* established by this package.
10. **Reproducibility:** CPU deterministic settings and seeds are provided but bitwise equality across OS, BLAS and hardware is not guaranteed. Publish environment, exact input schema, study cohort and preregistered evaluation plan with any study.

## 8. Repository structure and responsibilities

```text
configs/                 two parameterized configurations
src/researcher07/
  cli.py                 strict Windows CLI and trusted checkpoint inference
  config.py              validated configuration loader
  contracts/schema.py    versioned, aligned, non-pickle array contract
  data/synthetic.py      case-level synthetic fixtures and patient disjoint splits
  data/adapters.py       external pseudonymous CSV->NPZ adapter
  models/fusion.py       six neural feature-fusion models
  models/late.py         probability-only baseline
  training/preprocessing.py train-only normalization
  training/trainer.py    seeded training, modality dropout and prediction
  training/experiment.py complete experiment/ablation/report pipeline
  evaluation/metrics.py calibrated and uncalibrated research scores
  evaluation/calibration.py reference-only temperature calibration and decisions
  evaluation/plots.py   curves and ablation figures
  integration/           versioned contracts for researchers 05 and 06
tests/                   schema, adapter, gates, calibration and full smoke tests
examples/                strictly synthetic CSV input examples
docs/                    architecture, protocol, integration and limitations
.github/workflows/       Windows strict-version CI template
```

### GitHub publication (human-controlled)

Source files are GitHub-ready; the repository is **not automatically published to any account**. From the project root after local verification:

```powershell
git init
git add .
git commit -m "Researcher07: multimodal fusion and research evaluation toolkit"
# Create an empty repository through your authenticated GitHub account first.
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git branch -M main
git push -u origin main
```

Replace `YOUR_ACCOUNT/YOUR_REPOSITORY` with the repository you created. `.gitignore` excludes datasets, outputs and checkpoints; **never upload identifiable health records, patient images or raw researcher exports to a public repository**. Check the diff (`git status` / `git diff --cached`) before every push.

## 9. Citations, reporting and contributor acknowledgment

The code is informed by established ideas; a future paper must cite *actual* reused methods and evaluate novelty beyond known gating/dropout approaches:

- Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019). *Multimodal Machine Learning: A Survey and Taxonomy.* IEEE TPAMI, 41(2), 423–443. https://doi.org/10.1109/TPAMI.2018.2798607
- Neverova, N., et al. (2016). *ModDrop: Adaptive Multi-Modal Gesture Recognition.* IEEE TPAMI, 38(8). https://doi.org/10.1109/TPAMI.2015.2461544
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML, PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
- Collins, G. S., et al. (2024). *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* BMJ 385:e078378. https://doi.org/10.1136/bmj-2023-078378

**Suggested repository citation (software, not a clinical study):** Researcher 07 Team. (2026). *Researcher 07: Missingness-Aware Multimodal Breast Cancer Classification — Research Toolkit* (Version 0.1.0) [Software]. GitHub repository URL upon publication.

**Contributors:** Researcher 05 — upstream ultrasound/clinical model interfaces and future exports; Researcher 06 — future calibration and risk policy; Researcher 07 — fusion engine, interoperability, robustness, ablation/evaluation and reproducible software. Add verified individual names, contributions, research ethics approvals and data custodianship before publication.

## 10. License and intended use

MIT license applies to the source code only. It does not license third-party data or medical images. This is a **research-engineering toolkit, not medical advice**; do not use predictions to diagnose, triage, prescribe or deny care. Its generated confidence numbers must not be interpreted as validated probabilities of cancer in real patients.
