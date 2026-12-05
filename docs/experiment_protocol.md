# Experiment Protocol — pre-data specification

## Outcomes and comparison

Primary future real-data hypothesis: the `proposed` masked-gate+modality-dropout method improves patient-disjoint AUROC/AUPRC and usable coverage compared with a fixed late-fusion baseline, unimodal baselines, complete-case concatenation, missing-mask concatenation and gating without training dropout. **No improvement is presumed or guaranteed.** Secondary measures: sensitivity, specificity, Brier score, ECE, abstention coverage, selective accuracy, and patient-cluster bootstrap AUROC CI.

## Population definition

An independent data steward must specify eligibility criteria, pathology or appropriate reference standard, handling of bilateral lesions and multiple images per case, patient-time consistency, covariates and missingness provenance, and approval for use. Do not join unrelated patient records. Never evaluate a model on observations used to fit it, tune hyperparameters, fit the normalization parameters or calibrate it.

## Partitioning

Group by patient, not image. Default 65% train, 15% validation (early stop), 10% calibration fit and 10% test. Each patient is assigned to one split; a patient with different case labels is stratified by malignancy presence. If multiple centers are present, add a center-external test to assess transportability; patient grouping alone is insufficient to address site leakage.

## Preprocessing / labels

`label=0` benign, `label=1` malignant, `label=-1` unknown for inference only. Training and metrics do not accept unknown labels. Normalize each embedding dimension based on observed training cases only; ensure feature encoders from researcher 05 were themselves trained without test contamination. Missing vectors stay zero with explicit binary masks. Predictions for missing modalities are also zero but masked out. Do not use raw logits in the probability columns.

## Ablation controls

Keep patient splits, training epochs, learning rate, optimizer and hidden units comparable across trainable models. `late` uses predictions supplied by researcher 05, and is not directly comparable on training budgets or upstream-model selection; discuss this explicitly. `concat` evaluates only complete cases; always report denominator and coverage alongside performance. Repeat seeds and future external tests; report variability and patient-level confidence intervals, not cherry-picked single runs.

## Calibration and decisions

Fit reference temperature scaling **only on the calibration partition** after upstream model fitting. Never calibrate on test. Two arbitrary reference thresholds 0.40/0.60 create abstention; they are not clinically chosen operating points. The future researcher 06 module must supply its own documented threshold and calibration policy and be audited separately.

## Missingness robustness

Current synthetic generation induces largely random modality missingness and preserves at least one available modality in generated fixtures. Tests explicitly cover the all-missing case, requiring abstention. For real experiments evaluate actual missingness rates, conditional missingness due to clinical indications and hospital workflow, and MNAR sensitivity; do not claim this fixture establishes MNAR robustness.

## Study reporting

Any real-data research paper should comply with TRIPOD+AI when applicable, report source/hospital selection and label reference standard, patient demographic and clinical subgroups, exact data availability and exclusion rules, missingness patterns, hyperparameter-search protocol, seed variation, model provenance and all failures. Carry an explicit ethics/consent and data-management statement. Avoid deployment claims without evidence.
