# Architecture — Researcher 07 (Version 1.0)

## Data flow

Researcher 05 upstream outputs -> Pseudonymous case-level CSV -> strict adapter -> non-pickle NPZ -> patient-level stratified split -> train-only modality-specific normalization -> trainable feature networks and fixed late fusion -> held-out validation and separate calibrator-fit split -> untouched held-out test set -> metrics/subgroups/plots/checkpoints. Researcher 06's actual calibration/decision module is a future external adapter, not included in this repository.

## Interfaces

`FusionDataset` holds 11 aligned arrays, with separate feature and probability masks. The available means reflect actual exported data, not assumed values. Feature branches do not silently accept prediction-only input. Late fusion works with probability-only input. If all required modalities are absent, output is NaN plus eligibility=false; downstream selective decision maps that to -1 (abstain).

## Security / misuse boundaries

NPZ loading sets `allow_pickle=False`. Neural model restoration uses `torch.load(weights_only=True)` but users must load **only trusted files** and validate signed provenance for external checkpoints. CSV parsing never evaluates arbitrary Python. Patient IDs must be pseudonymous before data export. Source control excludes patient data and checkpoints. No network logging, remote endpoints, clinical patient interface, electronic health record integration or hospital deployment is provided.

## Gated fusion

Two modality-specific linear-ReLU projections map image and clinical representations to equal hidden dimension. Two trainable scalar gate heads take a projection plus an availability vector. Absent modality score is masked from the softmax and receives exactly zero weight, with normalized weights on present modalities. The final head receives gated projected features plus availability vector. In training `proposed` applies stochastic modality dropout without removing the last originally observed modality. `gated` disables stochastic dropout. `missing_concat` enables modality dropout and explicitly includes masks but does not learn gate weights. `concat` requires complete cases. All outputs are uncalibrated logits until a reference calibration stage is fitted.

## Pipeline phases

1. Phase 01: Python and PyTorch strict environment check, contracts, adapters, input validations, unit tests.
2. Phase 02: reproducible synthetic fixture, patient-group split, image-only/clinical-only and late baselines.
3. Phase 03: concatenation, missingness-aware concatenation, masked gating, proposed masked gating+dropout.
4. Phase 04: researcher 05 import and researcher 06 protocol boundary (no unprovided collaborator components claimed).
5. Phase 05: per-seed fitting, patient-disjoint validation/calibration/test, missingness strata, raw/calibrated metrics and cluster bootstrap confidence intervals.
6. Phase 06: JSON/CSV artifacts, research plots, test suite and professional README.

## Explicit limitations

Version 1 supports fixed-dimensional embeddings; it is not a universal ingestion system for pixel images, laboratory measurement series, and arbitrary spreadsheets. Transform raw data with validated upstream encoders before import. Any new feature dimensions require fresh training. The model is trained without validated clinical cohort data; synthetic performance is not efficacy evidence.
