# Data Contract v1.0 — Researcher 05 / Researcher 07

Input is **case-aligned**, not file-order aligned. Each row is one case. `case_id` must be unique and `patient_id` pseudonymous. A patient can have multiple cases, possibly different lesion labels. Both modalities on a row must refer to this specific case/patient and compatible time-point. Labels are case-level.

The `ingest` command requires the following CSV headers:

- `case_id`: nonempty unique case ID;
- `patient_id`: nonempty pseudonymous group ID;
- `label`: `0`, `1`, or blank for inference-only;
- `image_available` and `clinical_available`: `0`, `1`, `true`, `false`;
- `image_features` and `clinical_features`: JSON lists with dimensions set by CLI; may be blank;
- `image_probability`, `clinical_probability`: finite malignancy probability in `[0,1]`; may be blank;
- `image_model_version`, `clinical_model_version`: nonempty model export versions when corresponding modality available.

A modality is `available` if *either* features or probability are present; availability contradictions are errors. Prediction-only rows support only `late` without later feature extraction. Feature-only rows support feature methods; absence of probabilities causes late-fusion abstention if no prediction from either source. No branch will silently synthesize missing upstream predictions or features. Missing feature and probability values are represented by zeros with independently explicit masks, never by fabricated clinical measurements.

The serialized v1.0 NPZ keys:

`schema_version`, `case_ids`, `patient_ids`, `labels`, `image_features`, `clinical_features`, `image_mask`, `clinical_mask`, `image_probability`, `clinical_probability`, `image_pred_mask`, `clinical_pred_mask`.

All numeric features must be finite, probabilities within `[0,1]`, masks binary and case IDs unique. File loading uses `allow_pickle=False`. The application rejects incompatible schema versions, unexpected dimensions, malformed flags, NaNs, infinities and misaligned lengths.

### No raw identifiers or protected data

Never send names, contact information, dates of birth, addresses, hospitals' internal IDs, unredacted clinical narratives or medical images through this example CSV. Ensure the actual organization approves the required pseudonymization and that the provenance of embeddings is traceable in protected internal records. GitHub may contain the schema but not patient data.
