# Stage 1-3 Code Guide
## Environment setup

Use Python 3.12 and run these commands from the repository root on macOS or Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Download OULAD and extract the seven CSV files into `data/raw/oulad/` as described in `README.md`.

Run these scripts in order from the project root with the local virtual environment:

```bash
.venv/bin/python scripts/02_stage1_clean_features.py
.venv/bin/python scripts/03_stage2_similarity.py
.venv/bin/python scripts/04_stage3_classification.py
.venv/bin/python scripts/validate_stage1_3.py
```

The modelling bundle is `models/stage3_classifier_bundle.joblib` (about 92 MB).
It contains the fitted preprocessing pipeline, all three classifiers, the selected model,
the frozen thresholds, and the feature lists. It is intentionally excluded from Git
because it is a build artefact; rerun Stage 3 to recreate it exactly.

## Important leakage controls

- Day-28 cutoff: only VLE rows with `0 <= date <= 27`.
- Assessment cutoff: only submissions with `0 <= date_submitted <= 27`.
- The `final_result` and `at_risk` fields are never model features.
- Imputation, scaling and one-hot encoding are fitted only on the training split.
- Splits are grouped by `id_student`, with zero student overlap.
- Model and threshold selection happen on validation data before test access.

## Main results location

- Sample-level data card: `docs/data_card.md`
- Stage 1 record: `docs/stage1_report.md`
- Stage 2 record: `docs/stage2_report.md`
- Model card: `docs/model_card.md`
- Combined summary: `docs/stage1_3_summary.md`
- Automated checks: `outputs/tables/stage1_3_validation.csv`
