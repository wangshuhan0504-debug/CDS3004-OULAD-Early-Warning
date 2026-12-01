# CDS3004 Data Mining Group Project

**Working title:** Who falls behind? Early warning from learning-platform behaviour  
**中文标题:** 谁会在课程中掉队？基于学习平台行为数据的早期预警

This repository contains the reproducible analysis for a two-person CDS3004 data-mining project using the Open University Learning Analytics Dataset (OULAD).

## Project status

- [x] Stage 0 - Data collection and audit
- [x] Stage 1 - Data cleaning and preprocessing
- [x] Stage 2 - Similarity and distance
- [x] Stage 3 - Classification
- [x] Stage 4 - Clustering
- [x] Stage 5 - Association rule mining
- [x] Stage 6 - Evaluation and interpretation
- [ ] Stage 7 - Communication and submission

The authoritative execution plan is `output/docx/CDS3004_Data_Mining_Project_Stage_Plan_CN_EN.docx`.

## Stage 1-3 results

See `docs/stage1_3_summary.md`, `docs/stage1_report.md`, `docs/stage2_report.md`, `docs/model_card.md`, and `docs/stage4_6_summary.md`.

Key result: with a top-15% alert budget, Random Forest reaches test precision **0.9815**, recall **0.2678**, F1 **0.4207** and PR-AUC **0.8737**.

Validation: `python scripts/validate_stage1_3.py` and `python scripts/validate_stage4_6.py`

## Data source

Open University Learning Analytics Dataset (OULAD):

- Official collection: https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/
- UCI mirror used for the snapshot: https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset
- Licence: CC BY 4.0
- Citation: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171

Raw data are not committed because they are large. To reproduce Stage 0, download the archive and extract the seven CSV files into `data/raw/oulad/`.

Archive checksum:

```text
SHA-256 f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4
MD5     ea9f1293b549c3a93b70b8d349b442e2
```

## Stage 0 outputs

```bash
python scripts/01_stage0_audit.py
```

Generated files:

- `docs/data_card.md` - bilingual data card
- `docs/stage0_audit_summary.md` - one-page audit summary
- `outputs/tables/file_manifest.csv` - raw file checksums
- `outputs/tables/table_inventory.csv` - row counts, grain and keys
- `outputs/tables/column_profile.csv` - missingness and value ranges
- `outputs/tables/target_distribution.csv` - final_result classes
- `outputs/tables/target_by_module.csv` - outcome by module-presentation
- `outputs/tables/data_quality_audit.csv` - quality issues
- `outputs/tables/key_integrity.csv` - join integrity checks
- `outputs/tables/activity_coverage_summary.csv` - VLE/assessment coverage
- `outputs/tables/stage0_validation.csv` - automated Stage 0 checks
- `outputs/figures/schema.png` - relational schema
- `outputs/figures/target_distribution.png` - outcome distribution
- `outputs/figures/activity_coverage.png` - coverage vs at-risk share

Run the Stage 0 validator with:

```bash
python scripts/validate_stage0.py
```

Stage 0 review and Agent-use records are in `docs/stage0_acceptance.md` and `docs/agent_usage_log.md`.

## Key Stage 0 findings

- 32,593 student-module-presentation records from 28,785 unique students.
- 10,655,280 raw `studentVle` rows, but the student-site-day key is not unique. Stage 1 must aggregate `sum_click`.
- 3,365 student-module-presentations have no VLE record; 99.91% of these are at-risk. This is a descriptive association, not causal evidence.
- 6,750 records have no assessment record; 99.96% are at-risk. This full-table statistic must not be used directly as a day-28 predictor.
- 52.80% of records are at-risk (`Fail` + `Withdrawn`).
- Split all modelling data by `id_student`, not by random rows.

## Team roles

- Member A: data and patterns (Stages 0, 1 and 4)
- Member B: prediction and rules (Stages 3 and 5)
- Shared: Stages 2, 6 and 7

## Environment

Stage 0 was generated with:

```text
Python 3.12
pandas 2.2.3
numpy 2.3.5
Pillow 13.0.0
```

See `outputs/tables/audit_environment.csv` for the exact run metadata.
