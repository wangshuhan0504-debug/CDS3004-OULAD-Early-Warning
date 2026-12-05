# Who Falls Behind? Early Warning from Learning-Platform Behaviour

**CDS3004 Data Mining Group Project**

This project uses the Open University Learning Analytics Dataset (OULAD) to identify students who may need support, using learning-platform activity and assessment submissions from the first four weeks of a course.

Each record represents one student in one module presentation. The at-risk label combines `Fail` and `Withdrawn`. The analysis covers data quality, feature engineering, similarity, classification, clustering, and association rule mining.

## Analysis workflow

```mermaid
flowchart LR
    A["OULAD data"] --> B["Build features from days 0–27"]
    B --> C["Classification<br/>Rank records by risk"]
    B --> D["Clustering<br/>Describe behaviour profiles"]
    B --> E["Association rules<br/>Identify patterns linked to risk"]
```

See the [Project Code Guide](CODE_GUIDE.md) for the full workflow.

## Main result

The Random Forest alert threshold was set on the validation split to target a 15% alert budget. On the test split, it flagged **703 of 4,904 records (14.34%)**. Of those flagged records, **690** had an at-risk outcome.

| Test metric | Random Forest |
|---|---:|
| Precision | 0.9815 |
| Recall | 0.2678 |
| F1 | 0.4207 |
| PR-AUC | 0.8737 |

![Random Forest confusion matrix on the held-out test set](confusion_matrix.png)

The alert list was highly precise and covered about 27% of all at-risk test records. It can help staff prioritise a small set of cases for review. The study did not measure the effect of contacting students.

## Data source

- [Open University dataset page](https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/)
- [UCI dataset page](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
- [Download the OULAD archive](https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip)
- Licence: CC BY 4.0
- Citation: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics Dataset. *Scientific Data*, 4, 170171. [https://doi.org/10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171)

Download the archive and extract the seven CSV files into `data/raw/oulad/`. The raw data are obtained separately because the VLE activity file is large.

Checksums for the archive used in the original analysis:

```text
SHA-256 f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4
MD5     ea9f1293b549c3a93b70b8d349b442e2
```

## Run the project

Use **Python 3.12** and follow the [Project Code Guide](CODE_GUIDE.md) for installation, data preparation, the full script order, and validation commands. Python dependencies are listed in [`requirements.txt`](requirements.txt), and the analysis and validation scripts are in [`scripts/`](scripts/).

The scripts generate audit and evaluation documents under `docs/`, result tables under `outputs/tables/`, and figures under `outputs/figures/`. Stage 1 generates the processed dataset, and Stage 3 generates the fitted classifier bundle.

Some dependency versions are unpinned. Agreement with the original results has not been verified in a fresh environment.

## Evaluation notes

- The first-four-week observation window covers relative days **0–27** for VLE activity and assessment submissions.
- The main train, validation, and test splits are grouped by `id_student` so a student stays in one split.
- The supplementary five-fold CV is stratified by record within the main training split. Some students appear in multiple folds, which limits what this check establishes about performance on unseen students.
