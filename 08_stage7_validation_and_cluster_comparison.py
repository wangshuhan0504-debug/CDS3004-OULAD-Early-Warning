#!/usr/bin/env python3
"""Stage 7 addendum: stratified 5-fold CV and clustering model comparison.

The cross-validation uses only the sealed training split. All preprocessing is
refit inside each fold. The clustering comparison uses one shared behaviour
feature matrix for K-means, Ward and DBSCAN.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import kneighbors_graph
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
for p in (TABLES, FIGURES, DOCS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
CAPACITY = 0.15
N_FOLDS = 5


def build_preprocessor(numeric_features, count_features, categorical_features):
    """Mirror the leakage-safe preprocessing used by the main classifier."""
    numeric_count = [c for c in numeric_features if c in count_features]
    numeric_other = [c for c in numeric_features if c not in count_features]
    count_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if numeric_count:
        transformers.append(("num_count", count_pipe, numeric_count))
    if numeric_other:
        transformers.append(("num_other", other_pipe, numeric_other))
    if categorical_features:
        transformers.append(("cat", cat_pipe, categorical_features))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def capacity_threshold(scores: np.ndarray, capacity: float = CAPACITY) -> float:
    return float(np.quantile(scores, 1.0 - capacity, method="higher"))


def fold_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    threshold = capacity_threshold(score)
    pred = (score >= threshold).astype(int)
    return {
        "threshold": threshold,
        "alert_count": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "roc_auc": float(roc_auc_score(y_true, score)),
    }


def classification_cv(df: pd.DataFrame, fd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    num_features = fd[fd["dtype"] == "numeric"].query("used_in_classification == 1")["feature"].tolist()
    cat_features = fd[fd["dtype"] == "categorical"].query("used_in_classification == 1")["feature"].tolist()
    num_features = [c for c in num_features if c in df.columns]
    cat_features = [c for c in cat_features if c in df.columns]
    count_features = set(fd.loc[fd["transform"].str.contains("log1p", na=False), "feature"])

    train = df[df["split"] == "train"].reset_index(drop=True)
    X = train[num_features + cat_features].copy()
    y = train["at_risk"].astype(int).to_numpy()
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            max_depth=18,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
        "logistic_regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        ),
    }

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows: list[dict[str, float | int | str]] = []
    oof_rows: list[pd.DataFrame] = []
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), 1):
        preprocessor = build_preprocessor(num_features, count_features, cat_features)
        x_train = preprocessor.fit_transform(X.iloc[train_idx])
        x_valid = preprocessor.transform(X.iloc[valid_idx])
        y_train = y[train_idx]
        y_valid = y[valid_idx]
        for model_name, estimator in models.items():
            fitted = clone(estimator).fit(x_train, y_train)
            score = fitted.predict_proba(x_valid)[:, 1]
            threshold = capacity_threshold(score)
            pred = (score >= threshold).astype(int)
            metrics = fold_metrics(y_valid, score)
            rows.append({
                "fold": fold,
                "model": model_name,
                "n": int(len(valid_idx)),
                "positives": int(y_valid.sum()),
                "positive_rate": float(y_valid.mean()),
                "n_train": int(len(train_idx)),
                **metrics,
            })
            oof_rows.append(pd.DataFrame({
                "fold": fold,
                "model": model_name,
                "row_index": valid_idx,
                "id_student": train.loc[valid_idx, "id_student"].to_numpy(),
                "code_module": train.loc[valid_idx, "code_module"].to_numpy(),
                "y_true": y_valid,
                "y_score": score,
                "y_pred_top15": pred,
            }))

    cv_results = pd.DataFrame(rows)
    cv_results.to_csv(TABLES / "classification_5fold_cv.csv", index=False)
    pd.concat(oof_rows, ignore_index=True).to_csv(
        TABLES / "classification_5fold_oof_predictions.csv", index=False
    )

    metric_cols = ["pr_auc", "roc_auc", "precision", "recall", "f1", "alert_rate"]
    summary_parts = []
    for model_name, group in cv_results.groupby("model", sort=False):
        row: dict[str, float | int | str] = {
            "model": model_name,
            "folds": int(group["fold"].nunique()),
            "n_total": int(group["n"].sum()),
            "positive_rate": float(group["positives"].sum() / group["n"].sum()),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_sd"] = float(group[col].std(ddof=1))
            row[f"{col}_min"] = float(group[col].min())
            row[f"{col}_max"] = float(group[col].max())
        summary_parts.append(row)
    summary = pd.DataFrame(summary_parts)
    summary.to_csv(TABLES / "classification_5fold_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 4.55))
    colors = {"random_forest": "#0F766E", "logistic_regression": "#B5122E"}
    labels = {"random_forest": "Random forest", "logistic_regression": "Logistic regression"}
    for model_name, group in cv_results.groupby("model", sort=False):
        group = group.sort_values("fold")
        ax.plot(
            group["fold"], group["pr_auc"], marker="o", linewidth=2.2,
            markersize=7, color=colors[model_name], label=labels[model_name],
        )
        mean = group["pr_auc"].mean()
        ax.axhline(mean, color=colors[model_name], linestyle="--", linewidth=1.0, alpha=0.65)
        ax.text(
            5.10, mean, f"{mean:.3f}", color=colors[model_name],
            fontsize=9, va="center", ha="left", fontweight="bold",
        )
    ax.set_xticks(range(1, N_FOLDS + 1))
    ax.set_xlim(0.75, 5.48)
    ax.set_ylim(0.858, 0.882)
    ax.set_xlabel("Stratified fold")
    ax.set_ylabel("Fold PR-AUC")
    ax.set_title("Five-fold validation PR-AUC (training split only)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", frameon=False, ncol=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "classification_5fold_pr_auc.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return cv_results, summary


def behaviour_matrix(df: pd.DataFrame, fd: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame, np.ndarray]:
    features = fd[(fd["dtype"] == "numeric") & (fd["used_in_similarity"] == 1)]["feature"].tolist()
    if any(c in {"final_result", "at_risk", "split"} for c in features):
        raise ValueError("Outcome leakage in clustering features")
    train = df[df["split"] == "train"].reset_index(drop=True)
    x_raw = train[features].copy()
    log_features = fd.set_index("feature").loc[features, "transform"].str.contains("log1p").fillna(False)
    log_features = log_features[log_features].index.tolist()
    for col in log_features:
        x_raw[col] = np.log1p(x_raw[col].clip(lower=0))
    x = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(x_raw))
    return x, features, train, train["at_risk"].astype(int).to_numpy()


def cluster_metrics(x: np.ndarray, labels: np.ndarray, at_risk: np.ndarray) -> dict[str, float | int]:
    non_noise = labels != -1
    sizes = np.bincount(labels[non_noise])
    n_clusters = int(len(sizes))
    noise_share = float((~non_noise).mean())
    silhouette = float("nan")
    if n_clusters >= 2 and non_noise.sum() >= 3:
        silhouette = float(silhouette_score(
            x[non_noise], labels[non_noise],
            sample_size=min(8000, int(non_noise.sum())), random_state=SEED,
        ))
    return {
        "n_clusters": n_clusters,
        "noise_records": int((~non_noise).sum()),
        "noise_share": noise_share,
        "assigned_share": float(non_noise.mean()),
        "min_cluster_records": int(sizes.min()) if n_clusters else 0,
        "max_cluster_records": int(sizes.max()) if n_clusters else 0,
        "min_cluster_share": float(sizes.min() / len(labels)) if n_clusters else float("nan"),
        "max_cluster_share": float(sizes.max() / len(labels)) if n_clusters else float("nan"),
        "silhouette_non_noise": silhouette,
        "at_risk_share_min_cluster": float(at_risk[non_noise][labels[non_noise] == sizes.argmin()].mean()) if n_clusters else float("nan"),
    }


def clustering_comparison(df: pd.DataFrame, fd: pd.DataFrame, summary: pd.DataFrame):
    x, features, train, at_risk = behaviour_matrix(df, fd)

    kmeans = KMeans(n_clusters=4, n_init=20, max_iter=500, random_state=SEED)
    kmeans_labels = kmeans.fit_predict(x)

    connectivity = kneighbors_graph(x, n_neighbors=15, mode="connectivity", include_self=True, n_jobs=-1)
    ward = AgglomerativeClustering(
        n_clusters=4,
        linkage="ward",
        connectivity=connectivity,
        compute_full_tree=False,
    )
    ward_labels = ward.fit_predict(x)

    rows = []
    models = {
        "K-means": (kmeans_labels, "k=4; n_init=20"),
        "Ward": (ward_labels, "k=4; 15-NN connectivity"),
    }
    for name, (labels, params) in models.items():
        row = {"model": name, "params": params, **cluster_metrics(x, labels, at_risk)}
        row["ari_vs_kmeans"] = float(adjusted_rand_score(kmeans_labels, labels))
        rows.append(row)

    # DBSCAN is tuned on the same feature matrix. We deliberately choose the
    # best-silhouette run that returns four groups and <=10% noise, so the
    # comparison is against a four-group support design rather than an arbitrary
    # number of micro-clusters.
    dbscan_rows = []
    for min_samples in (10, 20, 30, 50):
        for eps in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
            labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(x)
            row = {
                "min_samples": min_samples,
                "eps": eps,
                **cluster_metrics(x, labels, at_risk),
            }
            row["meets_four_cluster_noise_rule"] = int(
                row["n_clusters"] == 4 and row["noise_share"] <= 0.10
            )
            dbscan_rows.append((row, labels))
    dbscan_grid = pd.DataFrame([r for r, _ in dbscan_rows])
    valid = dbscan_grid[dbscan_grid["meets_four_cluster_noise_rule"] == 1].copy()
    if valid.empty:
        raise RuntimeError("No DBSCAN configuration met the four-cluster/noise rule")
    selected = valid.sort_values(
        ["silhouette_non_noise", "noise_share"], ascending=[False, True]
    ).iloc[0]
    selected_key = (int(selected["min_samples"]), float(selected["eps"]))
    selected_labels = next(
        labels for row, labels in dbscan_rows
        if int(row["min_samples"]) == selected_key[0] and float(row["eps"]) == selected_key[1]
    )
    selected_metrics = cluster_metrics(x, selected_labels, at_risk)
    rows.append({
        "model": "DBSCAN",
        "params": f"eps={selected_key[1]:.1f}; min_samples={selected_key[0]}",
        **selected_metrics,
        "ari_vs_kmeans": float(adjusted_rand_score(kmeans_labels, selected_labels)),
    })
    dbscan_grid.to_csv(TABLES / "dbscan_tuning_grid.csv", index=False)

    comparison = pd.DataFrame(rows)
    comparison["selected_for_deployment"] = (comparison["model"] == "K-means").astype(int)
    comparison.to_csv(TABLES / "clustering_model_comparison.csv", index=False)

    # Cluster sizes and post-hoc risk shares.
    size_rows = []
    for name, labels in {
        "K-means": kmeans_labels,
        "Ward": ward_labels,
        "DBSCAN": selected_labels,
    }.items():
        values, counts = np.unique(labels, return_counts=True)
        for label, count in zip(values, counts):
            mask = labels == label
            size_rows.append({
                "model": name,
                "cluster_label": int(label),
                "cluster_name": "Noise" if label == -1 else f"C{int(label)}",
                "n": int(count),
                "share": float(count / len(labels)),
                "at_risk_share_posthoc": float(at_risk[mask].mean()),
            })
    size_table = pd.DataFrame(size_rows)
    size_table.to_csv(TABLES / "clustering_comparison_size_profiles.csv", index=False)

    # Compact, presentation-ready comparison figure.
    fig = plt.figure(figsize=(10.4, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.55)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    methods = ["K-means", "Ward", "DBSCAN"]
    palette = ["#172A46", "#0F766E", "#B5122E", "#D97706", "#6B7280"]
    for y, method in enumerate(methods[::-1]):
        group = size_table[size_table["model"] == method].copy()
        group = group.sort_values(["share"], ascending=False)
        left = 0.0
        for j, row in enumerate(group.itertuples()):
            width = row.share
            color = "#9CA3AF" if row.cluster_label == -1 else palette[min(j, 3)]
            ax1.barh(y, width, left=left, color=color, edgecolor="white", height=0.56)
            if width >= 0.075:
                ax1.text(left + width / 2, y, f"{width:.1%}", ha="center", va="center",
                         fontsize=8.3, color="white", fontweight="bold")
            left += width
    ax1.set_yticks(range(len(methods)))
    ax1.set_yticklabels(methods[::-1], fontsize=10.5, fontweight="bold")
    ax1.set_xlim(0, 1)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.set_xlabel("Share of training records")
    ax1.set_title("Cluster-size balance", loc="left", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.20)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    xpos = np.arange(len(methods))
    width = 0.24
    col = comparison.set_index("model").loc[methods]
    ax2.bar(xpos - width, col["silhouette_non_noise"], width, color="#172A46", label="Silhouette")
    ax2.bar(xpos, col["min_cluster_share"], width, color="#0F766E", label="Smallest cluster")
    ax2.bar(xpos + width, col["noise_share"], width, color="#B5122E", label="Noise")
    for i, (sil, small, noise) in enumerate(zip(
        col["silhouette_non_noise"], col["min_cluster_share"], col["noise_share"]
    )):
        ax2.text(i - width, sil + 0.012, f"{sil:.3f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(i, small + 0.012, f"{small:.1%}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(i + width, noise + 0.012, f"{noise:.1%}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(methods, fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 0.60)
    ax2.set_ylabel("Score / share")
    ax2.set_title("Separation versus usability", loc="left", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.20)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    fig.text(0.01, 0.01,
             "Silhouette excludes DBSCAN noise. Larger silhouette is not useful when one cluster holds almost every record and the smallest cluster is negligible.",
             fontsize=7.8, color="#667085")
    fig.savefig(FIGURES / "clustering_model_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = f"""# Stage 7 addendum | 5-fold CV and clustering comparison

## 1. Stratified 5-fold cross-validation

- Scope: **training split only** (`n={len(train):,}`), so the sealed validation and test sets are untouched.
- Each fold refits imputation, log transforms, scaling and one-hot encoding inside the fold.
- The same random-forest and logistic-regression specifications from the main analysis are reused.
- At 15% capacity, the threshold is calculated separately inside each held-out fold.

| Model | PR-AUC | ROC-AUC | Precision @15% | Recall @15% |
|---|---:|---:|---:|---:|
| Random forest | {summary.set_index('model').loc['random_forest','pr_auc_mean']:.3f} ± {summary.set_index('model').loc['random_forest','pr_auc_sd']:.3f} | {summary.set_index('model').loc['random_forest','roc_auc_mean']:.3f} ± {summary.set_index('model').loc['random_forest','roc_auc_sd']:.3f} | {summary.set_index('model').loc['random_forest','precision_mean']:.3f} | {summary.set_index('model').loc['random_forest','recall_mean']:.3f} |
| Logistic regression | {summary.set_index('model').loc['logistic_regression','pr_auc_mean']:.3f} ± {summary.set_index('model').loc['logistic_regression','pr_auc_sd']:.3f} | {summary.set_index('model').loc['logistic_regression','roc_auc_mean']:.3f} ± {summary.set_index('model').loc['logistic_regression','roc_auc_sd']:.3f} | {summary.set_index('model').loc['logistic_regression','precision_mean']:.3f} | {summary.set_index('model').loc['logistic_regression','recall_mean']:.3f} |

The random forest has only a very small PR-AUC advantage over logistic regression (about {summary.set_index('model').loc['random_forest','pr_auc_mean'] - summary.set_index('model').loc['logistic_regression','pr_auc_mean']:.4f}), smaller than the fold-to-fold variation. The stable result is the ranking quality and the top-15% trade-off, not a claim that one model is decisively better.

## 2. Clustering comparison

All three methods use the same **{len(features)} standardised behaviour features** on the training split. K-means and Ward are fixed to four groups; Ward uses a 15-nearest-neighbour connectivity graph for tractability. DBSCAN searches `eps` and `min_samples`; the reported run is the best-silhouette configuration with exactly four clusters and no more than 10% noise.

| Method | Clusters | Silhouette | Smallest cluster | Largest cluster | Noise | ARI vs K-means |
|---|---:|---:|---:|---:|---:|---:|
"""
    for row in comparison.itertuples():
        report += (
            f"| {row.model} | {row.n_clusters} | {row.silhouette_non_noise:.3f} | "
            f"{row.min_cluster_share:.1%} | {row.max_cluster_share:.1%} | "
            f"{row.noise_share:.1%} | {row.ari_vs_kmeans:.3f} |\n"
        )
    report += f"""
**Conclusion.** Ward and K-means recover a very similar four-group structure (ARI = {comparison.set_index('model').loc['Ward','ari_vs_kmeans']:.3f}). DBSCAN can obtain a higher silhouette because it isolates a few very dense micro-groups, but the largest cluster contains {comparison.set_index('model').loc['DBSCAN','max_cluster_share']:.1%} of students and the smallest only {comparison.set_index('model').loc['DBSCAN','min_cluster_share']:.1%}. That is not a usable four-pathway support scheme. K-means is retained for deployment because it assigns every record, is stable, and produces interpretable group sizes; Ward is a strong validation benchmark.

## Outputs

- `outputs/tables/classification_5fold_cv.csv`
- `outputs/tables/classification_5fold_summary.csv`
- `outputs/tables/classification_5fold_oof_predictions.csv`
- `outputs/figures/classification_5fold_pr_auc.png`
- `outputs/tables/clustering_model_comparison.csv`
- `outputs/tables/clustering_comparison_size_profiles.csv`
- `outputs/tables/dbscan_tuning_grid.csv`
- `outputs/figures/clustering_model_comparison.png`
"""
    (DOCS / "stage7_validation_addendum.md").write_text(report, encoding="utf-8")
    return comparison, summary, size_table


def main() -> None:
    df = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
    fd = pd.read_csv(TABLES / "feature_dictionary.csv")
    cv_results, cv_summary = classification_cv(df, fd)
    comparison, _, size_table = clustering_comparison(df, fd, cv_summary)
    print(json.dumps({
        "cv_summary": cv_summary[["model", "pr_auc_mean", "pr_auc_sd", "roc_auc_mean", "precision_mean", "recall_mean"]].to_dict(orient="records"),
        "clustering_comparison": comparison.to_dict(orient="records"),
        "clustering_sizes": size_table.to_dict(orient="records"),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
