#!/usr/bin/env python3
"""Stage 2: compare distance metrics on standardized day-28 behaviour features."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
MODELS = ROOT / "models"
for p in (TABLES, FIGURES, DOCS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_SIZE = 1800
K = 10


def main() -> None:
    df = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
    fd = pd.read_csv(TABLES / "feature_dictionary.csv")
    train = df[df["split"] == "train"].reset_index(drop=True)

    sim_features = fd[(fd["dtype"] == "numeric") & (fd["used_in_similarity"] == 1)]["feature"].tolist()
    sim_features = [c for c in sim_features if c in train.columns]
    if not sim_features:
        raise ValueError("No similarity features found")

    X_train_raw = train[sim_features].copy()
    log_cols = fd.set_index("feature").loc[sim_features, "transform"].str.contains("log1p").fillna(False)
    log_cols = log_cols[log_cols].index.tolist()
    for c in log_cols:
        X_train_raw[c] = np.log1p(X_train_raw[c].clip(lower=0))

    imputer = SimpleImputer(strategy="median", add_indicator=False)
    scaler = StandardScaler()
    X_imp = imputer.fit_transform(X_train_raw)
    X_scaled = scaler.fit_transform(X_imp)
    transformed_cols = sim_features
    Xdf = pd.DataFrame(X_scaled, columns=transformed_cols)

    joblib.dump({"features": sim_features, "log1p_features": log_cols,
                 "imputer": imputer, "scaler": scaler},
                MODELS / "stage2_preprocessor.joblib")

    # Correlation heatmap on the transformed training matrix.
    corr = Xdf.corr()
    plt.figure(figsize=(15, 12))
    sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1,
                square=False, linewidths=0.3, cbar_kws={"shrink": 0.75})
    plt.title("Correlation of transformed behaviour features (training set)")
    plt.tight_layout()
    plt.savefig(FIGURES / "correlation_heatmap.png", dpi=180)
    plt.close()

    # Sample the training set for pairwise metric comparison. Labels are not inputs;
    # they are used only to describe neighbourhood behaviour.
    sample = train.sample(n=min(SAMPLE_SIZE, len(train)), random_state=SEED).index.to_numpy()
    Xs = X_scaled[sample]
    ys = train.iloc[sample]["at_risk"].to_numpy()
    metrics = ["euclidean", "manhattan", "cosine"]
    D = {m: pairwise_distances(Xs, metric=m) for m in metrics}
    nn_sets: dict[str, np.ndarray] = {}
    nn_distances: dict[str, np.ndarray] = {}
    metric_rows = []

    for m in metrics:
        dm = D[m].copy()
        np.fill_diagonal(dm, np.inf)
        idx = np.argpartition(dm, K, axis=1)[:, :K]
        nn_sets[m] = idx
        d_sorted = np.take_along_axis(dm, idx, axis=1)
        nn_distances[m] = d_sorted
        nearest = d_sorted[:, 0]
        agreement = float(np.mean([
            ys[idx[i]] == ys[i] for i in range(len(idx))
        ]))
        sil = float(silhouette_score(D[m], ys, metric="precomputed"))
        person_agreement = np.array([ys[idx[i]].mean() if ys[i] == 1 else (1 - ys[idx[i]]).mean()
                                     for i in range(len(sample))])
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(500):
            pick = rng.integers(0, len(person_agreement), len(person_agreement))
            boot.append(person_agreement[pick].mean())
        metric_rows.append({
            "metric": m,
            "sample_n": len(sample),
            "k": K,
            "mean_nearest_neighbor_distance": float(nearest.mean()),
            "median_nearest_neighbor_distance": float(np.median(nearest)),
            "outcome_agreement_at_10": agreement,
            "agreement_ci_low": float(np.quantile(boot, 0.025)),
            "agreement_ci_high": float(np.quantile(boot, 0.975)),
            "outcome_silhouette": sil,
        })

    overlap_rows = []
    for m in metrics:
        row = {"metric": m}
        for other in metrics:
            vals = []
            for i in range(len(sample)):
                vals.append(len(set(nn_sets[m][i]) & set(nn_sets[other][i])) / K)
            row[f"overlap_at_10_vs_{other}"] = float(np.mean(vals))
        overlap_rows.append(row)
    overlap_df = pd.DataFrame(overlap_rows)
    metrics_df = pd.DataFrame(metric_rows).merge(overlap_df, on="metric")

    # Select by data structure and interpretability, not by outcome labels.
    # Euclidean is the transparent default for dense, standardized behaviour vectors.
    # Outcome agreement is reported only as a post-hoc diagnostic.
    selected_metric = "euclidean"
    metrics_df = metrics_df.sort_values(
        "metric", key=lambda x: x.map({"euclidean": 0, "manhattan": 1, "cosine": 2})
    ).reset_index(drop=True)
    metrics_df["selected"] = (metrics_df["metric"] == selected_metric).astype(int)
    metrics_df.to_csv(TABLES / "similarity_metrics.csv", index=False)

    # Build representative inspection cases from the full training set.
    t = train.copy()
    t["forum_ratio"] = t["vle_forum_clicks"] / t["vle_total_clicks"].replace(0, np.nan)
    t["quiz_ratio"] = t["vle_quiz_clicks"] / t["vle_total_clicks"].replace(0, np.nan)
    cases: list[tuple[str, int]] = []

    def add_case(label: str, candidates):
        if len(candidates) == 0:
            return
        idx = int(candidates[0])
        if idx not in [i for _, i in cases]:
            cases.append((label, idx))

    add_case("no_activity", t[t["no_activity_by_day28"] == 1].index)
    add_case("high_engagement", t["vle_total_clicks"].rank(method="first", ascending=False).nsmallest(50).index)
    add_case("forum_heavy", t.loc[t["vle_total_clicks"] > 100, "forum_ratio"].sort_values(ascending=False).head(100).index)
    add_case("quiz_heavy", t.sort_values("vle_quiz_clicks", ascending=False).head(50).index)
    add_case("assessment_only", t[(t["has_assessment_by_day28"] == 1) & (t["has_vle_activity"] == 0)].index)
    add_case("vle_only_no_early_assessment", t[(t["has_vle_activity"] == 1) & (t["has_assessment_by_day28"] == 0) & (t["vle_total_clicks"] > 50)].index)
    add_case("late_first_activity", t[t["has_vle_activity"] == 1].sort_values("vle_start_delay_days", ascending=False).head(50).index)
    add_case("declining_activity", t[t["vle_total_clicks"] > 100].sort_values("vle_activity_growth", ascending=True).head(50).index)

    # Fit nearest-neighbour search on the full training matrix with the chosen metric.
    nn = NearestNeighbors(n_neighbors=K + 1, metric=selected_metric, n_jobs=-1).fit(X_scaled)
    neighbor_rows = []
    detail_features = [
        "code_module", "code_presentation", "id_student", "final_result", "at_risk",
        "vle_total_clicks", "vle_active_days", "vle_distinct_sites", "vle_forum_clicks",
        "vle_quiz_clicks", "vle_content_clicks", "vle_start_delay_days",
        "vle_days_since_last_activity", "assessment_submitted_count", "assessment_mean_score",
        "has_vle_activity", "has_assessment_by_day28", "no_activity_by_day28",
    ]
    for label, idx in cases:
        dist, neigh = nn.kneighbors(X_scaled[idx:idx + 1], return_distance=True)
        # Drop self from the returned list.
        pairs = [(int(j), float(d)) for j, d in zip(neigh[0], dist[0]) if int(j) != idx][:K]
        base = t.loc[idx]
        for rank, (j, d) in enumerate(pairs, start=1):
            row = {
                "case_type": label,
                "representative_id_student": int(base["id_student"]),
                "representative_module": base["code_module"],
                "representative_presentation": base["code_presentation"],
                "representative_outcome": base["final_result"],
                "neighbor_rank": rank,
                "neighbor_distance": d,
            }
            nb = t.loc[j]
            for c in detail_features:
                row[f"representative_{c}"] = base[c]
                row[f"neighbor_{c}"] = nb[c]
            neighbor_rows.append(row)
    nearest_neighbors = pd.DataFrame(neighbor_rows)
    nearest_neighbors.to_csv(TABLES / "nearest_neighbors.csv", index=False)
    case_summary = nearest_neighbors.assign(
        same_outcome=nearest_neighbors["representative_final_result"].eq(nearest_neighbors["neighbor_final_result"])
    ).groupby("case_type", as_index=False).agg(
        representative_id_student=("representative_id_student", "first"),
        representative_outcome=("representative_outcome", "first"),
        neighbors_same_outcome_share=("same_outcome", "mean"),
        mean_neighbor_distance=("neighbor_distance", "mean"),
    ).sort_values("case_type")
    case_summary.to_csv(TABLES / "nearest_neighbor_case_summary.csv", index=False)

    # A compact distance-comparison chart.
    plot_df = pd.read_csv(TABLES / "similarity_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#172A46" if m != selected_metric else "#B5122E" for m in plot_df["metric"]]
    axes[0].bar(plot_df["metric"], plot_df["outcome_agreement_at_10"], color=colors)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Same-outcome share among 10 nearest neighbours")
    axes[0].set_title("Neighbour outcome agreement")
    for i, v in enumerate(plot_df["outcome_agreement_at_10"]):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center")
    axes[1].bar(plot_df["metric"], plot_df["outcome_silhouette"], color=colors)
    axes[1].set_ylabel("Outcome silhouette")
    axes[1].set_title("Outcome separation in distance space")
    for i, v in enumerate(plot_df["outcome_silhouette"]):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center")
    fig.suptitle("Distance metric comparison on the training sample")
    plt.tight_layout()
    plt.savefig(FIGURES / "distance_comparison.png", dpi=180)
    plt.close()

    # Metric decision report.
    best = metrics_df[metrics_df["selected"] == 1].iloc[0]
    euclid_row = metrics_df[metrics_df["metric"] == "euclidean"].iloc[0]
    report = f"""# Stage 2 Similarity and Distance | 相似度与距离

**Selected metric / 最终距离:** `{selected_metric}`  
**Training sample / 训练样本:** {len(sample):,} rows  
**Neighbours / 邻居数:** {K}

## Why this metric | 选择依据

Euclidean distance was chosen as the transparent default for dense, standardized behaviour vectors. Manhattan and cosine were compared as alternatives. Outcome labels were **not** used to choose the metric; they were used only after selection to describe whether the resulting neighbours had similar outcomes. The diagnostic top-{K} agreement was {euclid_row['outcome_agreement_at_10']:.4f} (bootstrap 95% CI {euclid_row['agreement_ci_low']:.4f}-{euclid_row['agreement_ci_high']:.4f}), and the three metrics were close. This supports interpretability, not a claim that one metric is universally superior.

选择 Euclidean，是因为标准化后的稠密行为特征需要一个透明、常用的默认距离；Manhattan 和 Cosine 作为对照。目标标签没有参与距离选择，只在选择完成后用于描述近邻结果是否相似。Euclidean 的 top-{K} 同结果比例为 {euclid_row['outcome_agreement_at_10']:.4f}（bootstrap 95% CI {euclid_row['agreement_ci_low']:.4f}-{euclid_row['agreement_ci_high']:.4f}），三种距离差异不大。这只支持“该距离可解释”，不能声称它在所有任务中最好。

## Transformations | 变换

- Count-like VLE and assessment features: `log1p`.
- All numeric similarity features: median imputation fitted on train, then `StandardScaler` fitted on train.
- Categorical and outcome fields: excluded from distance.

## Files | 输出

- `outputs/tables/similarity_metrics.csv`
- `outputs/tables/nearest_neighbors.csv`
- `outputs/tables/nearest_neighbor_case_summary.csv`
- `outputs/figures/correlation_heatmap.png`
- `outputs/figures/distance_comparison.png`
- `models/stage2_preprocessor.joblib`
"""
    (DOCS / "stage2_report.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "train_rows": len(train),
        "similarity_features": len(sim_features),
        "log1p_features": len(log_cols),
        "sample_n": len(sample),
        "selected_metric": selected_metric,
        "metrics": metrics_df.to_dict(orient="records"),
        "inspection_cases": [{"case": c, "id_student": int(t.loc[i, "id_student"]), "module": t.loc[i, "code_module"]} for c, i in cases],
    }, indent=2))


if __name__ == "__main__":
    main()
