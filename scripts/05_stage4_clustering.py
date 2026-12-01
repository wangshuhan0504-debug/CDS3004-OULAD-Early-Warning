#!/usr/bin/env python3
"""Stage 4: behaviour-only K-means clustering and post-hoc profiling."""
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
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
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
K_RANGE = range(2, 9)
SELECTED_K = 4
N_SEED_RUNS = 10
N_BOOTSTRAP = 20
BOOTSTRAP_FRAC = 0.8


def main() -> None:
    df = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
    fd = pd.read_csv(TABLES / "feature_dictionary.csv")

    # Behaviour features only. No outcome, no target-derived field, no demographics/module.
    features = fd[
        (fd["dtype"] == "numeric") & (fd["used_in_similarity"] == 1)
    ]["feature"].tolist()
    if any(c in {"final_result", "at_risk", "split"} for c in features):
        raise ValueError("Outcome leakage in cluster features")

    train = df[df["split"] == "train"].reset_index(drop=True)
    X_raw = train[features].copy()
    log_features = fd.set_index("feature").loc[features, "transform"].str.contains("log1p").fillna(False)
    log_features = log_features[log_features].index.tolist()
    for c in log_features:
        X_raw[c] = np.log1p(X_raw[c].clip(lower=0))

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X = scaler.fit_transform(imputer.fit_transform(X_raw))

    # K selection: statistical evidence plus a business-usability rule.
    selection_rows = []
    fits: dict[int, KMeans] = {}
    for k in K_RANGE:
        model = KMeans(n_clusters=k, n_init=20, max_iter=500, random_state=SEED)
        labels = model.fit_predict(X)
        sizes = np.bincount(labels, minlength=k)
        sil = silhouette_score(X, labels, sample_size=min(8000, len(X)), random_state=SEED)
        selection_rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": float(sil),
            "min_cluster_size": int(sizes.min()),
            "min_cluster_share": float(sizes.min() / len(X)),
            "max_cluster_share": float(sizes.max() / len(X)),
            "cluster_sizes": "|".join(str(int(x)) for x in sizes),
        })
        fits[k] = model
    selection = pd.DataFrame(selection_rows)
    # K=4 is selected because it preserves a clearly interpretable four-pathway structure,
    # has silhouette 0.326 (within 0.041 of K=2), and every cluster has at least 4.5% of trainees.
    # K=2 is statistically stronger but collapses all actionable sub-patterns into "active" vs "inactive".
    selection["selected"] = (selection["k"] == SELECTED_K).astype(int)
    selection["selection_note"] = ""
    selection.loc[selection.k == 2, "selection_note"] = "Highest silhouette; too coarse for action design"
    selection.loc[selection.k == SELECTED_K, "selection_note"] = "Chosen: good separation, 4.5% minimum cluster, four actionable pathways"
    selection.to_csv(TABLES / "k_selection.csv", index=False)

    baseline = fits[SELECTED_K]
    train_labels = baseline.labels_.astype(int)

    # Stability: multiple seeds on the full training set + bootstrap refits scored on full train.
    stability_rows = []
    rng = np.random.default_rng(SEED)
    for k in K_RANGE:
        base_labels = fits[k].labels_.astype(int)
        seed_aris = []
        for run in range(N_SEED_RUNS):
            km = KMeans(n_clusters=k, n_init=10, max_iter=400,
                        random_state=SEED + 1 + run)
            lab = km.fit_predict(X)
            seed_aris.append(adjusted_rand_score(base_labels, lab))
        boot_aris = []
        for run in range(N_BOOTSTRAP):
            idx = rng.choice(len(X), size=int(BOOTSTRAP_FRAC * len(X)), replace=True)
            km = KMeans(n_clusters=k, n_init=5, max_iter=300,
                        random_state=SEED + 1000 + run)
            km.fit(X[idx])
            lab_all = km.predict(X)
            boot_aris.append(adjusted_rand_score(base_labels, lab_all))
        stability_rows.append({
            "k": k,
            "seed_runs": N_SEED_RUNS,
            "seed_ari_mean": float(np.mean(seed_aris)),
            "seed_ari_sd": float(np.std(seed_aris, ddof=1)),
            "seed_ari_min": float(np.min(seed_aris)),
            "bootstrap_runs": N_BOOTSTRAP,
            "bootstrap_ari_mean": float(np.mean(boot_aris)),
            "bootstrap_ari_sd": float(np.std(boot_aris, ddof=1)),
            "bootstrap_ari_min": float(np.min(boot_aris)),
            "bootstrap_ari_ci_low": float(np.quantile(boot_aris, 0.025)),
            "bootstrap_ari_ci_high": float(np.quantile(boot_aris, 0.975)),
        })
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(TABLES / "cluster_stability.csv", index=False)

    # Assign all cohort rows using the frozen training-fitted centroids.
    all_raw = df[features].copy()
    for c in log_features:
        all_raw[c] = np.log1p(all_raw[c].clip(lower=0))
    X_all = scaler.transform(imputer.transform(all_raw))
    df["cluster_id"] = baseline.predict(X_all).astype(int)
    train = df[df["split"] == "train"].reset_index(drop=True)
    assigned = df[["code_module", "code_presentation", "id_student", "split",
                   "final_result", "at_risk", "cluster_id"]].copy()
    assigned.to_csv(TABLES / "cluster_assignments.csv", index=False)

    # Post-hoc names and actions. Names are based on raw-unit profiles, not outcome.
    cluster_names = {
        0: "Early submitters, low scores",
        1: "Low engagement, little early assessment",
        2: "No VLE activity",
        3: "Stable engaged learners",
    }
    cluster_names_cn = {
        0: "早期提交但低分型",
        1: "低参与少作业型",
        2: "无 VLE 活动型",
        3: "稳定高参与型",
    }
    actions = {
        0: "Academic tutoring and feedback follow-up; assess understanding, not access.",
        1: "Weekly check-in, study planning and early-assessment support.",
        2: "Immediate outreach and digital-access / registration / life-circumstance check.",
        3: "Maintain support and monitor sudden changes; do not overload this group.",
    }
    actions_cn = {
        0: "学术辅导与反馈跟进；重点检查理解困难，而非资源访问。",
        1: "每周跟进、学习计划与早期作业支持。",
        2: "立即联系，核查访问条件、注册状态和外部困难。",
        3: "维持支持，监控突然变化，不要给该群体过度加码。",
    }

    behavior_profile_cols = [
        "vle_total_clicks", "vle_active_days", "vle_active_weeks", "vle_distinct_sites",
        "vle_distinct_types", "vle_week_1_clicks", "vle_week_2_clicks", "vle_week_3_clicks",
        "vle_week_4_clicks", "vle_forum_clicks", "vle_quiz_clicks", "vle_content_clicks",
        "vle_activity_growth", "assessment_submitted_count", "assessment_first_submission_day",
        "assessment_mean_score", "assessment_fail_rate",
    ]
    profile_rows = []
    for scope, part in [("train", df[df["split"] == "train"]), ("all", df)]:
        for cid, g in part.groupby("cluster_id"):
            row = {
                "scope": scope, "cluster_id": int(cid),
                "cluster_name": cluster_names[int(cid)], "cluster_name_cn": cluster_names_cn[int(cid)],
                "n": len(g), "share": len(g) / len(part),
                "at_risk_share_posthoc": g["at_risk"].mean(),
                "early_assessment_submission_rate": g["has_assessment_by_day28"].mean(),
                "no_activity_rate": g["no_activity_by_day28"].mean(),
            }
            for c in behavior_profile_cols:
                row[f"mean_{c}"] = g[c].mean()
            row["action"] = actions[int(cid)]
            row["action_cn"] = actions_cn[int(cid)]
            profile_rows.append(row)
    profiles = pd.DataFrame(profile_rows)
    profiles.to_csv(TABLES / "cluster_profiles.csv", index=False)

    # Two-panel profile comparison chart.
    train_profiles = profiles[profiles.scope == "train"].sort_values("cluster_id")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                             gridspec_kw={"width_ratios": [1.0, 1.8]})
    x = np.arange(len(train_profiles))
    colors = ["#B5122E", "#D97706", "#7C3AED", "#0F766E"]
    axes[0].bar(x, train_profiles["at_risk_share_posthoc"] * 100, color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"C{i}" for i in train_profiles.cluster_id])
    axes[0].set_ylabel("At-risk share (%)")
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Post-hoc outcome by cluster")
    for i, (v, n) in enumerate(zip(train_profiles["at_risk_share_posthoc"] * 100, train_profiles["n"])):
        axes[0].text(i, v + 2, f"{v:.1f}%\nn={n:,}", ha="center", fontsize=9)

    profile_display_cols = [
        "mean_vle_total_clicks", "mean_vle_active_days", "mean_vle_distinct_sites",
        "mean_vle_week_4_clicks", "mean_vle_forum_clicks",
        "mean_assessment_submitted_count", "mean_assessment_mean_score",
    ]
    heat = train_profiles.set_index("cluster_id")[profile_display_cols].copy()
    heat = (heat - heat.min()) / (heat.max() - heat.min()).replace(0, np.nan)
    heat = heat.fillna(0)
    sns.heatmap(heat, cmap="YlGnBu", annot=False, cbar_kws={"label": "row-normalised value"}, ax=axes[1])
    axes[1].set_yticklabels([f"C{i}" for i in heat.index], rotation=0)
    axes[1].set_title("Raw behaviour profile (row-normalised for display)")
    fig.suptitle("K-means cluster profile comparison", fontsize=16)
    plt.tight_layout()
    plt.savefig(FIGURES / "cluster_profile_comparison.png", dpi=180)
    plt.close()

    # K-selection chart.
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(selection.k, selection.inertia, marker="o", color="#172A46", label="Inertia")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Inertia", color="#172A46")
    ax2 = ax1.twinx()
    ax2.plot(selection.k, selection.silhouette, marker="s", color="#B5122E", label="Silhouette")
    ax2.set_ylabel("Silhouette", color="#B5122E")
    ax1.axvline(SELECTED_K, color="#0F766E", linestyle="--", linewidth=2)
    ax1.text(SELECTED_K + 0.08, max(selection.inertia) * 0.92, "selected K=4", color="#0F766E")
    ax1.set_title("K selection: inertia and silhouette")
    fig.tight_layout()
    plt.savefig(FIGURES / "k_selection.png", dpi=180)
    plt.close()

    joblib.dump({
        "features": features, "log_features": log_features,
        "imputer": imputer, "scaler": scaler, "model": baseline,
        "selected_k": SELECTED_K, "cluster_names": cluster_names,
    }, MODELS / "stage4_kmeans_bundle.joblib")

    # Report.
    stab4 = stability[stability.k == SELECTED_K].iloc[0]
    report = f"""# Stage 4 Clustering | 聚类

**Selected K / 选定 K:** {SELECTED_K}  
**Input / 输入:** {len(features)} behaved features available by day 28; no outcome or target-derived field  
**Train rows / 训练样本:** {len(train):,}

## K selection | K 选择

K=2 has the highest silhouette ({selection.loc[selection.k == 2, 'silhouette'].iloc[0]:.4f}) but only separates broadly active from inactive learners. K={SELECTED_K} has silhouette **{selection.loc[selection.k == SELECTED_K, 'silhouette'].iloc[0]:.4f}**, all clusters contain at least **{selection.loc[selection.k == SELECTED_K, 'min_cluster_share'].iloc[0]:.1%}** of training records, and it separates four actionable pathways: never started, low engagement, early submitters with low scores, and stable engaged learners. This is a deliberate business-interpretability choice, not a claim that K={SELECTED_K} has the highest statistical score.

K=2 的 silhouette 最高（{selection.loc[selection.k == 2, 'silhouette'].iloc[0]:.4f}），但只区分“活跃/不活跃”。K={SELECTED_K} 的 silhouette 为 **{selection.loc[selection.k == SELECTED_K, 'silhouette'].iloc[0]:.4f}**，每个簇至少占训练集的 **{selection.loc[selection.k == SELECTED_K, 'min_cluster_share'].iloc[0]:.1%}**，并能分出四种可执行路径：未开始、低参与、早期提交但低分、稳定高参与。这是基于业务可解释性的选择，不声称 K={SELECTED_K} 的统计分数最高。

## Stability at K={SELECTED_K} | 稳定性

- Multi-seed ARI: mean **{stab4.seed_ari_mean:.4f}**, SD **{stab4.seed_ari_sd:.4f}**, minimum **{stab4.seed_ari_min:.4f}**
- Bootstrap ARI: mean **{stab4.bootstrap_ari_mean:.4f}**, 95% CI **{stab4.bootstrap_ari_ci_low:.4f}-{stab4.bootstrap_ari_ci_high:.4f}**, minimum **{stab4.bootstrap_ari_min:.4f}**

## Cluster profiles | 群体画像

| Cluster | Name | n (train) | At-risk (post-hoc) | Action |
|---|---|---:|---:|---|
"""
    for r in train_profiles.itertuples():
        report += f"| {r.cluster_id} | {r.cluster_name} | {r.n:,} | {r.at_risk_share_posthoc:.2%} | {r.action} |\n"
    report += """
The outcome mapping is post-hoc and is not an input to clustering. Cluster names describe observed behaviour, not student identity or character.

结果映射是事后分析，不是聚类输入。群体名称描述的是观察到行为，不是学生身份或人格。

## Outputs | 输出

- `outputs/tables/k_selection.csv`
- `outputs/tables/cluster_profiles.csv`
- `outputs/tables/cluster_stability.csv`
- `outputs/tables/cluster_assignments.csv`
- `outputs/figures/k_selection.png`
- `outputs/figures/cluster_profile_comparison.png`
- `models/stage4_kmeans_bundle.joblib`
"""
    (DOCS / "stage4_report.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "selected_k": SELECTED_K,
        "n_features": len(features),
        "silhouette": float(selection.loc[selection.k == SELECTED_K, "silhouette"].iloc[0]),
        "stability": stab4.to_dict(),
        "profiles_train": train_profiles[[
            "cluster_id", "cluster_name", "n", "at_risk_share_posthoc",
            "mean_vle_total_clicks", "mean_vle_active_days",
            "mean_assessment_submitted_count", "mean_assessment_mean_score",
        ]].to_dict(orient="records"),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
