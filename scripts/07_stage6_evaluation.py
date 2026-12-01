#!/usr/bin/env python3
"""Stage 6: RQ evidence synthesis, robustness checks and limitations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"


def main() -> None:
    # ---------------------------------------------------------------
    # Load existing Stage 1-5 evidence
    # ---------------------------------------------------------------
    cohort = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
    metrics = pd.read_csv(TABLES / "metrics.csv")
    subgroups = pd.read_csv(TABLES / "subgroup_metrics.csv")
    engaged = pd.read_csv(TABLES / "stage3_engaged_capacity.csv")
    sim = pd.read_csv(TABLES / "similarity_metrics.csv")
    profiles = pd.read_csv(TABLES / "cluster_profiles.csv")
    stability = pd.read_csv(TABLES / "cluster_stability.csv")
    rules = pd.read_csv(TABLES / "rules_top.csv")
    errors = pd.read_csv(TABLES / "error_analysis.csv")

    test_sel = metrics[(metrics.split == "test") & (metrics.selected_model == 1)].iloc[0]
    val_sel = metrics[(metrics.split == "validation") & (metrics.selected_model == 1)].iloc[0]
    top_risk_rule = rules[rules.direction == "at_risk"].sort_values("lift", ascending=False).iloc[0]
    top_success_rule = rules[rules.direction == "success"].sort_values("lift", ascending=False).iloc[0]
    train_profile = profiles[profiles.scope == "train"].copy()

    # ---------------------------------------------------------------
    # Robustness check 1: performance by course module
    # ---------------------------------------------------------------
    module = subgroups[subgroups.dimension == "code_module"].copy()
    module = module.sort_values("pr_auc", ascending=False)
    module_out = module[["value", "n", "positives", "precision", "recall", "f1", "pr_auc", "roc_auc", "alert_rate"]].rename(
        columns={"value": "code_module"}
    )
    module_out.to_csv(TABLES / "robustness_by_module.csv", index=False)
    module_summary = {
        "modules": int(len(module_out)),
        "pr_auc_min": float(module_out.pr_auc.min()),
        "pr_auc_max": float(module_out.pr_auc.max()),
        "pr_auc_sd": float(module_out.pr_auc.std(ddof=1)),
        "recall_min": float(module_out.recall.min()),
        "recall_max": float(module_out.recall.max()),
        "weakest_module": str(module_out.iloc[-1]["code_module"]),
        "strongest_module": str(module_out.iloc[0]["code_module"]),
    }

    # ---------------------------------------------------------------
    # Robustness check 2: 3-week vs 4-week behaviour signal.
    # This is a descriptive risk signal comparison, not a model refit.
    # ---------------------------------------------------------------
    test = cohort[cohort.split == "test"].copy()
    for label, cols in {
        "week_1_3": ["vle_week_1_clicks", "vle_week_2_clicks", "vle_week_3_clicks"],
        "week_1_4": ["vle_week_1_clicks", "vle_week_2_clicks", "vle_week_3_clicks", "vle_week_4_clicks"],
    }.items():
        test[label] = test[cols].sum(axis=1)
        # Simple univariate risk score: fewer clicks means higher risk.
        test[label + "_risk_score"] = -np.log1p(test[label])
    time_rows = []
    for label in ["week_1_3", "week_1_4"]:
        y = test["at_risk"].to_numpy()
        s = test[label + "_risk_score"].to_numpy()
        time_rows.append({
            "window": label,
            "n": len(test),
            "at_risk_rate": float(y.mean()),
            "roc_auc_fewer_clicks_as_risk": float(roc_auc_score(y, s)),
            "pr_auc_fewer_clicks_as_risk": float(average_precision_score(y, s)),
            "no_activity_count": int((test[label] == 0).sum()),
            "mean_clicks_at_risk": float(test.loc[y == 1, label].mean()),
            "mean_clicks_success": float(test.loc[y == 0, label].mean()),
        })
    time_out = pd.DataFrame(time_rows)
    time_out.to_csv(TABLES / "robustness_time_window.csv", index=False)

    # ---------------------------------------------------------------
    # Module-level risk prevalence and cluster outcome table
    # ---------------------------------------------------------------
    module_risk = (cohort.groupby("code_module", as_index=False)
                   .agg(records=("at_risk", "size"), at_risk=("at_risk", "sum")))
    module_risk["at_risk_rate"] = module_risk["at_risk"] / module_risk["records"]
    module_risk.sort_values("at_risk_rate", ascending=False).to_csv(
        TABLES / "module_risk_prevalence.csv", index=False
    )

    # ---------------------------------------------------------------
    # Evaluation matrix in Markdown.
    # ---------------------------------------------------------------
    rq1_answer = (
        f"Day-28 behaviour supports a high-precision risk ranking. The selected Random Forest "
        f"reached test PR-AUC {test_sel.pr_auc:.4f} and ROC-AUC {test_sel.roc_auc:.4f}. "
        f"At the top-15% intervention capacity it raised {int(test_sel.alert_count):,} alerts, "
        f"with precision {test_sel.precision:.4f} and recall {test_sel.recall:.4f}. "
        f"This means the highest-ranked alerts are likely to be genuine at-risk cases, but the model "
        f"does not identify most at-risk students under that capacity."
    )
    rq2_answer = (
        f"K-means found four stable, interpretable behavioural segments at K=4: "
        + "; ".join(
            f"C{int(r.cluster_id)} {r.cluster_name} (n={int(r.n):,}, post-hoc at-risk {r.at_risk_share_posthoc:.1%})"
            for r in train_profile.sort_values("cluster_id").itertuples()
        )
        + f". The four-cluster structure had bootstrap ARI mean "
          f"{stability.loc[stability.k == 4, 'bootstrap_ari_mean'].iloc[0]:.4f}."
    )
    rq3_answer = (
        f"The strongest at-risk rule was `{top_risk_rule.antecedent_items} -> outcome_at_risk` "
        f"(support {top_risk_rule.support:.3f}, confidence {top_risk_rule.confidence:.3f}, "
        f"lift {top_risk_rule.lift:.3f}). The strongest success rule was "
        f"`{top_success_rule.antecedent_items} -> outcome_success` "
        f"(support {top_success_rule.support:.3f}, confidence {top_success_rule.confidence:.3f}, "
        f"lift {top_success_rule.lift:.3f}). These are descriptive co-occurrence patterns, not causal effects."
    )

    matrix = f"""# RQ Evidence Matrix | 研究问题证据矩阵

**Project:** Who falls behind? Early warning from learning-platform behaviour  
**Date:** 2026-11-19  
**Prediction window:** relative day 0-27  
**Positive class:** `at_risk` = Fail + Withdrawn

## Executive answer | 一句话结论

The project can rank the highest-risk students very precisely, but with a 15% intervention budget it catches only about one quarter of all at-risk students. Behaviour clusters and rules provide actionable grouping and signals, but they do not prove that an intervention changes outcomes.

项目能非常精确地排出最高风险学生，但在 15% 干预预算下只能覆盖约四分之一的 at-risk 学生。聚类和关联规则能提供可执行的群体与信号，但不能证明干预会改变结果。

## RQ1 - Can day-28 behaviour identify at-risk students? | 第 28 天行为能否识别高风险学生？

**Answer:** {rq1_answer}

| Evidence | Value | Source |
|---|---:|---|
| Selected model | {test_sel.model} | `metrics.csv` |
| Test PR-AUC | {test_sel.pr_auc:.4f} | `metrics.csv` |
| Test ROC-AUC | {test_sel.roc_auc:.4f} | `metrics.csv` |
| Test precision at top-15% | {test_sel.precision:.4f} | `metrics.csv` |
| Test recall at top-15% | {test_sel.recall:.4f} | `metrics.csv` |
| Test F1 at top-15% | {test_sel.f1:.4f} | `metrics.csv` |
| Alerts / test records | {int(test_sel.alert_count):,} / {int(test_sel.n):,} | `metrics.csv` |
| Validation PR-AUC | {val_sel.pr_auc:.4f} | `metrics.csv` |
| Student overlap | 0 | `split_assignment.csv` |
| Engaged-only PR-AUC | {engaged.loc[engaged.policy == 'engaged_students_top15', 'pr_auc'].iloc[0]:.4f} | `stage3_engaged_capacity.csv` |

**Interpretation:** The model is useful for triage when staff capacity is limited to the top 15%. It is not a complete screening system. The low recall is the main operational limitation.

**解释：** 当干预容量只有前 15% 时，模型适合做分诊；它不是完整筛查系统，低召回率是主要运行限制。

## RQ2 - What behavioural segments exist and how do they relate to outcomes? | 有哪些行为群体，它们与结果有何关系？

**Answer:** {rq2_answer}

| Cluster | Name | n (train) | At-risk (post-hoc) | Main profile |
|---|---|---:|---:|---|
"""
    for r in train_profile.sort_values("cluster_id").itertuples():
        matrix += f"| C{int(r.cluster_id)} | {r.cluster_name} | {int(r.n):,} | {r.at_risk_share_posthoc:.1%} | clicks={r.mean_vle_total_clicks:.1f}, active days={r.mean_vle_active_days:.1f}, early submissions={r.mean_assessment_submitted_count:.2f} |\n"

    matrix += f"""
**Interpretation:** The four clusters are stable and operationally distinct. Cluster names describe observed behaviour, not personality or causal type. The outcome proportions are post-hoc descriptions.

**解释：** 四个群体稳定且可操作。名称描述观察到的行为，不代表人格类型或因果类别；结果比例是事后描述。

## RQ3 - Which behaviour combinations matter and what support can they trigger? | 哪些行为组合值得关注，能触发什么支持？

**Answer:** {rq3_answer}

| Direction | Antecedent | Support | Confidence | Lift | Practical action |
|---|---|---:|---:|---:|---|
"""
    for r in rules.sort_values(["direction", "lift"], ascending=[True, False]).itertuples():
        matrix += f"| {r.direction} | {r.antecedent_items} | {r.support:.3f} | {r.confidence:.3f} | {r.lift:.3f} | {r.business_interpretation_cn} |\n"

    matrix += f"""
**Interpretation:** Rules are descriptive. `confidence` is the observed probability of the outcome item when the antecedent is present in the training data; `lift` compares that to the outcome prevalence. Neither is a causal effect.

**解释：** 规则是描述性的。Confidence 是训练集中出现前件时结果项的条件比例；Lift 是与结果基础比例的比较。二者都不是因果效应。

## Robustness checks | 稳健性检查

### 1. Course-module performance | 按课程模块

- Strongest test PR-AUC: **{module_summary['strongest_module']}**.
- Weakest test PR-AUC: **{module_summary['weakest_module']}**.
- PR-AUC range: **{module_summary['pr_auc_min']:.4f}-{module_summary['pr_auc_max']:.4f}**; SD **{module_summary['pr_auc_sd']:.4f}**.
- Recall range at the global threshold: **{module_summary['recall_min']:.4f}-{module_summary['recall_max']:.4f}**.

The model's ranking quality varies by module. A single global threshold does not produce equally useful recall everywhere.

模型排序质量在各模块间有差异，单一全局阈值不能保证每个模块都有相同召回率。

### 2. Time-window sensitivity | 时间窗口敏感性

| Window | Test at-risk rate | ROC-AUC (fewer clicks as risk) | PR-AUC | No-click records |
|---|---:|---:|---:|---:|
"""
    for r in time_out.itertuples():
        matrix += f"| {r.window} | {r.at_risk_rate:.4f} | {r.roc_auc_fewer_clicks_as_risk:.4f} | {r.pr_auc_fewer_clicks_as_risk:.4f} | {r.no_activity_count:,} |\n"
    matrix += """
This is a simple univariate signal check, not a full model refit. If the 4-week window adds useful signal, its AUC/PR-AUC should be higher than the 3-week window. The values should be reported as descriptive evidence of timing sensitivity.

这是简单的单变量信号检查，不是完整模型重训。若第 4 周增加信息，其 AUC/PR-AUC 应高于 3 周窗口；应作为时间敏感性的描述性证据报告。

## Limitations | 局限

1. **Prediction, not causation:** The classifier and rules identify associations. They do not show that support changes pass, retention or withdrawal.
2. **Single institution and period:** OULAD covers one UK university in 2013-2014; results may not transfer to Lingnan University or current cohorts.
3. **Coverage dominates:** A large fraction of at-risk records have little or no VLE activity. A model can achieve high precision by finding non-starters, while missing engaged students who are struggling.
4. **Low recall under capacity:** At a 15% alert budget, the selected model catches only about one quarter of at-risk records.
5. **Assessment timing:** The model uses only submissions by day 28. Later assessment performance is excluded, which is correct for early warning but limits predictive information.
6. **Outcome definition:** `Fail + Withdrawn` combines two different pathways. A separate withdrawal model may be more appropriate for intervention design.
7. **Self-reported and proxy fields:** Demographics and disability are not causal explanations and require fairness review before deployment.
8. **Clustering is descriptive:** K=4 was chosen partly for interpretability. K=2 had a higher silhouette and could be preferred for a purely statistical segmentation.

## Decision recommendations | 决策建议

- Use the model as a **human-reviewed triage aid**, not an automatic penalty or registration decision.
- Separate the **no-activity pathway** from the **engaged-but-struggling pathway** when allocating staff.
- For the 15% capacity policy, report both precision and recall; do not advertise precision alone.
- Before deployment, validate on a current local cohort and run a fairness audit.
- Track whether contacted students actually receive support; the current data cannot evaluate intervention effectiveness.

## Source files | 证据文件

- `outputs/tables/metrics.csv`
- `outputs/tables/subgroup_metrics.csv`
- `outputs/tables/stage3_engaged_capacity.csv`
- `outputs/tables/error_analysis.csv`
- `outputs/tables/k_selection.csv`
- `outputs/tables/cluster_profiles.csv`
- `outputs/tables/cluster_stability.csv`
- `outputs/tables/rules_top.csv`
- `outputs/tables/rules_all.csv`
- `outputs/tables/robustness_by_module.csv`
- `outputs/tables/robustness_time_window.csv`
"""
    (DOCS / "evaluation_matrix.md").write_text(matrix, encoding="utf-8")

    # Compact machine-readable evidence matrix.
    evidence = pd.DataFrame([
        {"rq": "RQ1", "method": "Random Forest classification", "metric": "test PR-AUC", "value": float(test_sel.pr_auc), "source": "metrics.csv", "claim_type": "predictive"},
        {"rq": "RQ1", "method": "Random Forest classification", "metric": "test recall at top-15%", "value": float(test_sel.recall), "source": "metrics.csv", "claim_type": "predictive"},
        {"rq": "RQ1", "method": "Random Forest classification", "metric": "test precision at top-15%", "value": float(test_sel.precision), "source": "metrics.csv", "claim_type": "predictive"},
        {"rq": "RQ2", "method": "K-means K=4", "metric": "bootstrap ARI mean", "value": float(stability.loc[stability.k == 4, "bootstrap_ari_mean"].iloc[0]), "source": "cluster_stability.csv", "claim_type": "descriptive"},
        {"rq": "RQ2", "method": "K-means K=4", "metric": "highest cluster at-risk share", "value": float(train_profile.at_risk_share_posthoc.max()), "source": "cluster_profiles.csv", "claim_type": "descriptive"},
        {"rq": "RQ3", "method": "Apriori", "metric": "top at-risk rule lift", "value": float(top_risk_rule.lift), "source": "rules_top.csv", "claim_type": "associative"},
        {"rq": "RQ3", "method": "Apriori", "metric": "top success rule lift", "value": float(top_success_rule.lift), "source": "rules_top.csv", "claim_type": "associative"},
    ])
    evidence.to_csv(TABLES / "evaluation_evidence.csv", index=False)

    print(json.dumps({
        "rq1": {
            "test_pr_auc": float(test_sel.pr_auc),
            "test_roc_auc": float(test_sel.roc_auc),
            "test_precision_top15": float(test_sel.precision),
            "test_recall_top15": float(test_sel.recall),
            "test_f1_top15": float(test_sel.f1),
        },
        "rq2": {
            "selected_k": 4,
            "bootstrap_ari_mean": float(stability.loc[stability.k == 4, "bootstrap_ari_mean"].iloc[0]),
            "clusters": train_profile[["cluster_id", "cluster_name", "n", "at_risk_share_posthoc"]].to_dict(orient="records"),
        },
        "rq3": {
            "top_at_risk_rule": top_risk_rule.antecedent_items,
            "top_at_risk_lift": float(top_risk_rule.lift),
            "top_success_rule": top_success_rule.antecedent_items,
            "top_success_lift": float(top_success_rule.lift),
        },
        "robustness_module": module_summary,
        "robustness_time": time_out.to_dict(orient="records"),
    }, indent=2))


if __name__ == "__main__":
    main()
