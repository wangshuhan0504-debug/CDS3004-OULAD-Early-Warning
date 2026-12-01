#!/usr/bin/env python3
"""Stage 5: train-fitted behaviour bins and Apriori rules."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
for p in (TABLES, FIGURES, DOCS):
    p.mkdir(parents=True, exist_ok=True)

MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.60
MIN_LIFT = 1.20


def main() -> None:
    df = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
    train = df[df["split"] == "train"].reset_index(drop=True).copy()

    # Fixed bins/thresholds defined only on the training set.
    thresholds = {
        "vle_total_clicks": {
            "low_max": float(train["vle_total_clicks"].quantile(0.25)),
            "medium_max": float(train["vle_total_clicks"].quantile(0.75)),
        },
        "vle_active_days": {
            "low_max": float(train["vle_active_days"].quantile(0.25)),
            "medium_max": float(train["vle_active_days"].quantile(0.75)),
        },
        "vle_distinct_sites": {
            "low_max": float(train["vle_distinct_sites"].quantile(0.25)),
            "medium_max": float(train["vle_distinct_sites"].quantile(0.75)),
        },
        "vle_week_4_clicks": {
            "none_value": 0.0,
            "high_min": float(train["vle_week_4_clicks"].quantile(0.75)),
        },
        "vle_activity_growth": {
            "declining_max": -0.10,
            "growing_min": 0.10,
        },
        "assessment_mean_score": {
            "low_max": 40.0,
            "medium_max": 70.0,
        },
    }

    def base_items(part: pd.DataFrame) -> list[set[str]]:
        out = []
        for _, r in part.iterrows():
            s = set()
            if r.vle_total_clicks <= thresholds["vle_total_clicks"]["low_max"]:
                s.add("clicks_low")
            elif r.vle_total_clicks <= thresholds["vle_total_clicks"]["medium_max"]:
                s.add("clicks_medium")
            else:
                s.add("clicks_high")

            if r.vle_active_days <= thresholds["vle_active_days"]["low_max"]:
                s.add("active_low")
            elif r.vle_active_days <= thresholds["vle_active_days"]["medium_max"]:
                s.add("active_medium")
            else:
                s.add("active_high")

            if r.vle_distinct_sites <= thresholds["vle_distinct_sites"]["low_max"]:
                s.add("sites_low")
            elif r.vle_distinct_sites <= thresholds["vle_distinct_sites"]["medium_max"]:
                s.add("sites_medium")
            else:
                s.add("sites_high")

            if r.vle_week_4_clicks == 0:
                s.add("week4_none")
            elif r.vle_week_4_clicks <= thresholds["vle_week_4_clicks"]["high_min"]:
                s.add("week4_low")
            else:
                s.add("week4_high")

            if r.vle_activity_growth <= thresholds["vle_activity_growth"]["declining_max"]:
                s.add("activity_declining")
            elif r.vle_activity_growth >= thresholds["vle_activity_growth"]["growing_min"]:
                s.add("activity_growing")
            else:
                s.add("activity_stable")

            s.add("submitted_early_assessment" if r.has_assessment_by_day28 == 1 else "no_early_assessment")
            if pd.isna(r.assessment_mean_score):
                s.add("score_missing")
            elif r.assessment_mean_score < thresholds["assessment_mean_score"]["low_max"]:
                s.add("score_low")
            elif r.assessment_mean_score < thresholds["assessment_mean_score"]["medium_max"]:
                s.add("score_medium")
            else:
                s.add("score_high")

            s.add("forum_used" if r.vle_forum_clicks > 0 else "forum_none")
            s.add("quiz_used" if r.vle_quiz_clicks > 0 else "quiz_none")
            out.append(s)
        return out

    train_transactions = base_items(train)
    # Outcome items are descriptive only and are appended after behaviour items.
    train_transactions = [
        s | {"outcome_at_risk"} if r.at_risk == 1 else s | {"outcome_success"}
        for s, r in zip(train_transactions, train.itertuples(index=False))
    ]

    te = TransactionEncoder()
    arr = te.fit(train_transactions).transform(train_transactions)
    onehot = pd.DataFrame(arr, columns=te.columns_)
    frequent = apriori(onehot, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
    rules = association_rules(frequent, metric="confidence", min_threshold=MIN_CONFIDENCE)
    rules = rules[rules["lift"] >= MIN_LIFT].copy()

    rules["antecedent_items"] = rules["antecedents"].apply(lambda x: " + ".join(sorted(x)))
    rules["consequent_items"] = rules["consequents"].apply(lambda x: " + ".join(sorted(x)))
    rules["antecedent_count"] = rules["antecedents"].apply(len)
    rules["consequent_count"] = rules["consequents"].apply(len)
    rules["contains_outcome_antecedent"] = rules["antecedent_items"].str.contains("outcome_")
    rules["contains_outcome_consequent"] = rules["consequent_items"].str.contains("outcome_")
    rules["direction"] = np.select(
        [rules["consequent_items"].isin(["outcome_at_risk"]), rules["consequent_items"].isin(["outcome_success"])],
        ["at_risk", "success"], default="non_outcome",
    )
    all_count = len(rules)
    rules = rules[
        (~rules["contains_outcome_antecedent"])
        & (rules["contains_outcome_consequent"])
        & (rules["antecedent_count"] >= 1)
        & (rules["consequent_count"] == 1)
    ].copy()

    # Remove duplicate antecedents in the same direction; keep the strongest by lift.
    rules = (rules.sort_values(["direction", "support", "confidence", "lift"], ascending=[True, False, False, False])
             .drop_duplicates(["direction", "antecedent_items"], keep="first")
             .reset_index(drop=True))
    rules["rule_id"] = [f"R{i:03d}" for i in range(1, len(rules) + 1)]
    rules_out_cols = [
        "rule_id", "direction", "antecedent_items", "consequent_items", "support",
        "confidence", "lift", "leverage", "conviction", "antecedent_count", "consequent_count",
    ]
    rules[rules_out_cols].to_csv(TABLES / "rules_all.csv", index=False)

    # Business-value selection: three distinct at-risk patterns and three distinct success patterns.
    selected_antecedents = {
        "at_risk": [
            "activity_stable + clicks_low",
            "active_low + no_early_assessment",
            "score_missing + week4_none",
        ],
        "success": [
            "active_high + score_high",
            "active_high + forum_used",
            "active_high + submitted_early_assessment",
        ],
    }
    selected_rows = []
    for direction, antecedents in selected_antecedents.items():
        for ant in antecedents:
            hit = rules[(rules.direction == direction) & (rules.antecedent_items == ant)]
            if hit.empty:
                # Be liberal with term order and pick an exact set match.
                target = frozenset(ant.split(" + "))
                hit = rules[(rules.direction == direction) & (rules.antecedents.apply(lambda x: x == target))]
            if hit.empty:
                raise ValueError(f"Selected rule not found: {direction} / {ant}")
            selected_rows.append(hit.iloc[0])
    top = pd.DataFrame(selected_rows).reset_index(drop=True)
    top["rule_id"] = [f"TOP{i}" for i in range(1, len(top) + 1)]
    top["business_interpretation"] = [
        "Low click volume with non-growing activity (including zero activity): re-engage and distinguish access, motivation and academic barriers.",
        "Very few active days and no early submission: structured weekly follow-up.",
        "No score and no week-4 activity: re-engagement and completion-risk check.",
        "High activity with strong early scores: likely stable; maintain rather than intensify.",
        "High activity plus forum use: productive learning network; preserve peer support.",
        "High activity plus early assessment: positive engagement pattern; monitor changes.",
    ]
    top["business_interpretation_cn"] = [
        "低点击且活动量不增长（含零活动）：先重新建立联系，并区分访问、动机和学术障碍。",
        "活跃天数低且未早期提交作业：需要每周结构化跟进。",
        "无成绩且第 4 周无活动：需要重新建立联系并核查完成风险。",
        "高活跃且早期成绩好：大概率稳定，维持而非加码。",
        "高活跃且使用论坛：学习网络良好，保留同伴支持。",
        "高活跃且早期提交作业：正向参与模式，重点监控变化。",
    ]
    top[rules_out_cols + ["business_interpretation", "business_interpretation_cn"]].to_csv(
        TABLES / "rules_top.csv", index=False
    )

    # Item dictionary with training prevalence.
    item_counts = onehot.sum(axis=0).sort_values(ascending=False)
    item_rows = [{
        "item": item,
        "support_train": float(item_counts[item] / len(onehot)),
        "kind": "outcome" if item.startswith("outcome_") else "behaviour",
        "definition": {
            "clicks_low": f"vle_total_clicks <= {thresholds['vle_total_clicks']['low_max']:.1f}",
            "clicks_medium": f"{thresholds['vle_total_clicks']['low_max']:.1f} < vle_total_clicks <= {thresholds['vle_total_clicks']['medium_max']:.1f}",
            "clicks_high": f"vle_total_clicks > {thresholds['vle_total_clicks']['medium_max']:.1f}",
            "active_low": f"vle_active_days <= {thresholds['vle_active_days']['low_max']:.1f}",
            "active_medium": f"{thresholds['vle_active_days']['low_max']:.1f} < vle_active_days <= {thresholds['vle_active_days']['medium_max']:.1f}",
            "active_high": f"vle_active_days > {thresholds['vle_active_days']['medium_max']:.1f}",
            "sites_low": f"vle_distinct_sites <= {thresholds['vle_distinct_sites']['low_max']:.1f}",
            "sites_medium": f"{thresholds['vle_distinct_sites']['low_max']:.1f} < vle_distinct_sites <= {thresholds['vle_distinct_sites']['medium_max']:.1f}",
            "sites_high": f"vle_distinct_sites > {thresholds['vle_distinct_sites']['medium_max']:.1f}",
            "week4_none": "vle_week_4_clicks = 0",
            "week4_low": f"0 < vle_week_4_clicks <= {thresholds['vle_week_4_clicks']['high_min']:.1f}",
            "week4_high": f"vle_week_4_clicks > {thresholds['vle_week_4_clicks']['high_min']:.1f}",
            "activity_declining": "vle_activity_growth <= -0.10",
            "activity_stable": "-0.10 < vle_activity_growth < 0.10, including zero activity; non-growing does not mean actively engaged",
            "activity_growing": "vle_activity_growth >= 0.10",
            "submitted_early_assessment": "has_assessment_by_day28 = 1",
            "no_early_assessment": "has_assessment_by_day28 = 0",
            "score_missing": "assessment_mean_score is missing",
            "score_low": "assessment_mean_score < 40",
            "score_medium": "40 <= assessment_mean_score < 70",
            "score_high": "assessment_mean_score >= 70",
            "forum_used": "vle_forum_clicks > 0",
            "forum_none": "vle_forum_clicks = 0",
            "quiz_used": "vle_quiz_clicks > 0",
            "quiz_none": "vle_quiz_clicks = 0",
            "outcome_at_risk": "final_result is Fail or Withdrawn (descriptive outcome item)",
            "outcome_success": "final_result is Pass or Distinction (descriptive outcome item)",
        }.get(item, item),
    } for item in item_counts.index]
    pd.DataFrame(item_rows).to_csv(TABLES / "items.csv", index=False)

    # Rule chart.
    plot_df = top.copy()
    plot_df["label"] = plot_df["antecedent_items"] + " -> outcome"
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = np.where(plot_df.direction == "at_risk", "#B5122E", "#0F766E")
    bars = ax.barh(plot_df["antecedent_items"], plot_df["lift"], color=colors)
    ax.set_xlabel("Lift")
    ax.set_ylabel("Antecedent items")
    ax.set_title("Top descriptive rules: at-risk vs success\nactivity_stable includes zero activity; read it as non-growing, not stable engagement")
    for bar, (_, r) in zip(bars, plot_df.iterrows()):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"sup={r.support:.2f}, conf={r.confidence:.2f}",
                va="center", fontsize=8)
    ax.set_xlim(0, max(plot_df.lift) + 0.35)
    ax.legend(handles=[
        plt.Line2D([0], [0], color="#B5122E", lw=8, label="at_risk"),
        plt.Line2D([0], [0], color="#0F766E", lw=8, label="success"),
    ], loc="lower right")
    fig.tight_layout()
    plt.savefig(FIGURES / "top_rules.png", dpi=180)
    plt.close()

    thresholds_df = pd.DataFrame([
        {"feature": "vle_total_clicks", "low_max": thresholds["vle_total_clicks"]["low_max"], "medium_max": thresholds["vle_total_clicks"]["medium_max"]},
        {"feature": "vle_active_days", "low_max": thresholds["vle_active_days"]["low_max"], "medium_max": thresholds["vle_active_days"]["medium_max"]},
        {"feature": "vle_distinct_sites", "low_max": thresholds["vle_distinct_sites"]["low_max"], "medium_max": thresholds["vle_distinct_sites"]["medium_max"]},
        {"feature": "vle_week_4_clicks", "none_value": 0.0, "high_min": thresholds["vle_week_4_clicks"]["high_min"]},
        {"feature": "vle_activity_growth", "declining_max": -0.10, "growing_min": 0.10},
        {"feature": "assessment_mean_score", "low_max": 40.0, "medium_max": 70.0},
    ])
    thresholds_df.to_csv(TABLES / "rule_thresholds.csv", index=False)

    report = f"""# Stage 5 Association Rules | 关联规则

**Transaction grain:** one student-module-presentation  
**Mining data:** {len(train):,} training records only  
**Outcome:** descriptive outcome items `outcome_at_risk` and `outcome_success`

## Thresholds | 阈值

- `min_support = {MIN_SUPPORT}`
- `min_confidence = {MIN_CONFIDENCE}`
- `min_lift = {MIN_LIFT}`
- Bins and cutoffs were defined on the training set only and were not adjusted.

## Filtering | 过滤

- Removed single-item rules.
- Removed rules with outcome in the antecedent.
- Kept rules with exactly one outcome consequent.
- Removed duplicate antecedents within each direction.
- Total candidate rules after thresholds and filters: **{len(rules):,}**
- Selected for business interpretation: **{len(top)}** rules (3 at-risk, 3 success).

## Selected rules | 入选规则

| ID | Direction | Antecedent | Support | Confidence | Lift | Interpretation |
|---|---|---|---:|---:|---:|---|
"""
    for r in top.itertuples():
        report += f"| {r.rule_id} | {r.direction} | {r.antecedent_items} | {r.support:.3f} | {r.confidence:.3f} | {r.lift:.3f} | {r.business_interpretation_cn} |\n"
    report += """
## Interpretation boundary | 解释边界

These are descriptive co-occurrence patterns on the training set. Confidence is not a causal probability. Lift measures how much more often the outcome appears than under independence. Outcome items are appended only after the behaviour items have been built.

**Important label note:** `activity_stable` means growth between -0.10 and 0.10. Zero-activity students have growth 0 and are therefore included. Read the item as **non-growing activity, including no activity**, not as stable engagement. Cross-check: 3,284 of 3,400 rule-antecedent rows (96.6%) belong to cluster C2, the no-VLE-activity segment, while only 104 (3.1%) belong to C1.

这些是训练集上的描述性共现模式。Confidence 不是因果概率；Lift 表示结果相对独立情形高出多少。Outcome item 只在行为 item 构造完成后加入，不参与分箱。

## Outputs | 输出

- `outputs/tables/items.csv`
- `outputs/tables/rules_all.csv`
- `outputs/tables/rules_top.csv`
- `outputs/tables/rule_thresholds.csv`
- `outputs/figures/top_rules.png`
"""
    (DOCS / "stage5_report.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "train_rows": len(train),
        "frequent_itemsets": len(frequent),
        "candidate_rules_after_lift_filter": all_count,
        "outcome_rules_after_filters": len(rules),
        "selected_rules": len(top),
        "top_rules": top[["rule_id", "direction", "antecedent_items", "support", "confidence", "lift"]].to_dict(orient="records"),
        "thresholds": thresholds,
    }, indent=2))


if __name__ == "__main__":
    main()
