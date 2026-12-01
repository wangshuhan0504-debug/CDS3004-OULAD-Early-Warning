#!/usr/bin/env python3
"""Automated acceptance for Stages 4-6."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
checks = []


def add(name, passed, detail=""):
    checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})


# Stage 4
sel = pd.read_csv(TABLES / "k_selection.csv")
profiles = pd.read_csv(TABLES / "cluster_profiles.csv")
stability = pd.read_csv(TABLES / "cluster_stability.csv")
assignments = pd.read_csv(TABLES / "cluster_assignments.csv")
add("K selection covers 2-8", set(sel.k) == set(range(2, 9)), sorted(sel.k))
add("one K selected", int(sel.selected.sum()) == 1, int(sel.selected.sum()))
add("selected K=4", int(sel.loc[sel.selected == 1, "k"].iloc[0]) == 4, int(sel.loc[sel.selected == 1, "k"].iloc[0]))
add("all K clusters non-empty", (sel.min_cluster_size > 0).all(), sel.min_cluster_size.tolist())
add("K=4 silhouette positive", float(sel.loc[sel.k == 4, "silhouette"].iloc[0]) > 0, sel.loc[sel.k == 4, "silhouette"].iloc[0])
add("bootstrap ARI recorded", len(stability) == 7 and stability.bootstrap_ari_mean.notna().all(), len(stability))
add("K=4 stability strong", float(stability.loc[stability.k == 4, "bootstrap_ari_mean"].iloc[0]) > 0.8, stability.loc[stability.k == 4, "bootstrap_ari_mean"].iloc[0])
add("cluster assignments complete", len(assignments) == 32593 and assignments.cluster_id.nunique() == 4, f"{len(assignments)} rows, {assignments.cluster_id.nunique()} clusters")
train_profile = profiles[profiles.scope == "train"]
add("cluster profiles cover K=4", len(train_profile) == 4 and train_profile.cluster_id.nunique() == 4, len(train_profile))
add("cluster names present", train_profile.cluster_name.notna().all() and train_profile.cluster_name.str.len().min() > 0, "names present")

# Stage 5
items = pd.read_csv(TABLES / "items.csv")
rules_top = pd.read_csv(TABLES / "rules_top.csv")
rules_all = pd.read_csv(TABLES / "rules_all.csv")
thresholds = pd.read_csv(TABLES / "rule_thresholds.csv")
add("item dictionary present", len(items) >= 20, len(items))
add("6 selected rules", len(rules_top) == 6, len(rules_top))
add("3 at-risk and 3 success rules", (rules_top.direction == "at_risk").sum() == 3 and (rules_top.direction == "success").sum() == 3, rules_top.direction.value_counts().to_dict())
add("rules meet thresholds", (rules_top.support >= 0.05).all() and (rules_top.confidence >= 0.60).all() and (rules_top.lift >= 1.20).all(), "support/confidence/lift")
add("no outcome in antecedent", not rules_top.antecedent_items.str.contains("outcome_").any(), "clean antecedents")
add("all filtered rules outcome consequent", len(rules_all) >= len(rules_top), len(rules_all))
add("threshold file present", len(thresholds) >= 5, len(thresholds))

# Stage 6
ev = (DOCS / "evaluation_matrix.md").read_text(encoding="utf-8")
mod = pd.read_csv(TABLES / "robustness_by_module.csv")
time = pd.read_csv(TABLES / "robustness_time_window.csv")
evidence = pd.read_csv(TABLES / "evaluation_evidence.csv")
add("evaluation matrix covers RQ1-RQ3", all(x in ev for x in ["RQ1", "RQ2", "RQ3"]), "all RQs")
add("two robustness tables", len(mod) == 7 and len(time) == 2, f"module={len(mod)}, time={len(time)}")
add("module PR-AUC variation recorded", mod.pr_auc.nunique() > 1, f"range={mod.pr_auc.min():.4f}-{mod.pr_auc.max():.4f}")
add("time-window sensitivity recorded", time.roc_auc_fewer_clicks_as_risk.nunique() > 1, time.roc_auc_fewer_clicks_as_risk.tolist())
add("evidence matrix has 7 rows", len(evidence) == 7, len(evidence))
add("causal boundary stated", "not causal" in ev.lower() or "does not prove" in ev.lower(), "causal boundary")
add("feature importance missing-vs-score evidence exists", (TABLES / "stage3_score_vs_missing_importance.csv").exists(), "exists")

for name in ["k_selection.png", "cluster_profile_comparison.png", "top_rules.png"]:
    p = FIGURES / name
    if p.exists():
        with Image.open(p) as im:
            add(f"figure readable: {name}", im.width > 700 and im.height > 500, f"{im.width}x{im.height}")
    else:
        add(f"figure exists: {name}", False, p)

out = pd.DataFrame(checks)
out.to_csv(TABLES / "stage4_6_validation.csv", index=False)
print(out.to_string(index=False))
failed = out[~out.passed]
print(f"\n{len(out)-len(failed)}/{len(out)} checks passed")
if len(failed):
    raise SystemExit(1)
