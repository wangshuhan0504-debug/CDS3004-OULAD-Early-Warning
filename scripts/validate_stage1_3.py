#!/usr/bin/env python3
"""End-to-end validation for Stages 1-3."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
checks = []


def add(name, passed, detail=""):
    checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})


# Stage 1
cohort = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
split = pd.read_csv(TABLES / "split_assignment.csv")
fd = pd.read_csv(TABLES / "feature_dictionary.csv")
log = pd.read_csv(TABLES / "cleaning_log.csv")

add("cohort row count", len(cohort) == 32593, len(cohort))
add("target is binary", set(cohort["at_risk"].unique()) == {0, 1}, sorted(cohort["at_risk"].unique()))
add("target mapping", set(cohort.loc[cohort.final_result.isin(["Fail", "Withdrawn"]), "at_risk"]) == {1} and
    set(cohort.loc[cohort.final_result.isin(["Pass", "Distinction"]), "at_risk"]) == {0}, "mapping correct")
add("split covers cohort", set(split["id_student"]) == set(cohort["id_student"]), f"{split.id_student.nunique()} students")
add("no student crosses splits", cohort.groupby("id_student")["split"].nunique().max() == 1,
    int(cohort.groupby("id_student")["split"].nunique().max()))
split_counts = cohort.groupby("split").size().to_dict()
add("split record shares near 70/15/15",
    abs(split_counts["train"] / len(cohort) - 0.70) < 0.02 and
    abs(split_counts["validation"] / len(cohort) - 0.15) < 0.02 and
    abs(split_counts["test"] / len(cohort) - 0.15) < 0.02,
    split_counts)
add("no future day VLE feature fields", not any(c.startswith(("vle_day29", "vle_after", "final_result_")) for c in cohort.columns), "none")
add("no target-derived field in feature dictionary", not fd["feature"].isin(["final_result", "at_risk"]).any(), "none")
add("feature dictionary complete", fd["feature"].nunique() == len(fd) and len(fd) >= 50, len(fd))
add("cleaning log exists and has key rules", len(log) >= 10 and log["issue"].str.contains("date window|Pre-course|Post-window", regex=True).any(), len(log))

# Stage 2
sim = pd.read_csv(TABLES / "similarity_metrics.csv")
nn = pd.read_csv(TABLES / "nearest_neighbors.csv")
case_summary = pd.read_csv(TABLES / "nearest_neighbor_case_summary.csv")
add("three distance metrics", set(sim.metric) == {"euclidean", "manhattan", "cosine"}, sorted(sim.metric))
add("one selected distance", int(sim.selected.sum()) == 1, int(sim.selected.sum()))
add("nearest-neighbour rows", len(nn) == 8 * 10, len(nn))
add("case summary rows", len(case_summary) == 8, len(case_summary))

# Stage 3
metrics = pd.read_csv(TABLES / "metrics.csv")
imp = pd.read_csv(TABLES / "feature_importance.csv")
sub = pd.read_csv(TABLES / "subgroup_metrics.csv")
err = pd.read_csv(TABLES / "error_analysis.csv")
bundle = joblib.load(MODELS / "stage3_classifier_bundle.joblib")
sel = metrics[(metrics.split == "test") & (metrics.selected_model == 1)]
add("one selected model on test", len(sel) == 1, len(sel))
if len(sel) == 1:
    r = sel.iloc[0]
    add("selected model name", r.model == bundle["selected_model"], r.model)
    add("test metrics in range", 0 <= r.precision <= 1 and 0 <= r.recall <= 1 and 0 <= r.f1 <= 1 and 0 <= r.pr_auc <= 1,
        f"P={r.precision:.4f}, R={r.recall:.4f}, F1={r.f1:.4f}, PR-AUC={r.pr_auc:.4f}")
    add("test confusion sums to n", int(r.tn + r.fp + r.fn + r.tp) == int(r.n),
        f"{int(r.tn + r.fp + r.fn + r.tp)} == {int(r.n)}")
add("all required models present", {"majority_baseline", "logistic_regression", "random_forest"}.issubset(set(metrics.model)), sorted(set(metrics.model)))
add("feature importance non-empty", len(imp) > 0, len(imp))
add("error analysis complete", len(err) == int(sel.iloc[0]["n"]) if len(sel) == 1 else False, len(err))
add("subgroup metrics present", {"code_module", "engagement_status"}.issubset(set(sub.dimension)), sorted(set(sub.dimension)))

for name in ["correlation_heatmap.png", "distance_comparison.png", "confusion_matrix.png", "pr_curve.png", "feature_importance.png", "stage1_target_by_split.png"]:
    p = FIGURES / name
    if p.exists():
        with Image.open(p) as im:
            add(f"figure readable: {name}", im.width > 700 and im.height > 500, f"{im.width}x{im.height}")
    else:
        add(f"figure exists: {name}", False, p)

out = pd.DataFrame(checks)
out.to_csv(TABLES / "stage1_3_validation.csv", index=False)
print(out.to_string(index=False))
failed = out[~out.passed]
print(f"\n{len(out)-len(failed)}/{len(out)} checks passed")
if len(failed):
    raise SystemExit(1)
