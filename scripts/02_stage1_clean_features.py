#!/usr/bin/env python3
"""Stage 1: clean OULAD, build day-28 features and grouped splits.

Outputs:
- data/processed/analysis_cohort.csv.gz
- outputs/tables/cleaning_log.csv
- outputs/tables/feature_dictionary.csv
- outputs/tables/split_assignment.csv
- outputs/tables/stage1_target_by_split.csv
- outputs/tables/stage1_missingness.csv
- outputs/figures/stage1_target_by_split.png
- outputs/figures/stage1_missingness.png
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oulad"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
TMP = ROOT / "tmp"
for p in (PROCESSED, TABLES, FIGURES, DOCS, TMP):
    p.mkdir(parents=True, exist_ok=True)

WINDOW_START = 0
WINDOW_END = 27
SEED = 42
NA_VALUES = ["?", ""]


def sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def read_csv(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(RAW / name, na_values=NA_VALUES, keep_default_na=True, **kwargs)


def add_log(log: list[dict], step: str, table: str, issue: str, rule: str,
            rows_before: int | str, rows_affected: int | str, rows_after: int | str,
            rationale: str) -> None:
    log.append({
        "step": step,
        "table": table,
        "issue": issue,
        "rule": rule,
        "rows_before": rows_before,
        "rows_affected": rows_affected,
        "rows_after": rows_after,
        "rationale": rationale,
    })


def ols_slope(values: np.ndarray) -> np.ndarray:
    x = np.arange(values.shape[1], dtype=float)
    x = x - x.mean()
    return (values * x).sum(axis=1) / (x ** 2).sum()


def main() -> None:
    run_time = datetime.now().astimezone().isoformat(timespec="seconds")
    log: list[dict] = []

    # ------------------------------------------------------------------
    # Read stable tables
    # ------------------------------------------------------------------
    student = read_csv("studentInfo.csv", dtype={"id_student": "int64"})
    registration = read_csv("studentRegistration.csv", dtype={"id_student": "int64"})
    courses = read_csv("courses.csv")
    assessments = read_csv("assessments.csv")
    assessments["id_assessment"] = assessments["id_assessment"].astype("int64")
    assessments["date"] = pd.to_numeric(assessments["date"], errors="coerce")
    assessments["weight"] = pd.to_numeric(assessments["weight"], errors="coerce")
    student_assessment = read_csv("studentAssessment.csv", dtype={"id_assessment": "int64", "id_student": "int64"})
    vle = read_csv("vle.csv", dtype={"id_site": "int64"})

    add_log(log, "read", "studentInfo.csv", "Source cohort", "Read CSV; one row per student-module-presentation",
            len(student), 0, len(student), "Immutable cohort table")
    add_log(log, "read", "studentAssessment.csv", "Assessment submissions", "Read CSV; no rows removed at read time",
            len(student_assessment), 0, len(student_assessment), "Submission records are filtered by day window next")
    add_log(log, "read", "vle.csv", "VLE resource catalogue", "Read CSV; id_site is unique",
            len(vle), 0, len(vle), "Used to attach activity_type to VLE interaction records")

    # ------------------------------------------------------------------
    # Target mapping
    # ------------------------------------------------------------------
    student["at_risk"] = student["final_result"].map({
        "Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0,
    })
    if student["at_risk"].isna().any():
        raise ValueError("Unexpected final_result value")
    student["at_risk"] = student["at_risk"].astype("int8")

    # Preserve explicit unknown category for IMD.
    imd_missing = int(student["imd_band"].isna().sum())
    student["imd_band"] = student["imd_band"].fillna("Unknown")
    add_log(log, "clean", "studentInfo.csv", "Missing imd_band", "Fill with explicit 'Unknown' category",
            len(student), imd_missing, len(student), "Missingness may carry information; do not drop students")

    # Stable academic/context fields available before the course begins.
    student["disability_flag"] = (student["disability"] == "Y").astype("int8")
    student["num_of_prev_attempts"] = pd.to_numeric(student["num_of_prev_attempts"], errors="coerce")
    student["studied_credits"] = pd.to_numeric(student["studied_credits"], errors="coerce")

    # ------------------------------------------------------------------
    # VLE aggregation with DuckDB (preserves repeated source records by summing)
    # ------------------------------------------------------------------
    db_path = TMP / "stage1_oulad.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    raw_sv = sql_path(RAW / "studentVle.csv")
    con.execute(f"""
        CREATE TABLE raw_vle AS
        SELECT
            code_module::VARCHAR AS code_module,
            code_presentation::VARCHAR AS code_presentation,
            id_student::BIGINT AS id_student,
            id_site::BIGINT AS id_site,
            "date"::INTEGER AS vle_date,
            sum_click::BIGINT AS sum_click
        FROM read_csv_auto('{raw_sv}', header=true, nullstr=['', '?'], sample_size=-1)
    """)
    vle_counts = con.execute("""
        SELECT
            COUNT(*) AS raw_rows,
            COUNT(*) FILTER (WHERE vle_date < 0) AS before_day_0,
            COUNT(*) FILTER (WHERE vle_date > 27) AS after_day_27,
            COUNT(*) FILTER (WHERE vle_date BETWEEN 0 AND 27) AS in_window_rows
        FROM raw_vle
    """).fetchone()
    raw_rows, before_0, after_27, in_window_raw = map(int, vle_counts)
    add_log(log, "filter", "studentVle.csv", "Pre-course activity", "Keep only relative day 0-27",
            raw_rows, before_0, raw_rows - before_0, "Day-28 prediction cut-off; pre-course clicks are not part of the observation window")
    add_log(log, "filter", "studentVle.csv", "Post-window activity", "Remove relative day > 27",
            raw_rows - before_0, after_27, in_window_raw, "Future clickstream cannot enter a day-28 predictor")
    add_log(log, "aggregate", "studentVle.csv", "Repeated student-site-day source rows",
            "SUM(sum_click) GROUP BY module, presentation, student, site, day",
            in_window_raw, "", "", "Source rows are not independent clicks; raw row count would overstate event count")

    con.execute("""
        CREATE TABLE site_day AS
        SELECT
            code_module,
            code_presentation,
            id_student,
            id_site,
            vle_date,
            SUM(sum_click)::BIGINT AS clicks
        FROM raw_vle
        WHERE vle_date BETWEEN 0 AND 27
        GROUP BY code_module, code_presentation, id_student, id_site, vle_date
    """)
    site_day_rows = int(con.execute("SELECT COUNT(*) FROM site_day").fetchone()[0])
    add_log(log, "aggregate", "studentVle.csv", "Site-day aggregation complete",
            "One row per student-site-day after summing repeated keys",
            in_window_raw, in_window_raw - site_day_rows, site_day_rows,
            "Feature inputs now represent aggregate clicks, not duplicated source rows")

    # Daily features
    daily = con.execute("""
        WITH daily AS (
            SELECT code_module, code_presentation, id_student, vle_date,
                   SUM(clicks)::BIGINT AS daily_clicks
            FROM site_day
            GROUP BY code_module, code_presentation, id_student, vle_date
        )
        SELECT
            code_module, code_presentation, id_student,
            SUM(daily_clicks)::BIGINT AS vle_total_clicks,
            COUNT(*)::BIGINT AS vle_active_days,
            MAX(daily_clicks)::BIGINT AS vle_max_daily_clicks,
            MIN(vle_date)::BIGINT AS vle_first_active_day,
            MAX(vle_date)::BIGINT AS vle_last_active_day,
            COUNT(DISTINCT vle_date / 7)::BIGINT AS vle_active_weeks,
            SUM(CASE WHEN vle_date BETWEEN 0 AND 6 THEN daily_clicks ELSE 0 END)::BIGINT AS vle_week_1_clicks,
            SUM(CASE WHEN vle_date BETWEEN 7 AND 13 THEN daily_clicks ELSE 0 END)::BIGINT AS vle_week_2_clicks,
            SUM(CASE WHEN vle_date BETWEEN 14 AND 20 THEN daily_clicks ELSE 0 END)::BIGINT AS vle_week_3_clicks,
            SUM(CASE WHEN vle_date BETWEEN 21 AND 27 THEN daily_clicks ELSE 0 END)::BIGINT AS vle_week_4_clicks
        FROM daily
        GROUP BY code_module, code_presentation, id_student
    """).df()

    site = con.execute("""
        SELECT code_module, code_presentation, id_student,
               COUNT(DISTINCT id_site)::BIGINT AS vle_distinct_sites
        FROM site_day
        GROUP BY code_module, code_presentation, id_student
    """).df()

    # Attach resource types in DuckDB and aggregate by student and type.
    con.register("vle_catalog", vle[["id_site", "activity_type"]])
    type_by_student = con.execute("""
        SELECT s.code_module, s.code_presentation, s.id_student, v.activity_type,
               SUM(s.clicks)::BIGINT AS clicks
        FROM site_day s
        LEFT JOIN vle_catalog v USING (id_site)
        GROUP BY s.code_module, s.code_presentation, s.id_student, v.activity_type
    """).df()
    type_by_student["activity_type"] = type_by_student["activity_type"].fillna("Unknown")
    type_pivot = type_by_student.pivot_table(
        index=["code_module", "code_presentation", "id_student"],
        columns="activity_type", values="clicks", aggfunc="sum", fill_value=0,
    ).reset_index()
    type_pivot.columns.name = None

    content_types = ["resource", "subpage", "oucontent", "url", "page", "sharedsubpage", "folder", "htmlactivity", "repeatactivity", "dualpane"]
    for col in ["forumng", "quiz", "externalquiz", "homepage", "oucollaborate", "ouelluminate"]:
        if col not in type_pivot.columns:
            type_pivot[col] = 0
    existing_content = [c for c in content_types if c in type_pivot.columns]
    type_pivot["vle_forum_clicks"] = type_pivot["forumng"]
    type_pivot["vle_quiz_clicks"] = type_pivot["quiz"] + type_pivot["externalquiz"]
    type_pivot["vle_content_clicks"] = type_pivot[existing_content].sum(axis=1)
    type_pivot["vle_collaboration_clicks"] = type_pivot["oucollaborate"] + type_pivot["ouelluminate"]
    type_pivot["vle_homepage_clicks"] = type_pivot["homepage"]

    activity_cols = [c for c in type_pivot.columns if c not in ["code_module", "code_presentation", "id_student",
                                                                "vle_forum_clicks", "vle_quiz_clicks",
                                                                "vle_content_clicks", "vle_collaboration_clicks",
                                                                "vle_homepage_clicks"]]
    activity_matrix = type_pivot[activity_cols].to_numpy(dtype=float)
    type_totals = activity_matrix.sum(axis=1)
    probs = np.divide(activity_matrix, type_totals[:, None], out=np.zeros_like(activity_matrix), where=type_totals[:, None] > 0)
    log_probs = np.zeros_like(probs)
    np.log(probs, out=log_probs, where=probs > 0)
    entropy = -(probs * log_probs).sum(axis=1)
    type_pivot["vle_distinct_types"] = (activity_matrix > 0).sum(axis=1)
    type_pivot["vle_type_entropy"] = entropy
    type_pivot["vle_top_type_share"] = np.divide(
        activity_matrix.max(axis=1), type_totals,
        out=np.zeros_like(type_totals), where=type_totals > 0,
    )
    type_pivot = type_pivot[[
        "code_module", "code_presentation", "id_student",
        "vle_forum_clicks", "vle_quiz_clicks", "vle_content_clicks",
        "vle_collaboration_clicks", "vle_homepage_clicks",
        "vle_distinct_types", "vle_type_entropy", "vle_top_type_share",
    ]]

    vle_features = daily.merge(site, on=["code_module", "code_presentation", "id_student"], how="left")
    vle_features = vle_features.merge(type_pivot, on=["code_module", "code_presentation", "id_student"], how="left")
    vle_features["vle_clicks_per_active_day"] = vle_features["vle_total_clicks"] / vle_features["vle_active_days"].replace(0, np.nan)
    vle_features["vle_zero_click_days"] = 28 - vle_features["vle_active_days"]
    vle_features["vle_start_delay_days"] = vle_features["vle_first_active_day"]
    vle_features["vle_days_since_last_activity"] = 27 - vle_features["vle_last_active_day"]
    week_cols = [f"vle_week_{i}_clicks" for i in range(1, 5)]
    vle_features["vle_weekly_click_slope"] = ols_slope(vle_features[week_cols].to_numpy(dtype=float))
    vle_features["vle_activity_growth"] = (
        (vle_features["vle_week_4_clicks"] + vle_features["vle_week_3_clicks"])
        - (vle_features["vle_week_1_clicks"] + vle_features["vle_week_2_clicks"])
    ) / vle_features["vle_total_clicks"].replace(0, np.nan)
    vle_features["has_vle_activity"] = 1

    # Students with no in-window VLE record remain in the cohort and receive explicit zero/flag values.
    base_keys = student[["code_module", "code_presentation", "id_student"]].drop_duplicates()
    no_vle = len(base_keys.merge(vle_features[["code_module", "code_presentation", "id_student"]],
                                 how="left", indicator=True).query("_merge == 'left_only'"))
    add_log(log, "coverage", "studentVle.csv", "No in-window VLE activity",
            "Left join cohort and encode zero activity; do not drop",
            len(base_keys), no_vle, len(base_keys), "No activity is information; dropping it would remove the highest-risk group")

    # ------------------------------------------------------------------
    # Assessment features (submission date <= 27 only)
    # ------------------------------------------------------------------
    sa = student_assessment.merge(assessments, on="id_assessment", how="left", validate="many_to_one")
    add_log(log, "join", "studentAssessment.csv", "Attach assessment definitions",
            "Join id_assessment to assessments.csv",
            len(sa), 0, len(sa), "StudentAssessment has no module/presentation columns")
    sa["date_submitted"] = pd.to_numeric(sa["date_submitted"], errors="coerce")
    sa_before = len(sa)
    sa_in = sa[(sa["date_submitted"] >= WINDOW_START) & (sa["date_submitted"] <= WINDOW_END)].copy()
    sa_before_0 = int((sa["date_submitted"] < WINDOW_START).sum())
    sa_after_27 = int((sa["date_submitted"] > WINDOW_END).sum())
    sa_missing_date = int(sa["date_submitted"].isna().sum())
    add_log(log, "filter", "studentAssessment.csv", "Submission date window",
            "Keep submissions with 0 <= date_submitted <= 27",
            sa_before, sa_before - len(sa_in), len(sa_in),
            f"Excluded {sa_before_0} before day 0, {sa_after_27} after day 27, and {sa_missing_date} missing submission dates")

    sa_in["is_late"] = (
        sa_in["date"].notna() & (sa_in["date_submitted"] > sa_in["date"])
    ).astype("int8")
    sa_in["is_due_by_day28"] = (sa_in["date"] <= WINDOW_END).fillna(False).astype("int8")
    sa_in["score_valid"] = sa_in["score"].notna() & sa_in["score"].between(0, 100)
    sa_in["score_fail"] = (sa_in["score_valid"] & (sa_in["score"] < 40)).astype("int8")
    sa_in["assessment_type"] = sa_in["assessment_type"].fillna("Unknown")
    score_missing = int((~sa_in["score_valid"]).sum())
    add_log(log, "clean", "studentAssessment.csv", "Missing or invalid score within window",
            "Keep submission count; exclude score from score aggregates",
            len(sa_in), score_missing, len(sa_in), "A missing score is not evidence of a zero score")

    group_keys = ["code_module", "code_presentation", "id_student"]
    assessment_features = sa_in.groupby(group_keys, as_index=False).agg(
        assessment_submitted_count=("id_assessment", "nunique"),
        assessment_submission_days=("date_submitted", "nunique"),
        assessment_first_submission_day=("date_submitted", "min"),
        assessment_last_submission_day=("date_submitted", "max"),
        assessment_mean_score=("score", "mean"),
        assessment_min_score=("score", "min"),
        assessment_max_score=("score", "max"),
        assessment_fail_count=("score_fail", "sum"),
        assessment_late_count=("is_late", "sum"),
        assessment_banked_count=("is_banked", "sum"),
        assessment_due_by_day28_count=("is_due_by_day28", "sum"),
    )
    assessment_features["assessment_fail_rate"] = (
        assessment_features["assessment_fail_count"] / assessment_features["assessment_submitted_count"].replace(0, np.nan)
    )
    # Mean days before/after due among submissions with a known due date.
    known_due = sa_in[sa_in["date"].notna()].copy()
    known_due["days_early"] = known_due["date"] - known_due["date_submitted"]
    early = known_due.groupby(group_keys, as_index=False)["days_early"].mean().rename(
        columns={"days_early": "assessment_mean_days_early"}
    )
    assessment_features = assessment_features.merge(early, on=group_keys, how="left")

    # Type-specific submission counts.
    type_counts = sa_in.pivot_table(index=group_keys, columns="assessment_type",
                                    values="id_assessment", aggfunc="nunique", fill_value=0).reset_index()
    type_counts.columns.name = None
    for atype in ["TMA", "CMA", "Exam"]:
        if atype not in type_counts.columns:
            type_counts[atype] = 0
    type_counts = type_counts[group_keys + ["TMA", "CMA", "Exam"]].rename(columns={
        "TMA": "assessment_tma_count", "CMA": "assessment_cma_count", "Exam": "assessment_exam_count",
    })
    assessment_features = assessment_features.merge(type_counts, on=group_keys, how="left")

    due_counts = assessments[assessments["date"].notna() & (assessments["date"] <= WINDOW_END)].groupby(
        ["code_module", "code_presentation"], as_index=False
    ).size().rename(columns={"size": "assessments_due_by_day28"})
    assessment_features = assessment_features.merge(due_counts, on=["code_module", "code_presentation"], how="left")
    assessment_features["assessment_completion_rate_due_by_day28"] = (
        assessment_features["assessment_due_by_day28_count"] /
        assessment_features["assessments_due_by_day28"].replace(0, np.nan)
    ).clip(upper=1.0)

    assessment_count = len(assessment_features)
    add_log(log, "aggregate", "studentAssessment.csv", "Assessment features built",
            "Aggregate submissions by student-module-presentation using only day 0-27",
            len(sa_in), "", assessment_count, "Features use only submissions observable by the prediction cut-off")

    # ------------------------------------------------------------------
    # Merge cohort + VLE + assessment
    # ------------------------------------------------------------------
    df = student.merge(vle_features, on=group_keys, how="left", validate="one_to_one")
    df = df.merge(assessment_features, on=group_keys, how="left", validate="one_to_one")
    df["has_vle_activity"] = df["has_vle_activity"].fillna(0).astype("int8")
    df["has_assessment_by_day28"] = df["assessment_submitted_count"].notna().astype("int8")
    df["no_activity_by_day28"] = ((df["has_vle_activity"] == 0) & (df["has_assessment_by_day28"] == 0)).astype("int8")

    vle_num_cols = [c for c in df.columns if c.startswith("vle_")]
    vle_count_cols = [c for c in vle_num_cols if c not in ["vle_type_entropy", "vle_top_type_share", "vle_activity_growth", "vle_clicks_per_active_day", "vle_weekly_click_slope"]]
    for c in vle_count_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    # Derived ratios with no activity should remain explicitly zero on the original scale.
    for c in ["vle_clicks_per_active_day", "vle_activity_growth", "vle_type_entropy", "vle_top_type_share",
              "vle_start_delay_days", "vle_days_since_last_activity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["vle_clicks_per_active_day"] = df["vle_clicks_per_active_day"].fillna(0)
    df["vle_activity_growth"] = df["vle_activity_growth"].fillna(0)
    df["vle_type_entropy"] = df["vle_type_entropy"].fillna(0)
    df["vle_top_type_share"] = df["vle_top_type_share"].fillna(0)
    df["vle_start_delay_days"] = df["vle_start_delay_days"].fillna(28)
    df["vle_days_since_last_activity"] = df["vle_days_since_last_activity"].fillna(28)

    assessment_count_cols = [
        "assessment_submitted_count", "assessment_submission_days",
        "assessment_fail_count", "assessment_late_count",
        "assessment_banked_count", "assessment_due_by_day28_count", "assessment_tma_count",
        "assessment_cma_count", "assessment_exam_count", "assessments_due_by_day28",
    ]
    for c in assessment_count_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    # Scores and rates remain missing when no assessment was submitted; Stage 3 imputes with an indicator.
    for c in ["assessment_mean_score", "assessment_min_score", "assessment_max_score", "assessment_fail_rate",
              "assessment_first_submission_day", "assessment_last_submission_day",
              "assessment_mean_days_early", "assessment_completion_rate_due_by_day28"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ------------------------------------------------------------------
    # Split at student level: 70/15/15, stratified by each student's majority outcome
    # ------------------------------------------------------------------
    student_summary = df.groupby("id_student", as_index=False).agg(
        n_records=("id_student", "size"),
        at_risk_share=("at_risk", "mean"),
    )
    student_summary["stratum"] = (student_summary["at_risk_share"] >= 0.5).astype(int)
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trainval_idx, test_idx = next(sss_test.split(student_summary, student_summary["stratum"]))
    trainval = student_summary.iloc[trainval_idx].reset_index(drop=True)
    test = student_summary.iloc[test_idx].reset_index(drop=True)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.17647058823529413, random_state=SEED + 1)
    train_idx, val_idx = next(sss_val.split(trainval, trainval["stratum"]))
    train = trainval.iloc[train_idx].reset_index(drop=True)
    val = trainval.iloc[val_idx].reset_index(drop=True)

    train["split"] = "train"
    val["split"] = "validation"
    test["split"] = "test"
    split_assignment = pd.concat([train, val, test], ignore_index=True)[
        ["id_student", "split", "n_records", "at_risk_share"]
    ].sort_values(["split", "id_student"]).reset_index(drop=True)
    overlap = (
        set(split_assignment.loc[split_assignment["split"] == "train", "id_student"])
        & set(split_assignment.loc[split_assignment["split"] == "validation", "id_student"])
    ) | (
        set(split_assignment.loc[split_assignment["split"] == "train", "id_student"])
        & set(split_assignment.loc[split_assignment["split"] == "test", "id_student"])
    ) | (
        set(split_assignment.loc[split_assignment["split"] == "validation", "id_student"])
        & set(split_assignment.loc[split_assignment["split"] == "test", "id_student"])
    )
    if overlap:
        raise ValueError(f"Student leakage across splits: {len(overlap)} overlapping students")
    df = df.merge(split_assignment[["id_student", "split"]], on="id_student", how="left", validate="many_to_one")
    if df["split"].isna().any():
        raise ValueError("Split assignment missing for some cohort rows")

    split_summary = df.groupby("split", as_index=False).agg(
        records=("id_student", "size"),
        unique_students=("id_student", "nunique"),
        at_risk=("at_risk", "sum"),
        at_risk_rate=("at_risk", "mean"),
        no_vle_activity=("has_vle_activity", lambda s: int((s == 0).sum())),
        no_assessment_by_day28=("has_assessment_by_day28", lambda s: int((s == 0).sum())),
        no_activity_by_day28=("no_activity_by_day28", "sum"),
    )
    split_summary["at_risk_rate"] = split_summary["at_risk_rate"].round(6)
    split_summary.to_csv(TABLES / "stage1_target_by_split.csv", index=False)
    split_md = "| split | records | unique_students | at_risk | at_risk_rate | no_vle_activity | no_assessment_by_day28 | no_activity_by_day28 |\n"
    split_md += "|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for r in split_summary.itertuples(index=False):
        split_md += f"| {r.split} | {r.records:,} | {r.unique_students:,} | {r.at_risk:,} | {r.at_risk_rate:.6f} | {r.no_vle_activity:,} | {r.no_assessment_by_day28:,} | {r.no_activity_by_day28:,} |\n"
    split_assignment.to_csv(TABLES / "split_assignment.csv", index=False)

    add_log(log, "split", "analysis cohort", "Train/validation/test assignment",
            "Student-grouped 70/15/15; stratified on student majority outcome",
            len(student_summary), "", len(split_assignment),
            f"Train={len(train)} students, validation={len(val)}, test={len(test)}; overlap={len(overlap)}")

    # ------------------------------------------------------------------
    # Feature dictionary
    # ------------------------------------------------------------------
    behavior_numeric = [
        "vle_total_clicks", "vle_active_days", "vle_distinct_sites", "vle_distinct_types",
        "vle_active_weeks", "vle_max_daily_clicks", "vle_clicks_per_active_day",
        "vle_zero_click_days", "vle_start_delay_days", "vle_days_since_last_activity",
        "vle_week_1_clicks", "vle_week_2_clicks", "vle_week_3_clicks", "vle_week_4_clicks",
        "vle_weekly_click_slope", "vle_activity_growth", "vle_forum_clicks", "vle_quiz_clicks",
        "vle_content_clicks", "vle_collaboration_clicks", "vle_homepage_clicks",
        "vle_type_entropy", "vle_top_type_share",
        "has_vle_activity",
        "assessment_submitted_count", "assessment_submission_days", "assessment_first_submission_day",
        "assessment_last_submission_day", "assessment_mean_score", "assessment_min_score",
        "assessment_max_score", "assessment_fail_count", "assessment_fail_rate",
        "assessment_late_count", "assessment_banked_count", "assessment_mean_days_early",
        "assessment_due_by_day28_count", "assessments_due_by_day28",
        "assessment_completion_rate_due_by_day28", "assessment_tma_count", "assessment_cma_count",
        "assessment_exam_count", "has_assessment_by_day28", "no_activity_by_day28",
    ]
    context_numeric = ["studied_credits", "num_of_prev_attempts", "disability_flag"]
    context_categorical = ["code_module", "code_presentation", "highest_education", "imd_band", "age_band"]

    feature_rows = []
    for c in behavior_numeric + context_numeric:
        transform = "standardize"
        if c.startswith("vle_") and c in vle_count_cols:
            transform = "log1p then standardize"
        elif c.startswith("assessment_") and c in assessment_count_cols:
            transform = "log1p then standardize"
        elif c in ["vle_type_entropy", "vle_top_type_share", "vle_activity_growth",
                   "vle_clicks_per_active_day", "vle_weekly_click_slope"]:
            transform = "standardize"
        feature_rows.append({
            "feature": c,
            "dtype": "numeric",
            "definition": "",  # filled below
            "window": "day 0-27" if (c.startswith("vle_") or c.startswith("assessment_") or c.startswith("has_") or c.startswith("no_")) else "known at course start",
            "missing_handling": "median imputation with missing indicator in Stage 3" if c in [
                "assessment_first_submission_day", "assessment_last_submission_day",
                "assessment_mean_score", "assessment_min_score", "assessment_max_score",
                "assessment_fail_rate", "assessment_mean_days_early", "assessment_completion_rate_due_by_day28",
            ] else "no missing after cleaning",
            "transform": transform,
            "used_in_similarity": int(c in behavior_numeric),
            "used_in_classification": 1,
        })
    for c in context_categorical:
        feature_rows.append({
            "feature": c, "dtype": "categorical", "definition": "",
            "window": "known at course start", "missing_handling": "explicit Unknown category",
            "transform": "one-hot encode", "used_in_similarity": 0, "used_in_classification": 1,
        })

    definitions = {
        "vle_total_clicks": "Sum of sum_click after aggregating repeated student-site-day keys, days 0-27.",
        "vle_active_days": "Number of distinct days in 0-27 with at least one VLE click.",
        "vle_distinct_sites": "Number of distinct VLE resources visited in 0-27.",
        "vle_distinct_types": "Number of distinct activity_type values used in 0-27.",
        "vle_active_weeks": "Number of calendar weeks (day/7) with any VLE activity.",
        "vle_max_daily_clicks": "Maximum total clicks on a single day.",
        "vle_clicks_per_active_day": "Total clicks divided by active days; zero when inactive.",
        "vle_zero_click_days": "28 minus active days.",
        "vle_start_delay_days": "First active day; set to 28 when no activity.",
        "vle_days_since_last_activity": "27 minus last active day; set to 28 when no activity.",
        "vle_week_1_clicks": "Clicks in days 0-6.",
        "vle_week_2_clicks": "Clicks in days 7-13.",
        "vle_week_3_clicks": "Clicks in days 14-20.",
        "vle_week_4_clicks": "Clicks in days 21-27.",
        "vle_weekly_click_slope": "OLS slope of weekly clicks across the four observation weeks.",
        "vle_activity_growth": "(weeks 3-4 clicks - weeks 1-2 clicks) / total clicks.",
        "vle_forum_clicks": "Clicks on forumng resources.",
        "vle_quiz_clicks": "Clicks on quiz and externalquiz resources.",
        "vle_content_clicks": "Clicks on content resources including resource, subpage, oucontent, url and page.",
        "vle_collaboration_clicks": "Clicks on oucollaborate and ouelluminate resources.",
        "vle_homepage_clicks": "Clicks on the module homepage.",
        "vle_type_entropy": "Shannon entropy of click distribution across activity types.",
        "vle_top_type_share": "Largest activity-type share of total clicks.",
        "has_vle_activity": "1 if any VLE record exists in day 0-27, otherwise 0.",
        "assessment_submitted_count": "Distinct assessments submitted with 0 <= date_submitted <= 27.",
        "assessment_submission_days": "Distinct dates with an in-window assessment submission.",
        "assessment_first_submission_day": "Earliest in-window submission day; missing when no in-window submission.",
        "assessment_last_submission_day": "Latest in-window submission day; missing when no in-window submission.",
        "assessment_mean_score": "Mean score of in-window submissions with a valid score.",
        "assessment_min_score": "Minimum valid score of in-window submissions.",
        "assessment_max_score": "Maximum valid score of in-window submissions.",
        "assessment_fail_count": "In-window submissions with valid score < 40.",
        "assessment_fail_rate": "Fail count divided by valid scored submissions.",
        "assessment_late_count": "In-window submissions after the assessment due date.",
        "assessment_banked_count": "In-window submissions with is_banked = 1.",
        "assessment_mean_days_early": "Mean due date minus submission date; positive means early.",
        "assessment_due_by_day28_count": "In-window submitted assessments with due date <= 27.",
        "assessments_due_by_day28": "Course assessments with due date <= 27.",
        "assessment_completion_rate_due_by_day28": "Submitted due-by-day-28 assessments divided by assessments due by day 28.",
        "assessment_tma_count": "Distinct TMA assessments submitted in window.",
        "assessment_cma_count": "Distinct CMA assessments submitted in window.",
        "assessment_exam_count": "Distinct Exam assessments submitted in window.",
        "has_assessment_by_day28": "1 if at least one assessment was submitted in day 0-27.",
        "no_activity_by_day28": "1 if there is neither VLE activity nor assessment submission by day 28.",
        "studied_credits": "Total credits the student is studying in the presentation; known at registration.",
        "num_of_prev_attempts": "Number of previous attempts at this module; known at registration.",
        "disability_flag": "1 if the student declared a disability, otherwise 0.",
    }
    for row in feature_rows:
        row["definition"] = definitions.get(row["feature"], row["feature"].replace("_", " ").capitalize())

    feature_dictionary = pd.DataFrame(feature_rows)
    feature_dictionary.to_csv(TABLES / "feature_dictionary.csv", index=False)

    # ------------------------------------------------------------------
    # Save analysis cohort
    # ------------------------------------------------------------------
    keep_cols = (
        group_keys + ["id_student", "final_result", "at_risk", "split"]
        + behavior_numeric + context_numeric + context_categorical
    )
    keep_cols = list(dict.fromkeys(keep_cols))
    analysis = df[keep_cols].copy()
    # This is safe after target construction, but never use these fields as predictors.
    analysis.to_csv(PROCESSED / "analysis_cohort.csv.gz", index=False, compression="gzip")
    analysis.to_csv(PROCESSED / "analysis_features.csv.gz", index=False, compression="gzip")

    # Missingness table and figure.
    missing = analysis.isna().sum().rename("missing_count").reset_index().rename(columns={"index": "column"})
    missing["missing_pct"] = (100 * missing["missing_count"] / len(analysis)).round(4)
    missing = missing.sort_values(["missing_count", "column"], ascending=[False, True])
    missing.to_csv(TABLES / "stage1_missingness.csv", index=False)

    plt.figure(figsize=(10, 8))
    plot_missing = missing[missing["missing_count"] > 0].head(20)
    if plot_missing.empty:
        plt.text(0.5, 0.5, "No missing values in the analysis cohort", ha="center", va="center", fontsize=14)
        plt.axis("off")
    else:
        plt.barh(plot_missing["column"][::-1], plot_missing["missing_pct"][::-1], color="#B5122E")
        plt.xlabel("Missing (%)")
        plt.ylabel("Feature")
        plt.title("Top missing features in the day-28 analysis cohort")
        plt.tight_layout()
    plt.savefig(FIGURES / "stage1_missingness.png", dpi=180)
    plt.close()

    # Target by split chart.
    plt.figure(figsize=(9, 5.5))
    order = ["train", "validation", "test"]
    rates = split_summary.set_index("split").loc[order]
    bars = plt.bar(rates.index, rates["at_risk_rate"] * 100, color=["#172A46", "#0F766E", "#B5122E"])
    for bar, value, n in zip(bars, rates["at_risk_rate"] * 100, rates["records"]):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                 f"{value:.2f}%\nn={n:,}", ha="center", va="bottom", fontsize=10)
    plt.ylim(0, 75)
    plt.ylabel("At-risk share (%)")
    plt.title("At-risk prevalence by student-grouped split")
    plt.tight_layout()
    plt.savefig(FIGURES / "stage1_target_by_split.png", dpi=180)
    plt.close()

    # Cleaning log.
    add_log(log, "output", "analysis_cohort", "Final analysis cohort",
            "One row per student-module-presentation; target and split retained",
            len(student), "", len(analysis), "Features are restricted to day 0-27 and stable course/background fields")
    log_df = pd.DataFrame(log)
    log_df.to_csv(TABLES / "cleaning_log.csv", index=False)

    # Bilingual Stage 1 report.
    report = f"""# Stage 1 Cleaning and Feature Engineering | 数据清洗与特征工程

**Run / 运行时间:** {run_time}  
**Window / 观察窗口:** day 0-27  
**Target / 目标:** at_risk = Fail + Withdrawn; success = Pass + Distinction

## Outcome | 结果

- Analysis cohort: **{len(analysis):,}** student-module-presentation rows
- Raw VLE rows: **{raw_rows:,}**; in-window raw rows: **{in_window_raw:,}**
- After aggregation by student-site-day: **{site_day_rows:,}** unique keys
- No in-window VLE activity: **{no_vle:,}** records
- No assessment submission by day 28: **{int((df['has_assessment_by_day28'] == 0).sum()):,}** records
- No activity of either kind by day 28: **{int(df['no_activity_by_day28'].sum()):,}** records
- Features retained for modelling: **{len(feature_dictionary)}** base features before one-hot encoding
- Student-grouped splits: train **{len(train):,}** students, validation **{len(val):,}**, test **{len(test):,}**
- Student overlap across splits: **{len(overlap)}**

## Split summary | 切分摘要

{split_md}

## Leakage controls | 防泄漏控制

1. VLE features use only relative days 0-27.
2. Assessment features use only submissions with 0 <= date_submitted <= 27.
3. Final result is never a feature.
4. Scaling, imputation and one-hot encoding will be fitted on training data only.
5. The test set remains sealed until Stage 3 model and threshold freeze.

## Outputs | 输出

- `data/processed/analysis_cohort.csv.gz`
- `outputs/tables/cleaning_log.csv`
- `outputs/tables/feature_dictionary.csv`
- `outputs/tables/split_assignment.csv`
- `outputs/tables/stage1_target_by_split.csv`
- `outputs/tables/stage1_missingness.csv`
- `outputs/figures/stage1_target_by_split.png`
- `outputs/figures/stage1_missingness.png`
"""
    (DOCS / "stage1_report.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "analysis_rows": len(analysis),
        "unique_students": int(analysis["id_student"].nunique()),
        "raw_vle_rows": raw_rows,
        "in_window_vle_rows": in_window_raw,
        "site_day_rows": site_day_rows,
        "no_vle_records": no_vle,
        "no_assessment_by_day28": int((df["has_assessment_by_day28"] == 0).sum()),
        "no_activity_by_day28": int(df["no_activity_by_day28"].sum()),
        "features": len(feature_dictionary),
        "splits": split_summary.to_dict(orient="records"),
        "student_overlap": len(overlap),
    }, indent=2))


if __name__ == "__main__":
    main()
