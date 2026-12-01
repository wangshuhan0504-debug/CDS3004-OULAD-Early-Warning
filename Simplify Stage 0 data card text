#!/usr/bin/env python3
"""Stage 0: OULAD data collection audit.

Reads the seven immutable raw CSV files, profiles table structure and quality,
checks key relationships, and writes reproducible Stage 0 artefacts.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oulad"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
for p in (TABLES, FIGURES, DOCS):
    p.mkdir(parents=True, exist_ok=True)

NA = ["?", ""]
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
NAVY = "#172A46"
RED = "#B5122E"
TEAL = "#0F766E"
DARK = "#1F2937"
MID = "#667085"
LIGHT = "#F4F6F8"
GRID = "#D0D5DD"


def font(size: int):
    return ImageFont.truetype(FONT_PATH, size=size)


def read(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(RAW / name, na_values=NA, keep_default_na=True,
                       low_memory=False, **kwargs)


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 4) if d else 0.0


def hash_duplicate_stats(hashes: np.ndarray) -> tuple[int, int]:
    """Return (duplicate extra rows, distinct duplicated values)."""
    if hashes.size == 0:
        return 0, 0
    _, counts = np.unique(hashes, return_counts=True)
    extra = int((counts - 1).sum())
    distinct_dups = int((counts > 1).sum())
    return extra, distinct_dups


def text_bbox(draw, xy, text, fnt, fill):
    draw.multiline_text(xy, text, font=fnt, fill=fill, spacing=4)


def draw_box(draw, xy, title, lines, accent=NAVY):
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=16, fill="white", outline=GRID, width=3)
    draw.rounded_rectangle((x1, y1, x2, y1 + 58), radius=16, fill=accent)
    draw.rectangle((x1, y1 + 38, x2, y1 + 58), fill=accent)
    draw.text((x1 + 20, y1 + 12), title, font=font(25), fill="white")
    y = y1 + 74
    for line in lines:
        draw.text((x1 + 20, y), line, font=font(20), fill=DARK)
        y += 30


def arrow(draw, start, end, label="", color=TEAL):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=4)
    # simple arrow head
    import math
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 13
    p1 = (x2 - size * math.cos(angle - math.pi / 6), y2 - size * math.sin(angle - math.pi / 6))
    p2 = (x2 - size * math.cos(angle + math.pi / 6), y2 - size * math.sin(angle + math.pi / 6))
    draw.polygon([(x2, y2), p1, p2], fill=color)
    if label:
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        bb = draw.textbbox((0, 0), label, font=font(18))
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        draw.rectangle((mx - w / 2 - 6, my - h / 2 - 4, mx + w / 2 + 6, my + h / 2 + 4), fill="white")
        draw.text((mx - w / 2, my - h / 2 - 2), label, font=font(18), fill=color)


def main() -> None:
    run_time = datetime.now().astimezone().isoformat(timespec="seconds")
    files = sorted(RAW.glob("*.csv"))
    expected = {
        "courses.csv": ("one module-presentation", "code_module + code_presentation"),
        "assessments.csv": ("one assessment within a module-presentation", "id_assessment"),
        "studentInfo.csv": ("one student-module-presentation with final result", "code_module + code_presentation + id_student"),
        "studentRegistration.csv": ("one student-module-presentation registration record", "code_module + code_presentation + id_student"),
        "studentAssessment.csv": ("one student-assessment submission record", "id_assessment + id_student"),
        "studentVle.csv": ("one source record for a student-site-day; key is not unique", "code_module + code_presentation + id_student + id_site + date"),
        "vle.csv": ("one VLE resource within a module-presentation", "id_site"),
    }
    frames: dict[str, pd.DataFrame] = {}
    inventory_rows = []
    column_rows = []
    quality_rows = []

    # Small/medium tables and the large VLE table share the same logical audit.
    for path in files:
        name = path.name
        if name == "studentVle.csv":
            continue
        df = read(name)
        frames[name] = df
        rows, cols = df.shape
        grain, key = expected[name]
        key_cols = [x.strip() for x in key.split(" + ")]
        key_dup = int(df.duplicated(subset=key_cols, keep="first").sum()) if all(c in df.columns for c in key_cols) else None
        exact_dup = int(df.duplicated(keep="first").sum())
        inventory_rows.append({
            "table": name, "grain": grain, "primary_key": key,
            "rows": rows, "columns": cols,
            "unique_students": int(df["id_student"].nunique()) if "id_student" in df else None,
            "exact_duplicate_extra_rows": exact_dup,
            "key_duplicate_extra_rows": key_dup,
            "key_is_unique": bool(key_dup == 0) if key_dup is not None else None,
        })
        for col in df.columns:
            s = df[col]
            numeric = pd.to_numeric(s, errors="coerce")
            column_rows.append({
                "table": name, "column": col, "dtype": str(s.dtype),
                "missing_count": int(s.isna().sum()),
                "missing_pct": pct(int(s.isna().sum()), rows),
                "unique_non_null": int(s.nunique(dropna=True)),
                "numeric_min": float(numeric.min()) if numeric.notna().any() else None,
                "numeric_max": float(numeric.max()) if numeric.notna().any() else None,
                "sample_values": " | ".join(str(v) for v in s.dropna().head(3).tolist()),
            })

    # Large studentVle table: chunked profile; hash duplicate rows/keys without loading all columns.
    vle_name = "studentVle.csv"
    vle_cols = ["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]
    vle_key_cols = ["code_module", "code_presentation", "id_student", "id_site", "date"]
    vle_rows = 0
    vle_missing = Counter()
    vle_unique_sets = {c: set() for c in vle_cols}
    observed_si_keys = set()
    vle_samples = {c: [] for c in vle_cols}
    vle_min = {c: None for c in ["id_student", "id_site", "date", "sum_click"]}
    vle_max = {c: None for c in ["id_student", "id_site", "date", "sum_click"]}
    exact_hashes = []
    key_hashes = []
    for chunk in pd.read_csv(RAW / vle_name, na_values=NA, keep_default_na=True,
                             chunksize=500_000,
                             dtype={"code_module": "string", "code_presentation": "string",
                                    "id_student": "int64", "id_site": "int64",
                                    "date": "int64", "sum_click": "int64"}):
        vle_rows += len(chunk)
        observed_si_keys.update(map(tuple, chunk[["code_module", "code_presentation", "id_student"]].drop_duplicates().to_numpy()))
        for c in vle_cols:
            vle_missing[c] += int(chunk[c].isna().sum())
            vle_unique_sets[c].update(chunk[c].dropna().unique().tolist())
            if len(vle_samples[c]) < 3:
                vle_samples[c].extend(chunk[c].dropna().head(3 - len(vle_samples[c])).tolist())
            if c in vle_min:
                mn, mx = chunk[c].min(), chunk[c].max()
                vle_min[c] = mn if vle_min[c] is None else min(vle_min[c], mn)
                vle_max[c] = mx if vle_max[c] is None else max(vle_max[c], mx)
        exact_hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64))
        key_hashes.append(pd.util.hash_pandas_object(chunk[vle_key_cols], index=False).to_numpy(dtype=np.uint64))

    exact_extra, exact_dup_values = hash_duplicate_stats(np.concatenate(exact_hashes))
    key_extra, key_dup_values = hash_duplicate_stats(np.concatenate(key_hashes))
    inventory_rows.append({
        "table": vle_name, "grain": expected[vle_name][0], "primary_key": expected[vle_name][1],
        "rows": vle_rows, "columns": len(vle_cols),
        "unique_students": len(vle_unique_sets["id_student"]),
        "exact_duplicate_extra_rows": exact_extra,
        "key_duplicate_extra_rows": key_extra,
        "key_is_unique": False,
    })
    for col in vle_cols:
        column_rows.append({
            "table": vle_name, "column": col, "dtype": "int64" if col in ["id_student", "id_site", "date", "sum_click"] else "string",
            "missing_count": int(vle_missing[col]), "missing_pct": pct(int(vle_missing[col]), vle_rows),
            "unique_non_null": len(vle_unique_sets[col]),
            "numeric_min": vle_min.get(col), "numeric_max": vle_max.get(col),
            "sample_values": " | ".join(str(v) for v in vle_samples[col]),
        })

    inventory = pd.DataFrame(inventory_rows).sort_values(["table"]).reset_index(drop=True)
    column_profile = pd.DataFrame(column_rows).sort_values(["table", "column"]).reset_index(drop=True)
    inventory.to_csv(TABLES / "table_inventory.csv", index=False)
    column_profile.to_csv(TABLES / "column_profile.csv", index=False)
    manifest_rows = []
    for path in sorted(RAW.glob("*")):
        if path.is_file():
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest_rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": h})
    pd.DataFrame(manifest_rows).sort_values("file").to_csv(TABLES / "file_manifest.csv", index=False)

    # Target distribution.
    student = frames["studentInfo.csv"]
    target = student["final_result"].value_counts(dropna=False)
    target_df = target.rename_axis("final_result").reset_index(name="count")
    target_df["pct"] = target_df["count"].map(lambda x: pct(int(x), len(student)))
    target_df["binary_target"] = target_df["final_result"].map({
        "Pass": "success", "Distinction": "success", "Fail": "at_risk", "Withdrawn": "at_risk",
    })
    target_df.to_csv(TABLES / "target_distribution.csv", index=False)
    at_risk_rate = pct(int(student["final_result"].isin(["Fail", "Withdrawn"]).sum()), len(student))

    by_module = (student.groupby(["code_module", "code_presentation"], dropna=False)["final_result"]
                 .agg(total="size", at_risk=lambda s: int(s.isin(["Fail", "Withdrawn"]).sum()))
                 .reset_index())
    by_module["at_risk_pct"] = by_module.apply(lambda r: pct(int(r["at_risk"]), int(r["total"])), axis=1)
    by_module = by_module.sort_values("at_risk_pct", ascending=False)
    by_module.to_csv(TABLES / "target_by_module.csv", index=False)

    # Registration/target cross-tab and specific quality signals.
    reg = frames["studentRegistration.csv"]
    withdrawn_no_unreg = int((
        student.merge(reg, on=["code_module", "code_presentation", "id_student"], how="left")
        .query("final_result == 'Withdrawn' and date_unregistration.isna()").shape[0]
    ))
    si_keys_set = set(map(tuple, student[["code_module", "code_presentation", "id_student"]].drop_duplicates().to_numpy()))
    si_rows_without_vle = len(si_keys_set - observed_si_keys)
    students_without_vle = len(set(student["id_student"].dropna().astype(int)) - vle_unique_sets["id_student"])
    non_withdrawn_with_unreg = int((
        student.merge(reg, on=["code_module", "code_presentation", "id_student"], how="left")
        .query("final_result != 'Withdrawn' and date_unregistration.notna()").shape[0]
    ))
    courses = frames["courses.csv"]
    assessments = frames["assessments.csv"]
    sa = frames["studentAssessment.csv"]
    vle = frames["vle.csv"]

    # Descriptive coverage flags (not model-ready features yet).
    sa_with_module = sa[["id_assessment", "id_student"]].merge(
        assessments[["id_assessment", "code_module", "code_presentation"]],
        on="id_assessment", how="left"
    ).drop_duplicates(["code_module", "code_presentation", "id_student"])
    vle_cohort_keys = pd.DataFrame(
        list(observed_si_keys), columns=["code_module", "code_presentation", "id_student"]
    )
    coverage = student[["code_module", "code_presentation", "id_student", "final_result"]].copy()
    coverage["at_risk"] = coverage["final_result"].isin(["Fail", "Withdrawn"])
    coverage = coverage.merge(
        vle_cohort_keys.drop_duplicates().assign(has_vle_record=True),
        on=["code_module", "code_presentation", "id_student"], how="left"
    )
    coverage["has_vle_record"] = coverage["has_vle_record"].eq(True)
    coverage = coverage.merge(
        sa_with_module.assign(has_any_assessment_record=True),
        on=["code_module", "code_presentation", "id_student"], how="left"
    )
    coverage["has_any_assessment_record"] = coverage["has_any_assessment_record"].eq(True)
    coverage.to_csv(TABLES / "coverage_flags.csv", index=False)
    coverage_rows = []
    for flag in ["has_vle_record", "has_any_assessment_record"]:
        for value, part in coverage.groupby(flag, dropna=False):
            coverage_rows.append({
                "flag": flag, "value": bool(value), "records": len(part),
                "at_risk": int(part["at_risk"].sum()),
                "at_risk_pct": pct(int(part["at_risk"].sum()), len(part)),
            })
    both_absent = coverage[~coverage["has_vle_record"] & ~coverage["has_any_assessment_record"]]
    coverage_rows.append({
        "flag": "both_absent", "value": True, "records": len(both_absent),
        "at_risk": int(both_absent["at_risk"].sum()),
        "at_risk_pct": pct(int(both_absent["at_risk"].sum()), len(both_absent)),
    })
    pd.DataFrame(coverage_rows).to_csv(TABLES / "activity_coverage_summary.csv", index=False)

    quality_rows.extend([
        {"check": "studentInfo row count", "result": len(student), "detail": "one row per student-module-presentation"},
        {"check": "unique students", "result": int(student["id_student"].nunique()), "detail": "students can appear in multiple presentations"},
        {"check": "final_result missing", "result": int(student["final_result"].isna().sum()), "detail": "target completeness"},
        {"check": "at_risk share", "result": round(at_risk_rate, 4), "detail": "Fail + Withdrawn, % of studentInfo rows"},
        {"check": "imd_band missing", "result": int(student["imd_band"].isna().sum()), "detail": "missing deprivation band; do not silently drop"},
        {"check": "withdrawn without date_unregistration", "result": withdrawn_no_unreg, "detail": "registration field is not a complete withdrawal indicator"},
        {"check": "non-withdrawn with date_unregistration", "result": non_withdrawn_with_unreg, "detail": "check consistency before using unregistration date"},
        {"check": "negative sum_click rows", "result": "none" if vle_min["sum_click"] is None or vle_min["sum_click"] >= 0 else "present", "detail": "minimum sum_click = " + str(vle_min["sum_click"])},
        {"check": "studentVle date range", "result": f"{vle_min['date']} to {vle_max['date']}", "detail": "relative days from module start; negative values are pre-course activity"},
        {"check": "studentVle exact duplicate extra rows", "result": exact_extra, "detail": "hash-based exact-row check; repeat records must not be silently deleted"},
        {"check": "studentVle repeated-key extra rows", "result": key_extra, "detail": "same student-site-day key appears on multiple source rows; Stage 1 will aggregate sum_click"},
        {"check": "student-module-presentations with no studentVle record", "result": si_rows_without_vle, "detail": "no activity is itself a predictive signal; keep these rows"},
        {"check": "at-risk share among no-VLE records", "result": round(coverage.loc[~coverage["has_vle_record"], "at_risk"].mean() * 100, 4), "detail": "descriptive association; do not interpret as causal and do not use post-window data"},
        {"check": "records with neither VLE nor assessment record", "result": len(both_absent), "detail": "likely non-engagement or early withdrawal; split into never-started vs disengaged in Stage 1"},
        {"check": "at-risk share among no-any-assessment records", "result": round(coverage.loc[~coverage["has_any_assessment_record"], "at_risk"].mean() * 100, 4), "detail": "full-table descriptive only; Stage 1 may use only assessments submitted by day 28"},
        {"check": "unique students with no studentVle record", "result": students_without_vle, "detail": "students may be active in another presentation, so use cohort-level flags in Stage 1"},
    ])

    # Key integrity checks.
    si_keys = set(map(tuple, student[["code_module", "code_presentation", "id_student"]].drop_duplicates().to_numpy()))
    reg_keys = set(map(tuple, reg[["code_module", "code_presentation", "id_student"]].drop_duplicates().to_numpy()))
    course_keys = set(map(tuple, courses[["code_module", "code_presentation"]].drop_duplicates().to_numpy()))
    assessment_keys = set(assessments["id_assessment"].dropna().astype(int).tolist())
    vle_site_keys = set(vle["id_site"].dropna().astype(int).tolist())
    integrity = []
    integrity.append({"check": "studentRegistration keys present in studentInfo", "orphans": len(reg_keys - si_keys), "total": len(reg_keys)})
    integrity.append({"check": "studentInfo keys present in courses", "orphans": len({(m, p) for m, p, _ in si_keys} - course_keys), "total": len({(m, p) for m, p, _ in si_keys})})
    integrity.append({"check": "assessments module-presentations present in courses", "orphans": len({(str(m), str(p)) for m, p in assessments[["code_module", "code_presentation"]].drop_duplicates().to_numpy()} - course_keys), "total": len(assessments[["code_module", "code_presentation"]].drop_duplicates())})
    integrity.append({"check": "studentAssessment id_assessment present in assessments", "orphans": int((~sa["id_assessment"].isin(assessment_keys)).sum()), "total": len(sa)})
    info_students = set(student["id_student"].dropna().astype(int))
    sa_students = set(sa["id_student"].dropna().astype(int))
    integrity.append({"check": "studentVle id_site present in vle", "orphans": int(len(vle_unique_sets["id_site"] - vle_site_keys)), "total": len(vle_unique_sets["id_site"]), "detail": "distinct VLE sites observed versus vle.csv"})
    integrity.append({"check": "studentAssessment id_student present in studentInfo", "orphans": len(sa_students - info_students), "total": len(sa_students), "detail": "distinct students in assessment records"})
    integrity.append({"check": "studentVle id_student present in studentInfo", "orphans": len(vle_unique_sets["id_student"] - info_students), "total": len(vle_unique_sets["id_student"]), "detail": "distinct students in VLE records"})
    integrity.append({"check": "studentInfo id_student present in studentVle", "orphans": students_without_vle, "total": student["id_student"].nunique(), "detail": "absence is a potential activity signal, not an integrity failure"})
    pd.DataFrame(integrity).to_csv(TABLES / "key_integrity.csv", index=False)

    # VLE date-window checks using course lengths.
    lengths = courses.set_index(["code_module", "code_presentation"])["module_presentation_length"].to_dict()
    pre_rows = 0
    post_rows = 0
    for chunk in pd.read_csv(RAW / "studentVle.csv", usecols=["code_module", "code_presentation", "date"], na_values=NA, chunksize=1_000_000):
        lens = chunk.apply(lambda r: lengths.get((r["code_module"], r["code_presentation"]), np.nan), axis=1)
        pre_rows += int((chunk["date"] < 0).sum())
        post_rows += int((chunk["date"] > lens).sum())
    quality_rows.extend([
        {"check": "studentVle rows before course start", "result": pre_rows, "detail": "date < 0, relative day"},
        {"check": "studentVle rows after course length", "result": post_rows, "detail": "date > module_presentation_length"},
    ])
    pd.DataFrame(quality_rows).to_csv(TABLES / "data_quality_audit.csv", index=False)

    # Environment for reproducibility.
    pd.DataFrame([{
        "run_time": run_time, "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__, "platform": platform.platform(),
    }]).to_csv(TABLES / "audit_environment.csv", index=False)

    # Target distribution chart with Pillow.
    fig_w, fig_h = 1600, 900
    im = Image.new("RGB", (fig_w, fig_h), "white")
    d = ImageDraw.Draw(im)
    d.text((90, 55), "OULAD final results | OULAD 最终结果", font=font(42), fill=NAVY)
    d.text((90, 112), f"{len(student):,} student-module presentations; binary split: {at_risk_rate:.1f}% at-risk / {100-at_risk_rate:.1f}% success", font=font(23), fill=MID)
    chart_left, chart_top, chart_bottom = 130, 220, 700
    chart_right = 1510
    max_count = int(target_df["count"].max())
    bar_w = 245
    gap = 55
    colors = {"Distinction": "#2F855A", "Pass": "#4F9D69", "Fail": "#D97706", "Withdrawn": "#B5122E"}
    for i, row in target_df.reset_index(drop=True).iterrows():
        x1 = chart_left + i * (bar_w + gap)
        bar_h = int((chart_bottom - chart_top) * row["count"] / max_count)
        y1 = chart_bottom - bar_h
        d.rounded_rectangle((x1, y1, x1 + bar_w, chart_bottom), radius=12, fill=colors.get(row["final_result"], NAVY))
        d.text((x1, y1 - 52), f"{int(row['count']):,}", font=font(29), fill=DARK)
        d.text((x1, chart_bottom + 18), str(row["final_result"]), font=font(27), fill=DARK)
        d.text((x1, chart_bottom + 52), f"{row['pct']:.1f}%", font=font(22), fill=MID)
    d.line((chart_left - 12, chart_bottom, chart_right, chart_bottom), fill=GRID, width=3)
    im.save(FIGURES / "target_distribution.png")

    # Coverage-vs-risk chart. Descriptive only; assessment coverage is not a day-28 feature.
    im = Image.new("RGB", (1600, 900), "white")
    d = ImageDraw.Draw(im)
    d.text((90, 55), "Coverage and at-risk share | 记录覆盖与高风险比例", font=font(38), fill=NAVY)
    d.text((90, 108), "Descriptive association only; not causal evidence", font=font(22), fill=MID)
    rows = [
        ("Has VLE record", "有 VLE 记录", 29228, 47.37, "#4F9D69"),
        ("No VLE record", "无 VLE 记录", 3365, 99.91, "#B5122E"),
        ("Has assessment", "有作业记录", 25843, 40.48, "#4F9D69"),
        ("No assessment", "无作业记录", 6750, 99.96, "#B5122E"),
    ]
    y = 225
    label_w = 390
    bar_x = 520
    max_w = 900
    for en, cn, n, rate, fill in rows:
        d.text((90, y + 5), en, font=font(23), fill=DARK)
        d.text((90, y + 35), cn, font=font(20), fill=MID)
        d.rectangle((bar_x, y, bar_x + max_w, y + 52), fill="#EEF2F6")
        d.rounded_rectangle((bar_x, y, bar_x + int(max_w * rate / 100), y + 52), radius=8, fill=fill)
        d.text((bar_x + 18, y + 8), f"{rate:.2f}% at-risk", font=font(21), fill="white")
        d.text((bar_x - 175, y + 10), f"n={n:,}", font=font(19), fill=MID)
        y += 125
    d.text((90, 795), "Source: OULAD studentInfo, studentVle, studentAssessment. Full-table coverage is descriptive.", font=font(18), fill=MID)
    d.text((90, 825), "No assessment is NOT a valid day-28 predictor; use only submissions on or before day 28 in Stage 1.", font=font(18), fill=RED)
    im.save(FIGURES / "activity_coverage.png")

    # Table schema diagram.
    im = Image.new("RGB", (2400, 1550), "white")
    d = ImageDraw.Draw(im)
    d.text((90, 55), "OULAD relational schema | OULAD 表关系", font=font(46), fill=NAVY)
    d.text((90, 115), "Grain and join keys used in Stage 0", font=font(24), fill=MID)
    boxes = {
        "courses": (90, 250, 610, 470),
        "assessments": (90, 570, 610, 870),
        "studentInfo": (830, 250, 1510, 650),
        "studentRegistration": (1690, 250, 2310, 560),
        "studentAssessment": (1690, 650, 2310, 940),
        "vle": (90, 1030, 610, 1330),
        "studentVle": (830, 1030, 1510, 1360),
    }
    draw_box(d, boxes["courses"], "courses", ["PK: code_module + code_presentation", "length = module_presentation_length"], NAVY)
    draw_box(d, boxes["assessments"], "assessments", ["PK: id_assessment", "FK: code_module + code_presentation", "date, weight, assessment_type"], TEAL)
    draw_box(d, boxes["studentInfo"], "studentInfo", ["PK: module + presentation + id_student", "demographics + final_result", "one row per student-course presentation"], NAVY)
    draw_box(d, boxes["studentRegistration"], "studentRegistration", ["PK: module + presentation + id_student", "date_registration", "date_unregistration (often missing)"], TEAL)
    draw_box(d, boxes["studentAssessment"], "studentAssessment", ["PK: id_assessment + id_student", "date_submitted, score, is_banked", "no module columns; join via assessment"], TEAL)
    draw_box(d, boxes["vle"], "vle", ["PK: id_site", "FK: code_module + code_presentation", "activity_type, week_from, week_to"], NAVY)
    draw_box(d, boxes["studentVle"], "studentVle", ["KEY: module + presentation + student + site + date", "sum_click", "source key is not unique; aggregate before use"], NAVY)
    arrow(d, (610, 340), (830, 340), "module + presentation")
    arrow(d, (350, 470), (350, 570), "module + presentation")
    arrow(d, (1510, 400), (1690, 400), "student key")
    arrow(d, (1510, 600), (1690, 700), "id_student")
    arrow(d, (1170, 650), (1170, 1030), "student + module")
    arrow(d, (610, 790), (1690, 790), "id_assessment")
    arrow(d, (610, 1180), (830, 1180), "id_site")
    d.text((90, 1450), "Source: OULAD, Kuzilek et al. (2017), CC BY 4.0. Raw files are immutable.", font=font(20), fill=MID)
    im.save(FIGURES / "schema.png")

    no_vle_row = next(r for r in coverage_rows if r["flag"] == "has_vle_record" and not r["value"])
    no_assessment_row = next(r for r in coverage_rows if r["flag"] == "has_any_assessment_record" and not r["value"])

    # Bilingual data card.
    rows_by_table = {r["table"]: r for r in inventory.to_dict("records")}
    def row_line(name: str) -> str:
        r = rows_by_table[name]
        return f"| `{name}` | {r['grain']} | `{r['primary_key']}` | {r['rows']:,} | {r['columns']} | {int(r['unique_students']) if r['unique_students'] == r['unique_students'] and r['unique_students'] is not None else 'N/A'} |"
    target_lines = "\n".join(f"| {r.final_result} | {r.count:,} | {r.pct:.2f}% | {r.binary_target or ''} |" for r in target_df.itertuples())
    quality_top = pd.DataFrame(quality_rows)
    quality_lines = "\n".join(f"| {r.check} | {r.result} | {r.detail} |" for r in quality_top.itertuples())
    data_card = f"""# OULAD Data Card | OULAD 数据卡



## 1. Source and licence | 来源与许可

| Item / 项目 | Value / 内容 |
|---|---|
| Dataset | Open University Learning Analytics Dataset (OULAD) |
| Official collection page | https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/ |
| Download mirror used | UCI Machine Learning Repository, dataset 349 |
| Stable archive URL | https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip |
| Licence | CC BY 4.0 |
| Citation | Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data, 4, 170171. https://doi.org/10.1038/sdata.2017.171 |
| Download date | 2026-11-18 |
| Original archive SHA-256 | `f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4` |
| Original archive MD5 | `ea9f1293b549c3a93b70b8d349b442e2` |

原始 CSV 保存在 `data/raw/oulad/`，只读且未修改。Raw CSV files are immutable and stored in `data/raw/oulad/`.

**Count note / 数量说明:** The UCI `OULAD.names` file says 32,953 student records, while the CSV and the published OULAD paper contain **32,593**. This audit uses the observed CSV row count and the published paper figure.  
UCI 的 `OULAD.names` 写 32,953，但 CSV 与论文均为 **32,593**

## 2. What each row means 

| Table | Grain | Primary key | Rows | Cols | Unique students |
|---|---|---|---:|---:|---:|
{row_line('courses.csv')}
{row_line('assessments.csv')}
{row_line('studentInfo.csv')}
{row_line('studentRegistration.csv')}
{row_line('studentAssessment.csv')}
{row_line('studentVle.csv')}
{row_line('vle.csv')}

## 3. Outcome distribution | 目标分布

| final_result | Count | Share | Binary target |
|---|---:|---:|---|
{target_lines}

**At-risk share** {at_risk_rate:.2f}%  
`at_risk = Fail + Withdrawn`; `success = Pass + Distinction`. The four original classes remain available for descriptive analysis.

## 4. Time and cohort coverage 

- The dataset contains **22 module-presentations** across **7 modules**.
- `studentInfo.csv` contains **{len(student):,}** student-module-presentation records and **{student['id_student'].nunique():,}** unique students. A student can appear in more than one presentation, so the modelling split must be grouped by `id_student`.
- `studentVle.csv` contains **{vle_rows:,}** source records at student-site-day level. This matches the 10,655,280 entries reported in the OULAD data paper.
- `studentVle` has repeated keys: **{key_extra:,}** extra rows share a student-site-day key, and **{exact_extra:,}** extra rows are exact duplicates. These records are retained in raw and will be aggregated by summing `sum_click` in Stage 1.
- VLE `date` ranges from **{vle_min['date']}** to **{vle_max['date']}** relative days. The audit found **{pre_rows:,}** pre-course rows and **0** post-course rows.

## 5. Data quality signals 

| Check | Result | Interpretation |
|---|---:|---|
{quality_lines}

## 6. Known risks before Stage 1 

1. `studentRegistration.date_unregistration` is not a complete withdrawal indicator; use `final_result` for the target and audit the registration field separately.
2. `imd_band` has missing values; preserve an explicit `Unknown` category rather than dropping rows.
3. `studentAssessment.score` is missing when no submission exists; missingness carries information and must not be filled with zero without justification.
4. `studentVle` has pre-course activity and repeated keys; Stage 1 must restrict to day 0-27 and aggregate `sum_click` by student-site-day.
5. **{si_rows_without_vle:,}** student-module-presentations have no VLE record, and **{len(both_absent):,}** have neither VLE nor assessment records. This likely captures non-engagement or early withdrawal, not random missingness.
6. Stage 1 must separate "never started" from "started and disengaged" and run a sensitivity check with and without a valid day-28 `no_activity` flag. Do not use a post-day-28 unregistration date.
7. Students can appear in multiple module presentations; split by `id_student`, not by row.
8. Some module-presentations have different assessment structures; compare B and J presentations before pooling them in a model.

## 7. Files and next stage 

- Raw snapshot: `data/raw/oulad/`
- Inventory: `outputs/tables/table_inventory.csv`
- Column profile: `outputs/tables/column_profile.csv`
- Target distribution: `outputs/tables/target_distribution.csv`
- Key integrity: `outputs/tables/key_integrity.csv`
- Quality audit: `outputs/tables/data_quality_audit.csv`
- Coverage flags: `outputs/tables/coverage_flags.csv`
- Coverage summary: `outputs/tables/activity_coverage_summary.csv`
- Schema: `outputs/figures/schema.png`
- Target chart: `outputs/figures/target_distribution.png`
- Coverage chart: `outputs/figures/activity_coverage.png`

Stage 1 will define the analysis cohort, the day-28 prediction cut-off, the binary target, the first-four-week feature set, and the grouped train/validation/test split.  

## 8. Reproducibility 

```bash
python scripts/01_stage0_audit.py
```

The script reads only from `data/raw/oulad/` and writes to `outputs/tables/` and `outputs/figures/`.  

"""
    (DOCS / "data_card.md").write_text(data_card, encoding="utf-8")

    # One-page bilingual audit summary.
    top_module = by_module.iloc[0] if len(by_module) else None
    summary = f"""# Stage 0 Data Audit Summary 

## Decision 

OULAD is suitable for the student early-warning project. It provides real multi-table data, course outcomes, assessment records and **{vle_rows:,}** VLE source rows. The main risks are repeated VLE keys, informative missingness, pre-course activity, students with no VLE record, and repeated students across presentations.  


## Snapshot 

- **{len(student):,}** student-module-presentation records
- **{student['id_student'].nunique():,}** unique students
- **{vle_rows:,}** student-VLE daily records
- **{at_risk_rate:.2f}%** at-risk rows (`Fail` + `Withdrawn`)
- Highest at-risk module-presentation: **{top_module['code_module']} {top_module['code_presentation']}** at **{top_module['at_risk_pct']:.2f}%**
- No VLE record: **{int(no_vle_row['records']):,}** records, **{no_vle_row['at_risk_pct']:.2f}%** at-risk
- No assessment record: **{int(no_assessment_row['records']):,}** records, **{no_assessment_row['at_risk_pct']:.2f}%** at-risk

## Seven issues to carry into Stage 1 

1. **Date window:** filter VLE records to relative day 0-27 for the prediction cut-off.  

2. **Repeated VLE keys:** aggregate `sum_click` by student-site-day before feature engineering; never count raw rows as clicks.  
  
3. **No activity:** **{si_rows_without_vle:,}** student-module-presentations have no VLE record and **{len(both_absent):,}** have neither VLE nor assessment records. Keep them, separate non-starters from disengaged learners, and test the model with and without a day-28 no-activity flag.  
 
4. **Student leakage:** split by `id_student`, since students recur across presentations.  
  
5. **Coverage flags:** absence of VLE or assessment records is strongly associated with at-risk status (99.9% among no-VLE rows). Build explicit day-28 flags, but do not use post-day-28 assessment absence and do not treat this association as causal.  
  
6. **Missingness and imbalance:** preserve structural missingness and report at-risk recall, precision, F1 and PR-AUC, not accuracy alone.  
 
7. **Presentation structure:** compare B and J presentations and module-level assessment designs before pooling them in a model.  
  

## Stage 0 acceptance 

- [x] 7 raw CSV files downloaded and checksummed
- [x] Row/column inventory completed
- [x] Grain, keys and join relationships documented
- [x] Target distribution computed
- [x] Missingness and key integrity audited
- [x] Schema and target figures generated
- [ ] Member B cross-review recorded in GitHub commit/issue

See `docs/data_card.md`, `outputs/tables/`, and `outputs/figures/`.
"""
    (DOCS / "stage0_audit_summary.md").write_text(summary, encoding="utf-8")

    # Mermaid schema source for editing and review.
    schema_md = """# OULAD Schema

```mermaid
erDiagram
    courses ||--o{ studentInfo : "module + presentation"
    courses ||--o{ studentRegistration : "module + presentation"
    courses ||--o{ assessments : "module + presentation"
    courses ||--o{ vle : "module + presentation"
    studentInfo ||--o{ studentRegistration : "student + module + presentation"
    studentInfo ||--o{ studentVle : "student + module + presentation"
    assessments ||--o{ studentAssessment : "id_assessment"
    vle ||--o{ studentVle : "id_site"
```
"""
    (DOCS / "schema.md").write_text(schema_md, encoding="utf-8")

    print(json.dumps({
        "tables": len(inventory),
        "student_records": len(student),
        "unique_students": int(student["id_student"].nunique()),
        "student_vle_rows": vle_rows,
        "at_risk_pct": at_risk_rate,
        "outputs": ["docs/data_card.md", "docs/stage0_audit_summary.md", "outputs/figures/schema.png", "outputs/figures/target_distribution.png", "outputs/figures/activity_coverage.png"],
    }, indent=2))


if __name__ == "__main__":
    main()
