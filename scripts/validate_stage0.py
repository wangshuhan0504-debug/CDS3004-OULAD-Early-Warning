#!/usr/bin/env python3
"""Validate Stage 0 outputs against the raw snapshot."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oulad"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
FILES = ["assessments.csv", "courses.csv", "studentAssessment.csv",
         "studentInfo.csv", "studentRegistration.csv", "studentVle.csv", "vle.csv"]
checks: list[dict] = []


def add(name, passed, detail):
    checks.append({"check": name, "passed": bool(passed), "detail": detail})


for name in FILES:
    add(f"raw exists: {name}", (RAW / name).is_file(), str(RAW / name))

if all((RAW / f).is_file() for f in FILES):
    inv = pd.read_csv(TABLES / "table_inventory.csv").set_index("table")
    for name in FILES:
        rows = int(inv.loc[name, "rows"])
        with (RAW / name).open("rb") as fh:
            line_count = sum(1 for _ in fh) - 1
        add(f"row count: {name}", rows == line_count, f"inventory={rows:,}; csv={line_count:,}")

    manifest = pd.read_csv(TABLES / "file_manifest.csv").set_index("file")
    for name in FILES:
        h = hashlib.sha256((RAW / name).read_bytes()).hexdigest()
        add(f"sha256: {name}", h == manifest.loc[name, "sha256"], h)

    info = pd.read_csv(RAW / "studentInfo.csv")
    target = pd.read_csv(TABLES / "target_distribution.csv")
    add("target classes", set(target["final_result"]) == {"Pass", "Fail", "Withdrawn", "Distinction"}, ",".join(sorted(target["final_result"])))
    add("target rows sum", int(target["count"].sum()) == len(info), f"{target['count'].sum():,} vs {len(info):,}")
    add("target has no missing", info["final_result"].notna().all(), f"missing={info['final_result'].isna().sum()}")

    integrity = pd.read_csv(TABLES / "key_integrity.csv")
    structural = integrity[~integrity["check"].str.contains("studentInfo id_student present", na=False)]
    orphan_sum = pd.to_numeric(structural["orphans"], errors="coerce").fillna(0).sum()
    add("structural join orphans", orphan_sum == 0, f"sum={int(orphan_sum)}")

    vle_sum = 0
    min_click = None
    for chunk in pd.read_csv(RAW / "studentVle.csv", usecols=["sum_click"], chunksize=2_000_000):
        vle_sum += int(chunk["sum_click"].sum())
        mn = int(chunk["sum_click"].min())
        min_click = mn if min_click is None else min(min_click, mn)
    add("non-negative sum_click", min_click >= 0, f"min={min_click}")
    add("at least one VLE click", vle_sum > 0, f"sum_click={vle_sum:,}")

for path in ["schema.png", "target_distribution.png", "activity_coverage.png"]:
    p = FIGURES / path
    if p.exists():
        with Image.open(p) as im:
            add(f"figure readable: {path}", im.width > 1000 and im.height > 700, f"{im.width}x{im.height}")
    else:
        add(f"figure exists: {path}", False, str(p))

# data card must contain the source checksum and data caveats
card = (ROOT / "docs" / "data_card.md").read_text(encoding="utf-8")
add("data card archive hash", "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4" in card, "SHA-256 present")
add("data card VLE uniqueness warning", "key is not unique" in card, "warning present")
add("data card pre-course warning", "688,988" in card, "pre-course activity documented")
add("data card no-VLE warning", "3,365" in card, "no-activity signal documented")

out = pd.DataFrame(checks)
out.to_csv(TABLES / "stage0_validation.csv", index=False)
failed = out[~out["passed"]]
print(out.to_string(index=False))
print(f"\n{len(out) - len(failed)}/{len(out)} checks passed")
if len(failed):
    raise SystemExit(1)
