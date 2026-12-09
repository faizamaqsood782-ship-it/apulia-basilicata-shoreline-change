"""Apply manual review decisions to the draft labels.

Keep and unsure leave the draft unchanged; water and land overwrite the whole flagged area.
Unsure areas are also written to a separate mask so they can be handled later.

Usage:
    python scripts/apply_label_decisions.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import yaml

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data" / "processed" / "labels"
OVERRIDE = {"water": 1, "land": 0}


def apply_decisions(draft: np.ndarray, region_ids: np.ndarray,
                    decisions: dict[int, str]) -> tuple[np.ndarray, np.ndarray]:
    final = draft.copy()
    unsure = np.zeros(draft.shape, dtype=np.uint8)
    for region_id, decision in decisions.items():
        member = (region_ids == region_id) & (draft != 255)
        if decision in OVERRIDE:
            final[member] = OVERRIDE[decision]
        elif decision == "unsure":
            unsure[member] = 1
        elif decision != "keep":
            raise ValueError(f"Unknown decision: {decision}")
    return final, unsure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--decisions", type=Path, help="combined decisions file with '<area>/<id>' keys")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem = args.config.stem
    items = json.loads((LABEL_DIR / f"{stem}_review_items.json").read_text(encoding="utf-8"))["items"]
    if args.decisions:
        combined = json.loads(args.decisions.read_text(encoding="utf-8"))["decisions"]
        saved = {k.split("/", 1)[1]: v for k, v in combined.items() if k.startswith(f"{stem}/")}
    else:
        saved = json.loads((LABEL_DIR / f"{stem}_label_decisions.json").read_text(encoding="utf-8"))["decisions"]
    missing = [item["id"] for item in items if item["id"] not in saved]
    if missing:
        raise RuntimeError(f"Missing decisions: {missing}")

    rows = []
    for year in (config["labels"]["train_year"], config["labels"]["test_year"]):
        with rasterio.open(LABEL_DIR / f"{stem}_label_draft_{year}.tif") as src:
            draft, profile, transform = src.read(1), src.profile.copy(), src.transform
        regions = gpd.read_file(LABEL_DIR / f"{stem}_label_review_{year}.gpkg", layer="flagged_regions")
        year_items = [item for item in items if item["year"] == year]
        reviewed = regions[regions["region_id"].isin([item["region_id"] for item in year_items])]
        region_ids = rasterize(((g, int(i)) for g, i in zip(reviewed.geometry, reviewed["region_id"])),
                               out_shape=draft.shape, transform=transform, fill=0, dtype="int32")
        decisions = {item["region_id"]: saved[item["id"]]["decision"] for item in year_items}
        final, unsure = apply_decisions(draft, region_ids, decisions)

        with rasterio.open(LABEL_DIR / f"{stem}_label_final_{year}.tif", "w", **profile) as dst:
            dst.write(final, 1)
            dst.update_tags(values="0=land,1=water,255=nodata", source="NDWI draft + manual review")
        unsure_profile = {**profile, "nodata": None}
        with rasterio.open(LABEL_DIR / f"{stem}_label_unsure_{year}.tif", "w", **unsure_profile) as dst:
            dst.write(unsure, 1)

        counts = pd.Series(decisions.values()).value_counts()
        rows.append({
            "year": year, "reviewed_areas": len(decisions),
            **{f"decision_{name}": int(counts.get(name, 0)) for name in ("keep", "water", "land", "unsure")},
            "pixels_changed": int((final != draft).sum()), "unsure_pixels": int(unsure.sum()),
            "water_pct": round(100 * float((final == 1).mean()), 3),
        })
    report = pd.DataFrame(rows)
    report.to_csv(LABEL_DIR / f"{stem}_label_final_summary.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
