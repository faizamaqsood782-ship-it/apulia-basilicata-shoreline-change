"""Compare two sets of downloaded composites within a coastal buffer.

Usage:
    python scripts/compare_cloud_masks.py --config config/bari.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import yaml

ROOT = Path(__file__).resolve().parents[1]
COAST_BUFFER_M = 1000
LOW_VIEWS = 3
LARGE_NIR_CHANGE = 200  # 0.02 reflectance


def summarize(data: np.ndarray, zone: np.ndarray, nodata: int) -> dict[str, float]:
    missing = np.any(data[:6] == nodata, axis=0)
    views = data[6][zone]
    return {"lt3_views_pct": 100 * (views < LOW_VIEWS).mean(),
            "missing_pct": 100 * missing[zone].mean(), "median_views": float(np.median(views))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--baseline-dir", type=Path,
                        default=ROOT / "data" / "processed" / "composites_standard_mask")
    parser.add_argument("--candidate-dir", type=Path, default=ROOT / "data" / "processed" / "composites")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem = args.config.stem
    coast = gpd.read_file(ROOT / "data/processed/study_area" / f"{stem}_study_area.gpkg",
                          layer="reference_coastline")

    rows, zone = [], None
    for item in config["shorelines"]:
        year = item["year"]
        with rasterio.open(args.baseline_dir / f"{stem}_landsat_{year}.tif") as src:
            base = src.read()
            nodata = src.nodata
            if zone is None:
                zone = rasterize([(coast.buffer(COAST_BUFFER_M).union_all(), 1)],
                                 out_shape=(src.height, src.width), transform=src.transform,
                                 dtype="uint8").astype(bool)
        with rasterio.open(args.candidate_dir / f"{stem}_landsat_{year}.tif") as src:
            candidate = src.read()
        before, after = summarize(base, zone, nodata), summarize(candidate, zone, nodata)
        both = zone & (base[3] != nodata) & (candidate[3] != nodata)
        change = np.abs(candidate[3].astype(np.int32) - base[3].astype(np.int32))[both]
        rows.append({
            "year": year, "sensor": item["sensor"],
            "lt3_before_pct": before["lt3_views_pct"], "lt3_after_pct": after["lt3_views_pct"],
            "missing_before_pct": before["missing_pct"], "missing_after_pct": after["missing_pct"],
            "median_views_before": before["median_views"], "median_views_after": after["median_views"],
            "nir_change_mean": change.mean() / 10000,
            "nir_change_p95": np.percentile(change, 95) / 10000,
            "nir_change_gt_0_02_pct": 100 * (change > LARGE_NIR_CHANGE).mean(),
        })
    table = pd.DataFrame(rows)
    out = ROOT / "data" / "processed" / "imagery" / f"{stem}_cloud_mask_comparison.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
