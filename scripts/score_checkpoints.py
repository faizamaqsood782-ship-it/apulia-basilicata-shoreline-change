"""Score each water/land map against the waterline clicked on high-resolution photos.

Along every checkpoint transect the map is sampled every metre; each land/water change is a
shoreline crossing. The crossing nearest the clicked waterline is compared with it, as DSAS
would measure along a transect. Positive error = the map's shoreline lies seaward of the photo's.

Usage:
    python scripts/score_checkpoints.py --config config/bari.yaml

Outputs:
    outputs/evaluation/{stem}_checkpoints_{year}_errors.csv    one row per checkpoint and method
    outputs/evaluation/{stem}_checkpoints_{year}_summary.csv   one row per method
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[1]
NODATA = 255
METHODS = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "ndwi_otsu": "NDWI-Otsu",
           "canny_otsu": "Canny-Otsu", "reference_label": "Reference label (NDWI + review)"}


def crossings(classes: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Positions where consecutive valid samples change between land (0) and water (1)."""
    valid = classes != NODATA
    cls, pos = classes[valid], positions[valid]
    change = np.flatnonzero(cls[1:] != cls[:-1])
    gap_free = (pos[change + 1] - pos[change]) <= 2 * np.median(np.diff(positions))
    change = change[gap_free]
    return (pos[change] + pos[change + 1]) / 2


def nearest_crossing(found: np.ndarray, target: float) -> float:
    return float(found[np.argmin(np.abs(found - target))]) if found.size else float("nan")


def sample_transect(raster: np.ndarray, transform, x0: float, y0: float, seaward: tuple[float, float],
                    half_m: float, step_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    positions = np.arange(-half_m, half_m + step_m / 2, step_m)
    xs, ys = x0 + positions * seaward[0], y0 + positions * seaward[1]
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = (rows >= 0) & (rows < raster.shape[0]) & (cols >= 0) & (cols < raster.shape[1])
    classes = np.full(positions.shape, NODATA, dtype=np.uint8)
    classes[inside] = raster[rows[inside], cols[inside]]
    return classes, positions


def summarise(errors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in errors.groupby("method", sort=False):
        e = group["error_m"].dropna()
        a = e.abs()
        rows.append({"method": METHODS.get(method, method), "checkpoints": len(group),
                     "no_crossing": int(group["error_m"].isna().sum()),
                     "bias_m": e.mean(), "median_error_m": e.median(), "std_m": e.std(),
                     "mae_m": a.mean(), "rmse_m": float(np.sqrt((e ** 2).mean())),
                     "median_abs_m": a.median(), "p90_abs_m": a.quantile(0.9),
                     "within_15m_pct": 100 * (a <= 15).mean(), "within_30m_pct": 100 * (a <= 30).mean(),
                     "within_60m_pct": 100 * (a <= 60).mean()})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--extra", nargs=2, action="append", metavar=("NAME", "RASTER"), default=[],
                        help="score another water map (0 land, 1 water, 255 nodata), path relative to the project")
    parser.add_argument("--tag", default="", help="suffix for the output file names")
    parser.add_argument("--answers", type=Path, help="combined answers file with '<area>/cp_nnn' keys")
    parser.add_argument("--by-coast-type", action="store_true", help="add the ISPRA coast type of each checkpoint")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, year = args.config.stem, config["labels"]["test_year"]
    cp_dir = ROOT / "data" / "processed" / "checkpoints"
    meta = json.loads((cp_dir / f"{stem}_checkpoints.json").read_text(encoding="utf-8"))
    if args.answers:
        combined = json.loads((ROOT / args.answers).read_text(encoding="utf-8"))["answers"]
        answers = {k.split("/", 1)[1]: v for k, v in combined.items() if k.startswith(f"{stem}/")}
    else:
        answers = json.loads((cp_dir / f"{stem}_checkpoint_answers.json").read_text(encoding="utf-8"))["answers"]
    half_m = float(meta["transect_half_length_m"])

    rasters = {}
    for method in list(METHODS):
        path = (ROOT / "data" / "processed" / "labels" / f"{stem}_label_final_{year}.tif"
                if method == "reference_label" else ROOT / "outputs" / "predictions" / f"{stem}_{method}_{year}.tif")
        if not path.exists():  # e.g. no single-area model for this sector
            continue
        with rasterio.open(path) as src:
            rasters[method] = (src.read(1), src.transform)
    for name, path in args.extra:
        with rasterio.open(ROOT / path) as src:
            rasters[name] = (src.read(1), src.transform)
        METHODS.setdefault(name, name)

    rows = []
    for item in meta["items"]:
        answer = answers.get(item["id"])
        if not answer or answer["status"] != "point":
            continue
        for method, (raster, transform) in rasters.items():
            classes, positions = sample_transect(raster, transform, item["x"], item["y"], item["seaward"], half_m)
            found = crossings(classes, positions)
            crossing = nearest_crossing(found, answer["along_m"])
            rows.append({"checkpoint": item["id"], "municipality": item["municipality"], "method": method,
                         "photo_along_m": answer["along_m"], "map_along_m": crossing,
                         "error_m": crossing - answer["along_m"], "crossings_on_transect": int(found.size)})
    errors = pd.DataFrame(rows)
    if args.by_coast_type:  # ISPRA 2006 class of the coast segment nearest each checkpoint (within 150 m)
        from coast_type import ISPRA, ispra_class
        import geopandas as gpd
        from shapely.geometry import Point
        lith = gpd.read_file(ISPRA, layer="litologia_2006").to_crs(config["study"]["crs"])
        ctype = {}
        for item in meta["items"]:
            p = Point(item["x"], item["y"])
            near = lith.iloc[list(lith.sindex.query(p.buffer(150)))]
            if len(near):
                k = near.distance(p).idxmin()
                ctype[item["id"]] = ispra_class(lith.at[k, "litologia"], lith.at[k, "descrizion"])
            else:
                ctype[item["id"]] = "unknown"
        errors["coast_type"] = errors["checkpoint"].map(ctype)
    out_dir = ROOT / "outputs" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out_dir / f"{stem}_checkpoints_{year}{args.tag}_errors.csv", index=False)
    summary = summarise(errors)
    summary.to_csv(out_dir / f"{stem}_checkpoints_{year}{args.tag}_summary.csv", index=False)
    skipped = len(meta["items"]) - errors["checkpoint"].nunique()
    print(f"{errors['checkpoint'].nunique()} checkpoints scored, {skipped} without a clicked waterline")
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
