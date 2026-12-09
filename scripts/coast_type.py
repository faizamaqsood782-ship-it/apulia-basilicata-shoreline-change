"""Class every transect as sandy, rocky or artificial, from ISPRA and checked against the imagery.

ISPRA 'Assetto costiero 2006' lithology (data/raw/ispra_coast): the segment nearest to where the
transect meets the latest Landsat shoreline (within `max_distance_m`) gives the class:
    Sabbiosa, Ciottolosa -> sandy;  Rocciosa -> rocky;  ports, defence works, fills -> artificial;
    river banks and links -> river.
Imagery rule (independent check), on the Sentinel-2 composite of the latest year: along the transect
from `band_m[0]` to `band_m[1]` metres landward of the shoreline, a sample is sand when it is bright
(mean of blue, green, red above `sand_brightness`), unvegetated (NDVI below `sand_ndvi`) and dry
(MNDWI below 0); the transect is sandy when at least half its samples are sand.
Final class: ISPRA where available, otherwise the imagery rule. The hybrid uses U-Net on sandy
transects and Canny-Otsu on the others.

Usage:
    python scripts/coast_type.py --config config/bari.yaml
Output:
    outputs/coast_type/{stem}_coast_type.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from shapely.geometry import Point

from transect_analysis import intersections

ROOT = Path(__file__).resolve().parents[1]
ISPRA = ROOT / "data" / "raw" / "ispra_coast" / "ispra_assetto_costiero_2006.gpkg"
# Band and brightness chosen on Bari and Metaponto (2026-11-30): 0-30 m and 0.10 gave the best
# agreement with ISPRA (83% and 73%); 20-80 m reached the pinewood behind narrow eroding beaches.
SETTINGS = {"max_distance_m": 150.0, "band_m": (0.0, 30.0), "step_m": 5.0,
            "sand_brightness": 0.10, "sand_ndvi": 0.15}


def ispra_class(litologia: str | None, descrizione: str | None) -> str:
    lit = (litologia or "").strip()
    desc = (descrizione or "").strip()
    if lit in ("Sabbiosa", "Ciottolosa"):
        return "sandy"
    if lit == "Rocciosa":
        return "rocky"
    if "fiume" in desc.lower():
        return "river"
    return "artificial" if desc else "unknown"


def sand_fraction(samples: np.ndarray, brightness: float, ndvi_max: float) -> float:
    """samples: (n, 5) reflectances blue, green, red, nir, swir1. Fraction of sand-like samples."""
    if len(samples) == 0:
        return np.nan
    b, g, r, n, s = samples.T
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (n - r) / (n + r)
        mndwi = (g - s) / (g + s)
    sand = ((b + g + r) / 3 > brightness) & (ndvi < ndvi_max) & (mndwi < 0)
    return float(sand.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    parser.add_argument("--band", type=float, nargs=2, help="landward sampling band in metres, e.g. 5 40")
    parser.add_argument("--brightness", type=float, help="sand brightness threshold (reflectance)")
    args = parser.parse_args()
    if args.band:
        SETTINGS["band_m"] = tuple(args.band)
    if args.brightness:
        SETTINGS["sand_brightness"] = args.brightness
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, crs = args.config.stem, config["study"]["crs"]
    transects = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_transects_python.gpkg", layer="transects")
    shorelines = gpd.read_file(ROOT / "outputs" / "shorelines" / f"{stem}_shorelines.gpkg", layer="shorelines")
    latest = shorelines.sort_values("year").iloc[-1]
    s2_year = max(config["sentinel2"]["years"])
    lith = gpd.read_file(ISPRA, layer="litologia_2006", bbox=tuple(transects.total_bounds)).to_crs(crs)
    sindex = lith.sindex

    rows = []
    with rasterio.open(ROOT / "data" / "processed" / "composites_sentinel2" / f"{stem}_sentinel2_{s2_year}.tif") as src:
        names = list(src.descriptions)
        bands = [names.index(b) + 1 for b in ("blue", "green", "red", "nir", "swir1")]
        for _, t in transects.iterrows():
            hits = intersections(t.geometry, latest.geometry)
            row = {"TransectID": int(t["TransectID"]), "ispra": "no shoreline", "ispra_detail": None,
                   "sand_fraction": np.nan}
            if hits:
                d0 = hits[0]
                crossing = t.geometry.interpolate(d0)
                near = list(sindex.query(crossing.buffer(SETTINGS["max_distance_m"])))
                if near:
                    dist = lith.geometry.iloc[near].distance(crossing)
                    k = near[int(np.argmin(dist.to_numpy()))]
                    row["ispra"] = ispra_class(lith["litologia"].iloc[k], lith["descrizion"].iloc[k])
                    row["ispra_detail"] = f"{lith['litologia'].iloc[k] or ''} {lith['descrizion'].iloc[k] or ''}".strip()
                else:
                    row["ispra"] = "unknown"
                offsets = np.arange(SETTINGS["band_m"][0], SETTINGS["band_m"][1] + 0.1, SETTINGS["step_m"])
                pts = [t.geometry.interpolate(d0 + o) for o in offsets if d0 + o <= t.geometry.length]
                vals = np.array([v for v in src.sample([(p.x, p.y) for p in pts], indexes=bands)], dtype=float)
                vals = vals[(vals != -32768).all(axis=1)] / 10000.0 if len(vals) else vals
                row["sand_fraction"] = sand_fraction(vals, SETTINGS["sand_brightness"], SETTINGS["sand_ndvi"])
            rows.append(row)
    table = pd.DataFrame(rows)
    table["imagery"] = np.where(table["sand_fraction"].isna(), "unknown",
                                np.where(table["sand_fraction"] >= 0.5, "sandy", "not sandy"))
    known = table["ispra"].isin(["sandy", "rocky", "artificial", "river"])
    table["coast_type"] = np.where(known, table["ispra"],
                                   np.where(table["imagery"] == "sandy", "sandy", "rocky"))
    table["source"] = np.where(known, "ISPRA 2006", "imagery rule")
    table["method"] = np.where(table["coast_type"] == "sandy", "unet", "canny_otsu")

    out_dir = ROOT / "outputs" / "coast_type"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{stem}_coast_type.csv", index=False)
    both = table[known & (table["imagery"] != "unknown")]
    agree = ((both["ispra"] == "sandy") == (both["imagery"] == "sandy")).mean() if len(both) else np.nan
    print(f"{stem}: {len(table)} transects; coast type {table['coast_type'].value_counts().to_dict()}; "
          f"from ISPRA {int(known.sum())}; ISPRA vs imagery agreement on sandy/not sandy {agree:.0%}")
    print(pd.crosstab(table["ispra"], table["imagery"]).to_string())


if __name__ == "__main__":
    main()
