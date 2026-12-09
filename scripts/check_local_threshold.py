"""Robustness check: does a stretch's trend depend on how the shoreline threshold is set?

For the given municipalities (e.g. the sandy western Taranto arc), the Sentinel-2 shorelines are
re-extracted every year in several ways and the change statistics recomputed on the same transects:
    sector        the method used for the results (Canny-Otsu on the sector's coastal zone; sea = largest
                  water body, mainland = largest land body)
    eng_sector    same yearly threshold, robust topology of the per-image engine (sea and land bodies
                  of 0.5 km2 or more reached from seeds 300 m offshore / inland)
    eng_local     robust topology, Canny-Otsu threshold from the stretch's own coastal zone
    fixed_<t>     robust topology, the same NDWI threshold t every year (no year-to-year change)
A trend that keeps its sign and size across variants is unlikely to be a threshold artefact.
The largest-body topology alone fails with low thresholds where wet inland areas split the land.

Usage:
    python scripts/check_local_threshold.py --config config/taranto.yaml \
        --municipalities Ginosa Castellaneta Palagiano Massafra --tag west_arc
Output:
    outputs/evaluation/{stem}_{tag}_threshold_check.csv   (per variant and year: threshold, median position)
    outputs/evaluation/{stem}_{tag}_threshold_rates.csv   (per variant and transect: LRR, LCI, class)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import yaml
from scipy import ndimage

from extract_shorelines import clip_lines, contour_lines, drop_far_pieces, mainland, read_composite, source_settings
from rates_on_dsas_transects import drop_position_outliers
from segmentation_eval import canny_otsu
from shoreline_engine import extract_shoreline
from transect_analysis import decimal_year, intersections, rates, trend_class

ROOT = Path(__file__).resolve().parents[1]
FIXED = [-0.10, -0.05, 0.0, 0.03]
SEED_M, MIN_BODY_M2 = 300.0, 500_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--municipalities", nargs="*", help="default: the whole sector")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--source", choices=["sentinel2", "landsat"], default="sentinel2")
    parser.add_argument("--series", help="rates tag whose usable transects are checked (default: sentinel2, "
                                         "or landsat_1990_2009 for --source landsat)")
    parser.add_argument("--years", type=int, nargs=2, metavar=("FROM", "TO"))
    args = parser.parse_args()
    series = args.series or ("sentinel2" if args.source == "sentinel2" else "landsat_1990_2009")
    if args.source == "landsat" and not args.years:
        args.years = [1990, 2009]
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, s_cfg, d_cfg, crs = args.config.stem, config["shoreline_extraction"], config["dsas"], config["study"]["crs"]
    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coast = gpd.read_file(study, layer="reference_coastline").geometry.union_all()
    sector_zone = coast.buffer(s_cfg["zone_buffer_m"])
    local_coast = coast
    if args.municipalities:
        munis = gpd.read_file(study, layer="municipalities")
        chosen = munis[munis["COMUNE"].isin(args.municipalities)].geometry.union_all()
        local_coast = coast.intersection(chosen.buffer(50))
    local_zone = local_coast.buffer(s_cfg["zone_buffer_m"])
    italy = gpd.read_file(next((ROOT / "data" / "raw" / "boundaries" / "istat_2026").rglob("Com*.shp"))).to_crs(crs)
    land = italy[italy.intersects(sector_zone)].geometry.union_all()
    sea_seed_geom = sector_zone.difference(land.buffer(SEED_M))
    land_seed_geom = sector_zone.intersection(land.buffer(-SEED_M))

    rates_gdf = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_{series}_rates.gpkg", layer="rates")
    use = rates_gdf[(rates_gdf["ShrCount"] >= 3) & ~rates_gdf["flag_structure"].astype(bool)]
    if args.municipalities:
        use = use[use["municipality"].isin(args.municipalities)]
    src = source_settings(config, stem, args.source)
    years = [y for y, _ in src["entries"] if not args.years or args.years[0] <= y <= args.years[1]]
    tag = f"{series}_{args.tag}"
    variants = ["sector", "eng_sector", "eng_local"] + [f"fixed_{t:+.2f}" for t in FIXED]

    lines = {v: {} for v in variants}
    thresholds = {v: {} for v in variants}
    for year in years:
        index, valid, clear, profile = read_composite(src["composite"](year))
        shape, tf = valid.shape, profile["transform"]
        if year in src["min_views"]:  # as extract_shorelines: no shoreline where clear views are too few
            valid = valid & ~ndimage.binary_dilation(clear < src["min_views"][year], iterations=1)
        mask = lambda g: rasterio.features.geometry_mask([g], shape, tf, invert=True)  # noqa: E731
        sector_px, local_px = mask(sector_zone), mask(local_zone)
        sea_seed, land_seed = mask(sea_seed_geom), mask(land_seed_geom)

        water, thr = canny_otsu(index, valid, region=sector_px)
        got = clip_lines(contour_lines(mainland(water), valid, tf), local_zone, s_cfg["min_piece_m"])
        lines["sector"][year], thresholds["sector"][year] = got, thr

        def engine(threshold, region_px):
            out, used, _ = extract_shoreline(index, valid, region_px, tf, local_zone, s_cfg["min_piece_m"],
                                             MIN_BODY_M2, sea_seed, land_seed, threshold=threshold)
            return out, used

        lines["eng_sector"][year], thresholds["eng_sector"][year] = engine(thr, sector_px)
        lines["eng_local"][year], thresholds["eng_local"][year] = engine(None, local_px)
        for t in FIXED:
            v = f"fixed_{t:+.2f}"
            lines[v][year], thresholds[v][year] = engine(t, local_px)
        for v in variants:
            lines[v][year] = drop_far_pieces(lines[v][year], coast, s_cfg.get("max_piece_offset_m", 450.0))
        print(f"{year}: sector threshold {thr:.3f}, local {thresholds['eng_local'][year]:.3f}; km "
              + ", ".join(f"{v} {lines[v][year].length / 1000:.1f}" for v in variants), flush=True)

    t_years = np.array([decimal_year(f"{s_cfg['date_month_day']}/{y}") for y in years])
    uncert = np.array([src["uncertainty"][y] for y in years])
    rate_rows, pos = [], {v: {} for v in variants}
    for _, t in use.iterrows():
        for v in variants:
            dist = {}
            for k, y in enumerate(years):
                hits = intersections(t.geometry, lines[v][y])
                if hits:
                    dist[k] = -hits[0]
            drop_position_outliers(dist, d_cfg.get("position_outlier_m", 300.0))
            if len(dist) < 3:
                continue
            ks = np.array(sorted(dist))
            r = rates(t_years[ks], np.array([dist[k] for k in ks]), uncert[ks], d_cfg["confidence"])
            rate_rows.append({"variant": v, "TransOrder": int(t["TransOrder"]), "municipality": t["municipality"],
                              "n": len(ks), "LRR": r["LRR"], "LCI": r["LCI"], "class": trend_class(r["LRR"], r["LCI"])})
            if len(ks) >= len(years) - 1 and 0 in dist:
                pos[v][int(t["TransOrder"])] = {years[k]: dist[k] - dist[0] for k in dist}

    table = pd.DataFrame(rate_rows)
    out = ROOT / "outputs" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{stem}_{tag}_threshold_rates.csv", index=False)
    rows = []
    for v in variants:
        rel = pd.DataFrame(pos[v]).T
        for y in years:
            med = float(rel[y].median()) if y in rel else np.nan
            rows.append({"variant": v, "year": y, "threshold": round(thresholds[v][y], 4),
                         "median_position_vs_first_m": round(med, 1), "transects": len(rel)})
    check = pd.DataFrame(rows)
    check.to_csv(out / f"{stem}_{tag}_threshold_check.csv", index=False)

    print(f"\n{stem} {tag}: {use.shape[0]} transects; median position vs {years[0]} (m, + seaward)")
    print(check.pivot(index="year", columns="variant", values="median_position_vs_first_m")[variants].to_string())
    summary = table.groupby("variant").agg(
        transects=("LRR", "size"), mean_LRR=("LRR", "mean"), median_LRR=("LRR", "median"),
        pct_erosion=("class", lambda c: 100 * (c == "erosion").mean()),
        pct_accretion=("class", lambda c: 100 * (c == "accretion").mean())).round(2).reindex(variants)
    print(summary.to_string())


if __name__ == "__main__":
    main()
