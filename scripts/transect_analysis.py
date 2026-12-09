"""Cast transects from the offshore baseline and compute DSAS-style change statistics in Python.

This reproduces the DSAS method as a cross-check (and as a preview before DSAS is installed):
transects every `transect_spacing_m`, directions averaged over `smoothing_m` of baseline,
pointing landward; for each shoreline the intersection closest to the baseline is used.

Statistics per transect (positive = seaward movement / accretion):
    SCE  shoreline change envelope (m): largest distance between any two shorelines
    NSM  net shoreline movement (m): youngest minus oldest position
    EPR  end point rate (m/yr) = NSM / years, with ECI = sqrt(U_old^2 + U_young^2) / years
    LRR  linear regression rate (m/yr), with 95% confidence interval and R^2
    WLR  weighted linear regression rate (m/yr), weights 1 / uncertainty^2

Usage:
    python scripts/transect_analysis.py --config config/bari.yaml

Outputs (outputs/dsas/):
    {stem}_transects_python.gpkg, {stem}_transect_rates_python.csv, {stem}_rates_by_municipality_python.csv
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from shapely.geometry import LineString, Point

ROOT = Path(__file__).resolve().parents[1]


def decimal_year(text: str) -> float:
    month, day, year = (int(v) for v in text.split("/"))
    d = date(year, month, day)
    start = date(year, 1, 1)
    return year + (d - start).days / (date(year + 1, 1, 1) - start).days


def cast_transects(baseline: LineString, coastline: LineString, spacing: float, length: float,
                   smoothing: float) -> list[LineString]:
    transects = []
    for s in np.arange(spacing / 2, baseline.length, spacing):
        a = baseline.interpolate(max(s - smoothing / 2, 0))
        b = baseline.interpolate(min(s + smoothing / 2, baseline.length))
        tangent = np.array([b.x - a.x, b.y - a.y])
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        p = baseline.interpolate(s)
        probe = 500.0
        left = Point(p.x + normal[0] * probe, p.y + normal[1] * probe).distance(coastline)
        right = Point(p.x - normal[0] * probe, p.y - normal[1] * probe).distance(coastline)
        if right < left:
            normal = -normal
        transects.append(LineString([(p.x, p.y), (p.x + normal[0] * length, p.y + normal[1] * length)]))
    return transects


def intersections(transect: LineString, shoreline) -> list[float]:
    """Distances from the transect start to every crossing with the shoreline."""
    hit = transect.intersection(shoreline)
    if hit.is_empty:
        return []
    points = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Point"]
    start = Point(transect.coords[0])
    return sorted(start.distance(pt) for pt in points)


def rates(years: np.ndarray, positions: np.ndarray, uncertainty: np.ndarray, confidence: float) -> dict:
    """DSAS-style statistics. `positions` grow seaward (metres)."""
    order = np.argsort(years)
    years, positions, uncertainty = years[order], positions[order], uncertainty[order]
    out = {"n_shorelines": len(years), "first_year": years[0], "last_year": years[-1],
           "SCE": float(positions.max() - positions.min())}
    span = years[-1] - years[0]
    out["NSM"] = float(positions[-1] - positions[0])
    out["EPR"] = out["NSM"] / span if span > 0 else np.nan
    out["ECI"] = float(np.hypot(uncertainty[0], uncertainty[-1]) / span) if span > 0 else np.nan
    n = len(years)
    if n >= 3:
        t = stats.t.ppf(0.5 + confidence / 2, n - 2)
        X = np.column_stack([np.ones_like(years), years])
        for prefix, w in (("L", np.ones(n)), ("W", 1.0 / uncertainty ** 2)):
            W = np.diag(w)
            beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ positions)
            resid = positions - X @ beta
            sigma2 = (w * resid ** 2).sum() / (n - 2)
            cov = sigma2 * np.linalg.inv(X.T @ W @ X)
            mean = (w * positions).sum() / w.sum()
            total = (w * (positions - mean) ** 2).sum()
            # All positions identical (common with pixel-edge shorelines): rate 0, R2 undefined.
            r2 = 1 - (w * resid ** 2).sum() / total if total > 0 else np.nan
            rate_key = "LRR" if prefix == "L" else "WLR"
            slope = 0.0 if total == 0 else float(beta[1])
            out.update({rate_key: slope, f"{prefix}CI": float(t * np.sqrt(max(cov[1, 1], 0.0))),
                        f"{prefix}R2": float(r2), f"{prefix}SE": float(np.sqrt(sigma2))})
    else:
        out.update({k: np.nan for k in ("LRR", "LCI", "LR2", "LSE", "WLR", "WCI", "WR2", "WSE")})
    return out


RATE_TOLERANCE = 1e-6  # m/yr; rates this small are floating-point noise (e.g. identical positions)


def trend_class(rate: float, ci: float) -> str:
    if np.isnan(rate):
        return "insufficient data"
    if abs(rate) <= max(ci, RATE_TOLERANCE):
        return "no significant change"
    return "accretion" if rate > 0 else "erosion"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "bari.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, d_cfg, crs = args.config.stem, config["dsas"], config["study"]["crs"]
    inputs = ROOT / "outputs" / "dsas" / f"{stem}_dsas_inputs.gpkg"
    # One or more baseline segments (ports can cut the baseline), cast in order along the coast.
    segments = list(gpd.read_file(inputs, layer="baseline").sort_values("ID").geometry)
    shorelines = gpd.read_file(inputs, layer="shorelines")
    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coast_gdf = gpd.read_file(study, layer="reference_coastline")
    coastline = coast_gdf.geometry.union_all()
    municipalities = gpd.read_file(study, layer="municipalities")

    transects = [t for segment in segments
                 for t in cast_transects(segment, coastline, d_cfg["transect_spacing_m"],
                                         d_cfg["transect_length_m"], d_cfg["smoothing_m"])]
    years = np.array([decimal_year(d) for d in shorelines["DATE_"]])
    uncert = shorelines["UNCERTAINTY"].to_numpy(float)
    rows = []
    for tid, transect in enumerate(transects, start=1):
        dists, multiple = {}, 0
        for k, geom in enumerate(shorelines.geometry):
            hits = intersections(transect, geom)
            if hits:
                dists[k] = hits[0]                   # closest to the baseline (seaward-most)
                multiple += len(hits) > 1
        row = {"TransectID": tid, "multi_crossing_shorelines": multiple}
        if len(dists) >= 2:
            ks = np.array(sorted(dists))
            row.update(rates(years[ks], -np.array([dists[k] for k in ks]), uncert[ks], d_cfg["confidence"]))
        else:
            row.update({"n_shorelines": len(dists)})
        land_end = Point(transect.coords[-1])
        row["municipality"] = municipalities.iloc[municipalities.distance(land_end).argmin()]["COMUNE"]
        row["flag_structure"] = multiple > 0
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in ("LRR", "LCI", "EPR", "ECI"):
        if col not in table:
            table[col] = np.nan
    table["LRR_class"] = [trend_class(r, c) for r, c in zip(table["LRR"], table["LCI"])]
    table["EPR_class"] = [trend_class(r, c) for r, c in zip(table["EPR"], table["ECI"])]

    out_dir = ROOT / "outputs" / "dsas"
    gdf = gpd.GeoDataFrame(table, geometry=transects, crs=crs)
    target = out_dir / f"{stem}_transects_python.gpkg"
    target.unlink(missing_ok=True)
    gdf.to_file(target, layer="transects", driver="GPKG")
    table.to_csv(out_dir / f"{stem}_transect_rates_python.csv", index=False)

    usable = table[(table["n_shorelines"] >= 3) & ~table["flag_structure"]]
    summary = usable.groupby("municipality").agg(
        transects=("TransectID", "size"), mean_LRR=("LRR", "mean"), median_LRR=("LRR", "median"),
        mean_NSM=("NSM", "mean"), max_erosion_LRR=("LRR", "min"), max_accretion_LRR=("LRR", "max"),
        pct_erosion=("LRR_class", lambda c: 100 * (c == "erosion").mean()),
        pct_accretion=("LRR_class", lambda c: 100 * (c == "accretion").mean()),
        pct_no_change=("LRR_class", lambda c: 100 * (c == "no significant change").mean())).round(2)
    summary.to_csv(out_dir / f"{stem}_rates_by_municipality_python.csv")
    print(f"{len(table)} transects; {int(table['flag_structure'].sum())} cross a structure or cove "
          f"(a shoreline crossed more than once); {len(usable)} used in the summary")
    print(table.loc[table.index.isin(usable.index), "LRR_class"].value_counts().to_string())
    print(summary.to_string())


if __name__ == "__main__":
    main()
