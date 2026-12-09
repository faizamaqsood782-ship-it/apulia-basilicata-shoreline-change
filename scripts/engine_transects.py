"""Turn per-image shorelines into transect time series, flag outliers and correct sensor offsets.

Steps:
  1. Offshore baseline `baseline_offset_m` seaward of the ISTAT coastline; transects every
     `spacing_m`, pointing landward (as DSAS casts them).
  2. For every shoreline date: the crossing closest to the baseline on each transect (DSAS
     "seaward" rule). Position = minus the distance from the baseline (larger = further seaward).
  3. Outliers: a point further than max(3 robust SD, `min_outlier_m`) from the transect's
     one-year running median is flagged (kept in the table, left out of fits).
  4. Sensor offsets against Sentinel-2 (the most accurate sensor, see the Bari photo check),
     chained through the years two sensors both flew: S2-L8, S2-L9, L8-L7, L7-L5. Each offset is
     the median, over transects and months, of the difference between the sensors' monthly
     median positions. Corrected position = position minus the sensor's offset.

Usage:
    python scripts/engine_transects.py --config config/metaponto.yaml [--tag _test_mndwi]

Outputs (outputs/engine/{stem}/):
    transects{tag}.gpkg, positions{tag}.csv, sensor_offsets{tag}.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely import wkt
from shapely.geometry import Point

from prepare_dsas_inputs import main_line, seaward_baseline
from transect_analysis import cast_transects, intersections

ROOT = Path(__file__).resolve().parents[1]
OFFSET_CHAIN = [("landsat_8", "sentinel_2"), ("landsat_9", "sentinel_2"), ("landsat_7", "landsat_8"),
                ("landsat_5", "landsat_7")]


def flag_outliers(times, positions, window_days: int = 365, k: float = 3.0,
                  min_outlier_m: float = 30.0) -> np.ndarray:
    """True where a point lies further than max(k robust SD, min_outlier_m) from the running
    median (window `window_days`, centred) of its own transect. Returned in the input order."""
    t = pd.DatetimeIndex(times)
    if t.tz is not None:
        t = t.tz_convert(None)
    order = np.argsort(t.to_numpy(), kind="stable")
    s = pd.Series(np.asarray(positions, dtype=float)[order], index=t[order])
    median = s.rolling(f"{window_days}D", center=True, min_periods=3).median()
    resid = (s - median).abs().to_numpy()
    mad = np.nanmedian(resid) if np.isfinite(resid).any() else np.nan
    limit = max(k * 1.4826 * mad, min_outlier_m) if np.isfinite(mad) else min_outlier_m
    flags_sorted = np.nan_to_num(resid, nan=0.0) > limit
    flags = np.empty_like(flags_sorted)
    flags[order] = flags_sorted
    return flags


def pair_offset(df: pd.DataFrame, sensor: str, reference: str, min_pairs: int = 30) -> tuple[float, int]:
    """Median of (sensor - reference) monthly median positions over shared transect-months."""
    good = df[~df["outlier"]]
    times = good["time"].dt.tz_convert(None) if good["time"].dt.tz is not None else good["time"]
    monthly = (good.assign(month=times.dt.to_period("M"))
               .groupby(["sensor", "transect", "month"])["position"].median())
    if sensor not in monthly.index.get_level_values(0) or reference not in monthly.index.get_level_values(0):
        return np.nan, 0
    a, b = monthly.loc[sensor], monthly.loc[reference]
    both = a.index.intersection(b.index)
    if len(both) < min_pairs:
        return np.nan, len(both)
    return float(np.median(a.loc[both] - b.loc[both])), len(both)


def chain_offsets(df: pd.DataFrame) -> pd.DataFrame:
    """Offset of each sensor relative to Sentinel-2, chained through overlapping sensors."""
    offsets = {"sentinel_2": 0.0}
    rows = [{"sensor": "sentinel_2", "reference": "-", "offset_m": 0.0, "pairs": np.nan, "offset_vs_s2_m": 0.0}]
    for sensor, ref in OFFSET_CHAIN:
        if ref not in offsets or sensor not in set(df["sensor"]):
            continue
        d, n = pair_offset(df, sensor, ref)
        if np.isfinite(d):
            offsets[sensor] = offsets[ref] + d
        rows.append({"sensor": sensor, "reference": ref, "offset_m": d, "pairs": n,
                     "offset_vs_s2_m": offsets.get(sensor, np.nan)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "metaponto.yaml")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stem, t_cfg, crs = args.config.stem, config["transects"], config["study"]["crs"]
    study = ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg"
    coastline = main_line(gpd.read_file(study, layer="reference_coastline").geometry.union_all())
    municipalities = gpd.read_file(study, layer="municipalities")
    italy = gpd.read_file(next((ROOT / "data" / "raw" / "boundaries" / "istat_2026").rglob("Com*.shp"))).to_crs(crs)
    land = italy[italy.intersects(coastline.buffer(5000))].geometry.union_all()
    baseline = seaward_baseline([], coastline, land, t_cfg["baseline_offset_m"], 50)
    transects = cast_transects(baseline, coastline, t_cfg["spacing_m"], t_cfg["length_m"], t_cfg["smoothing_m"])
    tr = gpd.GeoDataFrame({"transect": np.arange(1, len(transects) + 1)}, geometry=transects, crs=crs)
    tr["municipality"] = [municipalities.iloc[municipalities.distance(Point(g.coords[-1])).argmin()]["COMUNE"]
                          for g in tr.geometry]

    out_dir = ROOT / "outputs" / "engine" / stem
    records = [json.loads(l) for l in (out_dir / f"shorelines{args.tag}.jsonl").read_text(encoding="utf-8").splitlines()]
    records = [r for r in records if r["status"] == "ok" and r["wkt"]]
    rows = []
    sindex = tr.sindex
    for r in records:
        shore = wkt.loads(r["wkt"])
        time = pd.to_datetime(np.mean(r["times_ms"]), unit="ms", utc=True)
        for i in sindex.query(shore, predicate="intersects"):
            hits = intersections(tr.geometry.iloc[i], shore)
            if hits:
                rows.append({"transect": int(tr["transect"].iloc[i]), "time": time, "day": r["day"],
                             "sensor": r["sensor"], "position": -hits[0], "crossings": len(hits),
                             "threshold": r["threshold"], "clear_fraction": r["clear_fraction"]})
    pos = pd.DataFrame(rows).sort_values(["transect", "time"]).reset_index(drop=True)
    pos["outlier"] = False
    for t, g in pos.groupby("transect"):
        if len(g) >= 5:
            pos.loc[g.index, "outlier"] = flag_outliers(g["time"], g["position"], min_outlier_m=t_cfg.get("min_outlier_m", 30))
    offsets = chain_offsets(pos)
    off = offsets.set_index("sensor")["offset_vs_s2_m"].to_dict()
    pos["offset_m"] = pos["sensor"].map(off)
    pos["position_corrected"] = pos["position"] - pos["offset_m"]

    tr["n_points"] = tr["transect"].map(pos[~pos["outlier"]].groupby("transect").size()).fillna(0).astype(int)
    tr["multi_crossing_share"] = tr["transect"].map((pos["crossings"] > 1).groupby(pos["transect"]).mean()).fillna(0)
    target = out_dir / f"transects{args.tag}.gpkg"
    target.unlink(missing_ok=True)
    tr.to_file(target, layer="transects", driver="GPKG")
    gpd.GeoDataFrame({"name": ["baseline"]}, geometry=[baseline], crs=crs).to_file(target, layer="baseline", driver="GPKG")
    pos.to_csv(out_dir / f"positions{args.tag}.csv", index=False)
    offsets.to_csv(out_dir / f"sensor_offsets{args.tag}.csv", index=False)
    print(f"{len(tr)} transects, baseline {baseline.length / 1000:.1f} km; {len(records)} shorelines -> "
          f"{len(pos)} positions, {int(pos['outlier'].sum())} outliers ({100 * pos['outlier'].mean():.1f}%)")
    print(pos.groupby("sensor").agg(dates=("day", "nunique"), points=("position", "size"),
                                    first=("day", "min"), last=("day", "max")).to_string())
    print(offsets.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
