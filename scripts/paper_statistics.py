"""Every number quoted in the manuscript, recomputed from the project outputs.

1. Orthophoto accuracy by coast type and method, with paired bootstrap of the difference in absolute
   error (10,000 resamples of checkpoints, seed 20261201).
2. Sector table: coast length, tide, shoreline uncertainty, transects, coast-type composition.
3. Rates of the two main series by sector and region: main-method mean/median LRR, range of the mean
   across threshold variants, significant and robust erosion/accretion shares.
4. Rates by coast type.
5. Sensor-change artefacts: region-wide shares by series, LRR produced by a pure step at 2014.
6. Municipal hotspots with variant ranges.

Usage:
    python scripts/paper_statistics.py
Output:
    outputs/paper/*.csv and outputs/paper/paper_numbers.txt
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "paper"
EVAL = ROOT / "outputs" / "evaluation"
SECTORS = ["foggia", "bat", "bari", "brindisi", "lecce", "taranto", "metaponto"]
NAMES = {"foggia": "Foggia", "bat": "BAT", "bari": "Bari", "brindisi": "Brindisi", "lecce": "Lecce",
         "taranto": "Taranto", "metaponto": "Ionian Basilicata"}
SERIES = {"landsat_1990_2009": "Landsat 5/7 1990-2009", "sentinel2": "Sentinel-2 2016-2024"}
METHODS = {"canny_otsu": "Canny-Otsu", "ndwi_otsu": "NDWI-Otsu", "U-Net pooled": "U-Net",
           "DeepLabV3+ pooled": "DeepLabV3+"}
SEED, B = 20261201, 10_000
LINES: list[str] = []


def say(text: str = "") -> None:
    print(text)
    LINES.append(text)


# ---------------------------------------------------------------- 1. accuracy
def accuracy() -> None:
    frames = []
    for s in ["bari", "foggia", "bat", "brindisi", "lecce", "taranto"]:
        df = pd.read_csv(EVAL / f"{s}_checkpoints_2018_pooled_errors.csv").assign(sector=s)
        frames.append(df)
    e = pd.concat(frames)
    e = e[e["method"].isin(METHODS)].assign(method=lambda d: d["method"].map(METHODS))
    e["group"] = e["coast_type"].replace({"river": "artificial", "unknown": "artificial"})
    e["key"] = e["sector"] + ":" + e["checkpoint"]
    rows = []
    for group in ["sandy", "rocky", "artificial", "all"]:
        g = e if group == "all" else e[e["group"] == group]
        for m in METHODS.values():
            x = g[g["method"] == m]["error_m"]
            a = x.dropna().abs()
            rows.append({"group": group, "method": m, "checkpoints": x.size, "no_crossing": int(x.isna().sum()),
                         "bias_m": x.mean(), "median_signed_m": x.median(), "mae_m": a.mean(),
                         "median_abs_m": a.median(), "rmse_m": np.sqrt((x.dropna() ** 2).mean()),
                         "within_30m_pct": 100 * (a <= 30).mean(), "within_60m_pct": 100 * (a <= 60).mean()})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(OUT / "accuracy_by_coast_type.csv", index=False)
    say("== Accuracy, 2018 maps vs 2019 orthophoto waterline ==")
    say(table.to_string(index=False))
    say("checkpoints per coast type: "
        + str(e.drop_duplicates("key")["group"].value_counts().to_dict()))

    rng = np.random.default_rng(SEED)
    boot = []
    for group in ["sandy", "rocky", "artificial", "all"]:
        g = e if group == "all" else e[e["group"] == group]
        wide = g.pivot_table(index="key", columns="method", values="error_m").abs()
        for other in ["U-Net", "DeepLabV3+", "NDWI-Otsu"]:
            pair = wide[["Canny-Otsu", other]].dropna()
            d = (pair["Canny-Otsu"] - pair[other]).to_numpy()
            idx = rng.integers(0, d.size, size=(B, d.size))
            means = d[idx].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            boot.append({"group": group, "comparison": f"Canny-Otsu minus {other}", "pairs": d.size,
                         "mean_diff_m": d.mean(), "ci_low_m": lo, "ci_high_m": hi,
                         "share_canny_better_pct": 100 * (d < 0).mean()})
    boot = pd.DataFrame(boot).round(2)
    boot.to_csv(OUT / "accuracy_paired_bootstrap.csv", index=False)
    say(f"\n== Paired bootstrap of |error| difference (B={B}, seed={SEED}) ==")
    say(boot.to_string(index=False))
    e.to_csv(OUT / "checkpoint_errors_long.csv", index=False)

    s2 = pd.read_csv(EVAL / "bari_checkpoints_2018_with_s2_summary.csv")
    say("\n== Bari, Sentinel-2 2019 vs Landsat 2018 (Canny-Otsu) ==")
    say(s2[s2["method"].str.contains("Sentinel-2|zone")][["method", "bias_m", "median_error_m", "std_m", "mae_m",
                                                           "within_15m_pct", "within_30m_pct", "within_60m_pct"]]
        .round(1).to_string(index=False))

    seg = []
    for s in SECTORS:
        m = pd.read_csv(EVAL / f"{s}_test_2018_models_apulia_metrics.csv")
        m = m[m["region"] == "coastal_strip_300m"].set_index("method")["miou"]
        seg.append({"sector": NAMES[s], **m.round(3).to_dict()})
    seg = pd.DataFrame(seg)
    seg.to_csv(OUT / "segmentation_miou_2018.csv", index=False)
    say("\n== 2018 test, mIoU in the 300 m coastal strip (pooled models) ==")
    say(seg.to_string(index=False))


# ---------------------------------------------------------------- 2-4. sectors, rates, coast type
def rates_table(stem: str, series: str) -> gpd.GeoDataFrame:
    return gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_{series}_rates.gpkg", layer="rates")


def coast_types(stem: str, rates: gpd.GeoDataFrame) -> pd.Series:
    """Coast type per TransOrder, matched to the rate transects where each transect crosses the reference
    coastline (Bari's rate transects come from the DSAS project, not from the Python transects)."""
    ct = pd.read_csv(ROOT / "outputs" / "coast_type" / f"{stem}_coast_type.csv")
    tr = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_transects_python.gpkg", layer="transects")
    tr = tr.merge(ct[["TransectID", "coast_type"]], on="TransectID")
    coast = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{stem}_study_area.gpkg",
                          layer="reference_coastline").to_crs(tr.crs).geometry.union_all()

    def crossing(line):
        hit = line.intersection(coast)
        pts = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Point"]
        start = line.interpolate(0)
        return min(pts, key=lambda q: q.distance(start)) if pts else line.interpolate(0.5, normalized=True)

    tr = tr.set_geometry([crossing(g) for g in tr.geometry], crs=tr.crs)
    r = rates[["TransOrder", "geometry"]].copy().to_crs(tr.crs)
    r = r.set_geometry([crossing(g) for g in r.geometry], crs=tr.crs)
    j = gpd.sjoin_nearest(r, tr[["TransectID", "coast_type", "geometry"]], max_distance=75, distance_col="d")
    j = j.drop_duplicates("TransOrder")
    if stem != "bari":
        agree = (j["TransOrder"] == j["TransectID"]).mean()
        assert agree > 0.99, (stem, agree)
    return j.set_index("TransOrder")["coast_type"]


def uncertainty(cfg: dict) -> dict:
    u = cfg["uncertainty"]
    tide = u["tidal_range_m"] / u["foreshore_slope"]
    l57 = np.sqrt(u["georeferencing_error_m"]["landsat_5"] ** 2 + u["pixel_error_m"] ** 2 + tide ** 2)
    l89 = np.sqrt(u["georeferencing_error_m"]["landsat_8"] ** 2 + u["pixel_error_m"] ** 2 + tide ** 2)
    s2 = np.sqrt(cfg["sentinel2"]["georeferencing_error_m"] ** 2 + cfg["sentinel2"]["pixel_error_m"] ** 2 + tide ** 2)
    return {"tide_m": u["tidal_range_m"], "E_tide_m": tide, "U_L57_m": l57, "U_L89_m": l89, "U_S2_m": s2}


def sectors_and_rates() -> None:
    sec_rows, rate_rows, type_rows, muni_rows = [], [], [], []
    all_types = []
    for s in SECTORS:
        cfg = yaml.safe_load((ROOT / "config" / f"{s}.yaml").read_text(encoding="utf-8"))
        study = ROOT / "data" / "processed" / "study_area" / f"{s}_study_area.gpkg"
        coast_km = gpd.read_file(study, layer="reference_coastline").to_crs("EPSG:32633").length.sum() / 1000
        row = {"sector": NAMES[s], "coast_km": coast_km, **uncertainty(cfg)}
        for series, label in SERIES.items():
            r = rates_table(s, series)
            usable = r[(r["ShrCount"] >= 3) & ~r["flag_structure"].astype(bool)].copy()
            usable["coast_type"] = usable["TransOrder"].map(coast_types(s, r)).fillna("unknown")
            rob = pd.read_csv(EVAL / f"{s}_{series}_robust_classes.csv").set_index("TransOrder")
            usable["robust"] = usable["TransOrder"].map(rob["robust"])
            usable["LRR_min"] = usable["TransOrder"].map(rob["LRR_min"])
            usable["LRR_max"] = usable["TransOrder"].map(rob["LRR_max"])
            usable["sector"], usable["series"] = NAMES[s], label
            all_types.append(usable.drop(columns="geometry"))
            row[f"transects_total"] = len(r)
            row[f"usable_{series}"] = len(usable)
            row[f"flagged_{series}"] = int(r["flag_structure"].astype(bool).sum())
            if series == "sentinel2":
                ct = usable["coast_type"].value_counts(normalize=True) * 100
                for t in ["sandy", "rocky", "artificial", "river", "unknown"]:
                    row[f"pct_{t}"] = ct.get(t, 0.0)
        sec_rows.append(row)
    sec = pd.DataFrame(sec_rows).round(2)
    sec.to_csv(OUT / "sector_table.csv", index=False)
    say("\n== Sectors ==")
    say(sec.to_string(index=False))

    t = pd.concat(all_types, ignore_index=True)
    t.to_csv(OUT / "usable_transects_long.csv", index=False)
    sens = pd.read_csv(ROOT / "outputs" / "regional" / "threshold_sensitivity_by_sector.csv")
    sens["sector"] = sens["sector"].replace({"Matera (Ionian Basilicata)": "Ionian Basilicata"})
    for label in SERIES.values():
        tt = t[t["series"] == label]
        groups = [(NAMES[s], tt[tt["sector"] == NAMES[s]]) for s in SECTORS] + [("Region", tt)]
        for name, g in groups:
            sv = sens[(sens["series"] == label) & (sens["sector"] == name)]
            if name == "Region":
                lo = hi = np.nan
            else:
                lo, hi = sv["mean_LRR_min_variant"].iloc[0], sv["mean_LRR_max_variant"].iloc[0]
            ero, acc = (g["LRR_class"] == "erosion").sum(), (g["LRR_class"] == "accretion").sum()
            rero, racc = (g["robust"] == "erosion").sum(), (g["robust"] == "accretion").sum()
            rate_rows.append({"series": label, "sector": name, "usable": len(g),
                              "mean_LRR": g["LRR"].mean(), "median_LRR": g["LRR"].median(),
                              "variant_mean_min": lo, "variant_mean_max": hi,
                              "mean_NSM": g["NSM"].mean() if "NSM" in g else np.nan,
                              "pct_erosion_sig": 100 * ero / len(g), "pct_erosion_robust": 100 * rero / len(g),
                              "pct_accretion_sig": 100 * acc / len(g), "pct_accretion_robust": 100 * racc / len(g),
                              "robust_of_sig_erosion_pct": 100 * rero / ero if ero else np.nan,
                              "robust_of_sig_accretion_pct": 100 * racc / acc if acc else np.nan,
                              "robust_erosion_km": rero * 0.1, "robust_accretion_km": racc * 0.1})
        for ctype in ["sandy", "rocky", "artificial", "river"]:
            g = tt[tt["coast_type"] == ctype]
            if len(g) == 0:
                continue
            type_rows.append({"series": label, "coast_type": ctype, "usable": len(g),
                              "mean_LRR": g["LRR"].mean(), "median_LRR": g["LRR"].median(),
                              "p10_LRR": g["LRR"].quantile(0.1), "p90_LRR": g["LRR"].quantile(0.9),
                              "pct_erosion_robust": 100 * (g["robust"] == "erosion").mean(),
                              "pct_accretion_robust": 100 * (g["robust"] == "accretion").mean(),
                              "share_of_robust_erosion_pct": 100 * (g["robust"] == "erosion").sum()
                              / max((tt["robust"] == "erosion").sum(), 1)})
    rates = pd.DataFrame(rate_rows).round(2)
    rates.to_csv(OUT / "rates_main_series.csv", index=False)
    say("\n== Rates, main series (robust = significant and same sign in all 7 threshold variants) ==")
    say(rates.to_string(index=False))
    types = pd.DataFrame(type_rows).round(2)
    types.to_csv(OUT / "rates_by_coast_type.csv", index=False)
    say("\n== Rates by coast type ==")
    say(types.to_string(index=False))

    muni = pd.read_csv(ROOT / "outputs" / "regional" / "threshold_sensitivity_by_municipality.csv")
    muni = muni[muni["transects"] >= 20]
    for label in SERIES.values():
        m = muni[muni["series"] == label].copy()
        m["robust_of_sig_erosion_pct"] = 100 * m["pct_erosion_robust"] / m["pct_erosion_main"].replace(0, np.nan)
        say(f"\n== Municipalities (>= 20 usable transects), {label}, sorted by main mean LRR ==")
        say(m.sort_values("mean_LRR_main")[["sector", "municipality", "transects", "mean_LRR_main",
                                            "mean_LRR_min_variant", "mean_LRR_max_variant", "pct_erosion_main",
                                            "pct_erosion_robust", "pct_accretion_main", "pct_accretion_robust"]]
            .to_string(index=False))


# ---------------------------------------------------------------- 5. sensor artefacts
def sensor_artefacts() -> None:
    region = pd.read_csv(ROOT / "outputs" / "regional" / "rates_region.csv")
    say("\n== Region-wide shares by series (main method) ==")
    say(region.to_string(index=False))
    years = np.array([1990, 1993, 1998, 2002, 2009, 2014, 2018, 2024], float) + 0.5
    for step in (-16.0, -11.4, +20.0):
        pos = np.where(years >= 2014, step, 0.0)
        say(f"pure step of {step:+.1f} m at 2014 -> LRR {np.polyfit(years, pos, 1)[0]:+.2f} m/yr over the 8 Landsat years")
    off = pd.read_csv(ROOT / "outputs" / "engine" / "metaponto" / "sensor_offsets.csv")
    say("Metaponto per-image sensor offsets vs Sentinel-2:\n" + off.round(1).to_string(index=False))

    rows = []
    for s in SECTORS:
        for label, series in [("Sentinel-2", "sentinel2"), ("Landsat 5/7", "landsat_1990_2009")]:
            chk = pd.read_csv(EVAL / f"{s}_{series}_all_threshold_check.csv")
            chk = chk[chk["variant"] == "sector"]
            for _, r in chk.iterrows():
                rows.append({"sector": NAMES[s], "series": label, "year": int(r["year"]),
                             "threshold": r["threshold"], "median_position_vs_first_m": r["median_position_vs_first_m"]})
    thr = pd.DataFrame(rows)
    thr.to_csv(OUT / "yearly_thresholds.csv", index=False)
    s2 = thr[thr["series"] == "Sentinel-2"].pivot(index="year", columns="sector", values="threshold")
    say("\n== Yearly Otsu thresholds, Sentinel-2 ==\n" + s2.round(3).to_string())
    corr = s2.corr().where(~np.eye(len(s2.columns), dtype=bool)).stack()
    say(f"between-sector correlation of yearly S2 thresholds: median {corr.median():.2f}, range {corr.min():.2f} to {corr.max():.2f}")
    for s in SECTORS:
        for series in ["sentinel2", "landsat_1990_2009"]:
            chk = pd.read_csv(EVAL / f"{s}_{series}_all_threshold_check.csv")
            sect = chk[chk["variant"] == "sector"]
            r = sect["threshold"].corr(sect["median_position_vs_first_m"])
            n = int(sect["median_position_vs_first_m"].notna().sum())
            say(f"{NAMES[s]:18s} {series:18s} corr(threshold, median position) = {r:+.2f} (years with a position: {n})")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    accuracy()
    sectors_and_rates()
    sensor_artefacts()
    (OUT / "paper_numbers.txt").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
