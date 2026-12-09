"""Leave-one-date-out sensitivity of the Landsat 5/7 1990-2009 rates.

For every sector, the transects and shorelines of the published series are reused:
transects come from outputs/dsas/{stem}_landsat_1990_2009_rates.gpkg (the same geometry and the
same usable set), positions are recomputed with the same seaward intersection and outlier rule as
scripts/rates_on_dsas_transects.py, and the full five-date fit is checked against the stored LRR.
Each of the five dates is then dropped in turn and the LRR, its 95% confidence interval and the
erosion/accretion classes are recomputed on the same transects (at least three remaining dates).

Usage:
    python scripts/leave_one_date_out.py

Outputs (outputs/review/):
    leave_one_date_out_landsat_1990_2009.csv           per sector (and Region) x dropped date
    leave_one_date_out_landsat_1990_2009_transects.csv per transect x dropped date
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from transect_analysis import decimal_year, intersections, rates, trend_class  # noqa: E402

SECTORS = {"foggia": "Foggia", "bat": "BAT", "bari": "Bari", "brindisi": "Brindisi",
           "lecce": "Lecce", "taranto": "Taranto", "metaponto": "Ionian Basilicata"}
OUTLIER_M = 300.0
CONF = 0.95


def positions(transects: gpd.GeoDataFrame, shorelines: gpd.GeoDataFrame) -> list[dict]:
    out = []
    for geom in transects.geometry:
        dist = {}
        for k, line in enumerate(shorelines.geometry):
            hits = intersections(geom, line)
            if hits:
                dist[k] = -hits[0]
        if len(dist) >= 3:                                 # same outlier rule as the series
            med = float(np.median(list(dist.values())))
            dist = {k: v for k, v in dist.items() if abs(v - med) <= OUTLIER_M}
        out.append(dist)
    return out


def fit(dist: dict, years: np.ndarray, unc: np.ndarray, drop: int | None):
    ks = np.array(sorted(k for k in dist if k != drop))
    if len(ks) < 3:
        return np.nan, "insufficient"
    r = rates(years[ks], np.array([dist[k] for k in ks]), unc[ks], CONF)
    return r["LRR"], trend_class(r["LRR"], r["LCI"])


def main() -> None:
    rows, per_transect = [], []
    for stem, sector in SECTORS.items():
        rated = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_landsat_1990_2009_rates.gpkg", layer="rates")
        usable = rated[(rated["ShrCount"] >= 3) & ~rated["flag_structure"].astype(bool)].reset_index(drop=True)
        sl = gpd.read_file(ROOT / "outputs" / "shorelines" / f"{stem}_shorelines.gpkg", layer="shorelines")
        sl = sl[sl["year"].between(1990, 2009)].sort_values("year").reset_index(drop=True)
        years = np.array([decimal_year(d) for d in sl["date"]])
        unc = sl["uncert_m"].to_numpy(float)
        labels = [str(int(y)) for y in sl["year"]]
        pos = positions(usable, sl)

        full = [fit(d, years, unc, None) for d in pos]
        lrr_full = np.array([f[0] for f in full])
        diff = np.nanmax(np.abs(lrr_full - usable["LRR"].to_numpy(float)))
        print(f"{sector}: {len(usable)} usable transects; dates {labels}; "
              f"max |LRR - stored LRR| = {diff:.2e} m/yr", flush=True)

        for drop in [None] + list(range(len(labels))):
            res = [fit(d, years, unc, drop) for d in pos] if drop is not None else full
            lrr = np.array([r[0] for r in res])
            cls = np.array([r[1] for r in res])
            ok = cls != "insufficient"
            name = "none" if drop is None else labels[drop]
            for t, (l, c) in enumerate(res):
                per_transect.append({"sector": sector, "TransOrder": int(usable.loc[t, "TransOrder"]),
                                     "dropped": name, "LRR": l, "class": c,
                                     "class_full": full[t][1], "LRR_full": full[t][0]})
            rows.append({"sector": sector, "dropped": name, "n": int(ok.sum()),
                         "mean_LRR": float(np.nanmean(lrr[ok])),
                         "median_LRR": float(np.nanmedian(lrr[ok])),
                         "pct_erosion": 100 * float((cls[ok] == "erosion").mean()),
                         "pct_accretion": 100 * float((cls[ok] == "accretion").mean())})

    pt = pd.DataFrame(per_transect)
    for name, g in pt.groupby("dropped"):
        ok = g["class"] != "insufficient"
        rows.append({"sector": "Region", "dropped": name, "n": int(ok.sum()),
                     "mean_LRR": g.loc[ok, "LRR"].mean(), "median_LRR": g.loc[ok, "LRR"].median(),
                     "pct_erosion": 100 * (g.loc[ok, "class"] == "erosion").mean(),
                     "pct_accretion": 100 * (g.loc[ok, "class"] == "accretion").mean()})
    table = pd.DataFrame(rows)

    # Sign stability: share of transects significant in the full series whose LOO fits keep that sign
    loo = pt[pt["dropped"] != "none"]
    sig = loo[loo["class_full"].isin(["erosion", "accretion"])]
    same_sign = (np.sign(sig["LRR"]) == np.sign(sig["LRR_full"])) | sig["LRR"].isna()
    still_sig = sig["class"] == sig["class_full"]
    by_t = sig.assign(same=same_sign, still=still_sig).groupby(["sector", "TransOrder"])
    stab = by_t.agg(all_same=("same", "all"), all_sig=("still", "all")).reset_index()
    print("\nSignificant transects in the full series:", len(stab))
    print(f"  keep their sign in all five leave-one-out fits: {100 * stab['all_same'].mean():.1f}%")
    print(f"  stay significant with the same sign in all five: {100 * stab['all_sig'].mean():.1f}%")
    print(stab.groupby("sector")[["all_same", "all_sig"]].mean().mul(100).round(1).to_string())

    out = ROOT / "outputs" / "review"
    out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(out / "leave_one_date_out_landsat_1990_2009.csv", index=False)
    pt.to_csv(out / "leave_one_date_out_landsat_1990_2009_transects.csv", index=False)
    stab.to_csv(out / "leave_one_date_out_landsat_1990_2009_stability.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
