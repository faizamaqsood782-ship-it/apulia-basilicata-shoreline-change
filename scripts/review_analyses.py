"""Extra robustness analyses (December 2026).

All use stored outputs only (shorelines, transects, checkpoint clicks, variant rates); nothing is re-extracted.

  1. Composite sensor offsets (review M1): Landsat 8/9 minus Sentinel-2 in the overlap years 2018 and 2024, and
     the TM/ETM+ -> OLI step estimated jointly with the trend on the eight-date Landsat record.
  2. Sentinel-2 2019 at all 350 checkpoints, scored on the shoreline vectors.
  3. Sector rates with the shared yearly error (M3a): regression of the yearly sector-mean position anomaly.
  4. Variant median and a stricter robustness rule (M3b, M3c).
  5. Threshold vs position correlation after detrending.
  6. Leave-one-date-out sensitivity of the 1990-2009 series.
  7. Bookkeeping: excluded length, record length, clear views, coast-type agreement, supplementary tables.

Usage:  python scripts/review_analyses.py        Outputs: outputs/review/*.csv and review_numbers.txt
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy import stats
from shapely.geometry import LineString, Point

from transect_analysis import decimal_year, rates, trend_class

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review"
OUT.mkdir(parents=True, exist_ok=True)
STEMS = {"foggia": "Foggia", "bat": "BAT", "bari": "Bari", "brindisi": "Brindisi", "lecce": "Lecce",
         "taranto": "Taranto", "metaponto": "Ionian Basilicata"}
SERIES = {"landsat_1990_2009": "Landsat 5/7 1990-2009", "sentinel2": "Sentinel-2 2016-2024"}
LOG: list[str] = []
rng = np.random.default_rng(20261201)


def say(text: str = "") -> None:
    print(text, flush=True)
    LOG.append(text)


def load_usable() -> pd.DataFrame:
    return pd.read_csv(ROOT / "outputs" / "paper" / "usable_transects_long.csv")


# ----------------------------------------------------------------------------------------------- positions
def positions(stem: str, shoreline_file: str) -> pd.DataFrame:
    """Seaward-most crossing of every shoreline on every DSAS transect (DSAS sign: position = -distance)."""
    transects = gpd.read_file(ROOT / "outputs" / "dsas" / f"{stem}_landsat_1990_2009_rates.gpkg", layer="rates")
    shorelines = gpd.read_file(ROOT / "outputs" / "shorelines" / shoreline_file, layer="shorelines")
    starts = [Point(g.coords[0]) for g in transects.geometry]
    rows = []
    for _, s in shorelines.iterrows():
        parts = [p for p in getattr(s.geometry, "geoms", [s.geometry])]
        tree = shapely.STRtree(parts)
        t_year = decimal_year(s["date"]) if isinstance(s["date"], str) and "/" in s["date"] else float(s["year"]) + 0.5
        for i, (tid, geom) in enumerate(zip(transects["TransOrder"], transects.geometry)):
            cand = tree.query(geom, predicate="intersects")
            if len(cand) == 0:
                continue
            d = []
            for c in cand:
                hit = geom.intersection(parts[c])
                d += [starts[i].distance(pt) for pt in getattr(hit, "geoms", [hit]) if pt.geom_type == "Point"]
            if d:
                rows.append({"TransOrder": int(tid), "year": int(s["year"]), "t": t_year, "pos": -min(d),
                             "multi": len(d) > 1, "sensor": s["sensor"]})
    return pd.DataFrame(rows)


def drop_outliers(pos: pd.DataFrame, limit: float = 300.0) -> pd.DataFrame:
    med = pos.groupby("TransOrder")["pos"].transform("median")
    n = pos.groupby("TransOrder")["pos"].transform("size")
    return pos[~((n >= 3) & ((pos["pos"] - med).abs() > limit))]


# ----------------------------------------------------------------------------------------------- 1. offsets
def sensor_offsets(all_pos: dict, usable: pd.DataFrame) -> None:
    say("\n=== 1. Composite sensor offsets (positive = first sensor seaward) ===")
    rows, steps, tm_etm = [], [], []
    for stem, sector in STEMS.items():
        L, S = all_pos[stem]["landsat"], all_pos[stem]["sentinel2"]
        ct = usable[(usable.sector == sector) & usable.series.str.startswith("Sentinel")].set_index("TransOrder")["coast_type"]
        ct57 = usable[(usable.sector == sector) & usable.series.str.startswith("Landsat")].set_index("TransOrder")["coast_type"]
        for year in (2018, 2024):
            a = L[(L.year == year) & ~L.multi].set_index("TransOrder")["pos"]
            b = S[(S.year == year) & ~S.multi].set_index("TransOrder")["pos"]
            d = (a - b).dropna()
            d = d[d.index.isin(ct.index)]
            for t, v in d.items():
                rows.append({"sector": sector, "year": year, "TransOrder": t, "coast_type": ct.get(t), "diff": v})
        # Joint fit on the eight Landsat dates: pos = a + b t + c [OLI]; c = composite TM/ETM+ -> OLI step.
        Lu = L[L.TransOrder.isin(ct57.index)]
        Lu = Lu[~Lu.groupby("TransOrder")["multi"].transform("any")]
        Lu = drop_outliers(Lu)
        for tid, g in Lu.groupby("TransOrder"):
            if len(g) < 8:
                continue
            t = g["t"].to_numpy() - 2007
            oli = (g["year"] >= 2014).to_numpy(float)
            X = np.column_stack([np.ones_like(t), t, oli])
            beta = np.linalg.lstsq(X, g["pos"].to_numpy(), rcond=None)[0]
            steps.append({"sector": sector, "TransOrder": tid, "coast_type": ct57.get(tid), "step": beta[2],
                          "trend": beta[1]})
            # Landsat 7 (2002) against a Landsat 5-only line through 1990, 1993, 1998, 2009.
            g5 = g[g.year.isin([1990, 1993, 1998, 2009])]
            g7 = g[g.year == 2002]
            if len(g5) == 4 and len(g7) == 1:
                b5 = np.polyfit(g5["t"], g5["pos"], 1)
                tm_etm.append({"sector": sector, "coast_type": ct57.get(tid),
                               "etm_minus_tm": float(g7["pos"].iloc[0] - np.polyval(b5, g7["t"].iloc[0]))})
    off = pd.DataFrame(rows)
    off.to_csv(OUT / "offsets_landsat89_minus_s2.csv", index=False)
    st = pd.DataFrame(steps)
    st.to_csv(OUT / "composite_step_tm_to_oli.csv", index=False)
    te = pd.DataFrame(tm_etm)

    def q(x):
        return f"{x.median():+.1f} [{x.quantile(.25):+.1f}, {x.quantile(.75):+.1f}] (n={len(x)})"
    say("Landsat 8/9 minus Sentinel-2, same-year composites, median [IQR]:")
    for (sec), g in off.groupby("sector", sort=False):
        say(f"  {sec:18s} 2018 {q(g[g.year == 2018]['diff'])}   2024 {q(g[g.year == 2024]['diff'])}")
    say(f"  {'Region':18s} 2018 {q(off[off.year == 2018]['diff'])}   2024 {q(off[off.year == 2024]['diff'])}")
    for c in ("sandy", "rocky", "artificial"):
        say(f"  coast {c:12s} both years {q(off[off.coast_type == c]['diff'])}")
    say("Composite TM/ETM+ -> OLI step c (joint fit with trend, 8 dates), median [IQR], % transects with c>0:")
    summary = []
    for sec, g in st.groupby("sector", sort=False):
        say(f"  {sec:18s} {q(g['step'])}  c>0: {100 * (g.step > 0).mean():.0f}%")
        summary.append({"sector": sec, "n": len(g), "median_step": g.step.median(), "q25": g.step.quantile(.25),
                        "q75": g.step.quantile(.75), "pct_positive": 100 * (g.step > 0).mean()})
    say(f"  {'Region':18s} {q(st['step'])}  c>0: {100 * (st.step > 0).mean():.0f}%")
    for c in ("sandy", "rocky", "artificial"):
        g = st[st.coast_type == c]
        say(f"  coast {c:12s} {q(g['step'])}  c>0: {100 * (g.step > 0).mean():.0f}%")
    summary.append({"sector": "Region", "n": len(st), "median_step": st.step.median(), "q25": st.step.quantile(.25),
                    "q75": st.step.quantile(.75), "pct_positive": 100 * (st.step > 0).mean()})
    pd.DataFrame(summary).round(2).to_csv(OUT / "composite_step_by_sector.csv", index=False)
    say("Landsat 7 (2002) minus Landsat-5 line, median [IQR]:")
    for sec, g in te.groupby("sector", sort=False):
        say(f"  {sec:18s} {q(g['etm_minus_tm'])}")
    say(f"  {'Region':18s} {q(te['etm_minus_tm'])}")
    # Implied rate of a step in the 8-date record (OLS slope of a 0/1 step over the actual dates).
    yrs = np.array([1990, 1993, 1998, 2002, 2009, 2014, 2018, 2024], float)
    unit = np.polyfit(yrs, (yrs >= 2014).astype(float), 1)[0]
    say(f"A 1 m seaward step at 2014 gives an 8-date LRR of {unit:+.4f} m/yr per metre of step")
    say(f"  -> regional median step {st.step.median():+.1f} m gives {unit * st.step.median():+.2f} m/yr")


# ----------------------------------------------------------------------------------------------- 2. checkpoints
def score_vectors(year_files: dict) -> pd.DataFrame:
    cp_dir = ROOT / "data" / "processed" / "checkpoints"
    apulia = json.loads((cp_dir / "apulia_checkpoint_answers.json").read_text(encoding="utf-8"))["answers"]
    rows = []
    for stem in [s for s in STEMS if s != "metaponto"]:
        meta = json.loads((cp_dir / f"{stem}_checkpoints.json").read_text(encoding="utf-8"))
        half = float(meta["transect_half_length_m"])
        if stem == "bari":
            answers = json.loads((cp_dir / "bari_checkpoint_answers.json").read_text(encoding="utf-8"))["answers"]
        else:
            answers = {k.split("/", 1)[1]: v for k, v in apulia.items() if k.startswith(f"{stem}/")}
        lines = {}
        for name, (fname, year) in year_files.items():
            s = gpd.read_file(ROOT / "outputs" / "shorelines" / fname.format(stem=stem), layer="shorelines")
            lines[name] = s[s.year == year].geometry.union_all()
        for item in meta["items"]:
            ans = answers.get(item["id"])
            if not ans or ans["status"] != "point":
                continue
            sx, sy = item["seaward"]
            x0, y0 = item["x"], item["y"]
            tr = LineString([(x0 - half * sx, y0 - half * sy), (x0 + half * sx, y0 + half * sy)])
            for name, geom in lines.items():
                hit = tr.intersection(geom)
                pts = [p for p in getattr(hit, "geoms", [hit]) if not p.is_empty and p.geom_type == "Point"]
                along = np.array([(p.x - x0) * sx + (p.y - y0) * sy for p in pts])
                c = float(along[np.argmin(np.abs(along - ans["along_m"]))]) if along.size else np.nan
                rows.append({"key": f"{stem}:{item['id']}", "sector": stem, "method": name,
                             "error_m": c - ans["along_m"]})
    return pd.DataFrame(rows)


def checkpoints() -> None:
    say("\n=== 2. Shoreline vectors scored at the 350 checkpoints (positive = seaward of the photo) ===")
    files = {"Landsat 2018": ("{stem}_shorelines.gpkg", 2018),
             "Sentinel-2 2019": ("{stem}_shorelines_sentinel2.gpkg", 2019),
             "Sentinel-2 2018": ("{stem}_shorelines_sentinel2.gpkg", 2018)}
    e = score_vectors(files)
    ref = pd.read_csv(ROOT / "outputs" / "paper" / "checkpoint_errors_long.csv")
    ctype = ref.drop_duplicates("key").set_index("key")["group"]
    e["coast_type"] = e["key"].map(ctype)
    e.to_csv(OUT / "checkpoints_vector_errors.csv", index=False)
    # Sanity: vector Landsat 2018 vs raster Canny-Otsu 2018 used in the paper.
    r = ref[ref.method == "Canny-Otsu"].set_index("key")["error_m"]
    v = e[e.method == "Landsat 2018"].set_index("key")["error_m"]
    d = (v - r).dropna()
    say(f"Sanity, Landsat 2018 vector vs raster Canny-Otsu: n={len(d)}, median |diff| {d.abs().median():.1f} m, "
        f"within 1 m {100 * (d.abs() < 1).mean():.0f}%, within 15 m {100 * (d.abs() < 15).mean():.0f}%")
    rows = []
    for (m, g), grp in e.groupby(["method", "coast_type"]):
        rows.append((m, g, grp))
    for m, grp in e.groupby("method"):
        rows.append((m, "all", grp))
    table = []
    for m, g, grp in rows:
        x = grp["error_m"].dropna()
        a = x.abs()
        table.append({"method": m, "coast_type": g, "n": len(grp), "no_crossing": int(grp.error_m.isna().sum()),
                      "bias": x.mean(), "sd": x.std(), "mae": a.mean(), "medae": a.median(),
                      "within30": 100 * (a <= 30).mean(), "within15": 100 * (a <= 15).mean()})
    t = pd.DataFrame(table).round(1)
    t.to_csv(OUT / "checkpoints_vector_summary.csv", index=False)
    say(t.to_string(index=False))
    # Paired: Sentinel-2 2019 vs Landsat 2018 (absolute error), bootstrap CI.
    say("Paired |S2 2019| - |Landsat 2018| (m), 95% bootstrap CI:")
    w = e.pivot_table(index=["key", "coast_type"], columns="method", values="error_m").reset_index()
    for g in ["sandy", "rocky", "artificial", "all"]:
        sub = w if g == "all" else w[w.coast_type == g]
        diff = (sub["Sentinel-2 2019"].abs() - sub["Landsat 2018"].abs()).dropna().to_numpy()
        boots = [rng.choice(diff, diff.size).mean() for _ in range(10000)]
        say(f"  {g:10s} n={diff.size} mean {diff.mean():+.1f} [{np.percentile(boots, 2.5):+.1f}, {np.percentile(boots, 97.5):+.1f}]")
    for sec, grp in e[e.method == "Sentinel-2 2019"].groupby("sector"):
        x = grp.error_m.dropna()
        say(f"  S2 2019 {sec:9s} n={len(x)} bias {x.mean():+.1f} MAE {x.abs().mean():.1f} <=30 m {100 * (x.abs() <= 30).mean():.0f}%")


# ----------------------------------------------------------------------------------------------- 3. shared yearly error
def shared_error(all_pos: dict, usable: pd.DataFrame) -> None:
    say("\n=== 3. Sector rate from the yearly sector-mean anomaly (shared yearly error included) ===")
    out = []
    for key, label, pos_key, years in (("sentinel2", "Sentinel-2 2016-2024", "sentinel2", range(2016, 2025)),
                                       ("landsat_1990_2009", "Landsat 5/7 1990-2009", "landsat",
                                        [1990, 1993, 1998, 2002, 2009])):
        for stem, sector in list(STEMS.items()) + [("region", "Region")]:
            if stem == "region":
                frames = [all_pos[s][pos_key].assign(sector=STEMS[s]) for s in STEMS]
                P = pd.concat(frames)
            else:
                P = all_pos[stem][pos_key].assign(sector=sector)
            U = usable[usable.series == label]
            ids = U[["sector", "TransOrder", "LRR"]]
            P = P[P.year.isin(list(years))].merge(ids, on=["sector", "TransOrder"])
            P = drop_outliers(P.assign(TransOrder=P.sector + ":" + P.TransOrder.astype(str)))
            full = P.groupby("TransOrder")["year"].transform("nunique") == len(list(years))
            P = P[full]
            P["anom"] = P["pos"] - P.groupby("TransOrder")["pos"].transform("mean")
            yr = P.groupby("year").agg(t=("t", "mean"), anom=("anom", "mean")).reset_index()
            n = len(yr)
            res = stats.linregress(yr["t"], yr["anom"])
            tcrit = stats.t.ppf(0.975, n - 2)
            resid = yr["anom"] - (res.intercept + res.slope * yr["t"])
            mean_lrr = P.drop_duplicates("TransOrder")["LRR"].mean()
            out.append({"series": label, "sector": sector, "transects_complete": P.TransOrder.nunique(),
                        "mean_LRR_main": mean_lrr, "sector_rate": res.slope, "ci95": tcrit * res.stderr,
                        "shared_year_sd_m": resid.std(ddof=2)})
    t = pd.DataFrame(out).round(2)
    t.to_csv(OUT / "sector_rate_shared_error.csv", index=False)
    say(t.to_string(index=False))


# ----------------------------------------------------------------------------------------------- 4. variants
def variants(usable: pd.DataFrame) -> None:
    say("\n=== 4. Variant median and stricter robustness ===")
    rows = []
    for key, label in SERIES.items():
        allv = []
        for stem, sector in STEMS.items():
            f = pd.read_csv(ROOT / "outputs" / "evaluation" / f"{stem}_{key}_all_threshold_rates.csv")
            U = usable[(usable.series == label) & (usable.sector == sector)].set_index("TransOrder")
            f = f[f.TransOrder.isin(U.index) & (f.variant != "sector")]
            main = U.reset_index()[["TransOrder", "LRR", "LRR_class"]].rename(columns={"LRR_class": "class"})
            main["variant"] = "main"
            v = pd.concat([main, f[["TransOrder", "LRR", "class", "variant"]]])
            v["sector"] = sector
            allv.append(v)
        V = pd.concat(allv)
        for sector, g in list(V.groupby("sector", sort=False)) + [("Region", V)]:
            means = g.groupby("variant")["LRR"].mean()
            n = g[g.variant == "main"].shape[0]
            main_cls = g[g.variant == "main"].set_index(["sector", "TransOrder"])["class"]
            sig_count = {}
            for cls in ("erosion", "accretion"):
                cnt = (g["class"] == cls).groupby([g.sector, g.TransOrder]).sum()
                sign = g.groupby([g.sector, g.TransOrder])["LRR"].agg(lambda x: (np.sign(x) == (-1 if cls == "erosion" else 1)).all())
                base = main_cls == cls
                sig_count[cls] = {
                    "current": 100 * (base & sign).sum() / n,
                    "sig_ge4": 100 * (base & (cnt >= 4)).sum() / n,
                    "sig_all7": 100 * (base & (cnt == 7)).sum() / n}
            rows.append({"series": label, "sector": sector, "n": n, "main": means["main"],
                         "variant_median": means.median(), "min": means.min(), "max": means.max(),
                         **{f"ero_{k}": v for k, v in sig_count["erosion"].items()},
                         **{f"acc_{k}": v for k, v in sig_count["accretion"].items()}})
    t = pd.DataFrame(rows).round(2)
    t.to_csv(OUT / "variant_median_and_strict_robust.csv", index=False)
    say(t.to_string(index=False))


# ----------------------------------------------------------------------------------------------- 5. detrended r
def detrended() -> None:
    say("\n=== 5. Threshold vs median position, raw and detrended ===")
    t = pd.read_csv(ROOT / "outputs" / "paper" / "yearly_thresholds.csv")
    for (sec, ser), g in t.groupby(["sector", "series"], sort=False):
        x, y, yr = g["threshold"].to_numpy(), g["median_position_vs_first_m"].to_numpy(), g["year"].to_numpy(float)
        if len(g) < 4 or np.std(y) == 0:
            continue
        r = np.corrcoef(x, y)[0, 1]
        rx = x - np.polyval(np.polyfit(yr, x, 1), yr)
        ry = y - np.polyval(np.polyfit(yr, y, 1), yr)
        rd = np.corrcoef(rx, ry)[0, 1]
        n = len(g)
        tstat = rd * np.sqrt((n - 3) / (1 - rd ** 2))
        p = 2 * stats.t.sf(abs(tstat), n - 3)
        say(f"  {sec:18s} {ser:12s} n={n} r={r:+.2f}  detrended r={rd:+.2f} (p={p:.3f})")


# ----------------------------------------------------------------------------------------------- 6. leave one out
def leave_one_out(all_pos: dict, usable: pd.DataFrame) -> None:
    say("\n=== 6. Leave-one-date-out, Landsat 5/7 1990-2009 (main method, significant shares) ===")
    years = [1990, 1993, 1998, 2002, 2009]
    U = usable[usable.series == "Landsat 5/7 1990-2009"]
    rows = []
    frames = []
    for stem, sector in STEMS.items():
        P = all_pos[stem]["landsat"]
        P = P[P.year.isin(years)].assign(sector=sector)
        frames.append(P.merge(U[["sector", "TransOrder"]], on=["sector", "TransOrder"]))
    P = pd.concat(frames)
    P = P.assign(key=P.sector + ":" + P.TransOrder.astype(str))
    P = P[~P.groupby("key")["multi"].transform("any")]
    P = drop_outliers(P.rename(columns={"TransOrder": "tid", "key": "TransOrder"}))
    for drop in [None] + years:
        Q = P if drop is None else P[P.year != drop]
        res = []
        for k, g in Q.groupby("TransOrder"):
            if len(g) < 3:
                continue
            r = rates(g["t"].to_numpy(), g["pos"].to_numpy(), np.ones(len(g)), 0.95)
            res.append({"key": k, "sector": g.sector.iloc[0], "LRR": r["LRR"], "cls": trend_class(r["LRR"], r["LCI"])})
        R = pd.DataFrame(res)
        ib = R[R.sector == "Ionian Basilicata"]
        rows.append({"dropped": drop or "none", "n": len(R), "ero": 100 * (R.cls == "erosion").mean(),
                     "acc": 100 * (R.cls == "accretion").mean(), "mean_LRR": R.LRR.mean(),
                     "IB_mean": ib.LRR.mean(), "IB_ero": 100 * (ib.cls == "erosion").mean()})
    t = pd.DataFrame(rows).round(2)
    t.to_csv(OUT / "leave_one_date_out_landsat57.csv", index=False)
    say(t.to_string(index=False))


# ----------------------------------------------------------------------------------------------- 7. bookkeeping
def bookkeeping(usable: pd.DataFrame) -> None:
    say("\n=== 7. Bookkeeping ===")
    say("Structure-flagged (excluded) transects, Sentinel-2 / Landsat 5/7:")
    tot = {"s2": [0, 0], "l57": [0, 0]}
    for stem, sector in STEMS.items():
        parts = []
        for key, k in (("sentinel2", "s2"), ("landsat_1990_2009", "l57")):
            r = pd.read_csv(ROOT / "outputs" / "dsas" / f"{stem}_{key}_rates.csv")
            f = int(r.flag_structure.sum())
            tot[k][0] += f
            tot[k][1] += len(r)
            parts.append(f"{f} of {len(r)} ({100 * f / len(r):.1f}%, {f / 10:.1f} km)")
        say(f"  {sector:18s} S2 {parts[0]}   L5/7 {parts[1]}")
    for k, (f, n) in tot.items():
        say(f"  Region {k}: {f} of {n} ({100 * f / n:.1f}%, {f / 10:.1f} km)")
    l = usable[usable.series.str.startswith("Landsat")]
    say(f"Positions per usable transect: Sentinel-2 all 9 = "
        f"{100 * (usable[usable.series.str.startswith('Sentinel')].ShrCount == 9).mean():.1f}%; "
        f"Landsat 5/7: {l.ShrCount.value_counts().sort_index().to_dict()}")
    say("Usable Sentinel-2 transects at Rotondella: "
        f"{int(((usable.municipality == 'Rotondella') & usable.series.str.startswith('Sentinel')).sum())}")
    # Coast type agreement and which source wins.
    frames = [pd.read_csv(ROOT / "outputs" / "coast_type" / f"{s}_coast_type.csv").assign(sector=STEMS[s]) for s in STEMS]
    C = pd.concat(frames)
    C["ispra"] = C["ispra"].fillna("not covered")
    cm = pd.crosstab(C["ispra"], C["imagery"].fillna("no data"), margins=True)
    cm.to_csv(OUT / "coast_type_confusion.csv")
    say("ISPRA 2006 class (rows) vs Sentinel-2 spectral rule (columns), all transects:")
    say(cm.to_string())
    say("Final class source: " + C["source"].value_counts().to_dict().__repr__())
    # Clear views per composite (median over the stored coastal blocks, pixels with >= 1 view).
    say("Clear views per pixel, median over the coastal zone:")
    rows = []
    for folder, sensor in (("composites", "Landsat"), ("composites_sentinel2", "Sentinel-2")):
        for p in sorted((ROOT / "data" / "processed" / folder).glob("*.tif")):
            stem, year = p.stem.split("_")[0], int(p.stem.split("_")[-1])
            with rasterio.open(p) as src:
                band = src.descriptions.index("clear_obs") + 1
                a = src.read(band, out_shape=(src.height // 4, src.width // 4))
                tags = src.tags()
            a = a[a > 0]
            rows.append({"sector": STEMS[stem], "sensor": sensor, "satellite": tags.get("sensor"), "year": year,
                         "scenes": int(tags.get("scenes_used", 0)), "median_clear_views": float(np.median(a)),
                         "p10": float(np.percentile(a, 10))})
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "clear_views.csv", index=False)
    say(cv.pivot_table(index="year", columns="sector", values="median_clear_views").to_string())
    # Supplementary tables.
    rows = []
    for (ser, sec), g in usable.groupby(["series", "sector"], sort=False):
        rows.append({"series": ser, "sector": sec, "n": len(g), "LRR": g.LRR.mean(), "WLR": g.WLR.mean(),
                     "EPR": g.EPR.mean(), "NSM": g.NSM.mean(), "SCE": g.SCE.mean()})
    pd.DataFrame(rows).round(2).to_csv(OUT / "supp_dsas_statistics.csv", index=False)
    m = usable.groupby(["sector", "municipality", "series"], sort=False).agg(
        n=("LRR", "size"), mean_LRR=("LRR", "mean"),
        ero=("robust", lambda c: 100 * (c == "erosion").mean()),
        acc=("robust", lambda c: 100 * (c == "accretion").mean())).reset_index()
    m.round(2).to_csv(OUT / "supp_municipalities.csv", index=False)


def main() -> None:
    usable = load_usable()
    checkpoints()
    all_pos = {}
    for stem in STEMS:
        all_pos[stem] = {"landsat": positions(stem, f"{stem}_shorelines.gpkg"),
                         "sentinel2": positions(stem, f"{stem}_shorelines_sentinel2.gpkg")}
        print(stem, len(all_pos[stem]["landsat"]), len(all_pos[stem]["sentinel2"]), flush=True)
    sensor_offsets(all_pos, usable)
    shared_error(all_pos, usable)
    variants(usable)
    detrended()
    leave_one_out(all_pos, usable)
    bookkeeping(usable)
    (OUT / "review_numbers.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
