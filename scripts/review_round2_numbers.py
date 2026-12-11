"""Round-2 review numbers: Table 3 checkpoint counts, line-based paired S2-Landsat scores, robust shares after removing the yearly shared shift, Taranto without 2016, Ionian Basilicata without 2021/2023.

Usage:  python scripts/review_round2_numbers.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_analyses import STEMS, drop_outliers, load_usable, positions  # noqa: E402
from transect_analysis import rates, trend_class  # noqa: E402

pd.set_option("display.width", 200)

# ---------------------------------------------------------------- TODO 1: n per method and coast type
d = pd.read_csv(ROOT / "outputs" / "paper" / "checkpoint_errors_long.csv")
print("== TODO 1: checkpoints with a land-water crossing, per method and coast type ==")
n = d.dropna(subset=["error_m"]).groupby(["method", "group"]).size().unstack()
n["all"] = n.sum(axis=1)
print(n)
print("All-column check (weighted from coast-type columns with these n):")
a = pd.read_csv(ROOT / "outputs" / "paper" / "accuracy_by_coast_type.csv").set_index(["group", "method"])
for m in ["Canny-Otsu", "NDWI-Otsu", "U-Net", "DeepLabV3+"]:
    x = d[(d.method == m)].dropna(subset=["error_m"])
    print(f"  {m:11s} All from rows: bias {x.error_m.mean():.1f} MAE {x.error_m.abs().mean():.1f} "
          f"<=30 {100*(x.error_m.abs()<=30).mean():.0f}  | table: bias {a.loc[('all', m), 'bias_m']} MAE {a.loc[('all', m), 'mae_m']}")

# ---------------------------------------------------------------- TODO 2: basis of the paired S2 - Landsat difference
print("\n== TODO 2: paired |S2 2019| - |Landsat 2018|, both scored on shoreline lines ==")
e = pd.read_csv(ROOT / "outputs" / "review" / "checkpoints_vector_errors.csv")
w = e.pivot_table(index=["key", "coast_type"], columns="method", values="error_m").reset_index()
for g in ["sandy", "rocky", "artificial", "all"]:
    sub = w if g == "all" else w[w.coast_type == g]
    sub = sub.dropna(subset=["Sentinel-2 2019", "Landsat 2018"])
    print(f"  {g:10s} n={len(sub)} Landsat-line MAE {sub['Landsat 2018'].abs().mean():.1f}  "
          f"S2 MAE {sub['Sentinel-2 2019'].abs().mean():.1f}  diff {(sub['Sentinel-2 2019'].abs()-sub['Landsat 2018'].abs()).mean():+.1f}")

# ---------------------------------------------------------------- Sentinel-2 positions (as review_s2_leave_one_out.py)
usable = load_usable()
U = usable[usable.series == "Sentinel-2 2016-2024"].copy()
frames = []
for stem, sector in STEMS.items():
    P = positions(stem, f"{stem}_shorelines_sentinel2.gpkg").assign(sector=sector)
    frames.append(P.merge(U[["sector", "TransOrder"]], on=["sector", "TransOrder"]))
P = pd.concat(frames)
P = P.assign(key=P.sector + ":" + P.TransOrder.astype(str))
P = P[~P.groupby("key")["multi"].transform("any")]
P = drop_outliers(P.rename(columns={"TransOrder": "tid", "key": "TransOrder"}))
U["key"] = U.sector + ":" + U.TransOrder.astype(str)
info = U.set_index("key")[["sector", "municipality", "coast_type", "robust", "LRR", "LRR_class"]]

# variant signs (all years), from the robust-class tables
var_frames = []
for stem, sector in STEMS.items():
    r = pd.read_csv(ROOT / "outputs" / "evaluation" / f"{stem}_sentinel2_robust_classes.csv")
    vcols = [c for c in r.columns if c.startswith(("eng_", "fixed_"))]
    r["key"] = sector + ":" + r.TransOrder.astype(str)
    r["vmin"], r["vmax"] = r[vcols].min(axis=1), r[vcols].max(axis=1)
    var_frames.append(r[["key", "vmin", "vmax"]])
V = pd.concat(var_frames).set_index("key")


def transect_rates(Q):
    out = {}
    for k, g in Q.groupby("TransOrder"):
        r = rates(g["t"].to_numpy(), g["pos"].to_numpy(), np.ones(len(g)), 0.95)
        out[k] = (r["LRR"], trend_class(r["LRR"], r["LCI"]))
    R = pd.DataFrame.from_dict(out, orient="index", columns=["LRR_new", "cls_new"])
    return R.join(info).join(V)


def robust_new(R):
    ero = (R.cls_new == "erosion") & (R.LRR_new < 0) & (R.vmax < 0)
    acc = (R.cls_new == "accretion") & (R.LRR_new > 0) & (R.vmin > 0)
    return np.where(ero, "erosion", np.where(acc, "accretion", "no significant change"))


R0 = transect_rates(P)
print("\nreproduction, all years: region mean", round(R0.LRR_new.mean(), 3), " IB mean",
      round(R0[R0.sector == "Ionian Basilicata"].LRR_new.mean(), 3))

# ---------------------------------------------------------------- TODO 5: IB without 2021 and 2023
print("\n== TODO 5: Ionian Basilicata main-method mean LRR ==")
for drop in [(), (2021,), (2023,), (2021, 2023)]:
    R = transect_rates(P[~P.year.isin(drop)])
    ib = R[R.sector == "Ionian Basilicata"]
    print(f"  without {drop or 'none'}: mean {ib.LRR_new.mean():+.2f}  median {ib.LRR_new.median():+.2f}  "
          f"sig erosion {100*(ib.cls_new=='erosion').mean():.1f}%  n={len(ib)}")

# ---------------------------------------------------------------- TODO 4: western Gulf of Taranto without 2016
print("\n== TODO 4: western Gulf of Taranto, accretion with and without 2016 ==")
R16 = transect_rates(P[P.year != 2016])
R16["robust_new"] = robust_new(R16)
R0["robust_new"] = robust_new(R0)
for m in ["Palagiano", "Castellaneta", "Massafra", "Ginosa"]:
    a0 = R0[(R0.sector == "Taranto") & (R0.municipality == m)]
    a1 = R16[(R16.sector == "Taranto") & (R16.municipality == m)]
    print(f"  {m:13s} n={len(a0)}  robust acc (paper column) {100*(a0.robust=='accretion').mean():.0f}%  "
          f"recomputed {100*(a0.robust_new=='accretion').mean():.0f}%  mean {a0.LRR_new.mean():+.2f} | "
          f"without 2016: sig acc {100*(a1.cls_new=='accretion').mean():.0f}%  robust acc {100*(a1.robust_new=='accretion').mean():.0f}%  "
          f"mean {a1.LRR_new.mean():+.2f}")
for lab, R in [("all years", R0), ("without 2016", R16)]:
    t = R[(R.sector == "Taranto") & R.municipality.isin(["Palagiano", "Castellaneta", "Massafra", "Ginosa"])]
    print(f"  four together, {lab}: n={len(t)} robust acc {100*(t.robust_new=='accretion').mean():.1f}%  "
          f"sig acc {100*(t.cls_new=='accretion').mean():.1f}%  mean {t.LRR_new.mean():+.2f}")

# ---------------------------------------------------------------- TODO 3: remove the shared yearly shift per sector and coast type
print("\n== TODO 3: robust shares after removing the yearly shared shift (per sector x coast type) ==")
Q = P.join(info[["sector", "coast_type"]].rename(columns={"sector": "sec"}), on="TransOrder")
Q["anom"] = Q.pos - Q.groupby("TransOrder")["pos"].transform("mean")
yr = Q.groupby(["sec", "coast_type", "year"]).agg(anom=("anom", "mean"), t=("t", "mean")).reset_index()
shift = []
for (s, c), g in yr.groupby(["sec", "coast_type"]):
    b = np.polyfit(g.t, g.anom, 1)
    shift.append(g.assign(shift=g.anom - np.polyval(b, g.t))[["sec", "coast_type", "year", "shift"]])
shift = pd.concat(shift)
print("  yearly shift SD by coast type (m):", shift.groupby("coast_type")["shift"].std().round(1).to_dict())
Q = Q.merge(shift, on=["sec", "coast_type", "year"])
Q["pos"] = Q.pos - Q["shift"]
R3 = transect_rates(Q)
R3["robust_new"] = robust_new(R3)
for ct in ["sandy", "rocky", "artificial", None]:
    a0 = R0 if ct is None else R0[R0.coast_type == ct]
    a3 = R3 if ct is None else R3[R3.coast_type == ct]
    print(f"  {ct or 'all':10s} n={len(a0)}  before: robust ero {100*(a0.robust_new=='erosion').mean():.1f}% "
          f"acc {100*(a0.robust_new=='accretion').mean():.1f}% (paper column ero {100*(a0.robust=='erosion').mean():.1f} "
          f"acc {100*(a0.robust=='accretion').mean():.1f}) | after: robust ero {100*(a3.robust_new=='erosion').mean():.1f}% "
          f"acc {100*(a3.robust_new=='accretion').mean():.1f}%  sig ero {100*(a3.cls_new=='erosion').mean():.1f}% "
          f"acc {100*(a3.cls_new=='accretion').mean():.1f}%")
for s in ["Ionian Basilicata", "Taranto"]:
    a0, a3 = R0[(R0.sector == s) & (R0.coast_type == "sandy")], R3[(R3.sector == s) & (R3.coast_type == "sandy")]
    print(f"  {s} sandy: before ero {100*(a0.robust_new=='erosion').mean():.1f} acc {100*(a0.robust_new=='accretion').mean():.1f} "
          f"| after ero {100*(a3.robust_new=='erosion').mean():.1f} acc {100*(a3.robust_new=='accretion').mean():.1f}")
