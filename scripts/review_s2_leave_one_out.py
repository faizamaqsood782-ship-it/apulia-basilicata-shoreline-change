"""Leave-one-year-out sensitivity of the Sentinel-2 2016-2024 series (main method, significant shares).

2016 composites rest on few Level-2A scenes (5-42 clear views per pixel against 32-184 later), so the
2016 row is the one that matters. Output: outputs/review/leave_one_year_out_sentinel2.csv
"""
import numpy as np
import pandas as pd

from review_analyses import OUT, STEMS, drop_outliers, load_usable, positions
from transect_analysis import rates, trend_class


def main() -> None:
    usable = load_usable()
    U = usable[usable.series == "Sentinel-2 2016-2024"]
    frames = []
    for stem, sector in STEMS.items():
        P = positions(stem, f"{stem}_shorelines_sentinel2.gpkg").assign(sector=sector)
        frames.append(P.merge(U[["sector", "TransOrder"]], on=["sector", "TransOrder"]))
    P = pd.concat(frames)
    P = P.assign(key=P.sector + ":" + P.TransOrder.astype(str))
    P = P[~P.groupby("key")["multi"].transform("any")]
    P = drop_outliers(P.rename(columns={"TransOrder": "tid", "key": "TransOrder"}))
    rows = []
    for drop in [None] + list(range(2016, 2025)):
        Q = P if drop is None else P[P.year != drop]
        res = []
        for k, g in Q.groupby("TransOrder"):
            r = rates(g["t"].to_numpy(), g["pos"].to_numpy(), np.ones(len(g)), 0.95)
            res.append({"sector": g.sector.iloc[0], "LRR": r["LRR"], "cls": trend_class(r["LRR"], r["LCI"])})
        R = pd.DataFrame(res)
        ib = R[R.sector == "Ionian Basilicata"]
        ta = R[R.sector == "Taranto"]
        rows.append({"dropped": drop or "none", "n": len(R), "ero": 100 * (R.cls == "erosion").mean(),
                     "acc": 100 * (R.cls == "accretion").mean(), "mean_LRR": R.LRR.mean(),
                     "IB_mean": ib.LRR.mean(), "IB_ero": 100 * (ib.cls == "erosion").mean(),
                     "TA_mean": ta.LRR.mean()})
    t = pd.DataFrame(rows).round(2)
    t.to_csv(OUT / "leave_one_year_out_sentinel2.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
