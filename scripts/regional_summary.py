"""Regional summary of shoreline change rates for all sectors and series (Canny-Otsu shorelines).

Reads, per sector, the by-municipality rate tables written by rates_on_dsas_transects.py (and, for
Bari, dsas_rates_from_project.py) and the per-transect rate layers, then writes:
    outputs/regional/rates_by_sector.csv        one row per sector and series
    outputs/regional/rates_by_municipality.csv  one row per municipality and series
    outputs/figures/regional_rates_map.png      transect rates along the whole coast (one series)
    outputs/figures/regional_rates_by_sector.png
Usage:
    python scripts/regional_summary.py --sectors foggia bat bari brindisi lecce taranto metaponto
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
SERIES = {  # label: file tag of rates_on_dsas_transects.py ("dsas" = all 8 Landsat years)
    "Landsat 1990-2024 (crosses sensor change)": "dsas",
    "Landsat 5/7 1990-2009": "landsat_1990_2009",
    "Landsat 8/9 2014-2024": "landsat_2014_2024",
    "Sentinel-2 2016-2024": "sentinel2",
}
SECTOR_NAMES = {"foggia": "Foggia", "bat": "BAT", "bari": "Bari", "brindisi": "Brindisi", "lecce": "Lecce",
                "taranto": "Taranto", "metaponto": "Matera (Ionian Basilicata)"}


def read_series(sector: str, tag: str) -> pd.DataFrame | None:
    path = ROOT / "outputs" / "dsas" / f"{sector}_{tag}_rates_by_municipality.csv"
    if not path.exists():
        return None
    return pd.read_csv(path).rename(columns={"Unnamed: 0": "municipality"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sectors", nargs="+", required=True)
    parser.add_argument("--map-series", default="sentinel2", help="file tag of the series drawn on the map")
    args = parser.parse_args()
    out_dir = ROOT / "outputs" / "regional"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, mun_rows = [], []
    for sector in args.sectors:
        for label, tag in SERIES.items():
            table = read_series(sector, tag)
            if table is None:
                continue
            for _, r in table.iterrows():
                rec = {"sector": SECTOR_NAMES.get(sector, sector), "series": label, **r.to_dict()}
                (rows if r["municipality"] == "All" else mun_rows).append(rec)
    by_sector = pd.DataFrame(rows).drop(columns="municipality")
    by_mun = pd.DataFrame(mun_rows)
    by_sector.to_csv(out_dir / "rates_by_sector.csv", index=False)
    by_mun.to_csv(out_dir / "rates_by_municipality.csv", index=False)

    # whole region per series, transect-weighted
    region = (pd.DataFrame(rows).assign(w=lambda d: d["transects"])
              .groupby("series").apply(lambda d: pd.Series({
                  "transects": d["w"].sum(),
                  "mean_LRR": np.average(d["mean_LRR"], weights=d["w"]),
                  "pct_erosion": np.average(d["pct_erosion"], weights=d["w"]),
                  "pct_accretion": np.average(d["pct_accretion"], weights=d["w"]),
                  "pct_no_change": np.average(d["pct_no_change"], weights=d["w"])})).round(2))
    region.to_csv(out_dir / "rates_region.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(by_sector[["sector", "series", "transects", "mean_LRR", "mean_NSM", "pct_erosion", "pct_no_change",
                         "pct_accretion"]].to_string(index=False))
        print(region.to_string())

    # map of one series along the whole coast
    frames = []
    for sector in args.sectors:
        p = ROOT / "outputs" / "dsas" / f"{sector}_{args.map_series}_rates.gpkg"
        if p.exists():
            frames.append(gpd.read_file(p, layer="rates").assign(sector=sector))
    if frames:
        g = pd.concat(frames)
        g = gpd.GeoDataFrame(g, geometry=g.geometry.interpolate(0.6, normalized=True), crs=frames[0].crs)
        usable = g[(g["ShrCount"] >= 3) & ~g["flag_structure"].astype(bool)]
        fig, ax = plt.subplots(figsize=(11, 10))
        for sector in args.sectors:
            p = ROOT / "data" / "processed" / "study_area" / f"{sector}_study_area.gpkg"
            gpd.read_file(p, layer="municipalities").boundary.plot(ax=ax, color="#d9d9d9", linewidth=0.3)
        g[g["flag_structure"].astype(bool)].plot(ax=ax, color="#9e9e9e", markersize=2, label="port, structure or river mouth")
        sc = ax.scatter(usable.geometry.x, usable.geometry.y, c=usable["LRR"].clip(-3, 3), cmap="RdBu",
                        norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3), s=4)
        fig.colorbar(sc, ax=ax, shrink=0.6, label="LRR (m/yr), + = seaward")
        label = next((k for k, v in SERIES.items() if v == args.map_series), args.map_series)
        ax.set_title(f"Shoreline change rate, {label}, 100 m transects")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(ROOT / "outputs" / "figures" / "regional_rates_map.png", dpi=120)

    # sector bars: share of eroding / stable / accreting per series
    fig, axes = plt.subplots(1, len(SERIES), figsize=(17, 5.5), sharey=True)
    order = [SECTOR_NAMES.get(s, s) for s in args.sectors]
    colours = {"pct_erosion": "#c0392b", "pct_no_change": "#bdbdbd", "pct_accretion": "#2471a3"}
    for ax, label in zip(axes, SERIES):
        d = by_sector[by_sector["series"] == label].set_index("sector").reindex(order)
        left = np.zeros(len(d))
        for col, colour in colours.items():
            ax.barh(range(len(d)), d[col].fillna(0), left=left, color=colour,
                    label=col.replace("pct_", "").replace("_", " "))
            left += d[col].fillna(0).to_numpy()
        ax.set_yticks(range(len(d)), order)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("% of transects")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "figures" / "regional_rates_by_sector.png", dpi=110)
    print("figures saved")


if __name__ == "__main__":
    main()
