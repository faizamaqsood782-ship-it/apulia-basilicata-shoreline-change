"""Figures of the manuscript that are not regional change maps (those come from plot_change_map.py --paper).

Reads the tables written by paper_statistics.py and the threshold-check outputs.

Usage:
    python scripts/make_paper_figures.py
Output:
    outputs/paper/fig_study_area.png, fig_accuracy.png, fig_sensor_artefact.png, fig_threshold.png,
    fig_hotspots.png
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_change_map import graticule, scale_north

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "paper"
EVAL = ROOT / "outputs" / "evaluation"
CRS = "EPSG:32633"
SECTORS = ["foggia", "bat", "bari", "brindisi", "lecce", "taranto", "metaponto"]
NAMES = {"foggia": "Foggia", "bat": "BAT", "bari": "Bari", "brindisi": "Brindisi", "lecce": "Lecce",
         "taranto": "Taranto", "metaponto": "Ionian Basilicata"}
# Okabe-Ito, colour-blind safe
SECTOR_COLOUR = {"Foggia": "#0072B2", "BAT": "#E69F00", "Bari": "#009E73", "Brindisi": "#CC79A7",
                 "Lecce": "#56B4E9", "Taranto": "#D55E00", "Ionian Basilicata": "#000000"}
METHOD_COLOUR = {"Canny-Otsu": "#0b4f8a", "NDWI-Otsu": "#7fb2e0", "U-Net": "#e08214", "DeepLabV3+": "#8e5ea2"}
RED, GREEN, GREY = "#c62828", "#1f5fa8", "#9e9e9e"  # GREEN is blue: erosion/accretion stay distinct with colour-vision deficiency
W1, W2 = 6.9, 3.4  # full and half text width (inches)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})


def panel(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(OUT / name)


# ---------------------------------------------------------------- study area
GAUGES = {"Vieste": (16.177, 41.888), "Bari": (16.866, 41.138), "Otranto": (18.497, 40.147),
          "Taranto": (17.224, 40.475)}
# coast type of the transects (coast_type.py: ISPRA 2006 lithology, imagery where ISPRA has no class); Okabe-Ito
COAST_TYPE_COLOUR = {"sandy": "#E69F00", "rocky": "#5a4a3a", "artificial": "#CC79A7", "river": "#0072B2"}
COAST_TYPE_LABEL = {"sandy": "sandy coast", "rocky": "rocky coast", "artificial": "artificial coast (ports, defences)",
                    "river": "river mouth or channel"}
PORTS = {"Manfredonia": (6000, 0, "left"), "Barletta": (-5000, -6000, "right"),
         "Monopoli": (-5000, -6000, "right"), "Brindisi": (-4000, -7000, "right"), "Gallipoli": (-5000, 0, "right")}
WATER, WATER_TEXT = "#4f8fc6", "#1f4e79"
# river label: position along the longest OSM part (0-1, from its first vertex) and offset (m), alignment
RIVER_LABEL = {"Fortore": (0.55, 3000, 0, "left"), "Ofanto": (0.55, -2500, -3500, "right"),
               "Bradano": (0.5, 3000, 0, "left"), "Basento": (0.3, 0, 3500, "center"),
               "Cavone": (0.55, 0, 3000, "center"), "Agri": (0.7, 0, -3500, "center"),
               "Sinni": (0.5, 0, -3500, "center")}
RESERVOIR_LABEL = {"Occhito": (3500, 0, "left"), "San Giuliano": (4000, 2500, "left"),
                   "Pertusillo": (0, -4500, "center"), "Monte Cotugno": (-3000, -6500, "center")}


def study_area() -> None:
    bdir = ROOT / "data" / "raw" / "boundaries" / "istat_2026"
    regions = gpd.read_file(next(bdir.rglob("Reg*_WGS84.shp"))).to_crs(CRS)
    provinces = gpd.read_file(next(bdir.rglob("ProvCM*_WGS84.shp"))).to_crs(CRS)
    focus = regions[regions["COD_REG"].astype(int).isin([16, 17])]
    fig = plt.figure(figsize=(W1, 4.9))
    ax = fig.add_axes([0, 0, 1, 1])
    regions.plot(ax=ax, color="#f3f1ec", edgecolor="#c8c8c8", linewidth=0.3, zorder=0)
    focus.plot(ax=ax, color="#e9e4d8", edgecolor="#8c8c8c", linewidth=0.5, zorder=1)
    provinces[provinces["COD_REG"].astype(int).isin([16, 17])].boundary.plot(ax=ax, color="#b9b2a3", linewidth=0.3,
                                                                           zorder=1)
    # rivers, reservoirs and dams (OpenStreetMap, osm_hydro.py)
    hydro = ROOT / "data" / "processed" / "osm_hydro" / "hydro.gpkg"
    rivers = gpd.read_file(hydro, layer="rivers").to_crs(CRS)
    reservoirs = gpd.read_file(hydro, layer="reservoirs").to_crs(CRS)
    dams = gpd.read_file(hydro, layer="dams").to_crs(CRS)
    rivers.plot(ax=ax, color=WATER, linewidth=0.7, zorder=1.6)
    reservoirs.plot(ax=ax, color=WATER, edgecolor=WATER, linewidth=0.4, zorder=1.7)
    for _, r in rivers.iterrows():
        geom = max(getattr(r.geometry, "geoms", [r.geometry]), key=lambda g: g.length)
        frac, dx, dy, ha = RIVER_LABEL[r["name"]]
        p = geom.interpolate(frac, normalized=True)
        ax.text(p.x + dx, p.y + dy, r["name"], fontsize=6, style="italic", color=WATER_TEXT, ha=ha, va="center",
                zorder=2.5)
    for _, r in reservoirs.iterrows():
        c = r.geometry.representative_point()
        dx, dy, ha = RESERVOIR_LABEL[r["name"]]
        ax.text(c.x + dx, c.y + dy, r["name"], fontsize=5.8, color=WATER_TEXT, ha=ha, va="center", zorder=2.5)
    dp = dams.geometry.centroid
    ax.scatter(dp.x, dp.y, s=16, marker="D", c="#222222", edgecolors="white", linewidths=0.4, zorder=2.6)
    # label anchor = point on the sector's coast nearest to its centroid; offset in metres (dx, dy)
    label_xy = {"Foggia": (-15000, -30000), "BAT": (-8000, -40000), "Bari": (-20000, -35000),
                "Brindisi": (38000, -12000), "Lecce": (30000, 22000), "Taranto": (20000, 32000),
                "Ionian Basilicata": (42000, -24000)}
    ends = []
    for s in SECTORS:
        coast = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{s}_study_area.gpkg",
                              layer="reference_coastline").to_crs(CRS)
        name = NAMES[s]
        coast.plot(ax=ax, color="#9a9a9a", linewidth=1.0, zorder=2)
        line = coast.geometry.union_all()
        # coast type of each 100 m transect, drawn at its crossing with the reference coastline
        tr = gpd.read_file(ROOT / "outputs" / "dsas" / f"{s}_transects_python.gpkg", layer="transects").to_crs(CRS)
        ct = pd.read_csv(ROOT / "outputs" / "coast_type" / f"{s}_coast_type.csv")[["TransectID", "coast_type"]]
        tr = tr[["TransectID", "geometry"]].merge(ct, on="TransectID").sort_values("TransectID")
        xy = []
        for _, r in tr.iterrows():
            hit = r.geometry.intersection(line)
            pts = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Point"]
            if pts:
                p = min(pts, key=lambda q: q.distance(r.geometry.interpolate(0)))
                xy.append((p.x, p.y, r["coast_type"]))
        pts = pd.DataFrame(xy, columns=["x", "y", "type"])
        for k, (t, col) in enumerate(COAST_TYPE_COLOUR.items()):
            g = pts[pts["type"] == t]
            ax.scatter(g["x"], g["y"], s=5, c=col, marker="s", linewidths=0,
                       zorder=3 + 0.1 * k)
        for i, j in ((0, 12), (len(pts) - 1, len(pts) - 13)):  # sector end: tick across the coast
            x0, y0, x1, y1 = pts.x.iloc[i], pts.y.iloc[i], pts.x.iloc[j], pts.y.iloc[j]
            d = np.hypot(x1 - x0, y1 - y0) or 1.0
            nx, ny = -(y1 - y0) / d * 4500, (x1 - x0) / d * 4500
            if all(np.hypot(e[0][0] + e[0][1] - 2 * x0, e[1][0] + e[1][1] - 2 * y0) > 6000 for e in ends):
                ends.append(([x0 - nx, x0 + nx], [y0 - ny, y0 + ny]))  # one tick where two sectors meet
        c = line.interpolate(line.project(line.centroid))
        dx, dy = label_xy[name]
        km = coast.length.sum() / 1000
        ax.annotate(f"{name}\n{km:.0f} km", (c.x, c.y), (c.x + dx, c.y + dy), fontsize=7.5, ha="center", va="center",
                    color="#222222", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=0.6), zorder=6)
        cp = ROOT / "data" / "processed" / "checkpoints" / f"{s}_checkpoints.gpkg"
        if cp.exists():
            pts = gpd.read_file(cp)
            pts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["lon"], pts["lat"]), crs="EPSG:4326").to_crs(CRS)
            pts.plot(ax=ax, color="black", markersize=1.6, linewidth=0, zorder=4.5)
    for xs, ys in ends:
        ax.plot(xs, ys, color="black", lw=1.1, zorder=5, solid_capstyle="butt")
    g = gpd.GeoDataFrame({"name": list(GAUGES)}, geometry=gpd.points_from_xy(*zip(*GAUGES.values())),
                         crs="EPSG:4326").to_crs(CRS)
    g.plot(ax=ax, marker="^", color="#222222", markersize=38, zorder=5)
    for _, r in g.iterrows():
        dx, dy = (-1000, -11000) if r["name"] == "Taranto" else (6000, 4000)
        ax.text(r.geometry.x + dx, r.geometry.y + dy, r["name"], fontsize=7, style="italic", zorder=6,
                ha="center" if r["name"] == "Taranto" else "left")
    # main ports: point of the coast nearest to the municipality's centroid (ISTAT 2026)
    com = gpd.read_file(next(bdir.rglob("Com*_WGS84.shp"))).to_crs(CRS)
    allcoast = gpd.GeoSeries(pd.concat([gpd.read_file(ROOT / "data" / "processed" / "study_area" /
                                                      f"{s}_study_area.gpkg", layer="reference_coastline")
                                        .to_crs(CRS).geometry for s in SECTORS]), crs=CRS).union_all()
    for town, (dx, dy, ha) in PORTS.items():
        c = com.loc[com["COMUNE"] == town].geometry.union_all().centroid
        p = allcoast.interpolate(allcoast.project(c))
        ax.plot(p.x, p.y, marker="s", ms=4.2, mfc="white", mec="black", mew=0.8, zorder=5.5)
        ax.text(p.x + dx, p.y + dy, town, fontsize=6.5, ha=ha, va="center", color="#333333", zorder=6)
    xmin, ymin, xmax, ymax = focus.total_bounds
    ax.set_xlim(xmin - 5000, xmax + 12000)
    ax.set_ylim(allcoast.bounds[1] - 9000, ymax + 8000)  # down to Santa Maria di Leuca and Nova Siri
    ax.set_aspect("equal")
    ax.set_facecolor("#dfeaf2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_visible(True)
    graticule(ax)
    ax.text(0.55, 0.78, "Adriatic Sea", transform=ax.transAxes, fontsize=9, style="italic", color="#4a6a85")
    ax.text(0.60, 0.17, "Ionian Sea", transform=ax.transAxes, fontsize=9, style="italic", color="#4a6a85")
    scale_north(ax, 0.38, 0.90)
    handles = [Line2D([], [], marker="s", color="none", markerfacecolor=c, markeredgewidth=0, markersize=6,
                      label=COAST_TYPE_LABEL[t]) for t, c in COAST_TYPE_COLOUR.items()]
    handles += [Line2D([], [], color="black", lw=1.1, marker="|", markersize=0, label="sector limit"),
                Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor="black",
                       markersize=4.2, label="main port"),
                Line2D([], [], marker="o", color="none", markerfacecolor="black", markeredgewidth=0, markersize=2.5,
                       label="orthophoto checkpoint (n = 350)"),
                Line2D([], [], marker="^", color="none", markerfacecolor="#222222", markersize=6,
                       label="ISPRA tide gauge"),
                Line2D([], [], color=WATER, lw=0.9, label="river"),
                Line2D([], [], marker="D", color="none", markerfacecolor="#222222", markeredgecolor="white",
                       markersize=4, label="dam and reservoir")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.695), frameon=True, framealpha=0.95,
              fontsize=6.5, labelspacing=0.3)
    iax = fig.add_axes([0.73, 0.70, 0.25, 0.28])
    italy = regions.dissolve()
    italy.plot(ax=iax, color="#e9e4d8", edgecolor="#8c8c8c", linewidth=0.3)
    focus.plot(ax=iax, color="#9a8f78", linewidth=0)
    iax.set_xticks([])
    iax.set_yticks([])
    iax.set_xlabel("")
    iax.set_ylabel("")
    iax.set_facecolor("#dfeaf2")
    for sp in iax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    save(fig, "fig_study_area.png")


# ---------------------------------------------------------------- accuracy
def accuracy() -> None:
    e = pd.read_csv(OUT / "checkpoint_errors_long.csv")
    boot = pd.read_csv(OUT / "accuracy_paired_bootstrap.csv")
    methods = list(METHOD_COLOUR)
    groups = ["sandy", "rocky", "artificial"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W1, 3.15), gridspec_kw={"width_ratios": [1.55, 1]})
    rng = np.random.default_rng(1)
    pos = []
    for gi, grp in enumerate(groups):
        for mi, m in enumerate(methods):
            x = gi * 5 + mi
            v = e[(e["group"] == grp) & (e["method"] == m)]["error_m"].dropna().to_numpy()
            ax.boxplot([v], positions=[x], widths=0.7, whis=(10, 90), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=METHOD_COLOUR[m], alpha=0.35, edgecolor=METHOD_COLOUR[m], lw=0.7),
                       medianprops=dict(color=METHOD_COLOUR[m], lw=1.4),
                       whiskerprops=dict(color=METHOD_COLOUR[m], lw=0.7), capprops=dict(color=METHOD_COLOUR[m], lw=0.7))
            ax.scatter(x + rng.uniform(-0.25, 0.25, v.size), np.clip(v, -90, 190), s=1.5, color=METHOD_COLOUR[m],
                       alpha=0.5, lw=0, zorder=3)
            pos.append(x)
        n = e[(e["group"] == grp)].drop_duplicates(["sector", "checkpoint"]).shape[0]
        ax.text(gi * 5 + 1.5, 195, f"{grp}\n(n = {n})", ha="center", va="top", fontsize=7.5)
    ax.axhspan(-30, 30, color="#eeeeee", zorder=0)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-90, 200)
    ax.set_xticks([])
    ax.set_xlim(-0.8, 13.8)
    ax.set_ylabel("Signed error, map minus photo waterline (m)\n(positive = seaward)")
    ax.legend(handles=[Patch(facecolor=METHOD_COLOUR[m], alpha=0.6, label=m) for m in methods], loc="lower left",
              ncol=2, frameon=False, bbox_to_anchor=(0.0, -0.02))
    panel(ax, "a")

    order = [("sandy", "Sandy"), ("rocky", "Rocky"), ("artificial", "Artificial"), ("all", "All")]
    comps = [("U-Net", "U-Net"), ("DeepLabV3+", "DeepLabV3+"), ("NDWI-Otsu", "NDWI-Otsu")]
    y = 0
    ticks, labels = [], []
    for grp, gname in order:
        for k, (c, cname) in enumerate(comps):
            r = boot[(boot["group"] == grp) & (boot["comparison"] == f"Canny-Otsu minus {c}")].iloc[0]
            yy = y - k * 0.8
            clear = r["ci_high_m"] < 0 or r["ci_low_m"] > 0  # filled marker: the 95% CI does not touch 0
            bx.errorbar(r["mean_diff_m"], yy, xerr=[[r["mean_diff_m"] - r["ci_low_m"]], [r["ci_high_m"] - r["mean_diff_m"]]],
                        fmt="o", color=METHOD_COLOUR[c], ms=3.8, lw=1, capsize=1.5,
                        mfc=METHOD_COLOUR[c] if clear else "white", mew=1, zorder=3)
        ticks.append(y - 0.8)
        labels.append(gname)
        y -= 3.2
    # Shaded halves say who is better; the zero line means "no difference".
    bx.axvspan(-19, 0, color="#e8f3ec", zorder=0)
    bx.axvspan(0, 9, color="#f6f6f6", zorder=0)
    bx.axvline(0, color="black", lw=0.8, zorder=1)
    bx.text(-18.4, 1.25, "\u2190 Canny-Otsu better", ha="left", va="center", fontsize=6.5, color="#1b7837",
            fontweight="bold")
    bx.text(8.6, 1.25, "other\nbetter \u2192", ha="right", va="center", fontsize=6.5, color="#555555")
    bx.set_yticks(ticks)
    bx.set_yticklabels(labels)
    bx.set_xticks([-15, -10, -5, 0, 5])
    bx.set_xticklabels(["\u221215", "\u221210", "\u22125", "0\n(no difference)", "5"])
    bx.set_xlabel("Canny-Otsu error minus other method's error (m)")
    bx.set_ylim(y + 0.9, 1.8)
    handles = [Line2D([], [], marker="o", color=METHOD_COLOUR[c], lw=1, ms=3.5, label=f"vs {c}") for c, _ in comps]
    colours = bx.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.39), ncol=3, frameon=False,
                        fontsize=6.5, handlelength=1.2, columnspacing=0.8)
    bx.add_artist(colours)
    # Second, separate key for the marker shape (grey, so it is not read as a fourth comparison).
    shapes = [Line2D([], [], marker="o", color="#777777", lw=0, ms=3.8, label="filled dot: clear difference"),
              Line2D([], [], marker="o", color="#777777", mfc="white", lw=0, ms=3.8,
                     label="open dot: tie (bar touches 0)")]
    bx.legend(handles=shapes, loc="upper center", bbox_to_anchor=(0.45, -0.49), ncol=2, frameon=False, fontsize=6.5,
              handlelength=0.8, columnspacing=1.2, labelcolor="#444444")
    bx.set_xlim(-19, 9)
    panel(bx, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_accuracy.png")


# ---------------------------------------------------------------- sensor artefact
def sensor_artefact() -> None:
    rates = pd.read_csv(ROOT / "outputs" / "regional" / "rates_by_sector.csv")
    rates["sector"] = rates["sector"].replace({"Matera (Ionian Basilicata)": "Ionian Basilicata"})
    region = pd.read_csv(ROOT / "outputs" / "regional" / "rates_region.csv")
    series = [("Landsat 1990-2024 (crosses sensor change)", "Landsat 1990-2024\n(crosses TM/ETM+ to OLI)", "#7b3294"),
              ("Landsat 5/7 1990-2009", "Landsat 5/7 1990-2009", "#a6611a"),
              ("Landsat 8/9 2014-2024", "Landsat 8/9 2014-2024", "#80cdc1"),
              ("Sentinel-2 2016-2024", "Sentinel-2 2016-2024", "#018571")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W1, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    names = [NAMES[s] for s in SECTORS] + ["Region"]

    def share(key: str, n: str) -> float:
        if n == "Region":
            return region[region["series"] == key]["pct_accretion"].iloc[0]
        return rates[(rates["series"] == key) & (rates["sector"] == n)]["pct_accretion"].iloc[0]

    # The record that crosses the sensor change is a bar; the three single-sensor series are markers near zero.
    key, lab, col = series[0]
    y = np.arange(len(names))
    vals = [share(key, n) for n in names]
    ax.barh(y, vals, height=0.55, color=col, alpha=0.85, label="Landsat 1990-2024 (crosses sensor change)")
    for yy, v in zip(y, vals):
        ax.text(v + 0.6, yy, f"{v:.1f}", va="center", fontsize=6.5, color=col)
    markers = {"Landsat 5/7 1990-2009": "o", "Landsat 8/9 2014-2024": "s", "Sentinel-2 2016-2024": "D"}
    for key, lab, col in series[1:]:
        ax.plot([share(key, n) for n in names], y, markers[key], color=col, ms=4.2, mec="white", mew=0.4,
                label=f"{lab} (single sensor)", zorder=4)
    ax.axhline(len(names) - 1.5, color="#bbbbbb", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    ax.set_xlabel("Transects with significant accretion (%)")
    ax.set_title("False accretion appears only when the series\ncrosses the TM/ETM+ to OLI change", loc="left",
                 fontsize=7.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2, frameon=False, fontsize=6.8,
              handletextpad=0.4, columnspacing=1.0)
    panel(ax, "a")

    off = pd.read_csv(ROOT / "outputs" / "engine" / "metaponto" / "sensor_offsets.csv")
    off = off[off["sensor"] != "sentinel_2"].copy()
    lab = {"landsat_5": "L5\nTM", "landsat_7": "L7\nETM+", "landsat_8": "L8\nOLI", "landsat_9": "L9\nOLI-2"}
    off = off.set_index("sensor").loc[["landsat_5", "landsat_7", "landsat_8", "landsat_9"]]
    bx.bar(range(4), off["offset_vs_s2_m"], color=["#a6611a", "#a6611a", "#80cdc1", "#80cdc1"], width=0.6)
    for i, (_, r) in enumerate(off.iterrows()):
        bx.text(i, r["offset_vs_s2_m"] - 0.6, f"{r['offset_vs_s2_m']:.1f} m\n({int(r['pairs']):,})", ha="center",
                va="top", fontsize=6.0)
    bx.set_xticks(range(4))
    bx.set_xticklabels([lab[s] for s in off.index])
    bx.axhline(0, color="black", lw=0.8)
    bx.text(3.45, 0.4, "Sentinel-2 shoreline", ha="right", va="bottom", fontsize=6.5)
    bx.annotate("landward", xy=(-0.55, -12), xytext=(-0.55, -3), ha="center", va="bottom", fontsize=6.5,
                color="#555555", rotation=90, arrowprops=dict(arrowstyle="->", color="#555555", lw=0.6))
    bx.set_xlim(-0.8, 3.5)
    bx.set_ylim(-23, 3)
    bx.set_ylabel("Offset from the Sentinel-2 shoreline\nof the same month (m)")
    bx.set_xlabel("Landsat sensor (paired transect-months in brackets)", fontsize=7)
    bx.set_title("Ionian Basilicata: Landsat shorelines lie\nlandward of Sentinel-2", loc="left", fontsize=7.8)
    panel(bx, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_sensor_artefact.png")


# ---------------------------------------------------------------- threshold sensitivity
def threshold() -> None:
    thr = pd.read_csv(OUT / "yearly_thresholds.csv")
    sens = pd.read_csv(ROOT / "outputs" / "regional" / "threshold_sensitivity_by_sector.csv")
    sens["sector"] = sens["sector"].replace({"Matera (Ionian Basilicata)": "Ionian Basilicata"})
    fig = plt.figure(figsize=(W1, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.45, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    s2 = thr[thr["series"] == "Sentinel-2"]
    dips = (2021, 2023)  # the two lowest Ionian Basilicata thresholds
    for d in dips:
        ax.axvspan(d - 0.35, d + 0.35, color="#e8e8e8", zorder=0)
    for name in [NAMES[s] for s in SECTORS]:
        g = s2[s2["sector"] == name]
        ib = name == "Ionian Basilicata"
        ax.plot(g["year"], g["threshold"], marker="o", ms=2.8 if ib else 2.2, lw=1.8 if ib else 0.9,
                color=SECTOR_COLOUR[name], label=name, zorder=3 if ib else 2)
    ax.set_ylabel("Otsu NDWI threshold")
    ax.set_xlabel("Composite year (Sentinel-2)")
    ax.legend(ncol=2, frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, -0.02))
    ax.set_ylim(-0.24, 0.07)
    ax.set_title("The automatic threshold changes every year", loc="left", fontsize=7.8)
    panel(ax, "a")

    bx = fig.add_subplot(gs[0, 1])
    chk = pd.read_csv(EVAL / "metaponto_sentinel2_all_threshold_check.csv")
    for d in dips:
        bx.axvspan(d - 0.35, d + 0.35, color="#e8e8e8", zorder=0)
    fixed = ["fixed_-0.10", "fixed_-0.05", "fixed_+0.00", "fixed_+0.03"]
    for k, v in enumerate(fixed):
        g = chk[chk["variant"] == v]
        bx.plot(g["year"], g["median_position_vs_first_m"], color="#4a90c9", lw=0.9, marker="o", ms=1.8,
                label="fixed thresholds (4 variants)" if k == 0 else None, zorder=2)
    for v, lab, ls in [("eng_sector", "seeded topology", "--"), ("eng_local", "seeded, local threshold", ":")]:
        g = chk[chk["variant"] == v]
        bx.plot(g["year"], g["median_position_vs_first_m"], color="#888888", lw=1.0, ls=ls, label=lab, zorder=3)
    g = chk[chk["variant"] == "sector"]
    bx.plot(g["year"], g["median_position_vs_first_m"], color="black", lw=2.0, marker="o", ms=3,
            label="main method (yearly threshold)", zorder=4)
    for d in dips:
        y = g.loc[g["year"] == d, "median_position_vs_first_m"].iloc[0]
        bx.text(d, y - 1.6, str(d), ha="center", va="top", fontsize=6.5)
    bx.set_ylabel("Median shoreline position\nrelative to 2016 (m)")
    bx.set_xlabel("Composite year (Ionian Basilicata, Sentinel-2)")
    bx.legend(frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(0, -0.03))
    bx.set_ylim(-38, 6)
    bx.set_title("Shoreline dips follow the low-threshold years\n(grey bands); fixed thresholds show no dips",
                 loc="left", fontsize=7.8)
    panel(bx, "b")

    cx = fig.add_subplot(gs[1, :])
    order = [NAMES[s] for s in SECTORS]
    for k in range(len(order)):  # light band behind every other sector so each pair reads as one group
        if k % 2 == 0:
            cx.axvspan(k - 0.5, k + 0.5, color="#f2f2f2", zorder=0, lw=0)
    for k, (ser, col, mk, lab) in enumerate([("Landsat 5/7 1990-2009", "#a6611a", "s", "Landsat 5/7, 1990-2009"),
                                             ("Sentinel-2 2016-2024", "#018571", "o", "Sentinel-2, 2016-2024")]):
        g = sens[sens["series"] == ser].set_index("sector").loc[order]
        x = np.arange(len(order)) + (k - 0.5) * 0.36
        lo, hi, main = g["mean_LRR_min_variant"], g["mean_LRR_max_variant"], g["mean_LRR_main"]
        # the main method can lie outside the variant range (Ionian Basilicata), so bar and symbol are drawn apart
        cx.vlines(x, lo, hi, color=col, lw=1.6, zorder=2)
        cx.plot(np.r_[x, x], np.r_[lo, hi], "_", color=col, ms=6, mew=1.2, zorder=2)
        cx.plot(x, main, mk, color=col, ms=5, mec="white", mew=0.5, label=lab, zorder=3)
    cx.axhline(0, color="black", lw=0.6, zorder=1)
    cx.set_xlim(-0.5, len(order) - 0.5)
    cx.set_xticks(range(len(order)))
    cx.set_xticklabels(order)
    cx.set_ylabel("Sector mean LRR (m yr$^{-1}$)")
    handles, labels = cx.get_legend_handles_labels()
    handles += [Line2D([], [], color="#666666", lw=1.4, marker="_", ms=7, mew=1.2)]
    labels += ["range across the 7 threshold variants\n(symbol: main method)"]
    cx.legend(handles, labels, frameon=False, loc="lower left", ncol=1, fontsize=6.6, handletextpad=0.5)
    cx.set_ylim(-2.15, 0.55)
    cx.set_title("Sector mean rates under the main method and the seven threshold variants", loc="left",
                 fontsize=7.8)
    panel(cx, "c")
    save(fig, "fig_threshold.png")


# ---------------------------------------------------------------- hotspots and coast type
def hotspots() -> None:
    muni = pd.read_csv(ROOT / "outputs" / "regional" / "threshold_sensitivity_by_municipality.csv")
    muni["sector"] = muni["sector"].replace({"Matera (Ionian Basilicata)": "Ionian Basilicata"})
    m = muni[(muni["series"] == "Sentinel-2 2016-2024") & (muni["transects"] >= 20)].copy()
    m = m[(m["mean_LRR_main"].abs() >= 0.35) | (m["pct_erosion_robust"] >= 15) | (m["pct_accretion_robust"] >= 15)]
    m = m.sort_values("mean_LRR_main")
    lt = pd.read_csv(OUT / "usable_transects_long.csv")
    fig = plt.figure(figsize=(W1, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=1.0)
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(m))
    cols = ax.get_yaxis_transform()  # x in axes fraction, y in data units
    for yy, (_, r) in zip(y, m.iterrows()):
        col = SECTOR_COLOUR[r["sector"]]
        ax.hlines(yy, r["mean_LRR_min_variant"], r["mean_LRR_max_variant"], color=col, lw=3.5, alpha=0.35)
        ax.plot(r["mean_LRR_main"], yy, "o", color=col, ms=4)
        ax.text(1.07, yy, f"{r['pct_erosion_robust']:.0f}", transform=cols, va="center", ha="center", fontsize=6.5,
                color=RED, clip_on=False)
        ax.text(1.24, yy, f"{r['pct_accretion_robust']:.0f}", transform=cols, va="center", ha="center",
                fontsize=6.5, color=GREEN, clip_on=False)
    top = len(m) - 0.4
    ax.text(1.155, top + 1.3, "robust share (%)", transform=cols, ha="center", va="bottom", fontsize=6.2,
            clip_on=False)
    ax.text(1.07, top, "ero.", transform=cols, ha="center", va="bottom", fontsize=6.2, color=RED, clip_on=False)
    ax.text(1.24, top, "acc.", transform=cols, ha="center", va="bottom", fontsize=6.2, color=GREEN, clip_on=False)
    split = (m["mean_LRR_main"] < 0).sum() - 0.5  # between net-eroding and net-accreting municipalities
    ax.axhline(split, color="#999999", lw=0.6, ls="--")
    ax.text(-3.5, split + 0.25, "net accretion \u2191", fontsize=6.2, color=GREEN, va="bottom")
    ax.text(-3.5, split - 0.25, "net erosion \u2193", fontsize=6.2, color=RED, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['municipality']} ({int(r['transects'])})" for _, r in m.iterrows()], fontsize=6.8)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlim(-3.6, 3.1)
    ax.set_ylim(-0.7, len(m) - 0.3)
    ax.set_xlabel("Municipal mean LRR 2016-2024 (m yr$^{-1}$)")
    sector_handles = [Line2D([], [], marker="o", color=SECTOR_COLOUR[n], lw=0, ms=4, label=n)
                      for n in SECTOR_COLOUR if n in set(m["sector"])]
    key_handles = [Line2D([], [], marker="o", color="#666666", lw=0, ms=4, label="main method"),
                   Line2D([], [], color="#666666", lw=3.5, alpha=0.35, label="range over 7 variants")]
    ax.legend(handles=sector_handles + key_handles, frameon=False, fontsize=6.3, loc="upper center",
              bbox_to_anchor=(0.5, -0.09), ncol=3, labelspacing=0.3, columnspacing=1.0)
    ax.set_title("Municipalities with the largest rates (Sentinel-2)", loc="left", fontsize=7.8, pad=24)
    panel(ax, "a")

    bx = fig.add_subplot(gs[0, 1])
    types = ["sandy", "rocky", "artificial"]
    ser = [("Landsat 5/7 1990-2009", "#a6611a"), ("Sentinel-2 2016-2024", "#018571")]
    for ti, t in enumerate(types):
        for k, (s, col) in enumerate(ser):
            v = lt[(lt["series"] == s) & (lt["coast_type"] == t)]["LRR"].dropna()
            x = ti + (k - 0.5) * 0.46
            bx.boxplot([v], positions=[x], widths=0.34, whis=(10, 90), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col, lw=0.7),
                       medianprops=dict(color=col, lw=1.4), whiskerprops=dict(color=col, lw=0.7),
                       capprops=dict(color=col, lw=0.7))
            g = lt[(lt["series"] == s) & (lt["coast_type"] == t)]
            ero = 100 * (g["robust"] == "erosion").mean()
            acc = 100 * (g["robust"] == "accretion").mean()
            # numbers in the series colour, directly above / below their own box
            bx.text(x, -2.55, f"{ero:.1f}", ha="center", fontsize=6.0, color=col, fontweight="bold")
            bx.text(x, 1.95, f"{acc:.1f}", ha="center", fontsize=6.0, color=col, fontweight="bold")
    bx.axhline(0, color="black", lw=0.6)
    bx.set_xticks(range(3))
    bx.set_xticklabels(types)
    bx.set_xlim(-0.75, 2.75)
    bx.set_ylim(-3.0, 3.0)
    bx.set_ylabel("Transect LRR (m yr$^{-1}$)")
    bx.legend(handles=[Patch(facecolor=c, alpha=0.5, label=s) for s, c in ser], frameon=False, fontsize=6.5,
              loc="upper left", bbox_to_anchor=(0, 1.0))
    bx.text(-0.7, 2.25, "robust accretion (% of transects):", ha="left", fontsize=6.3, color=GREEN)
    bx.text(-0.7, -2.25, "robust erosion (% of transects):", ha="left", fontsize=6.3, color=RED)
    bx.set_title("Rates by coast type\n(box: 25-75%; whiskers: 10-90%)", loc="left", fontsize=7.8)
    panel(bx, "b")
    save(fig, "fig_hotspots.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    study_area()
    accuracy()
    sensor_artefact()
    threshold()
    hotspots()


if __name__ == "__main__":
    main()
