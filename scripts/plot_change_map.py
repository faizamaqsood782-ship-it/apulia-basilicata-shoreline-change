"""Regional map of shoreline change: red = erosion, green = accretion, line width = rate.

Each 100 m transect colours the stretch of the ISTAT coastline it crosses (half-way to its
neighbours). Only rates significant at 95% (LRR beyond its confidence interval) are coloured;
other usable transects are drawn thin grey, transects at ports, structures and river mouths dark grey.

Usage:
    python scripts/plot_change_map.py --series landsat_1990_2009 \
        --sectors foggia bat bari brindisi lecce taranto metaponto
Output:
    outputs/figures/change_map_{series}.png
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
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from shapely.ops import linemerge

ROOT = Path(__file__).resolve().parents[1]
CRS = "EPSG:32633"
# Red/blue instead of red/green so that erosion and accretion stay distinct with colour-vision deficiency.
RED, GREEN, GREY, DARK = "#c62828", "#1f5fa8", "#c8c8c8", "#7a7a7a"


def graticule(ax, step: float = 1.0, color: str = "#8796a3", labels: bool = True) -> None:
    """Dashed meridians and parallels every `step` degrees, labelled on the left and bottom edges."""
    from pyproj import Transformer
    fwd = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    lons, lats = inv.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    xt, xl, yt, yl = [], [], [], []
    for lon in np.arange(np.ceil(min(lons) / step) * step, max(lons) + 1e-9, step):
        lat = np.linspace(min(lats) - 1, max(lats) + 1, 200)
        x, y = fwd.transform(np.full_like(lat, lon), lat)
        ax.plot(x, y, color=color, lw=0.35, ls=(0, (4, 3)), zorder=1.5)
        xb = float(np.interp(y0, y, x))
        if x0 < xb < x1:
            xt.append(xb)
            xl.append(f"{lon:.0f}°E")
    for lat in np.arange(np.ceil(min(lats) / step) * step, max(lats) + 1e-9, step):
        lon = np.linspace(min(lons) - 1, max(lons) + 1, 200)
        x, y = fwd.transform(lon, np.full_like(lon, lat))
        ax.plot(x, y, color=color, lw=0.35, ls=(0, (4, 3)), zorder=1.5)
        yb = float(np.interp(x0, x, y))
        if y0 < yb < y1:
            yt.append(yb)
            yl.append(f"{lat:.0f}°N")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    if labels:
        ax.set_xticks(xt)
        ax.set_xticklabels(xl, fontsize=6.5)
        ax.set_yticks(yt)
        ax.set_yticklabels(yl, fontsize=6.5, rotation=90, va="center")
        ax.tick_params(length=2, pad=1.5, width=0.5)


def scale_north(ax, fx: float, fy: float, km: int = 50, fontsize: float = 7, north: bool = True) -> None:
    """Scale bar of `km` starting at axes fraction (fx, fy), with a north arrow to its right."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xs, ys = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
    ax.plot([xs, xs + km * 1000], [ys, ys], color="black", lw=2, solid_capstyle="butt", zorder=6)
    ax.plot([xs, xs + km * 500], [ys, ys], color="white", lw=0.8, solid_capstyle="butt", zorder=7)
    ax.text(xs + km * 500, ys + 0.012 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=fontsize, zorder=7)
    if not north:
        return
    xn = xs + km * 1000 + 0.06 * (x1 - x0)
    ax.annotate("N", xy=(xn, ys + 0.075 * (y1 - y0)), xytext=(xn, ys - 0.005 * (y1 - y0)), ha="center", va="top",
                fontsize=fontsize + 1.5, arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8), zorder=7)
LABELS = {"landsat_1990_2009": "1990-2009, Landsat 5/7", "sentinel2": "2016-2024, Sentinel-2",
          "dsas": "1990-2024, Landsat (crosses sensor change)", "landsat_2014_2024": "2014-2024, Landsat 8/9"}
INSETS = [  # name, centre (UTM m), half-size (m)
    ("Ionian Basilicata (Metaponto - Nova Siri)", (650000, 4457000), 17000),
    ("Gulf of Manfredonia (Margherita di Savoia - Barletta)", (590000, 4583000), 17000),
    ("Lesina - Varano (northern Gargano)", (537000, 4638000), 17000),
]


BANDS = [(0.0, 1.0, 1.0), (1.0, 2.0, 1.9), (2.0, 3.0, 2.8), (3.0, np.inf, 3.8)]  # |LRR| m/yr -> line width (pt)
# --provinces: one light fill per studied province (ISTAT COD_UTS), chosen to stay apart from the red/green lines
PROVINCE_FILL = {71: ("Foggia", "#fbecb0"), 110: ("Barletta-Andria-Trani", "#e3d3f1"), 272: ("Bari", "#fdd2b0"),
                 74: ("Brindisi", "#f4cfe0"), 75: ("Lecce", "#d6dcf5"), 73: ("Taranto", "#efe0c4"),
                 77: ("Matera (Ionian Basilicata)", "#cdebe9")}
SEA_LIGHT = "#eef5fa"


def band(rate: float) -> int:
    a = abs(rate) if np.isfinite(rate) else 0.0
    return next(i for i, (lo, hi, _) in enumerate(BANDS) if lo <= a < hi)


def width(rate: np.ndarray, scale: float) -> np.ndarray:
    return np.array([scale * BANDS[band(r)][2] for r in np.atleast_1d(rate)])


def segments(sector: str, series: str, robust: bool = False) -> pd.DataFrame:
    """One coast segment per transect: from half-way to the previous crossing to half-way to the next.

    With `robust`, a significant trend whose sign changes under another threshold variant
    (summarise_threshold_check.py) is drawn as no significant change."""
    rates = gpd.read_file(ROOT / "outputs" / "dsas" / f"{sector}_{series}_rates.gpkg", layer="rates").to_crs(CRS)
    if robust:
        classes = pd.read_csv(ROOT / "outputs" / "evaluation" / f"{sector}_{series}_robust_classes.csv")
        not_robust = set(classes.loc[classes["robust"] == "not robust", "TransOrder"])
        rates.loc[rates["TransOrder"].isin(not_robust), "LRR_class"] = "no significant change"
    coast = gpd.read_file(ROOT / "data" / "processed" / "study_area" / f"{sector}_study_area.gpkg",
                          layer="reference_coastline").to_crs(CRS).geometry.union_all()
    rows = []
    for _, r in rates.sort_values("TransOrder").iterrows():
        hit = r.geometry.intersection(coast)
        pts = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Point"]
        if not pts:
            continue
        start = r.geometry.interpolate(0)
        p = min(pts, key=lambda q: q.distance(start))
        rows.append({"x": p.x, "y": p.y, "LRR": r.get("LRR"), "cls": r.get("LRR_class"),
                     "usable": (r.get("ShrCount", 0) or 0) >= 3 and not bool(r.get("flag_structure"))})
    df = pd.DataFrame(rows)
    xs, ys = df["x"].to_numpy(), df["y"].to_numpy()
    gap = np.hypot(np.diff(xs), np.diff(ys))
    mid_x, mid_y = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    segs = []
    for i in range(len(df)):
        a = (mid_x[i - 1], mid_y[i - 1]) if i > 0 and gap[i - 1] < 250 else (xs[i], ys[i])
        b = (mid_x[i], mid_y[i]) if i < len(df) - 1 and gap[i] < 250 else (xs[i], ys[i])
        segs.append([a, (xs[i], ys[i]), b])
    df["seg"] = segs
    df["sector"] = sector
    return df


def style(row) -> tuple[str, int]:
    if not row["usable"]:
        return "flagged", 0
    if row["cls"] in ("erosion", "accretion"):
        return row["cls"], band(row["LRR"])
    return "stable", 0


def runs(df: pd.DataFrame) -> list[tuple[str, int, list]]:
    """Join consecutive transects with the same class and width band into one line along the coast."""
    out = []
    for _, g in df.groupby("sector", sort=False):
        current, pts = None, []
        for _, row in g.iterrows():
            key = style(row)
            seg = row["seg"]
            joined = pts and np.hypot(pts[-1][0] - seg[0][0], pts[-1][1] - seg[0][1]) < 1.0
            if key == current and joined:
                pts.extend(seg[1:])
            else:
                if current is not None and len(pts) >= 2:
                    out.append((*current, pts))
                current, pts = key, list(seg)
        if current is not None and len(pts) >= 2:
            out.append((*current, pts))
    return out


def draw(ax, df: pd.DataFrame, scale: float) -> None:
    lines = runs(df)
    colour = {"flagged": DARK, "stable": GREY, "erosion": RED, "accretion": GREEN}
    for layer in ("flagged", "stable", "accretion", "erosion"):
        chosen = [l for l in lines if l[0] == layer]
        if not chosen:
            continue
        widths = [0.6 * scale if layer in ("flagged", "stable") else scale * BANDS[b][2] for _, b, _ in chosen]
        ax.add_collection(LineCollection([p for _, _, p in chosen], colors=colour[layer], linewidths=widths,
                                         zorder=3 if layer in ("erosion", "accretion") else 2,
                                         capstyle="round", joinstyle="round"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", default="landsat_1990_2009")
    parser.add_argument("--sectors", nargs="+", required=True)
    parser.add_argument("--robust", action="store_true", help="colour only trends robust to the threshold choice")
    parser.add_argument("--paper", action="store_true",
                        help="no title or footnote (the caption carries them); written to outputs/paper/")
    parser.add_argument("--provinces", action="store_true", help="fill each studied province with its own light colour")
    args = parser.parse_args()
    df = pd.concat([segments(s, args.series, args.robust) for s in args.sectors], ignore_index=True)

    regions = gpd.read_file(next((ROOT / "data" / "raw" / "boundaries" / "istat_2026").rglob("Reg*_WGS84.shp"))).to_crs(CRS)
    provinces = gpd.read_file(next((ROOT / "data" / "raw" / "boundaries" / "istat_2026").rglob("ProvCM*_WGS84.shp"))).to_crs(CRS)
    focus = regions[regions["COD_REG"].astype(int).isin([16, 17])]
    xmin, ymin, xmax, ymax = focus.total_bounds

    fig = plt.figure(figsize=(10, 6.9) if args.paper else (16, 11))
    ax = fig.add_axes([0.02, 0.04, 0.62, 0.9])
    studied = provinces[provinces["COD_UTS"].astype(int).isin(PROVINCE_FILL)].copy()
    studied["fill"] = studied["COD_UTS"].astype(int).map(lambda c: PROVINCE_FILL[c][1])
    studied["SIGLA"] = studied["SIGLA"].replace({"BT": "BAT"})  # the paper abbreviates Barletta-Andria-Trani as BAT
    sea = SEA_LIGHT if args.provinces else "#dfeaf2"

    def base(a, inset: bool) -> None:
        if args.provinces:
            regions.plot(ax=a, color="#f7f7f5", edgecolor="#c4c4c4", linewidth=0.4, zorder=0)
            studied.plot(ax=a, color=studied["fill"], edgecolor="#9a9a9a", linewidth=0.5, zorder=1)
            focus.boundary.plot(ax=a, color="#6f6f6f", linewidth=0.7, zorder=1)
        elif inset:
            regions.plot(ax=a, color="#ebe6da", edgecolor="#b5b5b5", linewidth=0.4, zorder=0)
        else:
            regions.plot(ax=a, color="#f4f1ea", edgecolor="#b5b5b5", linewidth=0.4, zorder=0)
            focus.plot(ax=a, color="#ebe6da", edgecolor="#8c8c8c", linewidth=0.6, zorder=1)
            provinces[provinces["COD_REG"].astype(int).isin([16, 17])].boundary.plot(ax=a, color="#b0a898",
                                                                                      linewidth=0.3, zorder=1)

    base(ax, inset=False)
    if args.provinces:
        for _, p in studied.iterrows():
            pt = p.geometry.representative_point()
            ax.text(pt.x, pt.y, p["SIGLA"], fontsize=8, color="#555555", ha="center", va="center", zorder=2)
    draw(ax, df, 1.0)
    for name, (cx, cy), half in INSETS:
        ax.add_patch(plt.Rectangle((cx - half, cy - half), 2 * half, 2 * half, fill=False, edgecolor="#333333",
                                   linewidth=0.8, zorder=4))
    ax.set_xlim(xmin - 10000, xmax + 10000)
    ax.set_ylim(ymin - 10000, ymax + 10000)
    ax.set_aspect("equal")
    ax.set_facecolor(sea)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    graticule(ax)
    scale_north(ax, 0.50, 0.84)
    usable = df[df["usable"]]
    n_e, n_a = (usable["cls"] == "erosion").sum(), (usable["cls"] == "accretion").sum()
    if not args.paper:
        ax.set_title(f"Shoreline change {LABELS.get(args.series, args.series)}: Apulia and Ionian Basilicata\n"
                     f"{len(usable):,} transects at 100 m; erosion {100 * n_e / len(usable):.1f}%, "
                     f"accretion {100 * n_a / len(usable):.1f}% (significant at 95%"
                     + (", same sign under all threshold variants)" if args.robust else ")"), fontsize=12)
    else:
        for k, (name, (cx, cy), half) in enumerate(INSETS, start=1):
            ax.text(cx - half + 1500, cy + half - 1500, str(k), fontsize=11, fontweight="bold", ha="left", va="top",
                    zorder=5)

    for k, (name, (cx, cy), half) in enumerate(INSETS):
        iax = fig.add_axes([0.66, 0.66 - k * 0.31, 0.32, 0.28])
        base(iax, inset=True)
        draw(iax, df, 1.6 if args.paper else 2.2)
        iax.set_xlim(cx - half, cx + half)
        iax.set_ylim(cy - half, cy + half)
        iax.set_aspect("equal")
        iax.set_facecolor(sea)
        iax.set_xticks([])
        iax.set_yticks([])
        iax.set_xlabel("")
        iax.set_ylabel("")
        iax.set_title(f"{k + 1}. {name}" if args.paper else name, fontsize=7.5 if args.paper else 9)
        scale_north(iax, 0.06, 0.06, km=5, fontsize=6.5, north=False)

    names = ["under 1", "1-2", "2-3", "over 3"]
    handles = [Line2D([], [], color=RED, linewidth=BANDS[i][2] * 1.2, label=f"erosion {n} m/yr") for i, n in enumerate(names)]
    handles += [Line2D([], [], color=GREEN, linewidth=BANDS[i][2] * 1.2, label=f"accretion {n} m/yr") for i, n in enumerate(names)]
    handles += [Line2D([], [], color=GREY, linewidth=1, label="no significant change"),
                Line2D([], [], color=DARK, linewidth=1, label="port, structure or river mouth (excluded)")]
    rate_legend = ax.legend(handles=handles, loc="lower left", fontsize=7 if args.paper else 8, framealpha=0.95,
                            title="Linear regression rate (LRR)", title_fontsize=7 if args.paper else 8,
                            labelspacing=0.25 if args.paper else 0.5)
    if args.provinces:
        from matplotlib.patches import Patch
        ax.add_artist(rate_legend)
        order = [71, 110, 272, 74, 75, 73, 77]  # north to south along the coast
        sigla = studied.set_index(studied["COD_UTS"].astype(int))["SIGLA"]
        patches = [Patch(facecolor=PROVINCE_FILL[c][1], edgecolor="#9a9a9a", linewidth=0.5,
                         label=f"{PROVINCE_FILL[c][0]} ({sigla[c]})") for c in order]
        ax.legend(handles=patches, loc="upper right", fontsize=7 if args.paper else 8, framealpha=0.95,
                  title="Province", title_fontsize=7 if args.paper else 8,
                  labelspacing=0.25 if args.paper else 0.5)
    source = "Sentinel-2 (10 m)" if args.series.startswith("sentinel2") else "Landsat (30 m)"
    if not args.paper:
        fig.text(0.02, 0.012, f"Shorelines: Canny-Otsu on annual {source} median composites; rates on 100 m transects "
                 "with DSAS formulas; coast: ISTAT 2026.", fontsize=8, color="#555555")
    name = f"change_map_{args.series}{'_robust' if args.robust else ''}{'_provinces' if args.provinces else ''}.png"
    out = ROOT / "outputs" / ("paper" if args.paper else "figures") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.paper:
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    else:
        fig.savefig(out, dpi=150)
    print(out, f"{len(df)} transects drawn")


if __name__ == "__main__":
    main()

