"""Same layout as plot_rate_comparison.py, but for the whole of Apulia (by province) and for Ionian Basilicata
(by municipality). Reads the regional tables in outputs/regional (structures already excluded).

Usage:
    python scripts/plot_rate_comparison_regions.py
Output:
    outputs/figures/apulia_rate_comparison.png (+ .csv)
    outputs/figures/basilicata_ionian_rate_comparison.png (+ .csv)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "outputs" / "regional"
OUT = ROOT / "outputs" / "figures"
SERIES = [  # (key in the regional tables, legend label, colour as in the paper's sensor figure)
    ("Landsat 1990-2024 (crosses sensor change)", "Landsat 1990-2024 (crosses sensor change)", "#7b3294"),
    ("Landsat 5/7 1990-2009", "Landsat 5/7 only, 1990-2009", "#a6611a"),
    ("Landsat 8/9 2014-2024", "Landsat 8/9 only, 2014-2024", "#80cdc1"),
    ("Sentinel-2 2016-2024", "Sentinel-2, 2016-2024", "#018571"),
]
CLASSES = [("pct_erosion", "erosion", "#c0392b"), ("pct_no_change", "no change", "#bdbdbd"),
           ("pct_accretion", "accretion", "#2471a3")]
APULIA = ["Foggia", "BAT", "Bari", "Brindisi", "Lecce", "Taranto"]  # north to south, as in the paper
BASILICATA = ["Bernalda", "Pisticci", "Scanzano Jonico", "Policoro", "Rotondella", "Nova Siri"]  # NE to SW
STATS = ["mean_LRR", "pct_erosion", "pct_accretion", "pct_no_change"]


def pooled(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Combine groups into one row per series, weighting each group by its number of transects."""
    rows = []
    for key, g in df.groupby("series"):
        w = g["transects"]
        rows.append({"unit": name, "series": key, "transects": w.sum(),
                     **{c: float(np.average(g[c], weights=w)) for c in STATS}})
    return pd.DataFrame(rows)


PAPER_RC = {"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
            "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
            "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False}


def plot(table: pd.DataFrame, order: list[str], total: str, title: str, stem: str, paper: str = "") -> None:
    """paper = output file name for the journal-size version (supplementary figure); empty = large version."""
    with plt.rc_context(PAPER_RC if paper else {}):
        _plot(table, order, total, title, stem, paper)


def _plot(table: pd.DataFrame, order: list[str], total: str, title: str, stem: str, paper: str) -> None:
    table.to_csv(OUT / f"{stem}_rate_comparison.csv", index=False)
    fs = 6.3 if paper else 8
    size = (6.9, 3.9) if paper else (15, 7.2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=size, gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(order))
    h = 0.8 / len(SERIES)
    for i, (key, label, colour) in enumerate(SERIES):
        vals = table[table.series == key].set_index("unit").reindex(order)["mean_LRR"]
        ax1.barh(y + (i - (len(SERIES) - 1) / 2) * h, vals, height=h, color=colour, label=label)
    ax1.set_yticks(y, order)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.axhline(len(order) - 1.5, color="#999999", lw=0.6, ls="--")
    ax1.invert_yaxis()
    ax1.axvline(0, color="black", linewidth=0.7)
    ax1.set_xlabel("Mean LRR (m/yr), + = seaward")
    unit = "province" if order[0] == "Foggia" else "municipality"
    if paper:
        ax1.set_title(f"Mean rate per {unit}", loc="left")
        ax1.legend(fontsize=fs, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, frameon=False,
                   handlelength=1.2, columnspacing=1.0)
    else:
        ax1.set_title(f"{title}: mean rate per {unit} (structures excluded)")
        ax1.legend(fontsize=fs, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)

    labels = [s[1] for s in SERIES]
    alls = table[table.unit == total].set_index("series").reindex([s[0] for s in SERIES])
    left = np.zeros(len(labels))
    yy = np.arange(len(labels))
    for col, name, colour in CLASSES:
        ax2.barh(yy, alls[col], left=left, color=colour, label=name)
        for j, v in enumerate(alls[col]):
            if v >= (8 if paper else 4):  # print the share inside its segment when there is room
                ax2.text(left[j] + v / 2, yy[j], f"{v:.0f}%", ha="center", va="center", fontsize=fs,
                         color="white" if name != "no change" else "black")
        left += alls[col].to_numpy()
    n = alls["transects"].astype(int)
    if paper:
        short = ["Landsat 1990-2024\n(crosses sensor\nchange)", "Landsat 5/7\n1990-2009", "Landsat 8/9\n2014-2024",
                 "Sentinel-2\n2016-2024"]
        ax2.set_yticks(yy, [f"{l}\nn = {k:,}" for l, k in zip(short, n)], fontsize=fs)
        fig.subplots_adjust(wspace=0.45)
    else:
        ax2.set_yticks(yy, [f"{l}\n(n = {k:,})".replace("(crosses", "\n(crosses") for l, k in zip(labels, n)],
                       fontsize=fs)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("% of transects (LRR vs its 95% confidence interval)")
    if paper:
        ax2.set_xlabel("% of transects (significant at 95%)")
        ax2.set_title(f"Share of transects, whole coast", loc="left")
        ax2.legend(fontsize=fs, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False,
                   handlelength=1.2)
        for ax, letter in ((ax1, "a"), (ax2, "b")):
            ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold",
                    ha="right", va="bottom")
        target = ROOT / "outputs" / "paper" / paper
        fig.savefig(target, dpi=300, bbox_inches="tight", pad_inches=0.03)
    else:
        ax2.set_title(f"Whole coast: {total}")
        ax2.legend(fontsize=fs, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
        fig.tight_layout()
        target = OUT / f"{stem}_rate_comparison.png"
        fig.savefig(target, dpi=300)
    plt.close(fig)
    print(target)


def main() -> None:
    sec = pd.read_csv(REG / "rates_by_sector.csv")
    mun = pd.read_csv(REG / "rates_by_municipality.csv")

    # Check the pooling against the published whole-study row (all seven sectors).
    check = pooled(sec, "Region").set_index("series")
    region = pd.read_csv(REG / "rates_region.csv").set_index("series")
    diff = (check[STATS] - region[STATS]).abs().max().max()
    print(f"max |pooled - rates_region| = {diff:.3f}")

    apu = sec[sec.sector.isin(APULIA)].rename(columns={"sector": "unit"})
    apu = pd.concat([apu[["unit", "series", "transects"] + STATS], pooled(apu, "Apulia (all)")])
    plot(apu, APULIA + ["Apulia (all)"], "Apulia (all)", "Apulia", "apulia")
    plot(apu, APULIA + ["Apulia (all)"], "Apulia (all)", "Apulia", "apulia", paper="fig_S1_apulia_rates.png")

    bas = mun[mun.sector.str.contains("Basilicata")].rename(columns={"municipality": "unit"})
    whole = sec[sec.sector.str.contains("Basilicata")].assign(unit="Ionian Basilicata (all)")
    bas = pd.concat([bas[["unit", "series", "transects"] + STATS], whole[["unit", "series", "transects"] + STATS]])
    plot(bas, BASILICATA + ["Ionian Basilicata (all)"], "Ionian Basilicata (all)", "Ionian Basilicata",
         "basilicata_ionian")
    plot(bas, BASILICATA + ["Ionian Basilicata (all)"], "Ionian Basilicata (all)", "Ionian Basilicata",
         "basilicata_ionian", paper="fig_S2_basilicata_rates.png")


if __name__ == "__main__":
    main()
