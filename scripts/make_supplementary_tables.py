"""Write the LaTeX tables S1-S6 of the Supplementary Material from the stored review outputs.

Usage:  python scripts/make_supplementary_tables.py
Output: paper_supplementary_v5/supp_tables.tex (\\input by supplementary.tex)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "outputs" / "review"
OUT = ROOT / "paper_supplementary_v5" / "supp_tables.tex"
SECTORS = ["Foggia", "BAT", "Bari", "Brindisi", "Lecce", "Taranto", "Ionian Basilicata"]


def num(x, d=2, sign=True):
    if pd.isna(x):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return "$" + s.replace("-", "-") + "$"


def tex_escape(s: str) -> str:
    try:  # some names were stored double-encoded (UTF-8 read as Latin-1), e.g. "NardÃ²"
        s = s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    for ch, tex in {"à": "\\`{a}", "è": "\\`{e}", "é": "\\'{e}", "ì": "\\`{i}",
                    "ò": "\\`{o}", "ù": "\\`{u}"}.items():
        s = s.replace(ch, tex)
    return s.replace("&", "\\&").replace("_", "\\_")


def table_s1() -> str:
    t = pd.read_csv(REV / "supp_dsas_statistics.csv")
    rows = []
    for ser, label in (("Landsat 5/7 1990-2009", "Landsat 5/7, 1990--2009"), ("Sentinel-2 2016-2024", "Sentinel-2, 2016--2024")):
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{label}}}}}\\\\")
        for s in SECTORS:
            r = t[(t.series == ser) & (t.sector == s)].iloc[0]
            rows.append(f"{s} & {int(r.n):,} & {num(r.LRR)} & {num(r.WLR)} & {num(r.EPR)} & {num(r.NSM, 1)} & {num(r.SCE, 1, False)}\\\\")
        if ser.startswith("Landsat"):
            rows.append("\\midrule")
    return r"""
\begin{table}[!htbp]
\centering
\caption{DSAS statistics by sector: means over usable transects, main method. LRR, WLR, EPR in \myr; NSM and SCE in m. Within a sensor-consistent series the shoreline uncertainty $U$ is the same for every date, so WLR equals LRR.}
\label{tab:S1}
\small
\begin{tabular}{lrrrrrr}
\toprule
Sector & $n$ & LRR & WLR & EPR & NSM & SCE\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def table_s2() -> str:
    c = pd.read_csv(REV / "coast_type_confusion.csv", index_col=0)
    order = ["sandy", "rocky", "artificial", "river", "unknown", "no shoreline", "All"]
    rows = []
    for k in order:
        if k not in c.index:
            continue
        r = c.loc[k]
        label = {"unknown": "no ISPRA segment within 150\\,m", "no shoreline": "no shoreline crossing", "All": "All"}.get(k, k)
        if k == "All":
            rows.append("\\midrule")
        rows.append(f"{label} & {int(r['sandy']):,} & {int(r['not sandy']):,} & {int(r['unknown']):,} & {int(r['All']):,}\\\\")
    return r"""
\begin{table}[!htbp]
\centering
\caption{Coast type: ISPRA 2006 lithology class (rows) against the Sentinel-2 spectral rule (columns), all 7,316 transects. The rule only separates sandy from not sandy. Where an ISPRA class exists it is used (7,189 transects); the rule fills 127 transects without one. Most disagreements are ISPRA sandy transects that the rule does not call sandy (narrow, vegetated or backed by structures).}
\label{tab:S2}
\small
\begin{tabular}{lrrrr}
\toprule
ISPRA 2006 & Rule: sandy & Rule: not sandy & No data & All\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def table_s3() -> str:
    c = pd.read_csv(REV / "clear_views.csv")
    p = c.pivot_table(index=["sensor", "year"], columns="sector", values="median_clear_views")
    rows = []
    for (sensor, year), r in p.iterrows():
        cells = " & ".join("--" if pd.isna(r.get(s)) else f"{r[s]:.0f}" for s in SECTORS)
        sat = c[(c.sensor == sensor) & (c.year == year)]["satellite"].iloc[0].replace("landsat_", "L").replace("sentinel_2", "S2")
        rows.append(f"{sensor} {year} ({sat}) & {cells}\\\\")
    head = " & ".join(["Ion.\\ Bas." if s == "Ionian Basilicata" else s for s in SECTORS])
    return r"""
\begin{table}[!htbp]
\centering
\caption{Clear views per pixel in each annual composite: median over the stored coastal blocks (pixels with at least one clear view). --: composite not stored locally for this summary (the shorelines exist). The 2016 Sentinel-2 composites rest on few Level-2A scenes.}
\label{tab:S3}
\small
\begin{tabular}{lrrrrrrr}
\toprule
Composite & """ + head + r"""\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def table_s4() -> str:
    l = pd.read_csv(REV / "leave_one_date_out_landsat57.csv")
    s = pd.read_csv(ROOT / "outputs" / "review" / "leave_one_year_out_sentinel2.csv")
    rows = ["\\multicolumn{6}{l}{\\textit{Landsat 5/7, 1990--2009}}\\\\"]
    for _, r in l.iterrows():
        rows.append(f"{'none' if r.dropped == 'none' else r.dropped} & {r.ero:.1f} & {r.acc:.1f} & {num(r.mean_LRR)} & {num(r.IB_mean)} & --\\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{6}{l}{\\textit{Sentinel-2, 2016--2024}}\\\\")
    for _, r in s.iterrows():
        rows.append(f"{'none' if r.dropped == 'none' else r.dropped} & {r.ero:.1f} & {r.acc:.1f} & {num(r.mean_LRR)} & {num(r.IB_mean)} & {num(r.TA_mean)}\\\\")
    return r"""
\begin{table}[!htbp]
\centering
\caption{Leave-one-date-out sensitivity (main method, no robustness filter). Ero./Acc.: regional share of usable transects with significant erosion or accretion; mean LRR of the region, of Ionian Basilicata and of Taranto (\myr).}
\label{tab:S4}
\small
\begin{tabular}{lrrrrr}
\toprule
Date left out & Ero.\ (\%) & Acc.\ (\%) & Region & Ion.\ Basilicata & Taranto\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def table_s5() -> str:
    m = pd.read_csv(REV / "supp_municipalities.csv")
    w = {}
    for _, r in m.iterrows():
        key = (r.sector, r.municipality)
        w.setdefault(key, {})["L" if r.series.startswith("Landsat") else "S"] = r
    rows = []
    for sector in SECTORS:
        keys = [k for k in w if k[0] == sector]
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textbf{{{sector}}}}}\\\\")
        for k in keys:
            cells = []
            for s in ("L", "S"):
                r = w[k].get(s)
                cells += ["--"] * 4 if r is None else [f"{int(r.n)}", num(r.mean_LRR), f"{r.ero:.0f}", f"{r.acc:.0f}"]
            rows.append(f"\\quad {tex_escape(k[1])} & " + " & ".join(cells) + "\\\\")
    return r"""
\begingroup\small
\setlength{\tabcolsep}{4pt}
\begin{longtable}{lrrrrrrrr}
\caption{Shoreline change by municipality in the two main series: usable transects $n$, mean LRR of the main method (\myr), and share of transects in robust erosion and robust accretion (\%). Municipalities with fewer than 20 usable transects are less reliable.}
\label{tab:S5}\\
\toprule
 & \multicolumn{4}{c}{Landsat 5/7, 1990--2009} & \multicolumn{4}{c}{Sentinel-2, 2016--2024}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Municipality & $n$ & LRR & Ero. & Acc. & $n$ & LRR & Ero. & Acc.\\
\midrule
\endfirsthead
\toprule
Municipality & $n$ & LRR & Ero. & Acc. & $n$ & LRR & Ero. & Acc.\\
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(rows) + r"""
\end{longtable}
\endgroup
"""


def table_s6() -> str:
    a = pd.read_csv(ROOT / "outputs" / "paper" / "accuracy_by_coast_type.csv")
    v = pd.read_csv(REV / "checkpoints_vector_summary.csv")
    groups = ["sandy", "rocky", "artificial", "all"]
    rows = ["\\multicolumn{5}{l}{\\textit{Landsat 2018, water maps}}\\\\"]
    for g in groups:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\quad {g} ({int(a[(a.group == g)].checkpoints.iloc[0])} checkpoints)}}\\\\")
        for _, r in a[a.group == g].iterrows():
            rows.append(f"\\qquad {r.method.replace('-', '--')} & {r.bias_m:.1f} & {r.mae_m:.1f} & {r.median_abs_m:.1f} & {r.within_30m_pct:.0f}\\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{5}{l}{\\textit{Canny--Otsu shoreline lines}}\\\\")
    for g in groups:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\quad {g}}}\\\\")
        for meth in ("Landsat 2018", "Sentinel-2 2018", "Sentinel-2 2019"):
            r = v[(v.method == meth) & (v.coast_type == g)].iloc[0]
            rows.append(f"\\qquad {meth} & {r.bias:.1f} & {r.mae:.1f} & {r.medae:.1f} & {r.within30:.0f}\\\\")
    return r"""
\begingroup\small
\begin{longtable}{lrrrr}
\caption{Positional accuracy against the 2019 orthophoto waterline, all statistics. Bias: mean signed error (positive seaward); MAE and MedAE: mean and median absolute error; $\leq$30\,m: share of checkpoints within one Landsat pixel. Upper block: water maps sampled along the checkpoint transects (as in Table~3 of the main text). Lower block: the extracted Canny--Otsu shoreline lines; on the 2018 Landsat shoreline the two scorings agree within 15\,m at 90\% of checkpoints.}
\label{tab:S6}\\
\toprule
 & Bias (m) & MAE (m) & MedAE (m) & $\leq$30\,m (\%)\\
\midrule
\endfirsthead
\toprule
 & Bias (m) & MAE (m) & MedAE (m) & $\leq$30\,m (\%)\\
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(rows) + r"""
\end{longtable}
\endgroup
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = "% Generated by scripts/make_supplementary_tables.py; do not edit by hand.\n"
    text += table_s1() + table_s2() + table_s3() + table_s4() + "\\clearpage\n" + table_s5() + table_s6()
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
