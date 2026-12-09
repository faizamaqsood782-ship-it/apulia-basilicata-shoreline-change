"""Estimate astronomical tidal range for an ISPRA station from yearly constituents.

Published phases use a reference that is not needed here. Range statistics are
therefore averaged over random phase draws, which is suitable for a long-run
climatology but not for predicting the tide at a given time.

Usage:
    python scripts/tide_range_from_constituents.py --station Bari
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "tide" / "ispra_constituents"
OUT_DIR = ROOT / "data" / "processed" / "tide"
MIN_TIDAL_FREQ_CPH = 0.03  # Excludes Z0 and long-period (seasonal/fortnightly) terms.
LUNAR_DAY_H = 24.84
SLOPES = (0.01, 0.02, 0.05, 0.10)
E_GEOREF_M = {"Landsat 5/7": 50.0, "Landsat 8/9": 12.0}
E_PIXEL_M = 15.0


def pdf_text(path: Path) -> str:
    exe = Path(sys.prefix) / "Library" / "bin" / "pdftotext.exe"
    result = subprocess.run(
        [str(exe), "-layout", str(path), "-"], capture_output=True, check=True
    )
    return result.stdout.decode("utf-8", errors="replace")


def parse_station(text: str, station: str) -> tuple[pd.DataFrame, str]:
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().lower() == station.lower()]
    if len(starts) != 1:
        raise ValueError(f"Expected one '{station}' table, found {len(starts)}.")
    rows, period = [], ""
    for line in lines[starts[0] + 1:]:
        if "Frequenza Ampiezza" in line or "ISPRA-ISTITUTO" in line:
            break
        if line.strip().startswith("Periodo"):
            period = line.strip()
        tokens = line.split()
        if len(tokens) >= 5 and tokens[0].isdigit() and re.fullmatch(r"\d*\.\d+", tokens[2]):
            rows.append({
                "number": int(tokens[0]), "name": tokens[1], "freq_cph": float(tokens[2]),
                "amp_cm": float(tokens[-2]), "phase_deg": float(tokens[-1]),
            })
    table = pd.DataFrame(rows)
    if table.empty or table["number"].tolist() != list(range(1, len(table) + 1)):
        raise ValueError(f"Incomplete constituent table for {station}.")
    return table, period


def range_statistics(
    freq_cph: np.ndarray, amp_m: np.ndarray, draws: int = 30, days: int = 365, seed: int = 42
) -> dict[str, float]:
    dt_h = 1 / 6
    t = np.arange(0, days * 24, dt_h, dtype=np.float64)
    arg = 2 * np.pi * np.outer(t, freq_cph)
    cos_m, sin_m = np.cos(arg).astype(np.float32), np.sin(arg).astype(np.float32)
    window = int(round(LUNAR_DAY_H / dt_h))
    usable = (len(t) // window) * window
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        phase = rng.uniform(0, 2 * np.pi, len(freq_cph))
        signal = cos_m @ (amp_m * np.cos(phase)) - sin_m @ (amp_m * np.sin(phase))
        blocks = signal[:usable].reshape(-1, window)
        daily = blocks.max(axis=1) - blocks.min(axis=1)
        stats.append((daily.mean(), np.percentile(daily, 95), daily.max()))
    mean, p95, maximum = np.mean(stats, axis=0)
    return {"mean_daily_range_m": float(mean), "p95_daily_range_m": float(p95),
            "max_daily_range_m": float(maximum)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", default="Bari")
    args = parser.parse_args()
    slug = args.station.lower().replace(" ", "_")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows, yearly = [], []
    for pdf in sorted(RAW_DIR.glob("ispra_tide_constituents_*.pdf")):
        year = int(pdf.stem.rsplit("_", 1)[1])
        table, period = parse_station(pdf_text(pdf), args.station)
        table.insert(0, "year", year)
        all_rows.append(table)
        tidal = table[table["freq_cph"] >= MIN_TIDAL_FREQ_CPH]
        amp = table.set_index("name")["amp_cm"]
        stats = range_statistics(tidal["freq_cph"].to_numpy(), tidal["amp_cm"].to_numpy() / 100)
        yearly.append({
            "year": year, "period": period, "n_constituents": len(table),
            **{f"{name}_cm": amp[name] for name in ("M2", "S2", "N2", "K1", "O1")},
            "form_number": (amp["K1"] + amp["O1"]) / (amp["M2"] + amp["S2"]),
            "four_constituent_range_m": 2 * (amp["M2"] + amp["S2"] + amp["K1"] + amp["O1"]) / 100,
            **stats,
        })
        print(f"{year}: {len(table)} constituents, M2={amp['M2']:.2f} cm, "
              f"mean={stats['mean_daily_range_m']:.3f} m, p95={stats['p95_daily_range_m']:.3f} m")

    pd.concat(all_rows).to_csv(OUT_DIR / f"{slug}_constituents.csv", index=False)
    by_year = pd.DataFrame(yearly)
    by_year.to_csv(OUT_DIR / f"{slug}_tidal_range_by_year.csv", index=False)

    metrics = ["mean_daily_range_m", "p95_daily_range_m", "max_daily_range_m",
               "four_constituent_range_m", "form_number"]
    summary = {m: {"median": by_year[m].median(), "min": by_year[m].min(), "max": by_year[m].max()}
               for m in metrics}
    design_range = summary["p95_daily_range_m"]["median"]
    sensitivity = []
    for slope in SLOPES:
        e_tide = design_range / slope
        row = {"slope": slope, "E_tide_m": e_tide}
        for sensor, e_g in E_GEOREF_M.items():
            row[f"U_{sensor}_m"] = float(np.sqrt(e_g**2 + E_PIXEL_M**2 + e_tide**2))
        sensitivity.append(row)
    pd.DataFrame(sensitivity).to_csv(OUT_DIR / f"{slug}_uncertainty_sensitivity.csv", index=False)
    (OUT_DIR / f"{slug}_tide_summary.json").write_text(
        json.dumps({"station": args.station, "years": [int(by_year.year.min()), int(by_year.year.max())],
                    "summary": summary, "design_range_m": design_range,
                    "sensitivity": sensitivity}, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "sensitivity": sensitivity}, indent=1))


if __name__ == "__main__":
    main()
