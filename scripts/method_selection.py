"""Apply the COAST evaluate-then-select rule to the checkpoint errors (December 2026).

For each coast type and each sector, every alternative (U-Net, DeepLabV3+, NDWI-Otsu) is compared with
Canny-Otsu by the paired difference in absolute error at the same checkpoints (percentile bootstrap, 10,000
resamples, seed 20261201). The rule: an alternative replaces the threshold only if it is more accurate and
the 95% interval of the paired difference excludes zero; otherwise (tie or worse) the threshold is kept.

Also reported:
  * the offset between methods: paired difference in SIGNED error (map shoreline position), which is the
    jump a method switch would put into a series or between neighbouring transects;
  * the number of checkpoints needed to detect a 5 m paired difference in absolute error
    (two-sided alpha 0.05, power 0.8), from the observed spread of the paired differences.

Input:  outputs/paper/checkpoint_errors_long.csv
Output: outputs/review/method_selection.csv
Usage:  python scripts/method_selection.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "Canny-Otsu"
ALTERNATIVES = ["U-Net", "DeepLabV3+", "NDWI-Otsu"]
N_BOOT, SEED, DELTA = 10_000, 20261201, 5.0
Z = 1.959964 + 0.841621  # two-sided 5 % and power 80 %


def boot_ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    err = pd.read_csv(ROOT / "outputs" / "paper" / "checkpoint_errors_long.csv")
    err = err.dropna(subset=["error_m"])
    wide = err.pivot_table(index=["key", "sector", "group"], columns="method", values="error_m").reset_index()
    rows = []
    strata = [("coast type", g, wide[wide["group"] == g]) for g in ("sandy", "rocky", "artificial")]
    strata += [("all", "all", wide)]
    strata += [("sector", s, wide[wide["sector"] == s]) for s in sorted(wide["sector"].unique())]
    # One generator drawn in the same order as paper_statistics.py, so the coast-type and "all" intervals
    # reproduce outputs/paper/accuracy_paired_bootstrap.csv exactly.
    rng = np.random.default_rng(SEED)
    for level, name, sub in strata:
        for alt in ALTERNATIVES:
            pair = sub[[BASE, alt]].dropna()
            if len(pair) < 5:
                continue
            d_abs = (pair[BASE].abs() - pair[alt].abs()).to_numpy()
            lo, hi = boot_ci(d_abs, rng)
            d_sig = (pair[alt] - pair[BASE]).to_numpy()
            slo, shi = boot_ci(d_sig, np.random.default_rng(SEED))
            if lo > 0:
                choice = alt
                verdict = "alternative better"
            elif hi < 0:
                choice = BASE
                verdict = "threshold better"
            else:
                choice = BASE
                verdict = "tie (threshold kept)"
            sd = float(d_abs.std(ddof=1))
            rows.append({
                "level": level, "stratum": name, "alternative": alt, "pairs": len(pair),
                "mae_threshold_m": round(float(pair[BASE].abs().mean()), 1),
                "mae_alternative_m": round(float(pair[alt].abs().mean()), 1),
                "diff_abs_m": round(float(d_abs.mean()), 2), "ci_low_m": round(lo, 2), "ci_high_m": round(hi, 2),
                "verdict": verdict, "selected": choice,
                "offset_signed_m": round(float(d_sig.mean()), 2),
                "offset_ci_low_m": round(slo, 2), "offset_ci_high_m": round(shi, 2),
                "sd_paired_abs_m": round(sd, 2),
                "checkpoints_for_5m": int(np.ceil((Z * sd / DELTA) ** 2)),
            })
    out = pd.DataFrame(rows)
    path = ROOT / "outputs" / "review" / "method_selection.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(out.drop(columns=["level"]))
    print("written", path)


if __name__ == "__main__":
    main()
