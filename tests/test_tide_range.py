import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tide_range_from_constituents import parse_station, range_statistics


def test_single_constituent_range_is_twice_amplitude():
    stats = range_statistics(np.array([0.08051140]), np.array([0.10]), draws=3, days=60)
    assert stats["mean_daily_range_m"] == pytest.approx(0.20, abs=0.001)
    assert stats["max_daily_range_m"] == pytest.approx(0.20, abs=0.001)


def test_two_constituents_reach_sum_of_amplitudes_at_spring():
    stats = range_statistics(np.array([0.08051140, 0.08333334]), np.array([0.10, 0.04]),
                             draws=3, days=120)
    assert stats["max_daily_range_m"] == pytest.approx(0.28, abs=0.005)
    assert stats["mean_daily_range_m"] < stats["max_daily_range_m"]


def test_parser_reads_only_requested_station():
    text = """Frequenza Ampiezza e Fase dei costituenti di marea
          Other
 1 Z0           0.00000000               1.0000    .00
Frequenza Ampiezza e Fase dei costituenti di marea
          Bari
Periodo da 01 Gennaio 2014 a 31 Dicembre 2014
 1 Z0           0.00000000               7.6218 180.00
 2 M2           0.08051140   12 25 14.16 9.5000 112.00
Frequenza Ampiezza e Fase dei costituenti di marea
          Otranto
 1 Z0           0.00000000               2.0000    .00
"""
    table, period = parse_station(text, "Bari")
    assert table["name"].tolist() == ["Z0", "M2"]
    assert table.loc[1, "amp_cm"] == 9.5
    assert "2014" in period
