import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transect_analysis import cast_transects, decimal_year, intersections, rates, trend_class


def test_decimal_year_mid_year():
    assert decimal_year("07/01/2024") == pytest.approx(2024 + 182 / 366)
    assert decimal_year("01/01/1990") == 1990.0


def test_transects_point_towards_the_coast():
    baseline = LineString([(0, 1000), (2000, 1000)])   # offshore baseline north of the coast
    coast = LineString([(0, 0), (2000, 0)])
    transects = cast_transects(baseline, coast, 100, 1500, 500)
    assert len(transects) == 20
    end = np.array(transects[5].coords[-1])
    assert end[1] == pytest.approx(-500)


def test_intersections_sorted_from_baseline():
    t = LineString([(0, 1000), (0, -500)])
    shore = MultiLineString([[(-50, 0), (50, 0)], [(-50, 300), (50, 300)]])
    assert intersections(t, shore) == pytest.approx([700, 1000])


def test_rates_on_a_steadily_eroding_coast():
    years = np.array([1990.5, 2000.5, 2010.5, 2020.5])
    positions = -2.0 * (years - years[0])       # 2 m/yr landward
    out = rates(years, positions, np.full(4, 10.0), 0.95)
    assert out["NSM"] == pytest.approx(-60)
    assert out["EPR"] == pytest.approx(-2)
    assert out["LRR"] == pytest.approx(-2)
    assert out["WLR"] == pytest.approx(-2)
    assert out["SCE"] == pytest.approx(60)
    assert out["ECI"] == pytest.approx(np.hypot(10, 10) / 30)
    assert trend_class(out["LRR"], 0.5) == "erosion"
    assert trend_class(0.2, 0.5) == "no significant change"


def test_identical_positions_are_no_change():
    years = np.array([1990.5, 1993.5, 1998.5, 2002.5, 2009.5, 2014.5, 2018.5, 2024.5])
    positions = np.full(8, -1040.2)
    out = rates(years, positions, np.full(8, 35.0), 0.95)
    assert out["LRR"] == 0.0 and out["WLR"] == 0.0 and out["NSM"] == 0.0
    assert np.isnan(out["LR2"])
    assert trend_class(out["LRR"], out["LCI"]) == "no significant change"
    assert trend_class(-1e-15, 1e-15 / 2) == "no significant change"
