import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_shoreline_checkpoints import place_points, seaward_normal


def test_points_are_evenly_spaced_and_skip_tiny_parts():
    parts = [LineString([(0, 0), (1000, 0)]), LineString([(5000, 0), (5010, 0)])]
    points = place_points(parts, 10, min_part_m=100)
    assert [p for p, _ in points] == [0] * 10
    assert [round(s) for _, s in points] == list(range(50, 1000, 100))


def test_points_continue_across_parts():
    parts = [LineString([(0, 0), (150, 0)]), LineString([(0, 10), (150, 10)])]
    points = place_points(parts, 3, min_part_m=100)
    assert points == [(0, 50.0), (1, 0.0), (1, 100.0)]


def test_normal_points_away_from_land():
    land = box(-1000, -1000, 1000, 0)  # land south of the line y = 0
    coast = LineString([(-500, 0), (500, 0)])
    assert np.allclose(seaward_normal(coast, 500, land, 150, 100), [0, 1])
    reversed_coast = LineString([(500, 0), (-500, 0)])
    assert np.allclose(seaward_normal(reversed_coast, 500, land, 150, 100), [0, 1])
