import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_dsas_inputs import seaward_baseline, seaward_baselines


def _coast_with_port():
    """Wavy coast along y = 0 (sea to the north; real coasts are irregular, so the baseline has
    vertices all along) with a 1 km breakwater at x = 5 km."""
    x = np.arange(0, 10001, 50.0)
    y = 100 * np.sin(2 * np.pi * x / 1000)
    coastline = LineString(np.column_stack([x, y]))
    land_poly = Polygon(list(zip(x, y)) + [(10000, -5000), (0, -5000)])
    land = unary_union([land_poly, box(-5000, -5000, 0, 100), box(10000, -5000, 15000, 100),
                        box(4800, -100, 5200, 1000)])
    return coastline, land


def test_port_cuts_baseline_into_two_segments_both_kept():
    coastline, land = _coast_with_port()
    segments = seaward_baselines([], coastline, land, offset_m=1000, end_margin_m=50)
    assert len(segments) == 2
    first, second = segments
    assert first.length > 3000 and second.length > 3000
    # ordered along the coast and oriented in the coast's direction
    assert first.interpolate(0).x < second.interpolate(0).x
    assert first.interpolate(0).x < first.interpolate(first.length).x
    # both lie seaward, about the offset away from the coast
    for line in segments:
        assert 800 < min(y for _, y in line.coords) and max(y for _, y in line.coords) < 1300


def test_pieces_shorter_than_minimum_are_dropped():
    coastline, land = _coast_with_port()
    segments = seaward_baselines([], coastline, land, offset_m=1000, end_margin_m=50, min_length_m=4400)
    assert all(s.length >= 4400 for s in segments)
    assert len(segments) <= 1


def test_single_baseline_keeps_longest_piece():
    coastline, land = _coast_with_port()
    line = seaward_baseline([], coastline, land, offset_m=1000, end_margin_m=50)
    longest = max(seaward_baselines([], coastline, land, offset_m=1000, end_margin_m=50), key=lambda g: g.length)
    assert abs(line.length - longest.length) < 1
