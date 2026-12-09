import sys
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString, MultiLineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_shorelines import clip_lines, contour_lines, drop_far_pieces, mainland


def test_far_offshore_piece_is_dropped():
    coast = LineString([(0, 0), (5000, 0)])
    near = LineString([(0, 150), (5000, 150)])      # real shoreline 150 m off the reference
    far = LineString([(1000, 800), (3000, 800)])    # spurious piece 800 m offshore
    out = drop_far_pieces(MultiLineString([near, far]), coast, 450)
    assert len(out.geoms) == 1 and out.geoms[0].equals(near)


def scene():
    """Land in the south (rows 10-19), sea in the north, with a lake on land and an islet at sea."""
    water = np.zeros((20, 20), np.uint8)
    water[:10, :] = 1
    water[14:16, 4:6] = 1      # inland lake
    water[3:5, 12:14] = 0      # detached breakwater / islet
    return water


def test_mainland_fills_lakes_and_drops_islets():
    land = mainland(scene())
    assert land[14, 4] and land[15, 5]           # lake counts as land
    assert not land[3, 12]                       # islet is not mainland
    assert land[10:, :].all() and not land[:10, :].any()


def test_contour_sits_between_land_and_sea_pixels():
    transform = from_origin(0, 600, 30, 30)       # row 9/10 edge at y = 300
    lines = contour_lines(mainland(scene()), np.ones((20, 20), bool), transform)
    assert len(lines) == 1
    ys = np.array(lines[0].coords)[:, 1]
    assert np.allclose(ys[(np.array(lines[0].coords)[:, 0] > 60) & (np.array(lines[0].coords)[:, 0] < 540)], 300)


def test_unusable_pixels_break_the_contour():
    transform = from_origin(0, 600, 30, 30)
    usable = np.ones((20, 20), bool)
    usable[:, 9:11] = False
    lines = contour_lines(mainland(scene()), usable, transform)
    assert len(lines) == 2


def test_clip_keeps_long_pieces_inside_zone():
    lines = [LineString([(0, 0), (1000, 0)]), LineString([(0, 50), (100, 50)])]
    out = clip_lines(lines, box(200, -10, 2000, 10), min_length_m=200)
    assert len(out.geoms) == 1
    assert out.length == pytest.approx(800)
