import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tiling import along_coast_position, axis_starts, spatial_split, tile_fractions, tile_origins


def test_tiles_reach_the_far_edge():
    assert axis_starts(1000, 512, 128) == [0, 128, 256, 384, 488]
    assert axis_starts(512, 512, 128) == [0]
    with pytest.raises(ValueError):
        axis_starts(100, 512, 128)


def test_fractions_ignore_nodata():
    label = np.full((4, 4), 255, np.uint8)
    label[:2, :2] = [[1, 1], [0, 1]]
    valid, water = tile_fractions(label, np.array([[0, 0]]), 4)
    assert valid[0] == pytest.approx(0.25)
    assert water[0] == pytest.approx(0.75)


def test_split_shares_no_pixels():
    origins = tile_origins(512, 4096, 512, 128)
    positions = along_coast_position(origins, 512, np.ones(len(origins), bool))
    train, validation, dropped = spatial_split(origins, 512, positions, 10, [2, 7])
    assert len(train) and len(validation) and len(dropped)
    assert set(train) | set(validation) | set(dropped) == set(range(len(origins)))
    for i in train:
        delta = np.abs(origins[validation] - origins[i])
        assert not np.any((delta[:, 0] < 512) & (delta[:, 1] < 512))


def test_bad_validation_group_rejected():
    origins = tile_origins(512, 2048, 512, 128)
    with pytest.raises(ValueError):
        spatial_split(origins, 512, np.arange(len(origins), dtype=float), 4, [4])
