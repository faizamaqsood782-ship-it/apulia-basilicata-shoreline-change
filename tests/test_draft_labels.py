import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_draft_labels import FLAG_BITS, draft_from_bands, flag_regions


def synthetic_scene():
    """Land on the left, sea on the right, one inland pond and one breakwater."""
    size = 120
    green = np.full((size, size), 800, dtype=np.int16)
    nir = np.full((size, size), 3000, dtype=np.int16)
    swir = np.full((size, size), 2500, dtype=np.int16)
    green[:, 60:] = 900
    nir[:, 60:] = 100
    swir[:, 60:] = 50
    green[20:26, 20:26], nir[20:26, 20:26], swir[20:26, 20:26] = 900, 100, 50
    green[90:93, 85:100], nir[90:93, 85:100], swir[90:93, 85:100] = 800, 3000, 2500
    land_reference = np.zeros((size, size), dtype=bool)
    land_reference[:, :60] = True
    clear = np.full((size, size), 20, dtype=np.int16)
    return green, nir, swir, clear, land_reference


def test_draft_labels_land_and_water():
    green, nir, swir, clear, land = synthetic_scene()
    result = draft_from_bands(green, nir, swir, clear, land, -32768)
    assert result["labels"][60, 10] == 0
    assert result["labels"][60, 110] == 1


def test_inland_water_and_breakwater_are_flagged():
    green, nir, swir, clear, land = synthetic_scene()
    flags = draft_from_bands(green, nir, swir, clear, land, -32768)["flags"]
    assert flags[22, 22] & FLAG_BITS["inland_water"]
    assert flags[91, 90] & FLAG_BITS["land_in_sea"]
    assert flags[91, 90] & FLAG_BITS["reference_mismatch"]
    assert flags[60, 10] == 0


def test_nodata_is_preserved():
    green, nir, swir, clear, land = synthetic_scene()
    green[5, 100] = -32768
    labels = draft_from_bands(green, nir, swir, clear, land, -32768)["labels"]
    assert labels[5, 100] == 255


def test_dark_sea_with_low_ndwi_stays_water():
    green, nir, swir, clear, land = synthetic_scene()
    green[40:44, 100:104], nir[40:44, 100:104], swir[40:44, 100:104] = 115, 83, 200
    labels = draft_from_bands(green, nir, swir, clear, land, -32768)["labels"]
    assert np.all(labels[40:44, 100:104] == 1)


def test_small_regions_are_ignored():
    flags = np.zeros((40, 40), dtype=np.uint8)
    flags[5, 5] = FLAG_BITS["inland_water"]
    flags[20:24, 20:24] = FLAG_BITS["inland_water"]
    _, table = flag_regions(flags, np.zeros((40, 40)))
    assert len(table) == 1
    assert table.loc[0, "pixels"] == 16
