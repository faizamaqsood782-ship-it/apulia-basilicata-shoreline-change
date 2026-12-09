import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coast_type import ispra_class, sand_fraction


@pytest.mark.parametrize("lit, desc, expected", [
    ("Sabbiosa", "Bassa", "sandy"), ("Ciottolosa", "Bassa", "sandy"), ("Rocciosa", "Alta", "rocky"),
    ("", "Opere Portuali", "artificial"), (None, "Sponde del fiume", "river"), (None, None, "unknown")])
def test_ispra_classes(lit, desc, expected):
    assert ispra_class(lit, desc) == expected


def test_sand_fraction():
    sand = [0.20, 0.22, 0.24, 0.30, 0.35]        # bright, NDVI < 0.15, MNDWI < 0
    pine = [0.03, 0.05, 0.04, 0.30, 0.15]        # dark and green
    water = [0.06, 0.07, 0.05, 0.02, 0.01]       # MNDWI > 0
    samples = np.array([sand, sand, pine, water])
    assert sand_fraction(samples, 0.12, 0.15) == pytest.approx(0.5)
    assert np.isnan(sand_fraction(np.empty((0, 5)), 0.12, 0.15))
