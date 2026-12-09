import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from apply_label_decisions import apply_decisions


def test_decisions_change_only_their_area():
    draft = np.array([[0, 0, 1, 1], [0, 0, 1, 255]], dtype=np.uint8)
    regions = np.array([[1, 1, 2, 2], [3, 3, 4, 4]], dtype=np.int32)
    final, unsure = apply_decisions(draft, regions, {1: "water", 2: "land", 3: "unsure", 4: "keep"})
    assert final.tolist() == [[1, 1, 0, 0], [0, 0, 1, 255]]
    assert unsure.tolist() == [[0, 0, 0, 0], [1, 1, 0, 0]]


def test_unknown_decision_is_rejected():
    with pytest.raises(ValueError):
        apply_decisions(np.zeros((1, 1), np.uint8), np.ones((1, 1), np.int32), {1: "delete"})
