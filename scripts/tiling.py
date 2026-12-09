"""Cut a scene into overlapping square tiles and split them into spatially separate sets.

Validation tiles are whole stretches of coast. Training tiles that share any pixel with a
validation tile are dropped, so overlap between tiles cannot leak into validation.
Only numpy is needed, so this module also runs where PyTorch is not installed.
"""
from __future__ import annotations

import numpy as np


def axis_starts(length: int, size: int, stride: int) -> list[int]:
    if length < size:
        raise ValueError(f"Scene side {length} is smaller than the tile size {size}")
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)  # last tile flush with the edge
    return starts


def tile_origins(height: int, width: int, size: int, stride: int) -> np.ndarray:
    """(row, col) of the top-left corner of every tile, as an (n, 2) array."""
    rows, cols = axis_starts(height, size, stride), axis_starts(width, size, stride)
    return np.array([(r, c) for r in rows for c in cols], dtype=np.int64)


def tile_fractions(label: np.ndarray, origins: np.ndarray, size: int,
                   nodata: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """Valid fraction and water fraction (of valid pixels) for each tile."""
    valid_frac, water_frac = [], []
    for r, c in origins:
        tile = label[r:r + size, c:c + size]
        valid = tile != nodata
        valid_frac.append(valid.mean())
        water_frac.append((tile[valid] == 1).mean() if valid.any() else 0.0)
    return np.array(valid_frac), np.array(water_frac)


def along_coast_position(origins: np.ndarray, size: int, coastal: np.ndarray) -> np.ndarray:
    """Position of each tile centre along the main direction of the coastal tiles."""
    centres = origins.astype(float) + size / 2
    reference = centres[coastal] if coastal.sum() >= 2 else centres
    mean = reference.mean(axis=0)
    _, _, vt = np.linalg.svd(reference - mean, full_matrices=False)
    direction = vt[0]
    if direction[1] < 0:  # orient west to east, so group numbers are stable
        direction = -direction
    return (centres - mean) @ direction


def overlaps(origins: np.ndarray, size: int, index: int, others: np.ndarray) -> bool:
    if len(others) == 0:
        return False
    delta = np.abs(origins[others] - origins[index])
    return bool(np.any((delta[:, 0] < size) & (delta[:, 1] < size)))


def spatial_split(origins: np.ndarray, size: int, positions: np.ndarray,
                  groups: int, validation_groups: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train, validation, dropped) tile indices."""
    if not validation_groups or max(validation_groups) >= groups or min(validation_groups) < 0:
        raise ValueError(f"validation_groups must be between 0 and {groups - 1}")
    chunks = np.array_split(np.argsort(positions, kind="stable"), groups)
    validation = np.sort(np.concatenate([chunks[g] for g in validation_groups]))
    rest = np.setdiff1d(np.arange(len(origins)), validation)
    keep = np.array([not overlaps(origins, size, i, validation) for i in rest], dtype=bool)
    return rest[keep], validation, rest[~keep]
