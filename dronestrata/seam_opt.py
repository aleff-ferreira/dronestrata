# SPDX-License-Identifier: AGPL-3.0-or-later
"""Corridor seam refinement: MRF energy descent along winner boundaries.

Within a corridor around each winner-id boundary, every cell chooses between
its winner and runner-up view by minimizing a two-term energy: a data term
penalizing the weaker view, and a smoothness term penalizing visible colour
transitions against the current labels of its four neighbours.  Minimization
is deterministic checkerboard ICM — locally optimal by construction, which is
documented rather than hidden.  All signals are candidate-internal (view
weights and view colours); the refinement can never see, and therefore never
game, any gate metric.
"""

from __future__ import annotations

import numpy as np


SEAM_OPT_VERSION = "2026-07-18.1"


def _boundary_corridor(best_id: np.ndarray, corridor: int) -> np.ndarray:
    boundary = np.zeros(best_id.shape, dtype=bool)
    boundary[:, 1:] |= best_id[:, 1:] != best_id[:, :-1]
    boundary[:, :-1] |= best_id[:, 1:] != best_id[:, :-1]
    boundary[1:, :] |= best_id[1:, :] != best_id[:-1, :]
    boundary[:-1, :] |= best_id[1:, :] != best_id[:-1, :]
    grown = boundary
    for _ in range(max(0, int(corridor) - 1)):
        padded = grown.copy()
        padded[1:, :] |= grown[:-1, :]
        padded[:-1, :] |= grown[1:, :]
        padded[:, 1:] |= grown[:, :-1]
        padded[:, :-1] |= grown[:, 1:]
        grown = padded
    return grown


def _neighbor_color_cost(rgb: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Sum of mean-abs colour differences to the four neighbours' chosen colours."""

    cost = np.zeros(chosen.shape[:2], dtype=np.float32)
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
        neighbor = np.roll(chosen, shift, axis=axis)
        difference = np.abs(rgb.astype(np.int16) - neighbor.astype(np.int16)).mean(axis=2)
        if axis == 0 and shift == 1:
            difference[0, :] = 0
        elif axis == 0:
            difference[-1, :] = 0
        elif shift == 1:
            difference[:, 0] = 0
        else:
            difference[:, -1] = 0
        cost += difference.astype(np.float32)
    return cost


def corridor_refine_swaps(
    best_rgb: np.ndarray,
    second_rgb: np.ndarray,
    best_w: np.ndarray,
    second_w: np.ndarray,
    best_id: np.ndarray,
    valid: np.ndarray,
    *,
    corridor: int = 5,
    iterations: int = 3,
    weight_floor_ratio: float = 0.25,
    data_weight: float = 12.0,
) -> np.ndarray:
    """Return the swap mask that lowers seam energy inside boundary corridors."""

    eligible = (
        np.asarray(valid, dtype=bool)
        & (np.asarray(second_w) > 0)
        & (np.asarray(second_w) >= weight_floor_ratio * np.asarray(best_w))
        & _boundary_corridor(np.asarray(best_id), corridor)
    )
    if not eligible.any():
        return np.zeros(best_id.shape, dtype=bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        data_cost_second = data_weight * np.clip(
            (np.asarray(best_w, dtype=np.float32) - np.asarray(second_w, dtype=np.float32))
            / np.maximum(np.asarray(best_w, dtype=np.float32), 1e-6),
            0.0,
            1.0,
        )

    swap = np.zeros(best_id.shape, dtype=bool)
    rows, cols = np.indices(best_id.shape[:2])
    parity = (rows + cols) % 2
    for _ in range(max(1, int(iterations))):
        changed = 0
        for phase in (0, 1):
            chosen = np.where(swap[..., None], second_rgb, best_rgb)
            smooth_keep = _neighbor_color_cost(best_rgb, chosen)
            smooth_swap = _neighbor_color_cost(second_rgb, chosen)
            energy_keep = smooth_keep
            energy_swap = smooth_swap + data_cost_second
            decide = eligible & (parity == phase)
            new_state = np.where(decide, energy_swap < energy_keep, swap)
            changed += int((new_state != swap).sum())
            swap = new_state
        if changed == 0:
            break
    return swap & eligible
