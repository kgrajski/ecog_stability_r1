"""
Spatial utilities for ECoG electrode positioning and distance calculations.

This module provides the single source of truth for electrode spatial operations,
supporting both visualization (unified grid) and imputation (separate grids) use cases.

Author: kag
Created: 2025-01-29
"""

from typing import Dict, Tuple

import numpy as np


def electrode_to_grid_position(electrode_id: int) -> Dict:
    """
    Convert electrode ID to grid position (SINGLE SOURCE OF TRUTH).

    Electrode layout:
    - Channels 1-64: Ventral grid (8x8)
    - Channels 65-128: Dorsal grid (8x8)

    Args:
        electrode_id: Electrode channel ID (1-128)

    Returns:
        Dictionary with grid info: {'grid': str, 'row': int, 'col': int}
    """
    if 1 <= electrode_id <= 64:
        # Ventral grid: channels 1-64
        grid = "ventral"
        ch_offset = electrode_id - 1  # 0-63
    elif 65 <= electrode_id <= 128:
        # Dorsal grid: channels 65-128
        grid = "dorsal"
        ch_offset = electrode_id - 65  # 0-63
    else:
        raise ValueError(f"Invalid electrode ID: {electrode_id}. Must be 1-128.")

    # Convert to 8x8 grid position (row, col)
    row = ch_offset // 8
    col = ch_offset % 8

    return {"grid": grid, "row": row, "col": col}


def electrode_to_logical_position(electrode_id: int) -> Tuple[int, int]:
    """
    Map electrode ID to (row, col) in 16x8 logical grid for visualization.

    Ventral grid (electrodes 1-64): rows 0-7
    Dorsal grid (electrodes 65-128): rows 8-15
    Both grids are 8 columns wide.

    Args:
        electrode_id: Electrode number (1-128)

    Returns:
        Tuple of (row, col) in 16x8 logical grid
    """
    if 1 <= electrode_id <= 64:  # Ventral grid
        idx = electrode_id - 1
        return idx // 8, idx % 8  # rows 0-7, cols 0-7
    elif 65 <= electrode_id <= 128:  # Dorsal grid
        idx = electrode_id - 65
        return (idx // 8) + 8, idx % 8  # rows 8-15, cols 0-7
    else:
        raise ValueError(f"Invalid electrode ID: {electrode_id}. Must be 1-128.")


def calculate_logical_distance(elec1: int, elec2: int) -> int:
    """
    Calculate Manhattan distance in unified 16x8 logical grid (for visualization).

    This treats both grids as a single logical unit for visualization purposes.
    Distance between ventral electrode 64 and dorsal electrode 65 = 8 units.

    Args:
        elec1, elec2: Electrode IDs (1-128)

    Returns:
        Manhattan distance in logical grid coordinates
    """
    r1, c1 = electrode_to_logical_position(elec1)
    r2, c2 = electrode_to_logical_position(elec2)
    return abs(r1 - r2) + abs(c1 - c2)


def calculate_physical_distance(elec1: int, elec2: int) -> float:
    """
    Calculate physical distance between electrodes (for imputation).

    Uses Euclidean distance within the same grid, infinite distance between grids.
    This prevents imputation across physically separated dorsal/ventral grids.

    Args:
        elec1, elec2: Electrode IDs (1-128)

    Returns:
        Euclidean distance in grid units (infinite for different grids)
    """
    pos1 = electrode_to_grid_position(elec1)
    pos2 = electrode_to_grid_position(elec2)

    # Different grids = infinite distance (prevents cross-grid imputation)
    if pos1["grid"] != pos2["grid"]:
        return float("inf")

    # Same grid: Euclidean distance
    row_diff = pos1["row"] - pos2["row"]
    col_diff = pos1["col"] - pos2["col"]
    return np.sqrt(row_diff**2 + col_diff**2)


def get_spatial_neighbors(
    center_electrode: int,
    available_electrodes: list,
    max_distance: float,
    distance_type: str = "physical",
) -> list:
    """
    Find spatial neighbors within distance threshold.

    Args:
        center_electrode: Electrode ID to find neighbors for
        available_electrodes: List of available electrode IDs
        max_distance: Maximum distance threshold
        distance_type: 'physical' (for imputation) or 'logical' (for visualization)

    Returns:
        List of (electrode_id, distance) tuples, sorted by distance
    """
    if distance_type == "physical":
        distance_func = calculate_physical_distance
    elif distance_type == "logical":
        distance_func = calculate_logical_distance
    else:
        raise ValueError(
            f"Invalid distance_type: {distance_type}. Use 'physical' or 'logical'."
        )

    neighbors = []

    for elec_id in available_electrodes:
        if elec_id == center_electrode:
            continue  # Skip self

        distance = distance_func(center_electrode, elec_id)

        if distance <= max_distance:
            neighbors.append((elec_id, distance))

    # Sort by distance (closest first)
    neighbors.sort(key=lambda x: x[1])
    return neighbors


def create_spatially_ordered_pairs(distance_type: str = "logical") -> list:
    """
    Create electrode pairs ordered by spatial distance.

    Args:
        distance_type: 'physical' or 'logical' distance calculation

    Returns:
        List of (electrode1, electrode2, distance) tuples
    """
    if distance_type == "physical":
        distance_func = calculate_physical_distance
    elif distance_type == "logical":
        distance_func = calculate_logical_distance
    else:
        raise ValueError(f"Invalid distance_type: {distance_type}")

    pairs = []
    for i in range(1, 129):  # Electrodes 1-128
        for j in range(i + 1, 129):
            distance = distance_func(i, j)
            if distance != float("inf"):  # Skip infinite distances
                pairs.append((i, j, distance))

    # Sort by distance
    pairs.sort(key=lambda x: x[2])
    return pairs
