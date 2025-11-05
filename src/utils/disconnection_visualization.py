#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Disconnection visualization utilities for electrode failure experiments.

This module provides visualization capabilities to verify that electrode
disconnection is working correctly across different experiment types.

Author: kag
Created: 2025-01-31
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import torch


def log_disconnection_details(electrode_id: int, grid_size: int, 
                            disconnection_method: str, noise_std: float = None,
                            affected_electrodes: List[int] = None,
                            feature_indices: List[int] = None):
    """
    Log detailed information about electrode disconnection for verification.
    
    Args:
        electrode_id: Center electrode being disconnected
        grid_size: Size of grid being disconnected
        disconnection_method: "zero" or "gaussian_noise"
        noise_std: Standard deviation for noise (if applicable)
        affected_electrodes: List of electrode IDs that will be affected
        feature_indices: List of feature indices that will be modified
    """
    print(f"🎯 DISCONNECTION DETAILS:")
    print(f"   Center electrode: {electrode_id}")
    print(f"   Grid size: {grid_size}x{grid_size}")
    print(f"   Affected electrodes: {affected_electrodes}")
    print(f"   Total feature indices: {len(feature_indices) if feature_indices else 'N/A'}")
    print(f"   Method: {disconnection_method}")
    if disconnection_method == "gaussian_noise":
        print(f"   Noise std: {noise_std}")
    
    # Log electrode-to-feature mapping if available
    if affected_electrodes and feature_indices:
        print(f"   Electrode → Feature mapping:")
        for eid in affected_electrodes:
            # Find features for this electrode (assuming 1:1 mapping for envelope features)
            electrode_features = [i for i, feat_idx in enumerate(feature_indices) if feat_idx == eid - 1]
            if electrode_features:
                print(f"     Electrode {eid} → Feature index {eid - 1}")


def create_disconnection_visualization(original_dataset: List[Tuple[torch.Tensor, torch.Tensor]],
                                     modified_dataset: List[Tuple[torch.Tensor, torch.Tensor]],
                                     electrode_id: int, grid_size: int,
                                     disconnection_method: str, noise_std: float = None,
                                     trial_idx: int = 0, output_dir: str = None,
                                     experiment_type: str = "exp0"):
    """
    Create visualization showing before/after electrode disconnection.
    
    Args:
        original_dataset: Original dataset before disconnection
        modified_dataset: Dataset after disconnection
        electrode_id: Center electrode being disconnected
        grid_size: Size of grid being disconnected
        disconnection_method: "zero" or "gaussian_noise"
        noise_std: Standard deviation for noise (if applicable)
        trial_idx: Which trial to visualize (default: first trial)
        output_dir: Where to save visualization
        experiment_type: "exp0", "exp1", or "exp2" for different feature types
    """
    
    # Get affected electrodes (assuming standard 8x8 grid)
    affected_electrodes = _get_electrode_grid(electrode_id, grid_size)
    
    # Create multi-panel visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Panel 1: Electrode grid layout
    _plot_electrode_grid(axes[0,0], electrode_id, grid_size, affected_electrodes)
    
    # Panel 2: Original signal (affected electrodes)
    _plot_signal_comparison(axes[0,1], original_dataset, modified_dataset, 
                           affected_electrodes, trial_idx, "Original", experiment_type)
    
    # Panel 3: Modified signal (affected electrodes)
    _plot_signal_comparison(axes[1,0], original_dataset, modified_dataset,
                           affected_electrodes, trial_idx, "Modified", experiment_type)
    
    # Panel 4: Difference plot
    _plot_signal_difference(axes[1,1], original_dataset, modified_dataset,
                           affected_electrodes, trial_idx, experiment_type)
    
    # Add title and save
    title = f"Electrode Disconnection: {electrode_id} ({grid_size}x{grid_size} grid, {disconnection_method})"
    if disconnection_method == "gaussian_noise":
        title += f", σ={noise_std}"
    
    fig.suptitle(title, fontsize=14)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename = f"disconnection_vis_electrode_{electrode_id}_grid_{grid_size}x{grid_size}_{disconnection_method}"
        if disconnection_method == "gaussian_noise":
            filename += f"_std{noise_std}"
        filename += f"_{experiment_type}.png"
        
        plt.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches='tight')
        print(f"📊 Visualization saved: {filename}")
    
    plt.close(fig)  # Close to free memory


def _get_electrode_grid(center_electrode: int, grid_size: int) -> List[int]:
    """
    Get list of electrode IDs in a grid around the center electrode.
    
    Args:
        center_electrode: Center electrode ID (1-64 for ventral)
        grid_size: Size of grid (1 = single electrode, 3 = 3x3 grid, etc.)
        
    Returns:
        List of electrode IDs in the grid
    """
    if grid_size == 1:
        return [center_electrode]
    
    # Convert to 0-based indexing for grid calculations
    electrode_offset = center_electrode - 1
    center_row = electrode_offset // 8
    center_col = electrode_offset % 8
    
    # Calculate grid boundaries
    radius = grid_size // 2
    min_row = max(0, center_row - radius)
    max_row = min(7, center_row + radius)
    min_col = max(0, center_col - radius)
    max_col = min(7, center_col + radius)
    
    # Collect electrode IDs in the grid
    electrode_ids = []
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            electrode_id = row * 8 + col + 1
            electrode_ids.append(electrode_id)
    
    return sorted(electrode_ids)


def _plot_electrode_grid(ax, electrode_id: int, grid_size: int, affected_electrodes: List[int]):
    """Plot the 8x8 electrode grid showing which electrodes are affected."""
    # Create 8x8 grid representation
    grid = np.zeros((8, 8))
    
    # Mark affected electrodes
    for eid in affected_electrodes:
        row, col = _electrode_id_to_grid_position(eid)
        grid[row, col] = 1
    
    # Mark center electrode differently
    center_row, center_col = _electrode_id_to_grid_position(electrode_id)
    grid[center_row, center_col] = 2
    
    # Plot with color coding (origin='lower' to put electrode 1 in bottom-left)
    im = ax.imshow(grid, cmap='RdYlBu_r', vmin=0, vmax=2, origin='lower')
    ax.set_title("Affected Electrodes (Red=Center, Blue=Grid)")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    
    # Add electrode ID annotations
    for row in range(8):
        for col in range(8):
            eid = row * 8 + col + 1
            if eid in affected_electrodes:
                ax.text(col, row, str(eid), ha='center', va='center', 
                       fontweight='bold', color='white')


def _electrode_id_to_grid_position(electrode_id: int) -> Tuple[int, int]:
    """
    Convert electrode ID to grid row, col position.
    
    Standard 8x8 grid layout (matching existing codebase):
    - electrode 1 → (0, 0) bottom-left
    - electrode 9 → (0, 1) 
    - electrode 64 → (7, 7) top-right
    """
    electrode_offset = electrode_id - 1
    col = electrode_offset % 8  # Column (0-7)
    row = electrode_offset // 8  # Row (0-7, where 0 is bottom)
    return row, col


def _plot_signal_comparison(ax, original_dataset, modified_dataset, 
                           affected_electrodes: List[int], trial_idx: int, 
                           title: str, experiment_type: str):
    """Plot signal comparison for affected electrodes."""
    
    # Get original and modified signals
    original_signal = original_dataset[trial_idx][0]  # (time, features)
    modified_signal = modified_dataset[trial_idx][0]
    
    # Plot each affected electrode
    for eid in affected_electrodes:
        if experiment_type == "exp0":
            # For envelope features, direct 1:1 mapping
            feature_idx = eid - 1
        else:
            # For correlation features, we'd need more complex mapping
            # For now, just use the electrode ID as feature index
            feature_idx = eid - 1
        
        # Make sure feature index is within bounds
        if feature_idx < original_signal.shape[1]:
            if title == "Original":
                signal_data = original_signal[:, feature_idx]
            else:
                signal_data = modified_signal[:, feature_idx]
            
            ax.plot(signal_data, label=f"Electrode {eid}", alpha=0.7, linewidth=1)
    
    ax.set_title(f"{title} Signal (Affected Electrodes)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)


def _plot_signal_difference(ax, original_dataset, modified_dataset,
                           affected_electrodes: List[int], trial_idx: int, experiment_type: str):
    """Plot the difference between original and modified signals."""
    
    original_signal = original_dataset[trial_idx][0]
    modified_signal = modified_dataset[trial_idx][0]
    
    # Plot difference for each affected electrode
    for eid in affected_electrodes:
        if experiment_type == "exp0":
            # For envelope features, direct 1:1 mapping
            feature_idx = eid - 1
        else:
            # For correlation features, we'd need more complex mapping
            feature_idx = eid - 1
        
        # Make sure feature index is within bounds
        if feature_idx < original_signal.shape[1]:
            difference = original_signal[:, feature_idx] - modified_signal[:, feature_idx]
            ax.plot(difference, label=f"Electrode {eid}", alpha=0.7, linewidth=1)
    
    ax.set_title("Signal Difference (Original - Modified)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Difference")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)


def create_correlation_disconnection_visualization(original_dataset: List[Tuple[torch.Tensor, torch.Tensor]],
                                                 modified_dataset: List[Tuple[torch.Tensor, torch.Tensor]],
                                                 electrode_id: int, grid_size: int,
                                                 disconnection_method: str, noise_std: float = None,
                                                 trial_idx: int = 0, output_dir: str = None,
                                                 experiment_type: str = "exp1"):
    """
    Create 4-panel visualization for correlation-based electrode disconnection.
    
    Args:
        original_dataset: Original dataset before disconnection
        modified_dataset: Dataset after disconnection
        electrode_id: Center electrode being disconnected
        grid_size: Size of grid being disconnected (shows spatial context)
        disconnection_method: "zero" or "gaussian_noise"
        noise_std: Standard deviation for noise (if applicable)
        trial_idx: Which trial to visualize (default: first trial)
        output_dir: Where to save visualization
        experiment_type: "exp1" or "exp2" for different correlation types
    """
    
    # Get affected electrodes (for spatial grid display)
    affected_electrodes = _get_electrode_grid(electrode_id, grid_size)
    
    # Create multi-panel visualization
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    
    # Panel 1: Electrode grid layout (showing center and grid)
    _plot_electrode_grid(axes[0,0], electrode_id, grid_size, affected_electrodes)
    
    # Panel 2: Original correlation features (all affected electrodes)
    _plot_correlation_signal_comparison(axes[0,1], original_dataset, modified_dataset, 
                                       affected_electrodes, trial_idx, "Original", experiment_type)
    
    # Panel 3: Modified correlation features (all affected electrodes)
    _plot_correlation_signal_comparison(axes[1,0], original_dataset, modified_dataset,
                                       affected_electrodes, trial_idx, "Modified", experiment_type)
    
    # Panel 4: Correlation difference (all affected electrodes)
    _plot_correlation_signal_difference(axes[1,1], original_dataset, modified_dataset,
                                       affected_electrodes, trial_idx, experiment_type)
    
    # Add title and save
    title = f"Correlation Disconnection: {electrode_id} ({grid_size}x{grid_size} grid, {disconnection_method})"
    if disconnection_method == "gaussian_noise":
        title += f", σ={noise_std}"
    
    fig.suptitle(title, fontsize=14)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename = f"correlation_disconnection_vis_electrode_{electrode_id}_grid_{grid_size}x{grid_size}_{disconnection_method}"
        if disconnection_method == "gaussian_noise":
            filename += f"_std{noise_std}"
        filename += f"_{experiment_type}.png"
        
        plt.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches='tight')
        print(f"📊 Correlation visualization saved: {filename}")
    
    plt.close(fig)  # Close to free memory


def _plot_correlation_signal_comparison(ax, original_dataset, modified_dataset, 
                                       affected_electrodes: List[int], trial_idx: int, 
                                       title: str, experiment_type: str):
    """Plot correlation signal comparison for all affected electrodes."""
    
    # Get original and modified signals
    original_signal = original_dataset[trial_idx][0]  # (time, features)
    modified_signal = modified_dataset[trial_idx][0]
    
    # Import the appropriate electrode mapper
    if experiment_type == "exp1":
        from src.models.exp1.electrode_utils import CorrelationElectrodeMapper
    elif experiment_type == "exp2":
        from src.models.exp2.electrode_utils import CorrelationElectrodeMapper
    else:
        raise ValueError(f"Unknown experiment_type: {experiment_type}")
    
    mapper = CorrelationElectrodeMapper()
    
    # Plot correlation features for each affected electrode
    line_count = 0
    for eid in affected_electrodes:
        # Get all correlation feature indices for this electrode
        feature_indices = mapper.get_electrode_correlation_indices(eid)
        
        # Plot each correlation feature
        for feature_idx in feature_indices:
            if feature_idx < original_signal.shape[1]:
                if title == "Original":
                    signal_data = original_signal[:, feature_idx]
                else:
                    signal_data = modified_signal[:, feature_idx]
                
                # Get electrode pair for labeling
                try:
                    pair = mapper.get_electrode_pair_from_index(feature_idx)
                    label = f"{pair[0]}-{pair[1]}"
                except:
                    label = f"E{eid}-F{feature_idx}"
                
                # Use colormap for line colors
                color = plt.cm.viridis(line_count / max(1, len(affected_electrodes) * 10))
                
                ax.plot(signal_data, label=label, alpha=0.7, linewidth=0.8, color=color)
                line_count += 1
    
    ax.set_title(f"{title} Correlation Features (All Affected Electrodes)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Correlation Value")
    
    # Add legend on the side (limit to first 20 entries to avoid clutter)
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 20:
        ax.legend(handles[:20], labels[:20], bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.text(1.05, 0.5, f"... and {len(handles)-20} more", transform=ax.transAxes, fontsize=8, va='center')
    else:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    ax.grid(True, alpha=0.3)


def _plot_correlation_signal_difference(ax, original_dataset, modified_dataset,
                                       affected_electrodes: List[int], trial_idx: int, experiment_type: str):
    """Plot the difference between original and modified correlation signals."""
    
    original_signal = original_dataset[trial_idx][0]
    modified_signal = modified_dataset[trial_idx][0]
    
    # Import the appropriate electrode mapper
    if experiment_type == "exp1":
        from src.models.exp1.electrode_utils import CorrelationElectrodeMapper
    elif experiment_type == "exp2":
        from src.models.exp2.electrode_utils import CorrelationElectrodeMapper
    else:
        raise ValueError(f"Unknown experiment_type: {experiment_type}")
    
    mapper = CorrelationElectrodeMapper()
    
    # Plot difference for each correlation feature
    line_count = 0
    for eid in affected_electrodes:
        # Get all correlation feature indices for this electrode
        feature_indices = mapper.get_electrode_correlation_indices(eid)
        
        # Plot each correlation feature difference
        for feature_idx in feature_indices:
            if feature_idx < original_signal.shape[1]:
                difference = original_signal[:, feature_idx] - modified_signal[:, feature_idx]
                
                # Get electrode pair for labeling
                try:
                    pair = mapper.get_electrode_pair_from_index(feature_idx)
                    label = f"{pair[0]}-{pair[1]}"
                except:
                    label = f"E{eid}-F{feature_idx}"
                
                # Use colormap for line colors
                color = plt.cm.viridis(line_count / max(1, len(affected_electrodes) * 10))
                
                ax.plot(difference, label=label, alpha=0.7, linewidth=0.8, color=color)
                line_count += 1
    
    ax.set_title("Correlation Difference (Original - Modified)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Difference")
    
    # Add legend on the side (limit to first 20 entries to avoid clutter)
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 20:
        ax.legend(handles[:20], labels[:20], bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.text(1.05, 0.5, f"... and {len(handles)-20} more", transform=ax.transAxes, fontsize=8, va='center')
    else:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
