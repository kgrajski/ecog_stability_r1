#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate Interactive Trial Animation

Creates synchronized animated visualizations of ECoG features across LGLP and HGLP data.

MVP (Phase 1): Envelope features only
- Row 1: LG Dorsal, LG Ventral, HG Dorsal, HG Ventral (8×8 grids)
- Animation controls: play/pause, speed (1x, 2x, 5x, 10x)
- Time markers: stimulus onset/offset, speech onset/offset
- Colorscale: Fixed per trial (not per frame)

Future Phases:
- Row 2: LG-C and HG-C correlation matrices
- Row 3: HG-PC partial correlation matrices

Author: kag
Created: 2025-11-10
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import sqlite3
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.paths import get_project_root, get_data_root  # noqa: E402

# Plotly imports
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def find_trial_file_from_db(processed_dir, session_date, task, stimulus, rep_idx, trial_id, feature_type='envelope'):
    """
    Find trial CSV file by querying the database.
    
    Args:
        processed_dir: Processed data directory (e.g., .../angrick_lglp)
        session_date: Session date string (e.g., "2022_09_22")
        task: Task name (e.g., "SRT")
        stimulus: Stimulus name (e.g., "BAH")
        rep_idx: Repetition index (int)
        trial_id: Trial ID (int)
        feature_type: Feature type (e.g., 'envelope', 'correlation_matrix', 'partial_correlation_matrix')
    
    Returns:
        Path to CSV file or None
    """
    db_path = os.path.join(processed_dir, "ecog_processed_metadata.db")
    
    if not os.path.exists(db_path):
        print(f"  Warning: Database not found: {db_path}")
        return None
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Determine which column to query based on feature type
    if feature_type == 'envelope':
        column = 'trial_data_fname'
    elif feature_type == 'correlation_matrix':
        column = 'correlation_fname'
    elif feature_type == 'partial_correlation_matrix':
        column = 'partial_correlation_fname'
    else:
        print(f"  Warning: Unknown feature type: {feature_type}")
        conn.close()
        return None
    
    # Query for trial with matching metadata
    query = f"""
    SELECT {column}
    FROM trials 
    WHERE session_date = ? 
      AND task = ?
      AND stimulus_name = ? 
      AND repetition_index = ? 
      AND trial_id = ?
    """
    
    cursor.execute(query, (session_date, task, stimulus, rep_idx, trial_id))
    result = cursor.fetchone()
    conn.close()
    
    if result and result[0]:
        # Database stores just the filename; files are in trial_data subdirectory
        file_path = os.path.join(processed_dir, "trial_data", result[0])
        if os.path.exists(file_path):
            return file_path
    
    return None


def load_envelope_data(csv_path):
    """
    Load envelope data from CSV (handles .csv and .csv.gz, long or wide format).
    
    Returns:
        dict with:
        - 'data': (n_frames, 128) array of envelope values
        - 'timestamps': (n_frames,) array of time values
        - 'metadata': dict with trial info
    """
    # pandas automatically handles .gz compression
    df = pd.read_csv(csv_path)
    
    # Check format: long format has 'electrode_id' and 'window_idx' columns
    if 'electrode_id' in df.columns and 'window_idx' in df.columns:
        # Long format: pivot to wide
        # Each row is (electrode, window) -> value is envelope_power
        pivot_df = df.pivot(index='window_idx', columns='electrode_id', values='envelope_power')
        
        # Ensure electrodes are in order 1-128
        electrode_ids = sorted(pivot_df.columns)
        envelope_data = pivot_df[electrode_ids].values  # (n_frames, 128)
        
        # Get times and metadata from first electrode's data (same for all electrodes)
        first_electrode_df = df[df['electrode_id'] == electrode_ids[0]].sort_values('window_idx')
        timestamps = first_electrode_df['window_start_time'].values
        
        # Extract metadata from first row
        first_row = first_electrode_df.iloc[0]
        
        # Calculate speech timing from latency and duration
        onset_time = first_row['onset_time']
        speech_latency = first_row.get('speech_latency_s', np.nan)
        speech_duration = first_row.get('speech_duration_s', np.nan)
        
        if not pd.isna(speech_latency) and not pd.isna(speech_duration):
            speech_onset = onset_time + speech_latency
            speech_offset = speech_onset + speech_duration
        else:
            speech_onset = np.nan
            speech_offset = np.nan
        
        metadata = {
            'session_date': first_row['session_date'],
            'task': first_row.get('task', 'SRT'),
            'stimulus': first_row['stimulus_name'],
            'repetition_index': first_row['repetition_idx'],
            'trial_number': first_row['trial_id'],
            'onset_time': onset_time,
            'offset_time': first_row['offset_time'],
            'speech_onset': speech_onset,
            'speech_offset': speech_offset,
            'speech_latency_s': speech_latency,
            'speech_duration_s': speech_duration,
        }
    else:
        # Wide format: columns are envelope_1, envelope_2, ...
        envelope_cols = [f'envelope_{i}' for i in range(1, 129)]
        envelope_data = df[envelope_cols].values  # (n_frames, 128)
        
        # Extract timestamps
        timestamps = df['window_start_time'].values
        
        # Extract metadata from first row
        first_row = df.iloc[0]
        
        # Calculate speech timing from latency and duration
        onset_time = first_row['onset_time']
        speech_latency = first_row.get('speech_latency_s', np.nan)
        speech_duration = first_row.get('speech_duration_s', np.nan)
        
        if not pd.isna(speech_latency) and not pd.isna(speech_duration):
            speech_onset = onset_time + speech_latency
            speech_offset = speech_onset + speech_duration
        else:
            speech_onset = np.nan
            speech_offset = np.nan
        
        metadata = {
            'session_date': first_row['session_date'],
            'task': first_row.get('task', 'SRT'),
            'stimulus': first_row['stimulus_name'],
            'repetition_index': first_row['repetition_index'],
            'trial_number': first_row['trial_number'],
            'onset_time': onset_time,
            'offset_time': first_row['offset_time'],
            'speech_onset': speech_onset,
            'speech_offset': speech_offset,
            'speech_latency_s': speech_latency,
            'speech_duration_s': speech_duration,
        }
    
    return {
        'data': envelope_data,
        'timestamps': timestamps,
        'metadata': metadata
    }


def load_correlation_data(csv_path):
    """
    Load correlation matrix data from CSV (handles .csv and .csv.gz).
    
    Correlation data is in wide format with columns like cor_1_2, cor_1_3, ..., cor_127_128
    representing pairwise correlations between electrodes.
    
    Returns:
        dict with:
        - 'data': (n_frames, 128, 128) array of correlation matrices
        - 'timestamps': (n_frames,) array of time values
        - 'metadata': dict with trial info
    """
    df = pd.read_csv(csv_path)
    
    n_frames = len(df)
    
    # Initialize correlation matrix array (diagonal is NaN for self-correlations)
    corr_matrices = np.full((n_frames, 128, 128), np.nan)
    
    # Get correlation columns (format: cor_i_j where i < j, 1-indexed)
    corr_cols = [col for col in df.columns if col.startswith('cor_')]
    
    # Fill in correlation values for each frame
    for frame_idx in range(n_frames):
        for col in corr_cols:
            # Parse electrode indices from column name (e.g., "cor_1_2" -> e1=0, e2=1)
            parts = col.split('_')
            e1 = int(parts[1]) - 1  # Convert to 0-indexed
            e2 = int(parts[2]) - 1
            
            corr_value = df[col].iloc[frame_idx]
            
            # Correlation matrix is symmetric
            corr_matrices[frame_idx, e1, e2] = corr_value
            corr_matrices[frame_idx, e2, e1] = corr_value
    
    # Extract timestamps
    timestamps = df['window_start_time'].values
    
    # Extract metadata from first row
    first_row = df.iloc[0]
    
    # Calculate speech timing
    onset_time = first_row['onset_time']
    speech_latency = first_row.get('speech_latency_s', np.nan)
    speech_duration = first_row.get('speech_duration_s', np.nan)
    
    if not pd.isna(speech_latency) and not pd.isna(speech_duration):
        speech_onset = onset_time + speech_latency
        speech_offset = speech_onset + speech_duration
    else:
        speech_onset = np.nan
        speech_offset = np.nan
    
    metadata = {
        'session_date': first_row['session_date'],
        'task': first_row.get('task', 'SRT'),
        'stimulus': first_row['stimulus_name'],
        'repetition_index': first_row.get('repetition_idx', first_row.get('repetition_index')),
        'trial_number': first_row.get('trial_id', first_row.get('trial_number')),
        'onset_time': onset_time,
        'offset_time': first_row['offset_time'],
        'speech_onset': speech_onset,
        'speech_offset': speech_offset,
        'speech_latency_s': speech_latency,
        'speech_duration_s': speech_duration,
    }
    
    return {
        'data': corr_matrices,
        'timestamps': timestamps,
        'metadata': metadata
    }


def reshape_to_8x8_grid(electrode_vector, electrode_range):
    """
    Reshape 64-electrode vector to 8×8 grid.
    
    Args:
        electrode_vector: (64,) array
        electrode_range: 'ventral' (1-64) or 'dorsal' (65-128)
    
    Returns:
        (8, 8) array arranged spatially
    
    Grid orientation (Plotly displays row 0 at bottom):
        - Ventral: Electrode 1-8 on bottom row (row 0, left to right)
        - Dorsal: Electrode 65-72 on bottom row (row 0, left to right)
    """
    grid = np.zeros((8, 8))
    
    for i in range(64):
        row = i // 8   # Row 0 (bottom in Plotly): electrodes 0-7, Row 1: 8-15, etc.
        col = i % 8    # Column from left to right: 0, 1, 2, ..., 7
        grid[row, col] = electrode_vector[i]
    
    return grid


def pad_frames_with_noise(data, target_frames):
    """
    Pad data with N(0,1) noise to reach target frame count.
    
    Args:
        data: (n_frames, n_features) array
        target_frames: Target number of frames
    
    Returns:
        (target_frames, n_features) padded array
    """
    n_frames, n_features = data.shape
    
    if n_frames >= target_frames:
        return data[:target_frames]
    
    # Pad with Gaussian noise
    noise = np.random.randn(target_frames - n_frames, n_features)
    return np.vstack([data, noise])


def create_animation_figure(lg_data, hg_data, lg_corr_data, hg_corr_data, hg_pcorr_data):
    """
    Create Plotly animation figure with envelope grids and correlation matrices.
    
    Args:
        lg_data: dict from load_envelope_data (LGLP)
        hg_data: dict from load_envelope_data (HGLP)
        lg_corr_data: dict from load_correlation_data (LGLP)
        hg_corr_data: dict from load_correlation_data (HGLP)
        hg_pcorr_data: dict from load_correlation_data (HGLP partial correlation)
    
    Returns:
        Plotly Figure object
    """
    # Determine max frames and pad if needed
    lg_frames = lg_data['data'].shape[0]
    hg_frames = hg_data['data'].shape[0]
    lg_corr_frames = lg_corr_data['data'].shape[0]
    hg_corr_frames = hg_corr_data['data'].shape[0]
    hg_pcorr_frames = hg_pcorr_data['data'].shape[0]
    max_frames = max(lg_frames, hg_frames, lg_corr_frames, hg_corr_frames, hg_pcorr_frames)
    
    print(f"  LG env: {lg_frames}, HG env: {hg_frames}, LG corr: {lg_corr_frames}, HG corr: {hg_corr_frames}, HG pcorr: {hg_pcorr_frames}, Max: {max_frames}")
    
    # Pad envelope data to max frames
    lg_envelope = pad_frames_with_noise(lg_data['data'], max_frames)
    hg_envelope = pad_frames_with_noise(hg_data['data'], max_frames)
    
    # Pad correlation data - repeat last frame for correlations
    lg_corr = lg_corr_data['data']
    if lg_corr.shape[0] < max_frames:
        pad_frames = max_frames - lg_corr.shape[0]
        last_frame = lg_corr[-1:, :, :]
        padding = np.repeat(last_frame, pad_frames, axis=0)
        lg_corr = np.concatenate([lg_corr, padding], axis=0)
    
    hg_corr = hg_corr_data['data']
    if hg_corr.shape[0] < max_frames:
        pad_frames = max_frames - hg_corr.shape[0]
        last_frame = hg_corr[-1:, :, :]
        padding = np.repeat(last_frame, pad_frames, axis=0)
        hg_corr = np.concatenate([hg_corr, padding], axis=0)
    
    hg_pcorr = hg_pcorr_data['data']
    if hg_pcorr.shape[0] < max_frames:
        pad_frames = max_frames - hg_pcorr.shape[0]
        last_frame = hg_pcorr[-1:, :, :]
        padding = np.repeat(last_frame, pad_frames, axis=0)
        hg_pcorr = np.concatenate([hg_pcorr, padding], axis=0)
    
    # Pad timestamps (use last timestamp + stride)
    lg_times = lg_data['timestamps']
    hg_times = hg_data['timestamps']
    
    if len(lg_times) < max_frames:
        stride = lg_times[1] - lg_times[0] if len(lg_times) > 1 else 0.012
        extra = np.arange(1, max_frames - len(lg_times) + 1) * stride + lg_times[-1]
        lg_times = np.concatenate([lg_times, extra])
    
    if len(hg_times) < max_frames:
        stride = hg_times[1] - hg_times[0] if len(hg_times) > 1 else 0.012
        extra = np.arange(1, max_frames - len(hg_times) + 1) * stride + hg_times[-1]
        hg_times = np.concatenate([hg_times, extra])
    
    # Calculate colorscale range using percentiles (better for log units)
    # Use P1-P99 to capture dynamic range while avoiding outliers
    all_envelope_data = np.concatenate([lg_envelope, hg_envelope])
    vmin = np.nanpercentile(all_envelope_data, 1)
    vmax = np.nanpercentile(all_envelope_data, 99)
    
    print(f"  Colorscale range (P1-P99): [{vmin:.2f}, {vmax:.2f}]")
    print(f"  Data min/max: [{np.nanmin(all_envelope_data):.2f}, {np.nanmax(all_envelope_data):.2f}]")
    print(f"  Data mean±std: {np.nanmean(all_envelope_data):.2f}±{np.nanstd(all_envelope_data):.2f}")
    
    # Get metadata for event timing
    metadata = lg_data['metadata']
    onset_time = metadata['onset_time']
    stim_onset_rel = 0
    stim_offset_rel = metadata['offset_time'] - onset_time
    speech_onset_rel = metadata['speech_onset'] - onset_time if not np.isnan(metadata['speech_onset']) else None
    speech_offset_rel = metadata['speech_offset'] - onset_time if not np.isnan(metadata['speech_offset']) else None
    
    # Create subplots: 3 rows × 6 columns (compact)
    # Row 1: Envelope (8x8 grids) - MUST BE SQUARE - columns 2-5 (centered)
    # Row 2: Correlation matrices (64x64) - all 6 columns
    # Row 3: Partial Correlation matrices (64x64) - all 6 columns
    fig = make_subplots(
        rows=3, cols=6,
        subplot_titles=('', 'LG Env Dorsal', 'LG Env Ventral', 'HG Env Dorsal', 'HG Env Ventral', '',
                       'LG-C Intra-Dorsal', 'LG-C Intra-Ventral', 'LG-C Inter-Grid', 
                       'HG-C Intra-Dorsal', 'HG-C Intra-Ventral', 'HG-C Inter-Grid',
                       'HG-PC Intra-Dorsal', 'HG-PC Intra-Ventral', 'HG-PC Inter-Grid',
                       'HG-PC Intra-Dorsal', 'HG-PC Intra-Ventral', 'HG-PC Inter-Grid'),
        horizontal_spacing=0.02,
        vertical_spacing=0.0,  # ZERO vertical spacing between rows
        row_heights=[0.34, 0.33, 0.33]  # Give slightly more to row 1 to push others up
        # Equal column widths - let square aspect ratios determine sizing
    )
    
    # Create electrode pair labels for correlation hover (reused for all frames)
    # Intra-dorsal: electrodes 65-128
    intra_dorsal_pairs = np.zeros((64, 64), dtype=object)
    for i in range(64):
        for j in range(64):
            intra_dorsal_pairs[i, j] = f"{i+65} ↔ {j+65}"
    
    # Intra-ventral: electrodes 1-64
    intra_ventral_pairs = np.zeros((64, 64), dtype=object)
    for i in range(64):
        for j in range(64):
            intra_ventral_pairs[i, j] = f"{i+1} ↔ {j+1}"
    
    # Inter-grid: dorsal (rows) vs ventral (cols)
    inter_grid_pairs = np.zeros((64, 64), dtype=object)
    for i in range(64):
        for j in range(64):
            inter_grid_pairs[i, j] = f"{i+65} ↔ {j+1}"
    
    # Prepare frames for animation
    frames = []
    
    for frame_idx in range(max_frames):
        # Extract electrode data for this frame
        lg_dorsal = lg_envelope[frame_idx, 64:128]  # Electrodes 65-128
        lg_ventral = lg_envelope[frame_idx, 0:64]    # Electrodes 1-64
        hg_dorsal = hg_envelope[frame_idx, 64:128]
        hg_ventral = hg_envelope[frame_idx, 0:64]
        
        # Reshape to 8×8 grids for envelopes
        lg_dorsal_grid = reshape_to_8x8_grid(lg_dorsal, 'dorsal')
        lg_ventral_grid = reshape_to_8x8_grid(lg_ventral, 'ventral')
        hg_dorsal_grid = reshape_to_8x8_grid(hg_dorsal, 'dorsal')
        hg_ventral_grid = reshape_to_8x8_grid(hg_ventral, 'ventral')
        
        # Extract correlation submatrices for this frame
        lg_corr_frame = lg_corr[frame_idx]  # (128, 128)
        hg_corr_frame = hg_corr[frame_idx]
        hg_pcorr_frame = hg_pcorr[frame_idx]
        
        # LG-C matrices
        lg_intra_dorsal = lg_corr_frame[64:128, 64:128]  # (64, 64)
        lg_intra_ventral = lg_corr_frame[0:64, 0:64]     # (64, 64)
        lg_inter_grid = lg_corr_frame[64:128, 0:64]      # (64, 64)
        
        # HG-C matrices
        hg_corr_intra_dorsal = hg_corr_frame[64:128, 64:128]  # (64, 64)
        hg_corr_intra_ventral = hg_corr_frame[0:64, 0:64]     # (64, 64)
        hg_corr_inter_grid = hg_corr_frame[64:128, 0:64]      # (64, 64)
        
        # HG-PC matrices
        hg_pcorr_intra_dorsal = hg_pcorr_frame[64:128, 64:128]  # (64, 64)
        hg_pcorr_intra_ventral = hg_pcorr_frame[0:64, 0:64]     # (64, 64)
        hg_pcorr_inter_grid = hg_pcorr_frame[64:128, 0:64]      # (64, 64)
        
        # Create electrode labels for hover (matching grid orientation)
        # Ventral: 1-64, Dorsal: 65-128
        # Bottom row (row 0 in Plotly): electrodes 1-8 or 65-72
        ventral_labels = np.zeros((8, 8), dtype=int)
        dorsal_labels = np.zeros((8, 8), dtype=int)
        
        for i in range(64):
            row = i // 8  # Same as grid reshaping
            col = i % 8
            ventral_labels[row, col] = i + 1      # IDs 1-64
            dorsal_labels[row, col] = i + 65      # IDs 65-128
        
        # Create frame with heatmaps (Row 1: 4 envelopes cols 2-5, Row 2: 6 correlations, Row 3: 6 partial correlations)
        frame_data = [
            # Row 1, Col 2-5: Envelope grids (col 1 and 6 are empty)
            go.Heatmap(
                z=lg_dorsal_grid,
                colorscale='Reds',
                zmin=vmin, zmax=vmax,
                showscale=False,
                customdata=dorsal_labels,
                hovertemplate='Electrode: %{customdata}<br>Value: %{z:.2f}<extra></extra>',
                xaxis='x2', yaxis='y2'
            ),
            go.Heatmap(
                z=lg_ventral_grid,
                colorscale='Reds',
                zmin=vmin, zmax=vmax,
                showscale=False,
                customdata=ventral_labels,
                hovertemplate='Electrode: %{customdata}<br>Value: %{z:.2f}<extra></extra>',
                xaxis='x3', yaxis='y3'
            ),
            go.Heatmap(
                z=hg_dorsal_grid,
                colorscale='Reds',
                zmin=vmin, zmax=vmax,
                showscale=False,
                customdata=dorsal_labels,
                hovertemplate='Electrode: %{customdata}<br>Value: %{z:.2f}<extra></extra>',
                xaxis='x4', yaxis='y4'
            ),
            go.Heatmap(
                z=hg_ventral_grid,
                colorscale='Reds',
                zmin=vmin, zmax=vmax,
                showscale=True,
                colorbar=dict(title='Log μV²', x=1.01, y=0.83, len=0.25, yanchor='middle'),
                customdata=ventral_labels,
                hovertemplate='Electrode: %{customdata}<br>Value: %{z:.2f}<extra></extra>',
                xaxis='x5', yaxis='y5'
            ),
            # Row 2, Col 1-6: Correlation matrices (LG-C and HG-C)
            go.Heatmap(
                z=lg_intra_dorsal,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_dorsal_pairs,
                hovertemplate='%{customdata}<br>Corr: %{z:.3f}<extra></extra>',
                xaxis='x7', yaxis='y7'
            ),
            go.Heatmap(
                z=lg_intra_ventral,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_ventral_pairs,
                hovertemplate='%{customdata}<br>Corr: %{z:.3f}<extra></extra>',
                xaxis='x8', yaxis='y8'
            ),
            go.Heatmap(
                z=lg_inter_grid,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=inter_grid_pairs,
                hovertemplate='%{customdata}<br>Corr: %{z:.3f}<extra></extra>',
                xaxis='x9', yaxis='y9'
            ),
            go.Heatmap(
                z=hg_corr_intra_dorsal,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_dorsal_pairs,
                hovertemplate='%{customdata}<br>Corr: %{z:.3f}<extra></extra>',
                xaxis='x10', yaxis='y10'
            ),
            go.Heatmap(
                z=hg_corr_intra_ventral,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_ventral_pairs,
                hovertemplate='%{customdata}<br>Corr: %{z:.3f}<extra></extra>',
                xaxis='x11', yaxis='y11'
            ),
            go.Heatmap(
                z=hg_corr_inter_grid,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=True,
                colorbar=dict(title='Correlation', x=1.01, y=0.50, len=0.25, yanchor='middle'),
                customdata=inter_grid_pairs,
                hovertemplate='%{customdata}<br>Corr: %{z:.3f}<extra></extra>',
                xaxis='x12', yaxis='y12'
            ),
            # Row 3, Col 1-6: Partial Correlation matrices (HG-PC)
            go.Heatmap(
                z=hg_pcorr_intra_dorsal,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_dorsal_pairs,
                hovertemplate='%{customdata}<br>PCorr: %{z:.3f}<extra></extra>',
                xaxis='x13', yaxis='y13'
            ),
            go.Heatmap(
                z=hg_pcorr_intra_ventral,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_ventral_pairs,
                hovertemplate='%{customdata}<br>PCorr: %{z:.3f}<extra></extra>',
                xaxis='x14', yaxis='y14'
            ),
            go.Heatmap(
                z=hg_pcorr_inter_grid,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=inter_grid_pairs,
                hovertemplate='%{customdata}<br>PCorr: %{z:.3f}<extra></extra>',
                xaxis='x15', yaxis='y15'
            ),
            go.Heatmap(
                z=hg_pcorr_intra_dorsal,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_dorsal_pairs,
                hovertemplate='%{customdata}<br>PCorr: %{z:.3f}<extra></extra>',
                xaxis='x16', yaxis='y16'
            ),
            go.Heatmap(
                z=hg_pcorr_intra_ventral,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=False,
                customdata=intra_ventral_pairs,
                hovertemplate='%{customdata}<br>PCorr: %{z:.3f}<extra></extra>',
                xaxis='x17', yaxis='y17'
            ),
            go.Heatmap(
                z=hg_pcorr_inter_grid,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                showscale=True,
                colorbar=dict(title='Partial Corr', x=1.01, y=0.17, len=0.25, yanchor='middle'),
                customdata=inter_grid_pairs,
                hovertemplate='%{customdata}<br>PCorr: %{z:.3f}<extra></extra>',
                xaxis='x18', yaxis='y18'
            ),
        ]
        
        # Frame metadata (use HG time as reference since it has more frames)
        current_time = hg_times[frame_idx]
        
        # Determine current event status
        in_stimulus = stim_onset_rel <= current_time - onset_time <= stim_offset_rel
        in_speech = (speech_onset_rel is not None and 
                    speech_onset_rel <= current_time - onset_time <= speech_offset_rel)
        
        # Build status indicators
        status_parts = []
        if in_stimulus:
            status_parts.append('🔴 <b>STIMULUS</b>')
        if in_speech:
            status_parts.append('🟢 <b>SPEECH</b>')
        status_str = ' | '.join(status_parts) if status_parts else ''
        
        # Create shapes for visual indicators (colored bars at bottom of figure)
        shapes = []
        if in_stimulus:
            shapes.append(dict(
                type="rect",
                xref="paper", yref="paper",
                x0=0, x1=1, y0=-0.08, y1=-0.05,
                fillcolor="red", opacity=0.7,
                line_width=0
            ))
        if in_speech:
            shapes.append(dict(
                type="rect",
                xref="paper", yref="paper",
                x0=0, x1=1, y0=-0.12, y1=-0.09,
                fillcolor="green", opacity=0.7,
                line_width=0
            ))
        
        frames.append(go.Frame(
            data=frame_data,
            name=str(frame_idx),
            layout=go.Layout(
                title_text=(f"Frame: {frame_idx:03d}/{max_frames} (HG) | "
                           f"Time: {current_time:.3f}s | "
                           f"{status_str if status_str else 'Pre-stimulus'}"),
                shapes=shapes
            )
        ))
    
    # Add initial frame data
    # Row 1: Envelopes (cols 2-5, centered)
    fig.add_trace(frames[0].data[0], row=1, col=2)
    fig.add_trace(frames[0].data[1], row=1, col=3)
    fig.add_trace(frames[0].data[2], row=1, col=4)
    fig.add_trace(frames[0].data[3], row=1, col=5)
    # Row 2: Correlations (all 6 cols)
    fig.add_trace(frames[0].data[4], row=2, col=1)
    fig.add_trace(frames[0].data[5], row=2, col=2)
    fig.add_trace(frames[0].data[6], row=2, col=3)
    fig.add_trace(frames[0].data[7], row=2, col=4)
    fig.add_trace(frames[0].data[8], row=2, col=5)
    fig.add_trace(frames[0].data[9], row=2, col=6)
    # Row 3: Partial Correlations (all 6 cols)
    fig.add_trace(frames[0].data[10], row=3, col=1)
    fig.add_trace(frames[0].data[11], row=3, col=2)
    fig.add_trace(frames[0].data[12], row=3, col=3)
    fig.add_trace(frames[0].data[13], row=3, col=4)
    fig.add_trace(frames[0].data[14], row=3, col=5)
    fig.add_trace(frames[0].data[15], row=3, col=6)
    
    # Add frames to figure
    fig.frames = frames
    
    # Build compact title with timing info
    trial_title = (f"{metadata['session_date']} | {metadata['task']} | {metadata['stimulus']} | "
                  f"Rep {metadata['repetition_index']} Trial {metadata['trial_number']}")
    
    # Create timing annotations (compact, single line - very tight to top)
    timing_annotations = [
        dict(text=f'🔴 Stim: {stim_onset_rel:.2f}s-{stim_offset_rel:.2f}s', 
             x=0.40, y=1.02, xref='paper', yref='paper', showarrow=False,
             font=dict(color='red', size=10)),
        dict(text=(f'🟢 Speech: {speech_onset_rel:.2f}s-{speech_offset_rel:.2f}s (lat: {metadata["speech_latency_s"]:.2f}s)' 
                  if speech_onset_rel is not None 
                  else 'Speech: N/A'),
             x=0.70, y=1.02, xref='paper', yref='paper', showarrow=False,
             font=dict(color='green' if speech_onset_rel else 'gray', size=10)),
    ]
    
    # Update layout (compact)
    fig.update_layout(
        title=dict(
            text=trial_title,
            x=0.5,
            xanchor='center',
            font=dict(size=12)
        ),
        height=1000,  # Balanced height - all 3 rows visible with proper square aspect ratios
        width=1800,
        showlegend=False,
        margin=dict(t=25, b=5, l=40, r=40),  # AGGRESSIVE margin reduction - squeeze tight!
        updatemenus=[
            dict(
                type='buttons',
                direction='right',
                showactive=False,
                x=0.02,
                y=1.01,
                xanchor='left',
                yanchor='bottom',
                pad=dict(r=3, t=3),
                buttons=[
                    dict(label='◀◀', method='animate',
                         args=[None, dict(frame=dict(duration=0), fromcurrent=False, mode='immediate')]),
                    dict(label='▶', method='animate',
                         args=[None, dict(frame=dict(duration=100, redraw=True), 
                                         fromcurrent=True, mode='immediate')]),
                    dict(label='⏸', method='animate',
                         args=[[None], dict(frame=dict(duration=0), mode='immediate')]),
                    dict(label='1x', method='animate',
                         args=[None, dict(frame=dict(duration=100))]),
                    dict(label='2x', method='animate',
                         args=[None, dict(frame=dict(duration=50))]),
                    dict(label='5x', method='animate',
                         args=[None, dict(frame=dict(duration=20))]),
                    dict(label='10x', method='animate',
                         args=[None, dict(frame=dict(duration=10))]),
                ]
            )
        ]
    )
    
    # Add timing annotations to existing subplot title annotations
    for ann in timing_annotations:
        fig.add_annotation(ann)
    
    # Update axes to hide ticks for all panels and constrain aspect ratios
    for row in range(1, 4):  # 3 rows
        for col in range(1, 7):  # 6 columns
            fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=row, col=col)
            fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=row, col=col)
    
    # Constrain aspect ratio to be SQUARE - using constrain='domain' to avoid padding
    # Row 1: envelope grids (cols 2-5)
    for col in range(2, 6):
        fig.update_yaxes(scaleanchor=f"x{col}", scaleratio=1, constrain='domain', row=1, col=col)
    
    # Row 2: correlation matrices (all 6 cols)
    for col in range(1, 7):
        x_idx = 6 + col  # x7-x12
        fig.update_yaxes(scaleanchor=f"x{x_idx}", scaleratio=1, constrain='domain', row=2, col=col)
    
    # Row 3: partial correlation matrices (all 6 cols)
    for col in range(1, 7):
        x_idx = 12 + col  # x13-x18
        fig.update_yaxes(scaleanchor=f"x{x_idx}", scaleratio=1, constrain='domain', row=3, col=col)
    
    # Make subplot titles (first 18 annotations) compact with minimal padding
    # The first 18 annotations are the subplot titles (3 rows × 6 cols), the rest are timing indicators
    for i, annotation in enumerate(fig.layout.annotations):
        if i < 18:  # Subplot titles only
            annotation.font.size = 7
            annotation.font.color = 'black'
            annotation.yshift = -35  # Position titles close to panels
    
    return fig


def parse_trial_id(trial_id_str):
    """Parse trial ID string into components."""
    parts = trial_id_str.split('_')
    return {
        'session_date': f"{parts[0]}_{parts[1]}_{parts[2]}",
        'task': parts[3],
        'block': parts[4],
        'stimulus': parts[5],
        'rep_idx': int(parts[6].replace('rep', '')),
        'trial_id': int(parts[7].replace('trial', ''))
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Generate trial animation')
    parser.add_argument('--trial', required=True, 
                       help='Trial ID (e.g., "2022_09_22_SRT_01_BAH_rep0_trial3")')
    parser.add_argument('--output-dir', default=None,
                       help='Output directory (default: data/processed/animations)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("TRIAL ANIMATION GENERATOR (MVP - Phase 1)")
    print("=" * 80)
    print(f"\nTrial: {args.trial}")
    
    # Parse trial ID
    trial_info = parse_trial_id(args.trial)
    print(f"  Session: {trial_info['session_date']}")
    print(f"  Task: {trial_info['task']}")
    print(f"  Stimulus: {trial_info['stimulus']}")
    print(f"  Rep: {trial_info['rep_idx']}, Trial: {trial_info['trial_id']}")
    
    # Setup paths
    project_dir = get_project_root()
    data_dir = get_data_root()
    
    lg_processed_dir = os.path.join(project_dir, "data/processed/angrick_lglp")
    hg_processed_dir = os.path.join(data_dir, "processed/angrick_hglp")
    
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(project_dir, "data/processed/animations")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nLGLP data: {lg_processed_dir}")
    print(f"HGLP data: {hg_processed_dir}")
    print(f"Output: {output_dir}")
    
    # Find and load LGLP envelope data
    print(f"\nLoading LGLP envelope data...")
    lg_file = find_trial_file_from_db(
        lg_processed_dir,
        trial_info['session_date'],
        trial_info['task'],
        trial_info['stimulus'],
        trial_info['rep_idx'],
        trial_info['trial_id'],
        'envelope'
    )
    if not lg_file:
        print(f"❌ LGLP envelope file not found")
        return 1
    
    lg_data = load_envelope_data(lg_file)
    print(f"  ✅ Loaded {lg_data['data'].shape[0]} frames from {os.path.basename(lg_file)}")
    
    # Find and load HGLP envelope data
    print(f"\nLoading HGLP envelope data...")
    hg_file = find_trial_file_from_db(
        hg_processed_dir,
        trial_info['session_date'],
        trial_info['task'],
        trial_info['stimulus'],
        trial_info['rep_idx'],
        trial_info['trial_id'],
        'envelope'
    )
    if not hg_file:
        print(f"❌ HGLP envelope file not found")
        return 1
    
    hg_data = load_envelope_data(hg_file)
    print(f"  ✅ Loaded {hg_data['data'].shape[0]} frames from {os.path.basename(hg_file)}")
    
    # Find and load LGLP correlation data
    print(f"\nLoading LGLP correlation data...")
    lg_corr_file = find_trial_file_from_db(
        lg_processed_dir,
        trial_info['session_date'],
        trial_info['task'],
        trial_info['stimulus'],
        trial_info['rep_idx'],
        trial_info['trial_id'],
        'correlation_matrix'
    )
    if not lg_corr_file:
        print(f"❌ LGLP correlation file not found")
        return 1
    
    lg_corr_data = load_correlation_data(lg_corr_file)
    print(f"  ✅ Loaded {lg_corr_data['data'].shape[0]} frames from {os.path.basename(lg_corr_file)}")
    
    # Find and load HGLP correlation data
    print(f"\nLoading HGLP correlation data...")
    hg_corr_file = find_trial_file_from_db(
        hg_processed_dir,
        trial_info['session_date'],
        trial_info['task'],
        trial_info['stimulus'],
        trial_info['rep_idx'],
        trial_info['trial_id'],
        'correlation_matrix'
    )
    if not hg_corr_file:
        print(f"❌ HGLP correlation file not found")
        return 1
    
    hg_corr_data = load_correlation_data(hg_corr_file)
    print(f"  ✅ Loaded {hg_corr_data['data'].shape[0]} frames from {os.path.basename(hg_corr_file)}")
    
    # TODO: Add HGLP partial correlation data later
    # For now, create dummy HG-PC data by copying HG-C
    print(f"\nUsing HG-C as placeholder for HG-PC (Row 3)...")
    hg_pcorr_data = hg_corr_data  # Placeholder
    
    # Create animation figure
    print(f"\nGenerating animation figure...")
    fig = create_animation_figure(lg_data, hg_data, lg_corr_data, hg_corr_data, hg_pcorr_data)
    
    # Save HTML
    output_file = os.path.join(output_dir, f"{args.trial}_animation.html")
    fig.write_html(output_file)
    
    print(f"\n✅ Animation saved: {output_file}")
    print(f"\nTo view: open {output_file}")
    
    print(f"\n{'='*80}")
    print("DONE!")
    print(f"{'='*80}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

