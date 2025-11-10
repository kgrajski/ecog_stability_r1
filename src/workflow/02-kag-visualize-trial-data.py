#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualization workflow script for ECoG trial data (SRT, KRT, and future tasks).

This script creates comprehensive 2x2 subplot visualizations for processed ECoG envelope data:
- Top Left: Dorsal ECoG envelope (channels 65-128, unrolled)
- Top Right: Ventral ECoG envelope (channels 1-64, unrolled)
- Bottom Left: Speech envelope + raw analog + VAD labels + stimulus markers
- Bottom Right: Same as bottom left (duplicate as requested)

All subplots share synchronized x-axes - zooming/panning on any subplot will update all others.

The script processes CSV files from the ETL pipeline and generates interactive HTML visualizations
with enhanced hover information for VAD parameter fine-tuning. Output files use centralized
filename generation for consistency with the overall data pipeline.

Features:
- Task-agnostic processing (SRT, KRT, future tasks)
- Unified color scaling across both ECoG grids for direct comparison
- Enhanced hover data showing VAD calculation details (thresholds, signal heights)
- Synchronized x-axis zooming across all subplots
- Consistent filename handling using TrialData.generate_filename()

Author: kag
Created: 2025-01-13
Updated: 2025-02-01 (Made task-agnostic for SRT/KRT compatibility)
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.visualization.trial_visualizer import TrialDataVisualizer  # noqa: E402


def detect_available_tasks(processed_base_dir):
    """
    Detect which tasks have processed data available.
    
    Args:
        processed_base_dir: Base processed data directory
        
    Returns:
        List of available tasks and their data directories
    """
    task_dirs = []
    
    # Check for unified trial_data directory (new structure)
    trial_data_dir = os.path.join(processed_base_dir, "trial_data")
    if os.path.exists(trial_data_dir) and os.listdir(trial_data_dir):
        task_dirs.append(("UNIFIED", trial_data_dir))
    
    # Check for legacy SRT data directory (backward compatibility)
    srt_dir = os.path.join(processed_base_dir, "syllable_repetition_feature_data")
    if os.path.exists(srt_dir) and os.listdir(srt_dir):
        task_dirs.append(("SRT_LEGACY", srt_dir))
    
    return task_dirs


def main():
    """Main visualization workflow for ECoG trial data (SRT, KRT, and future tasks)."""

    script_name = "02-kag-visualize-trial-data"
    start_time = time.perf_counter()
    print("*** " + script_name + " - START ***")

    print("=" * 80)
    print("ECOG TRIAL VISUALIZATION WORKFLOW")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # =========================================================================
    # CONFIGURATION
    # =========================================================================

    # Directory configuration
    # Data source: r1 local processed data (LGLP) or ecog_stability (HGLP)
    from src.utils.paths import get_project_root, get_data_root  # noqa: E402
    
    # For LGLP: use r1's local data
    project_dir = get_project_root()
    
    # For HGLP: point to ecog_stability (auto-detected)
    data_dir_hglp = get_data_root()  # Auto-detects Mac or AWS location
    
    # -------------------------------------------------------------------------
    # SELECT PREPROCESSING METHOD TO VISUALIZE
    # -------------------------------------------------------------------------
    preprocessing_method = "low_gamma"   # Options: "high_gamma", "low_gamma"
    # preprocessing_method = "high_gamma"  # Uncomment to visualize HGLP instead
    
    # Set directory based on preprocessing method
    if preprocessing_method == "high_gamma":
        processed_base_dir = os.path.join(data_dir_hglp, "processed/angrick_hglp")
    elif preprocessing_method == "low_gamma":
        processed_base_dir = os.path.join(project_dir, "data/processed/angrick_lglp")
    else:
        raise ValueError(f"Unknown preprocessing method: {preprocessing_method}")
    
    # Detect available tasks and their data directories
    available_tasks = detect_available_tasks(processed_base_dir)
    
    if not available_tasks:
        print("❌ No processed task data found!")
        return
        
    print("\n📊 Available Data:")
    for data_type, data_dir in available_tasks:
        print(f"  - {data_type}: {os.path.basename(data_dir)}")
    
    # Use first available data directory (preferring unified structure)
    data_type, processed_dir = available_tasks[0]

    # Visualization filtering configuration (None = process all)
    # Filters work for both SRT (e.g., "BAH", "SAH") and KRT (e.g., "KRT") stimuli
    session_filter = None  # None for all sessions, or list like ["2022_09_22"]
    task_filter = None  # None for all tasks, or list like ["SRT"], ["KRT"]
    stimulus_filter = None  # None for all stimuli, or list like ["BAH"]
    rep_filter = None  # None for all reps, or list like [1, 2]
    
    # Feature type configuration (NEW)
    # Options: "correlation_matrix" (LG-C) or "partial_correlation_matrix" (LG-PC)
    feature_type = "correlation_matrix"  # View correlation matrices


    # =========================================================================
    # PROCESSING
    # =========================================================================

    print("\nConfiguration:")
    print(f"  Data source: {data_type}")
    print(f"  Processed data directory: {processed_dir}")
    print(f"  Session filter: {session_filter or 'All sessions'}")
    print(f"  Stimulus filter: {stimulus_filter or 'All stimuli'}")
    print(
        f"  Repetition filter: {rep_filter if rep_filter is not None else 'All repetitions'}"
    )
    print(f"  Task filter: {task_filter or 'All tasks'}")

    # Create visualizer
    print("\nInitializing TrialDataVisualizer...")
    visualizer = TrialDataVisualizer(
        processed_dir,
        enable_compression=True,  # Enable compression for efficient storage
        compression_level=6,  # Balance between compression ratio and speed
    )

    # Run visualization workflow
    print("\nStarting visualization generation...")
    print(
        f"Filters: session={session_filter}, stimulus={stimulus_filter}, rep={rep_filter}, task={task_filter}"
    )

    try:
        # Generate envelope visualizations (existing functionality)
        if 1:
            visualizer.visualize_trials(
                session_filter=session_filter,
                stimulus_filter=stimulus_filter,
                rep_filter=rep_filter,
                task_filter=task_filter,
            )

        # Generate matrix visualizations (new functionality)
        if 1:
            print(f"\nStarting matrix visualization generation for {feature_type}...")
            visualizer.visualize_trial_matrices(
                feature_type=feature_type,  # NEW: specify correlation vs partial correlation
                session_filter=session_filter,
                stimulus_filter=stimulus_filter,
                rep_filter=rep_filter,
                task_filter=task_filter,
            )

        # Generate spatial matrix visualizations (variation #1)
        if 1:
            print(f"\nStarting spatial matrix visualization generation for {feature_type}...")
            visualizer.visualize_trial_matrices_spatial(
                feature_type=feature_type,  # NEW: specify correlation vs partial correlation
                session_filter=session_filter,
                stimulus_filter=stimulus_filter,
                rep_filter=rep_filter,
                task_filter=task_filter,
            )

        # Generate distance decay analysis (variation #2)
        if 0:
            print(f"\nStarting distance decay analysis for {feature_type}...")
            visualizer.visualize_correlation_distance_decay(
                feature_type=feature_type,  # NEW: specify correlation vs partial correlation
                session_filter=session_filter,
                stimulus_filter=stimulus_filter,
                rep_filter=rep_filter,  # Pass for consistency (ignored internally)
                task_filter=task_filter,
                use_fisher_z=False,  # Data already in Fisher Z format from ETL - no double transform!
                correlation_aggregation="absolute",  # Use absolute value to prevent cancellation
            )

        print("\n✅ Visualization generation completed successfully!")

    except Exception as e:
        print(f"\n❌ ERROR during visualization generation: {str(e)}")
        raise

    print(f"\nTotal elapsed time: {time.perf_counter() - start_time:.4f} seconds")
    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()

