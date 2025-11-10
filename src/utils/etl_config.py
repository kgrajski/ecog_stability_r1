#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared ETL configuration for both single and multi-GPU processing.

This module provides common configuration functions used by:
- 01-kag-etl-ecog-data.py (single GPU)
- 01-kag-etl-ecog-data-ray.py (multi-GPU Ray)

Author: kag
Created: 2025-01-31
"""

import os
from src.utils.paths import get_project_root


def get_etl_config():
    """
    Get shared ETL configuration for consistent processing across single and multi-GPU scripts.
    
    Returns:
        dict: Complete ETL configuration including all parameters needed for UnifiedTaskETL
    """
    project_dir = get_project_root()
    
    return {
        # Directory configuration
        'project_dir': project_dir,
        'interim_dir': os.path.join(project_dir, "data/interim/angrick_hglp"),
        'processed_dir': os.path.join(project_dir, "data/processed/angrick_hglp"),
        
        # ETL processing configuration
        'preprocessing_method': "high_gamma",
        'feature_extraction_method': "envelope",
        
        # Trial window configuration (in milliseconds)
        'pre_stimulus_offset_ms': 144,
        'trial_duration_ms': 1000 + 144 * 12,  # 1000 + pre_stimulus_offset_ms * 12
        
        # Processing configuration: Currently focused on single trial for testing
        'session_dates_subset': ["2022_09_22"],  # None = process all sessions
        'tasks_filter': ["SRT"],      # List of tasks to process: ["SRT", "KRT"] or None for all
        'blocks_filter': ["01"],       # List of blocks to process: ["01", "02"] or None for all  
        'stimuli_subset': ["BAH"],      # None = process all stimuli  
        'repetitions_subset': None,  # None = process all repetitions
        
        # Method-specific configuration
        'preprocessing_config': {
            # High-gamma preprocessing options (following Angrick et al.)
            "apply_zero_mean": True,
            "bandpass_low": 70.0,
            "bandpass_high": 170.0,
            "bandpass_order": 4,
            "enable_notch_120hz": True,
            "notch_bandwidth": 4.0,
            "notch_order": 4,
        },
        
        'feature_extraction_config': {
            "window_length": 48,
            "overlap_ratio": 0.75,
            "envelope_method": "hilbert",
            "smoothing_window": None,
            "log_transform": True,
            "enable_vad_labeling": True,
            "vad_threshold_k": 1.5,
            "valid_trial_buffer_windows": 3,  # Buffer windows required at end of trial
        },
        
        # Bad channel detection and imputation configuration
        'bad_channel_config': {
            # Detection settings
            "constant_std_threshold": 1e-6,
            "amplitude_outlier_factor": 10.0,
            "zero_signal_threshold": 1e-9,
            "enable_constant_detection": True,
            "enable_amplitude_detection": True,
            "enable_zero_detection": True,
            # Imputation settings
            "enable_imputation": True,
            "imputation_method": "simple_average",
            "max_imputation_distance": 1,
            "min_neighbors_required": 2,
        },
        
        # ETL initialization options
        'create_debug_plots': True,
    }


def get_multi_gpu_test_config():
    """
    Get streamlined test configuration for 8-GPU validation.
    All 8 GPUs process BAH stimulus with first 2 repetitions for quick testing.
    
    Returns:
        dict: ETL configuration for 8-GPU testing
    """
    config = get_etl_config()
    
    # Override for 8-GPU session-based test (each GPU gets one session)
    config.update({
        'session_dates_subset': [
            "2022_09_22", "2022_09_23", "2022_09_28", "2022_09_30",
            "2022_10_05", "2022_10_06", "2022_10_10", "2022_10_27"
        ],  # 8 sessions = 1 per GPU
        'blocks_filter': ["01"],       # Just block 01 to limit scope  
        'stimuli_subset': ["BAH"],     # Just BAH stimulus for quick testing
        'repetitions_subset': [1, 2],  # Just first 2 repetitions = 16 trials total (8 sessions × 1 stimulus × 2 reps)
        'tasks_filter': ["SRT"],       # Only SRT
    })
    
    return config


def get_production_config():
    """
    Get production configuration for processing all 780 SRT trials.
    
    Returns:
        dict: ETL configuration for full SRT dataset processing
    """
    config = get_etl_config()
    
    # Override for full SRT dataset
    config.update({
        'session_dates_subset': None,  # Process all sessions
        'blocks_filter': None,         # Process all blocks
        'stimuli_subset': None,        # Process all stimuli
        'repetitions_subset': None,    # Process all repetitions
        'tasks_filter': ["SRT"],       # Only SRT for now
    })
    
    return config


def get_full_partial_correlation_timing_test_config():
    """
    Get configuration for timing test of full partial correlation computation.
    Small subset for estimating total runtime.
    
    Returns:
        dict: ETL configuration for full partial correlation timing test
    """
    config = get_etl_config()
    
    # Override for timing test (small subset)
    config.update({
        'session_dates_subset': ["2022_09_22", "2022_09_23"],  # Just 2 sessions for timing
        'blocks_filter': ["01"],       # Just block 01
        'stimuli_subset': ["BAH"],     # Just BAH stimulus
        'repetitions_subset': [1, 2],  # Just first 2 repetitions = 4 trials total
        'tasks_filter': ["SRT"],       # Only SRT
    })
    
    return config


def get_full_partial_correlation_production_config():
    """
    Get production configuration for processing all 780 SRT trials with full partial correlation.
    
    Returns:
        dict: ETL configuration for full SRT dataset with full partial correlation
    """
    config = get_etl_config()
    
    # Override for full SRT dataset with full partial correlation
    config.update({
        'session_dates_subset': None,  # Process all sessions
        'blocks_filter': None,         # Process all blocks
        'stimuli_subset': None,        # Process all stimuli
        'repetitions_subset': None,    # Process all repetitions
        'tasks_filter': ["SRT"],       # Only SRT for now
    })
    
    return config


def get_full_dataset_config():
    """
    Get configuration for processing the complete dataset (2700 trials: SRT + KRT).
    
    Returns:
        dict: ETL configuration for full dataset processing
    """
    config = get_etl_config()
    
    # Override for complete dataset
    config.update({
        'session_dates_subset': None,  # Process all sessions
        'blocks_filter': None,         # Process all blocks
        'stimuli_subset': None,        # Process all stimuli
        'repetitions_subset': None,    # Process all repetitions
        'tasks_filter': None,          # Process both SRT and KRT
    })
    
    return config


def validate_etl_config(config):
    """
    Validate ETL configuration and check that required directories exist.
    
    Args:
        config (dict): ETL configuration from get_etl_config()
        
    Returns:
        tuple: (is_valid, error_message, available_tasks)
    """
    interim_dir = config['interim_dir']
    
    # Check that interim directory exists
    if not os.path.exists(interim_dir):
        return False, f"Interim directory does not exist: {interim_dir}", []
    
    # Check that interim database exists
    interim_db_path = os.path.join(interim_dir, "ecog_task_metadata.db")
    if not os.path.exists(interim_db_path):
        return False, f"Interim database does not exist: {interim_db_path}", []
    
    # Check available tasks
    srt_csv_dir = os.path.join(interim_dir, "syllable_repetition_sample_data")
    krt_csv_dir = os.path.join(interim_dir, "keyword_reading_sample_data")
    
    available_tasks = []
    if os.path.exists(srt_csv_dir):
        available_tasks.append("SRT")
    if os.path.exists(krt_csv_dir):
        available_tasks.append("KRT")
    
    if not available_tasks:
        return False, "No interim CSV directories found", []
    
    return True, None, available_tasks


def format_config_for_display(config_dict, config_name):
    """
    Format a configuration dictionary for user-friendly display.
    Simple one-key-per-line format.
    """
    lines = [f"{config_name}:"]
    for key, value in config_dict.items():
        lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def display_etl_config(config):
    """
    Display ETL configuration in a user-friendly format.
    
    Args:
        config (dict): ETL configuration from get_etl_config()
    """
    print("\nETL Configuration:")
    print(f"  Interim directory: {config['interim_dir']}")
    print(f"  Processed directory: {config['processed_dir']}")
    print(f"  Preprocessing method: {config['preprocessing_method']}")
    print(f"  Feature extraction method: {config['feature_extraction_method']}")
    print(f"  Trial window: -{config['pre_stimulus_offset_ms']}ms to +{config['trial_duration_ms']}ms")

    if config['session_dates_subset']:
        print(f"  Session subset: {config['session_dates_subset']}")
    else:
        print("  Processing all sessions")

    if config['tasks_filter']:
        print(f"  Tasks filter: {config['tasks_filter']}")
    else:
        print("  Processing all tasks")

    if config['blocks_filter']:
        print(f"  Blocks filter: {config['blocks_filter']}")
    else:
        print("  Processing all blocks")

    if config['stimuli_subset']:
        print(f"  Stimuli subset: {config['stimuli_subset']}")
    else:
        print("  Processing all stimuli")

    if config['repetitions_subset']:
        print(f"  Repetitions subset: {config['repetitions_subset']}")
    else:
        print("  Processing all repetitions")

    print(f"\n{format_config_for_display(config['preprocessing_config'], 'Preprocessing')}")
    print(f"{format_config_for_display(config['feature_extraction_config'], 'Feature Extraction')}")
    print(f"{format_config_for_display(config['bad_channel_config'], 'Bad Channel Detection')}")


def get_lglp_production_config():
    """
    Get production configuration for LGLP (low-gamma) processing: LGLP envelope + LG-C + LG-PC.
    Processes all tasks and sessions with low-gamma band (30-55Hz).
    
    Returns:
        dict: ETL configuration for full LGLP dataset processing
    """
    project_dir = get_project_root()
    
    return {
        # Directory configuration - parallel to HGLP
        'project_dir': project_dir,
        'interim_dir': os.path.join(project_dir, "data/interim/angrick_lglp"),
        'processed_dir': os.path.join(project_dir, "data/processed/angrick_lglp"),
        
        # ETL processing configuration
        'preprocessing_method': "low_gamma",  # Factory key for LowGammaPreprocessor
        'feature_extraction_method': "envelope",
        
        # Trial window configuration (in milliseconds)
        'pre_stimulus_offset_ms': 144,
        'trial_duration_ms': 1000 + 144 * 12,
        
        # Process everything (all tasks, sessions, stimuli, repetitions)
        'session_dates_subset': None,
        'tasks_filter': None,
        'blocks_filter': None,
        'stimuli_subset': None,
        'repetitions_subset': None,
        
        # Low-gamma preprocessing configuration
        'preprocessing_config': {
            "apply_zero_mean": True,
            "bandpass_low": 30.0,   # Low-gamma band
            "bandpass_high": 55.0,  # Low-gamma band
            "bandpass_order": 4,
            "enable_notch_60hz": True,  # 60Hz notch for low-gamma (vs 120Hz for high-gamma)
            "notch_bandwidth": 4.0,     # ±2 Hz → 58-62 Hz rejection
            "notch_order": 4,
        },
        
        # Feature extraction config (identical to HGLP)
        'feature_extraction_config': {
            "window_length": 48,
            "overlap_ratio": 0.75,
            "envelope_method": "hilbert",
            "smoothing_window": None,
            "log_transform": True,
            "enable_vad_labeling": True,
            "vad_threshold_k": 1.5,
            "valid_trial_buffer_windows": 3,
        },
        
        # Bad channel detection and imputation (identical to HGLP)
        'bad_channel_config': {
            "constant_std_threshold": 1e-6,
            "amplitude_outlier_factor": 10.0,
            "zero_signal_threshold": 1e-9,
            "enable_constant_detection": True,
            "enable_amplitude_detection": True,
            "enable_zero_detection": True,
            "enable_imputation": True,
            "imputation_method": "simple_average",
            "max_imputation_distance": 1,
            "min_neighbors_required": 2,
        },
        
        'create_debug_plots': True,
    }


def get_lglp_test_config():
    """
    Get test configuration for LGLP: quick test with BAH stimulus only.
    
    Returns:
        dict: ETL configuration for LGLP testing
    """
    config = get_lglp_production_config()
    
    # Override for quick test
    config.update({
        'session_dates_subset': ["2022_09_22"],
        'tasks_filter': ["SRT"],
        'blocks_filter': ["01"],
        'stimuli_subset': ["BAH"],
        'repetitions_subset': [1, 2],
    })
    
    return config
