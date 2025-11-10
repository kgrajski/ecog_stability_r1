#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Unified ECoG Task Data ETL Processing Workflow
Supports both Syllable Repetition Task (SRT) and Keyword Reading Task (KRT) data.
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.etl.base_etl import UnifiedTaskETL  # noqa: E402
from src.utils.paths import get_project_root, get_data_root  # noqa: E402


def format_config_for_display(config_dict, config_name):
    """
    Format a configuration dictionary for user-friendly display.
    Simple one-key-per-line format.
    """
    lines = [f"{config_name}:"]
    for key, value in config_dict.items():
        lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def main():
    """Main ETL workflow for processing syllable repetition data."""

    script_name = "01-kag-etl-ecog-data"
    start_time = time.perf_counter()
    print("*** " + script_name + " - START ***")

    print("=" * 80)
    print("UNIFIED ECOG TASK DATA ETL PROCESSING WORKFLOW")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # =========================================================================
    # CONFIGURATION
    # =========================================================================

    # Directory configuration
    # Data source: ecog_stability (shared interim raw data, auto-detected)
    data_dir = get_data_root()  # Auto-detects Mac or AWS location
    interim_dir = os.path.join(data_dir, "interim/angrick")
    
    # Output directory: ecog_stability_r1 (local processed data)
    project_dir = get_project_root()

    # -------------------------------------------------------------------------
    # SELECT PREPROCESSING METHOD
    # -------------------------------------------------------------------------
    preprocessing_method = "low_gamma"   # Options: "high_gamma", "low_gamma"
    # preprocessing_method = "high_gamma"  # Uncomment to use HGLP instead
    
    # -------------------------------------------------------------------------
    # CONFIGURE PREPROCESSING (based on method selected above)
    # -------------------------------------------------------------------------
    if preprocessing_method == "high_gamma":
        processed_dir = os.path.join(project_dir, "data/processed/angrick_hglp")
        preprocessing_config = {
            "apply_zero_mean": True,
            "bandpass_low": 70.0,
            "bandpass_high": 170.0,
            "bandpass_order": 4,
            "enable_notch_120hz": True,
            "notch_bandwidth": 4.0,
            "notch_order": 4,
        }
    elif preprocessing_method == "low_gamma":
        processed_dir = os.path.join(project_dir, "data/processed/angrick_lglp")
        preprocessing_config = {
            "apply_zero_mean": True,
            "bandpass_low": 30.0,
            "bandpass_high": 55.0,
            "bandpass_order": 4,
            "enable_notch_60hz": True,
            "notch_bandwidth": 4.0,
            "notch_order": 4,
        }
    else:
        raise ValueError(f"Unknown preprocessing method: {preprocessing_method}")
    
    # -------------------------------------------------------------------------
    # FEATURE EXTRACTION CONFIGURATION
    # -------------------------------------------------------------------------
    feature_extraction_method = "envelope"
    
    feature_extraction_config = {
        "window_length": 96,      # LGLP: 96ms window (~3 periods at 30Hz)
        "overlap_ratio": 0.875,   # LGLP: 96ms × 0.125 = 12ms stride (matches HGLP)
        "envelope_method": "hilbert",
        "smoothing_window": None,
        "log_transform": True,
        "enable_vad_labeling": True,
        "vad_threshold_k": 1.5,
        "valid_trial_buffer_windows": 3,
    }
    
    # -------------------------------------------------------------------------
    # TRIAL WINDOW CONFIGURATION
    # -------------------------------------------------------------------------
    pre_stimulus_offset_ms = 144
    trial_duration_ms = 1000 + pre_stimulus_offset_ms * 12
    
    # -------------------------------------------------------------------------
    # PROCESSING FILTERS
    # -------------------------------------------------------------------------
    session_dates_subset = None  # List of sessions ["2022_09_22"] or None for all
    tasks_filter = ["SRT"]  # List of tasks to process: ["SRT", "KRT"] or None for all
    blocks_filter = None  # List of blocks to process: ["01", "02"] or None for all  
    stimuli_subset = None  # None = process all stimuli  
    repetitions_subset = None  # None = process all repetitions
    
    # -------------------------------------------------------------------------
    # BAD CHANNEL DETECTION CONFIGURATION
    # -------------------------------------------------------------------------
    bad_channel_config = {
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
    }

    # =========================================================================
    # DISPLAY CONFIGURATION
    # =========================================================================

    print("\nETL Configuration:")
    print(f"  Interim directory: {interim_dir}")
    print(f"  Processed directory: {processed_dir}")
    print(f"  Preprocessing method: {preprocessing_method}")
    print(f"  Feature extraction method: {feature_extraction_method}")
    print(
        f"  Trial window: -{pre_stimulus_offset_ms}ms to +{trial_duration_ms}ms"
    )

    if session_dates_subset:
        print(f"  Session subset: {session_dates_subset}")
    else:
        print("  Processing all sessions")

    if tasks_filter:
        print(f"  Tasks filter: {tasks_filter}")
    else:
        print("  Processing all tasks")

    if blocks_filter:
        print(f"  Blocks filter: {blocks_filter}")
    else:
        print("  Processing all blocks")

    if stimuli_subset:
        print(f"  Stimuli subset: {stimuli_subset}")
    else:
        print("  Processing all stimuli")

    if repetitions_subset:
        print(f"  Repetitions subset: {repetitions_subset}")
    else:
        print("  Processing all repetitions")

    print(f"\n{format_config_for_display(preprocessing_config, 'Preprocessing')}")
    print(
        f"{format_config_for_display(feature_extraction_config, 'Feature Extraction')}"
    )
    print(f"{format_config_for_display(bad_channel_config, 'Bad Channel Detection')}")

    # Display available methods
    try:
        available_methods = UnifiedTaskETL.get_available_methods()
        print(
            f"\nAvailable preprocessing methods: {available_methods['preprocessing']}"
        )
        print(
            f"Available feature extraction methods: {available_methods['feature_extraction']}"
        )
    except Exception as e:
        print(f"Warning: Could not get available methods: {e}")

    # =========================================================================
    # VALIDATE CONFIGURATION
    # =========================================================================

    # Check that interim directory exists
    if not os.path.exists(interim_dir):
        print(f"ERROR: Interim directory does not exist: {interim_dir}")
        print("Please run 00-kag-get-raw-ecog-data.py first to generate interim data.")
        return

    # Check that interim database exists
    interim_db_path = os.path.join(interim_dir, "ecog_task_metadata.db")
    if not os.path.exists(interim_db_path):
        print(f"ERROR: Interim database does not exist: {interim_db_path}")
        print("Please run 00-kag-get-srt-raw-data.py and/or 00-kag-get-krt-raw-data.py first to generate the database.")
        return

    # Check that interim CSV directories exist (at least one task should be available)
    srt_csv_dir = os.path.join(interim_dir, "syllable_repetition_sample_data")
    krt_csv_dir = os.path.join(interim_dir, "keyword_reading_sample_data")
    
    available_tasks = []
    if os.path.exists(srt_csv_dir):
        available_tasks.append("SRT")
        print(f"✓ SRT CSV data found: {srt_csv_dir}")
    if os.path.exists(krt_csv_dir):
        available_tasks.append("KRT")
        print(f"✓ KRT CSV data found: {krt_csv_dir}")
    
    if not available_tasks:
        print(f"ERROR: No interim CSV directories found:")
        print(f"  SRT: {srt_csv_dir}")
        print(f"  KRT: {krt_csv_dir}")
        print("Please run 00-kag-get-srt-raw-data.py and/or 00-kag-get-krt-raw-data.py first to generate CSV files.")
        return
    
    print(f"Available tasks for processing: {', '.join(available_tasks)}")

    print("\n✓ Configuration validated successfully")

    # =========================================================================
    # INITIALIZE ETL PROCESSOR
    # =========================================================================

    print("\nInitializing ETL processor...")

    try:
        etl_processor = UnifiedTaskETL(
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            preprocessing_method=preprocessing_method,
            feature_extraction_method=feature_extraction_method,
            pre_stimulus_offset_ms=pre_stimulus_offset_ms,
            trial_duration_ms=trial_duration_ms,
            preprocessing_config=preprocessing_config,
            feature_extraction_config=feature_extraction_config,
            bad_channel_config=bad_channel_config,
            create_debug_plots=True,
        )
        print("ETL Configuration:")
        print(f"  Interim dir: {etl_processor.interim_dir}")
        print(f"  Processed dir: {etl_processor.processed_dir}")
        print(f"  Preprocessing: {etl_processor.preprocessor.get_description()}")
        print(
            f"  Feature extraction: {etl_processor.feature_extractor.get_description()}"
        )
        print(f"  Trial window: {etl_processor.trial_duration_ms}ms")
        print("✓ ETL processor initialized successfully")

    except Exception as e:
        print(f"ERROR: Failed to initialize ETL processor: {e}")
        return

    # =========================================================================
    # PROCESS DATA
    # =========================================================================

    print(f"\n{'='*80}")
    print("STARTING ETL PROCESSING")
    print(f"{'='*80}")

    processing_start_time = time.perf_counter()

    try:
        # Process all sessions
        stats = etl_processor.process_all_sessions(
            session_dates=session_dates_subset,
            tasks_filter=tasks_filter,
            blocks_filter=blocks_filter,
            stimuli_subset=stimuli_subset,
            repetitions_subset=repetitions_subset,
        )

        processing_end_time = time.perf_counter()
        processing_duration = processing_end_time - processing_start_time

        print(f"\n{'='*80}")
        print("ETL PROCESSING COMPLETED SUCCESSFULLY")
        print(f"{'='*80}")
        print(f"Processing time: {processing_duration:.2f} seconds")
        print(f"Sessions processed: {stats['sessions_processed']}")
        print(f"Trials processed: {stats['trials_processed']}")
        print(f"Features extracted: {stats['features_extracted']}")
        print(f"Errors encountered: {stats['errors']}")

        if stats["trials_processed"] > 0:
            avg_time_per_trial = processing_duration / stats["trials_processed"]
            print(f"Average time per trial: {avg_time_per_trial:.3f} seconds")

    except Exception as e:
        print(f"\nERROR: ETL processing failed: {e}")
        import traceback

        traceback.print_exc()
        return

    # =========================================================================
    # SUMMARY AND CLEANUP
    # =========================================================================

    end_time = time.perf_counter()
    total_duration = end_time - start_time

    print(f"\n{'='*80}")
    print("WORKFLOW SUMMARY")
    print(f"{'='*80}")
    print(f"Script: {script_name}")
    print(f"Total execution time: {total_duration:.2f} seconds")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Display output directory contents
    print(f"\nOutput directory: {processed_dir}")
    if os.path.exists(processed_dir):
        processed_db_path = os.path.join(processed_dir, "ecog_processed_metadata.db")
        processed_csv_dir = os.path.join(processed_dir, "trial_data")

        if os.path.exists(processed_db_path):
            db_size = os.path.getsize(processed_db_path) / 1024  # KB
            print(f"  Database: ecog_processed_metadata.db ({db_size:.1f} KB)")

        if os.path.exists(processed_csv_dir):
            csv_files = [f for f in os.listdir(processed_csv_dir) if f.endswith(".csv")]
            print(f"  Feature CSV files: {len(csv_files)} files in trial_data/")

            if csv_files:
                # Show a few example filenames
                example_files = csv_files[:3]
                print("  Example files:")
                for filename in example_files:
                    filepath = os.path.join(processed_csv_dir, filename)
                    file_size = os.path.getsize(filepath) / 1024  # KB
                    print(f"    {filename} ({file_size:.1f} KB)")
                if len(csv_files) > 3:
                    print(f"    ... and {len(csv_files) - 3} more")

    print("\n✓ ETL workflow completed successfully")

    print(f"\n{'='*80}")
    print("OUTPUT SUMMARY")
    print(f"{'='*80}")
    print(f"Processed data location: {processed_dir}")
    print("  📁 trial_data/")
    print(
        "      └── Individual trial CSV files with envelope/correlation features and valid_trial status"
    )
    print("      └── Supports both SRT and KRT task data")
    print("  📄 ecog_processed_metadata.db")
    print(
        "      └── Unified database with trial validity, file references, and speech statistics"
    )
    print("          • speech_latency_s: Time to first speech detection (SRT & KRT)")
    print("          • speech_duration_s: Duration of speech segment (SRT & KRT)")
    print("          • speech_windows_count: Number of windows with detected speech")
    print("          • post_stimulus_windows_count: Total post-stimulus windows (SRT only)")
    print(
        "          • speech_coverage_ratio: Fraction of post-stimulus period with speech"
    )
    print(f"{'='*80}")

    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()

