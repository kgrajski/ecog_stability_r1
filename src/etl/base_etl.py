"""
Base ETL class for SyllableRepetitionTask data processing.

This module provides the main ETL orchestrator that coordinates:
- Loading data from interim database and CSV files
- Trial segmentation with stimulus timing
- Signal preprocessing using factory methods
- Feature extraction using factory methods
- Saving processed data to database and CSV files

Author: kag
Created: 2025-01-13
"""

import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.data.session_utils import setup_channel_mappings
from src.etl.bad_channel_manager import BadChannelManager
from src.etl.feature_extractors import (
    create_feature_extractor,
    get_available_extractors,
)
from src.etl.preprocessors import create_preprocessor, get_available_preprocessors
from src.etl.trial_data import TrialData
from src.utils.correlation_utils import compute_partial_correlation_matrix


class UnifiedTaskETL:
    """
    ETL orchestrator for unified ECoG task data processing (SRT, KRT, and future tasks).
    Handles extraction, preprocessing, feature extraction, and database creation.
    """

    def __init__(
        self,
        interim_dir: str,
        processed_dir: str,
        preprocessing_method: str = "basic",
        feature_extraction_method: str = "envelope",
        pre_stimulus_offset_ms: float = 144,
        trial_duration_ms: float = 1000 + 12 * 144,
        preprocessing_config: Optional[Dict] = None,
        feature_extraction_config: Optional[Dict] = None,
        bad_channel_config: Optional[Dict] = None,
        create_debug_plots: bool = False,
    ):
        """
        Initialize UnifiedTaskETL.

        Args:
            interim_dir: Directory containing interim data (database + CSV files)
            processed_dir: Directory to save processed data
            preprocessing_method: Name of preprocessing method to use
            feature_extraction_method: Name of feature extraction method to use
            pre_stimulus_offset_ms: Time before stimulus onset to include (ms)
            post_stimulus_offset_ms: Time after stimulus offset to include (ms)
            preprocessing_config: Configuration parameters for preprocessor
            feature_extraction_config: Configuration parameters for feature extractor
            bad_channel_config: Configuration parameters for bad channel detection
            create_debug_plots: Whether to create debug visualizations
        """
        self.interim_dir = Path(interim_dir)
        self.processed_dir = Path(processed_dir)
        self.preprocessing_method = preprocessing_method
        self.feature_extraction_method = feature_extraction_method
        self.pre_stimulus_offset_ms = pre_stimulus_offset_ms
        self.trial_duration_ms = trial_duration_ms
        self.create_debug_plots = create_debug_plots

        # Ensure processed directory exists
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Initialize preprocessor and feature extractor
        self.preprocessor = create_preprocessor(
            preprocessing_method, **(preprocessing_config or {})
        )
        self.feature_extractor = create_feature_extractor(
            feature_extraction_method, **(feature_extraction_config or {})
        )

        # Initialize bad channel manager
        self.bad_channel_manager = BadChannelManager(bad_channel_config)

        self.interim_db_path = self.interim_dir / "ecog_task_metadata.db"
        
        # Multi-task CSV directory support
        self.interim_csv_dirs = {
            "SRT": self.interim_dir / "syllable_repetition_sample_data",
            "KRT": self.interim_dir / "keyword_reading_sample_data"
        }
        
        self.processed_csv_dir = self.processed_dir / "trial_data"
        self.processed_csv_dir.mkdir(parents=True, exist_ok=True)

        print("ETL Configuration:")
        print(f"  Interim dir: {self.interim_dir}")
        print(f"  Processed dir: {self.processed_dir}")
        print(f"  Preprocessing: {self.preprocessor.get_description()}")
        print(f"  Feature extraction: {self.feature_extractor.get_description()}")
        print(
            f"  Trial window: -{self.pre_stimulus_offset_ms}ms to +{self.trial_duration_ms}ms"
        )

    def process_all_sessions(
        self,
        session_dates: Optional[List[str]] = None,
        tasks_filter: Optional[List[str]] = None,
        blocks_filter: Optional[List[str]] = None,
        stimuli_subset: Optional[List[str]] = None,
        repetitions_subset: Optional[List[int]] = None,
        create_database: bool = True,
    ) -> Dict[str, int]:
        """
        Process all sessions in the interim database.

        Args:
            session_dates: List of session dates to process (all if None)
            tasks_filter: List of task names to process (e.g., ['SRT', 'KRT']). None for all tasks.
            blocks_filter: List of block IDs to process (e.g., ['01', '02']). None for all blocks.
            stimuli_subset: List of stimulus names to process (all if None)
            repetitions_subset: List of repetition indices to process (all if None)
            create_database: Whether to create updated database after processing (default True)

        Returns:
            Dictionary with processing statistics
        """
        # Get all available sessions
        all_sessions = self._get_available_sessions(tasks_filter)
        
        # Filter by session dates if specified
        if session_dates is not None:
            sessions_to_process = [(sd, bid, task) for sd, bid, task in all_sessions if sd in session_dates]
        else:
            sessions_to_process = all_sessions
            
        # Filter by blocks if specified
        if blocks_filter is not None:
            sessions_to_process = [(sd, bid, task) for sd, bid, task in sessions_to_process if bid in blocks_filter]

        stats = {
            "sessions_processed": 0,
            "trials_processed": 0,
            "features_extracted": 0,
            "errors": 0,
        }

        # Initialize speech statistics tracking
        speech_stats = {
            "speech_latencies": [],  # Latency from stimulus offset to first speech (seconds)
            "speech_durations": [],  # Duration of speech periods (seconds)
            "trials_no_speech": 0,
            "trials_speech_cutoff": 0,
            "trials_valid": 0,
        }

        for session_date, block_id, task in sessions_to_process:
            try:
                print(f"\nProcessing session: {session_date}, block: {block_id}, task: {task}")
                session_stats = self.process_session(
                    session_date, block_id, task, stimuli_subset, repetitions_subset, speech_stats
                )

                stats["sessions_processed"] += 1
                stats["trials_processed"] += session_stats["trials_processed"]
                stats["features_extracted"] += session_stats["features_extracted"]

            except Exception as e:
                print(f"Error processing session {session_date}, block {block_id}, task {task}: {e}")
                stats["errors"] += 1

        print("\nETL Processing Complete:")
        print(f"  Sessions processed: {stats['sessions_processed']}")
        print(f"  Trials processed: {stats['trials_processed']}")
        print(f"  Features extracted: {stats['features_extracted']}")
        print(f"  Errors: {stats['errors']}")

        # Display speech statistics summary
        self._display_speech_statistics_summary(speech_stats)

        # Create updated database with trial validity and file references
        if create_database:
            print("\nCreating updated ecog_processed_metadata database...")
            self._create_updated_database()
        else:
            print("\nSkipping database creation (will be handled by coordinator)")

        return stats

    def process_session(
        self,
        session_date: str,
        block_id: str,
        task: str,
        stimuli_subset: Optional[List[str]] = None,
        repetitions_subset: Optional[List[int]] = None,
        speech_stats: Optional[Dict] = None,
    ) -> Dict[str, int]:
        """
        Process a single session.

        Args:
            session_date: Session date in YYYY_MM_DD format
            block_id: Block identifier (e.g., "01", "02")
            task: Task identifier (e.g., "SRT", "KRT")
            stimuli_subset: List of stimulus names to process (all if None)
            repetitions_subset: List of repetition indices to process (all if None)
            speech_stats: Dictionary to accumulate speech statistics (optional)

        Returns:
            Dictionary with processing statistics for this session
        """
        stats = {"trials_processed": 0, "features_extracted": 0}

        # Load session metadata and signal data
        session_metadata = self._load_session_metadata(session_date, block_id, task)
        (
            signal_data,
            channel_info,
            channel_ids,
            channel_names,
        ) = self._load_session_signal_data_with_mapping(session_date, block_id, task, session_metadata)
        trials_metadata = self._load_trials_metadata(session_date, block_id, task)

        # Session-level bad channel detection

        # Get database bad channels
        db_bad_channels = channel_info["bad_channel_ids"]

        # Use representative data from session for bad channel detection
        # Strategy: Use first 10% of session data (multiple trials worth)
        representative_length = max(
            1000, signal_data.shape[0] // 10
        )  # At least 1000 samples
        representative_data = signal_data[:representative_length, :]

        # Extract channel signals for detection (same logic as trial extraction)
        def extract_session_channels(channel_ids, channel_map, bad_channel_ids):
            """Extract channel data for session-level analysis."""
            channel_signals = []
            for ch_id in channel_ids:
                if ch_id in channel_map and ch_id not in bad_channel_ids:
                    col_idx = channel_map[ch_id]
                    signal = representative_data[:, col_idx]
                    channel_signals.append(signal)
                else:
                    # Missing or bad channel - fill with NaN
                    channel_signals.append(
                        np.full(representative_data.shape[0], np.nan)
                    )
            return np.array(channel_signals).T  # Shape: (n_timepoints, n_channels)

        session_signal_matrix = extract_session_channels(
            channel_ids, channel_info["channel_map"], db_bad_channels
        )

        # Run session-level bad channel detection
        print(
            f"    🔍 Running session-level bad channel detection on {representative_length} samples..."
        )
        detection_results = self.bad_channel_manager.detect_bad_channels(
            session_signal_matrix.T,
            channel_ids,  # BadChannelManager expects (n_channels, n_timepoints)
        )

        # Generate session-level detection report
        detection_report = self.bad_channel_manager.generate_detection_report(
            session_date, detection_results, db_bad_channels
        )
        print(f"    {detection_report.replace(chr(10), chr(10) + '    ')}")

        # Combine database bad channels + newly detected bad channels for this session
        session_bad_channels = list(
            set(db_bad_channels + detection_results["detected_channels"])
        )
        print(
            f"    📋 Final session bad channels: {len(session_bad_channels)} channels {session_bad_channels}"
        )

        # Group trials by stimulus and repetition
        trial_groups = self._group_trials_by_stimulus_and_repetition(
            trials_metadata, stimuli_subset, repetitions_subset
        )

        for (stimulus_name, repetition_idx), trial_ids in trial_groups.items():
            try:
                # Process each trial in this group
                for trial_id in trial_ids:
                    trial_data = self._extract_trial_data(
                        session_date,
                        trial_id,
                        stimulus_name,
                        repetition_idx,
                        signal_data,
                        channel_info,
                        channel_ids,
                        channel_names,
                        session_metadata,
                        trials_metadata.loc[
                            trials_metadata["trial_id"] == trial_id
                        ].iloc[0],
                        session_bad_channels,  # Pass session-level bad channels
                        task,
                        block_id,
                    )

                    # Apply preprocessing
                    preprocessed_trial_data = self._apply_preprocessing(trial_data)

                    # Apply feature extraction
                    feature_trial_data = self._apply_feature_extraction(
                        preprocessed_trial_data
                    )

                    # Extract speech statistics if tracking enabled
                    if speech_stats is not None:
                        trial_stats = self._extract_speech_statistics(
                            feature_trial_data, speech_stats
                        )
                        # Add speech statistics to TrialData for CSV output
                        feature_trial_data.speech_statistics = trial_stats

                    # Save feature data
                    self._save_trial_features(feature_trial_data)

                    # Compute and save matrices (using preprocessed data, not features)
                    self._compute_and_save_matrices(
                        preprocessed_trial_data
                    )

                    # Debug plots can be added here for specific feature extractors

                    stats["trials_processed"] += 1
                    stats["features_extracted"] += 1

            except Exception as e:
                print(f"  Error processing {stimulus_name} rep {repetition_idx}: {e}")

        print(
            f"  Processed {stats['trials_processed']} trials, "
            f"extracted {stats['features_extracted']} feature sets"
        )

        return stats

    def _get_available_sessions(self, tasks_filter: Optional[List[str]] = None) -> List[Tuple[str, str, str]]:
        """Get list of available (session_date, block_id, task) from interim database.
        
        Args:
            tasks_filter: List of task names to filter by (e.g., ['SRT', 'KRT']). None for all tasks.
            
        Returns:
            List of (session_date, block_id, task) tuples
        """
        conn = sqlite3.connect(self.interim_db_path)
        cursor = conn.cursor()

        if tasks_filter:
            placeholders = ','.join('?' for _ in tasks_filter)
            query = f"SELECT session_date, block_id, task FROM sessions WHERE task IN ({placeholders}) ORDER BY session_date, block_id, task"
            cursor.execute(query, tasks_filter)
        else:
            cursor.execute("SELECT session_date, block_id, task FROM sessions ORDER BY session_date, block_id, task")
        
        sessions = [(row[0], row[1], row[2]) for row in cursor.fetchall()]

        conn.close()
        return sessions

    def _load_session_metadata(self, session_date: str, block_id: str, task: str) -> Dict:
        """Load session metadata from interim database using unified schema."""
        conn = sqlite3.connect(self.interim_db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM sessions WHERE session_date = ? AND block_id = ? AND task = ?", 
                      (session_date, block_id, task))
        row = cursor.fetchone()

        if row is None:
            raise ValueError(f"Session {session_date}, block {block_id}, task {task} missing from database")

        # Get column names
        columns = [description[0] for description in cursor.description]
        session_metadata = dict(zip(columns, row))

        conn.close()
        return session_metadata

    def _load_session_signal_data_with_mapping(
        self, session_date: str, block_id: str, task: str, session_metadata: Dict
    ) -> Tuple[np.ndarray, Dict, List[int], List[str]]:
        """Load signal data and channel mappings using unified schema."""
        session_type = session_metadata["session_type"]
        
        # Use task-specific CSV directory
        csv_paths_to_try = []
        
        if task == "SRT":
            # SRT format: {session_date}_{session_type}_signal.csv
            csv_paths_to_try.append(self.interim_csv_dirs["SRT"] / f"{session_date}_{session_type}_signal.csv")
        elif task == "KRT":
            # KRT format: {session_date}_{block_id}_{session_type}_signal.csv
            csv_paths_to_try.append(self.interim_csv_dirs["KRT"] / f"{session_date}_{block_id}_{session_type}_signal.csv")
        else:
            # Try both formats for unknown tasks
            csv_paths_to_try.append(self.interim_csv_dirs.get("SRT", self.interim_dir / "syllable_repetition_sample_data") / f"{session_date}_{session_type}_signal.csv")
            csv_paths_to_try.append(self.interim_csv_dirs.get("KRT", self.interim_dir / "keyword_reading_sample_data") / f"{session_date}_{block_id}_{session_type}_signal.csv")
        
        csv_path = None
        for path in csv_paths_to_try:
            if path.exists():
                csv_path = path
                break
                
        if csv_path is None:
            raise FileNotFoundError(f"Signal CSV not found. Tried: {csv_paths_to_try}")

        # Load channel metadata from database
        channel_names, bad_channels = self._load_channel_metadata(session_date, block_id, task)

        # Set up channel mappings using the same function as SyllableRepetitionTask
        (
            signal_columns,
            dorsal_channel_map,
            dorsal_channel_ids,
            ventral_channel_map,
            ventral_channel_ids,
            bad_channel_ids,
            ainp1_channel,
        ) = setup_channel_mappings(str(csv_path), channel_names, bad_channels)

        # Load CSV data in original column order
        df = pd.read_csv(csv_path)
        signal_data = df[signal_columns].values  # Shape: (n_timepoints, n_csv_columns)

        # Combine channel maps into single dict (channel_id -> csv_column_index)
        combined_channel_map = {}
        combined_channel_map.update(dorsal_channel_map)
        combined_channel_map.update(ventral_channel_map)

        # Package channel information (including bad channels and microphone) for downstream use
        channel_info = {
            "channel_map": combined_channel_map,
            "bad_channel_ids": bad_channel_ids,
            "ainp1_channel": ainp1_channel,  # (column_index, gain, offset) or None
        }

        # Create sequential channel IDs list (1-128) for output compatibility
        sequential_channel_ids = (
            dorsal_channel_ids + ventral_channel_ids
        )  # All valid channel IDs
        sequential_channel_names = [f"chan{ch_id}" for ch_id in sequential_channel_ids]

        return (
            signal_data,
            channel_info,
            sequential_channel_ids,
            sequential_channel_names,
        )

    def _load_channel_metadata(self, session_date: str, block_id: str, task: str) -> Tuple[List[str], List[str]]:
        """Load channel names and bad channels from database using unified schema."""
        conn = sqlite3.connect(self.interim_db_path)

        # Load channel names in order
        channels_df = pd.read_sql_query(
            "SELECT channel_name FROM channels WHERE session_date = ? AND block_id = ? AND task = ? ORDER BY channel_id",
            conn,
            params=(session_date, block_id, task),
        )
        channel_names = channels_df["channel_name"].tolist()

        # Load bad channels
        bad_channels_df = pd.read_sql_query(
            "SELECT channel_name FROM channels WHERE session_date = ? AND block_id = ? AND task = ? AND is_bad_channel = 1",
            conn,
            params=(session_date, block_id, task),
        )
        bad_channels = bad_channels_df["channel_name"].tolist()

        conn.close()
        return channel_names, bad_channels

    def _load_trials_metadata(self, session_date: str, block_id: str, task: str) -> pd.DataFrame:
        """Load trials metadata from interim database using unified schema."""
        conn = sqlite3.connect(self.interim_db_path)

        df = pd.read_sql_query(
            "SELECT * FROM trials WHERE session_date = ? AND block_id = ? AND task = ? ORDER BY trial_id",
            conn,
            params=(session_date, block_id, task),
        )

        conn.close()
        return df

    def _group_trials_by_stimulus_and_repetition(
        self,
        trials_metadata: pd.DataFrame,
        stimuli_subset: Optional[List[str]],
        repetitions_subset: Optional[List[int]],
    ) -> Dict[Tuple[str, int], List[int]]:
        """Group trials by stimulus name and repetition index using stored repetition_index."""
        # Filter trials if subsets specified
        filtered_trials = trials_metadata.copy()

        if stimuli_subset is not None:
            filtered_trials = filtered_trials[
                filtered_trials["stimulus_name"].isin(stimuli_subset)
            ]

        # Filter by repetition subset if specified (using stored repetition_index)
        if repetitions_subset is not None:
            filtered_trials = filtered_trials[
                filtered_trials["repetition_index"].isin(repetitions_subset)
            ]

        # Group by stimulus name and stored repetition index
        trial_groups = {}

        for _, trial_row in filtered_trials.iterrows():
            stimulus_name = trial_row["stimulus_name"]
            repetition_idx = trial_row["repetition_index"]  # Use stored repetition_index
            trial_id = trial_row["trial_id"]
            
            key = (stimulus_name, repetition_idx)
            if key not in trial_groups:
                trial_groups[key] = []
            trial_groups[key].append(trial_id)

        return trial_groups

    def _extract_trial_data(
        self,
        session_date: str,
        trial_id: int,
        stimulus_name: str,
        repetition_idx: int,
        signal_data: np.ndarray,
        channel_info: Dict,
        channel_ids: List[int],
        channel_names: List[str],
        session_metadata: Dict,
        trial_metadata: pd.Series,
        session_bad_channels: List[int],  # Session-level bad channels
        task: str,
        block_id: str,
    ) -> TrialData:
        """Extract trial data with appropriate time windows."""
        sampling_rate = session_metadata["sampling_rate"]

        # Calculate time windows in samples
        pre_offset_samples = int(self.pre_stimulus_offset_ms * sampling_rate / 1000)
        trial_duration_samples = int(self.trial_duration_ms * sampling_rate / 1000)

        # Get stimulus boundaries
        onset_sample = trial_metadata["stimulus_onset_sample"]
        offset_sample = trial_metadata["stimulus_offset_sample"]

        # Extract windowed signal from full session
        start_sample = max(0, onset_sample - pre_offset_samples)
        end_sample = min(signal_data.shape[0], start_sample + trial_duration_samples)

        signal_window = signal_data[
            start_sample:end_sample, :
        ]  # Shape: (n_timepoints, n_csv_columns)

        # Extract channel mappings
        channel_map = channel_info["channel_map"]
        # Use session-level bad channels (already includes DB + detected bad channels)
        bad_channel_ids = session_bad_channels

        # Extract data for each channel using channel mapping
        def extract_channel_data(channel_ids, channel_map, bad_channel_ids):
            """Extract data for channels using channel mapping."""
            channel_signals = []
            for ch_id in channel_ids:
                if ch_id in bad_channel_ids:
                    # Bad channel - fill with NaN
                    channel_signals.append(np.full(signal_window.shape[0], np.nan))
                elif ch_id in channel_map:
                    col_idx = channel_map[ch_id]
                    channel_signals.append(signal_window[:, col_idx])
                else:
                    # Missing channel - fill with NaN
                    channel_signals.append(np.full(signal_window.shape[0], np.nan))
            return np.array(channel_signals)  # Shape: (n_channels, n_timepoints)

        trial_signal = extract_channel_data(channel_ids, channel_map, bad_channel_ids)

        # Perform spatial neighbor imputation for session-level bad channels
        # (Imputation still happens per-trial using trial-specific data)
        if bad_channel_ids:
            (
                imputed_signal,
                imputation_results,
            ) = self.bad_channel_manager.impute_bad_channels(
                trial_signal, channel_ids, bad_channel_ids
            )

            # Update trial signal with imputed data
            trial_signal = imputed_signal
        else:
            imputation_results = {
                "imputed_channels": [],
                "failed_channels": [],
                "method": "none",
            }

        # Extract microphone data if available
        microphone_data = None
        ainp1_channel = channel_info.get("ainp1_channel")
        if ainp1_channel is not None:
            channel_idx, gain, offset = ainp1_channel
            microphone_data = signal_window[:, channel_idx]  # Shape: (n_timepoints,)
            print(
                f"    📡 Microphone data extracted: {len(microphone_data)} samples, range [{microphone_data.min():.3f}, {microphone_data.max():.3f}]"
            )
        else:
            print("    ⚠️  No microphone channel (ainp1) found in signal data")

        # Calculate timing relative to trial start
        onset_time = (onset_sample - start_sample) / sampling_rate
        offset_time = (offset_sample - start_sample) / sampling_rate

        trial_data = TrialData(
            session_date=session_date,
            trial_id=trial_id,
            stimulus_name=stimulus_name,
            repetition_idx=repetition_idx,
            signal_data=trial_signal,
            channel_ids=channel_ids,
            channel_names=channel_names,
            sampling_rate=sampling_rate,
            onset_time=onset_time,
            offset_time=offset_time,
            preprocessing_method="raw",
            feature_type="signal",
            task=task,
            block_id=block_id,
        )

        # Add microphone data as additional metadata
        if microphone_data is not None:
            trial_data.microphone_data = microphone_data
            trial_data.microphone_channel_info = ainp1_channel

        # Add bad channel metadata (detection was done at session-level)
        trial_data.bad_channel_detection = {
            "db_bad_channels": channel_info[
                "bad_channel_ids"
            ],  # Original DB bad channels
            "session_bad_channels": bad_channel_ids,  # Final session-level bad channels
            "detection_scope": "session_level",  # Indicates session-level detection was used
        }

        trial_data.bad_channel_imputation = {
            "imputed_channels": imputation_results["imputed_channels"],
            "failed_channels": imputation_results["failed_channels"],
            "imputation_method": imputation_results["method"],
            "imputation_summary": {
                "total_bad": len(bad_channel_ids),
                "successfully_imputed": len(imputation_results["imputed_channels"]),
                "failed_imputation": len(imputation_results["failed_channels"]),
                "imputation_rate": (
                    len(imputation_results["imputed_channels"]) / len(bad_channel_ids)
                    if bad_channel_ids
                    else 0.0
                ),
            },
        }

        return trial_data

    def _apply_preprocessing(self, trial_data: TrialData) -> TrialData:
        """Apply preprocessing to trial data."""
        preprocessed_signal = self.preprocessor.preprocess_multi_channel(
            trial_data.signal_data, trial_data.sampling_rate
        )

        # Create new TrialData with preprocessed signal
        preprocessed_trial_data = TrialData(
            session_date=trial_data.session_date,
            trial_id=trial_data.trial_id,
            stimulus_name=trial_data.stimulus_name,
            repetition_idx=trial_data.repetition_idx,
            signal_data=preprocessed_signal,
            channel_ids=trial_data.channel_ids,
            channel_names=trial_data.channel_names,
            sampling_rate=trial_data.sampling_rate,
            onset_time=trial_data.onset_time,
            offset_time=trial_data.offset_time,
            preprocessing_method=self.preprocessing_method,
            feature_type="signal",
            task=trial_data.task,
            block_id=trial_data.block_id,
        )

        # Preserve microphone data if it exists
        if hasattr(trial_data, "microphone_data"):
            preprocessed_trial_data.microphone_data = trial_data.microphone_data
        if hasattr(trial_data, "microphone_channel_info"):
            preprocessed_trial_data.microphone_channel_info = (
                trial_data.microphone_channel_info
            )

        return preprocessed_trial_data

    def _apply_feature_extraction(self, trial_data: TrialData) -> TrialData:
        """Apply feature extraction to preprocessed trial data."""
        return self.feature_extractor.extract_features(trial_data)

    def _save_trial_features(self, feature_trial_data: TrialData) -> None:
        """Save feature trial data to self-contained CSV."""
        # Save to CSV (now includes all metadata)
        csv_path = feature_trial_data.save_to_csv(str(self.processed_csv_dir))
        print(f"    Saved features: {Path(csv_path).name}")

    def _compute_and_save_matrices(
        self, trial_data: TrialData
    ) -> None:
        """Dispatcher for matrix computation - supports independent covariance/correlation and partial correlation paths."""
        
        # Configuration flags for matrix computation paths
        compute_covariance_correlation = True      # DISABLED - CPU bottleneck
        compute_partial_correlation = False          # ENABLED - Full 128-electrode partial correlation  
        compute_ventral_partial_correlation = False # DISABLED - Focus on full matrices for timing test
        
        # Common preprocessing: prepare electrode-ordered signal data
        electrode_sorted_signal, window_params = self._prepare_signal_and_windowing(trial_data)
        
        # Path 1: Covariance and Correlation matrices (existing workflow)
        if compute_covariance_correlation:
            self._compute_and_save_covariance_correlation(trial_data, electrode_sorted_signal, window_params)
        
        # Path 2: Partial Correlation matrices (full grid - disabled for now)  
        if compute_partial_correlation:
            self._compute_and_save_partial_correlation_gpu(trial_data, electrode_sorted_signal, window_params)
        
        # Path 3: Ventral-only Partial Correlation matrices (NEW: GPU-optimized, 2016 pairs)
        if compute_ventral_partial_correlation:
            # Extract ventral-only signal (electrodes 1-64, first 64 channels in electrode_sorted order)
            ventral_signal = electrode_sorted_signal[:64, :]
            ventral_window_params = window_params.copy()
            ventral_window_params['n_channels'] = 64  # Update channel count for ventral-only
            
            # Reuse existing method with ventral data and feature type
            self._compute_and_save_partial_correlation_gpu(
                trial_data, ventral_signal, ventral_window_params, 
                feature_type="ventral_partial_correlation_matrix"
            )

    def _prepare_signal_and_windowing(self, trial_data: TrialData) -> tuple:
        """Common preprocessing: electrode reordering and windowing parameters."""
        signal = trial_data.signal_data  # Shape: (128, n_timepoints) in ETL order
        sampling_rate = trial_data.sampling_rate
        n_channels, n_timepoints = signal.shape
        channel_ids = trial_data.channel_ids  # ETL order: [65, 66, ..., 128, 1, 2, ..., 64]

        # ✅ Reorder signal data by electrode ID (1, 2, 3, ..., 128)
        # This ensures correlation matrix position (i,j) = correlation between electrode (i+1) and (j+1)
        electrode_order = sorted(range(len(channel_ids)), key=lambda i: channel_ids[i])
        electrode_sorted_signal = signal[electrode_order, :]
        # Now: row 0 = electrode 1, row 1 = electrode 2, ..., row 127 = electrode 128

        # Use same windowing parameters as feature extractor
        window_length = getattr(self.feature_extractor, "window_length", 48)
        overlap_ratio = getattr(self.feature_extractor, "overlap_ratio", 0.75)

        # Calculate window parameters
        step_size = int(window_length * (1 - overlap_ratio))
        n_windows = (n_timepoints - window_length) // step_size + 1

        # Window timing
        window_centers = np.arange(n_windows) * step_size + window_length // 2
        window_times = window_centers / sampling_rate
        
        # Package windowing parameters
        window_params = {
            'window_length': window_length,
            'overlap_ratio': overlap_ratio, 
            'step_size': step_size,
            'n_windows': n_windows,
            'window_centers': window_centers,
            'window_times': window_times,
            'sampling_rate': sampling_rate,
            'n_channels': n_channels,
            'n_timepoints': n_timepoints
        }
        
        return electrode_sorted_signal, window_params

    def _compute_and_save_covariance_correlation(self, trial_data: TrialData, electrode_sorted_signal: np.ndarray, window_params: dict) -> None:
        """Compute and save covariance and correlation matrices (existing workflow)."""
        # Extract parameters
        window_length = window_params['window_length']
        step_size = window_params['step_size']
        n_windows = window_params['n_windows']
        window_times = window_params['window_times']
        sampling_rate = window_params['sampling_rate']
        n_channels = window_params['n_channels']

        # Initialize output arrays for flattened matrices
        n_pairs = n_channels * (n_channels - 1) // 2  # Lower triangular pairs
        covariance_data = np.zeros((n_windows, n_pairs))
        correlation_data = np.zeros((n_windows, n_pairs))

        # Compute matrices for each window
        for win_idx in range(n_windows):
            start_idx = win_idx * step_size
            end_idx = start_idx + window_length

            # ✅ Extract window data from ELECTRODE-ORDERED signal
            window_signal = electrode_sorted_signal[
                :, start_idx:end_idx
            ]  # Shape: (n_channels, window_length) - now in electrode order!

            # Compute covariance matrix
            cov_matrix = np.cov(window_signal)  # Shape: (n_channels, n_channels)

            # Derive correlation matrix from covariance
            std_devs = np.sqrt(np.diag(cov_matrix))
            corr_matrix = cov_matrix / np.outer(std_devs, std_devs)

            # Set diagonal to 1.0 (correlation of signal with itself)
            np.fill_diagonal(corr_matrix, 1.0)

            # Extract lower triangular elements (excluding diagonal)
            tril_indices = np.tril_indices(n_channels, k=-1)
            covariance_data[win_idx, :] = cov_matrix[tril_indices]
            
            # Apply Fisher Z-transform to correlation values (DRY principle)
            # Fisher Z = arctanh(r) = 0.5 * ln((1+r)/(1-r))
            corr_values = corr_matrix[tril_indices]
            
            # Clip correlations to avoid numerical issues with arctanh
            corr_values = np.clip(corr_values, -0.9999, 0.9999)
            
            # Apply Fisher Z-transform
            fisher_z_values = np.arctanh(corr_values)
            correlation_data[win_idx, :] = fisher_z_values

        # Generate column names for covariance and correlation matrices
        column_names_cov = self._generate_matrix_column_names(n_channels, "cov")
        column_names_corr = self._generate_matrix_column_names(n_channels, "cor")

        # Create TrialData objects for covariance and correlation matrices
        cov_trial_data = TrialData(
            session_date=trial_data.session_date,
            trial_id=trial_data.trial_id,
            stimulus_name=trial_data.stimulus_name,
            repetition_idx=trial_data.repetition_idx,
            signal_data=covariance_data.T,  # Transpose to match TrialData convention
            channel_ids=column_names_cov,  # Use channel_names as channel_ids
            channel_names=column_names_cov,
            sampling_rate=1.0 / (step_size / sampling_rate),  # Effective sampling rate
            onset_time=trial_data.onset_time,
            offset_time=trial_data.offset_time,
            feature_type="covariance_matrix",
            preprocessing_method=self.preprocessing_method,
            task=trial_data.task,
            block_id=trial_data.block_id,
        )

        corr_trial_data = TrialData(
            session_date=trial_data.session_date,
            trial_id=trial_data.trial_id,
            stimulus_name=trial_data.stimulus_name,
            repetition_idx=trial_data.repetition_idx,
            signal_data=correlation_data.T,  # Transpose to match TrialData convention
            channel_ids=column_names_corr,  # Use channel_names as channel_ids
            channel_names=column_names_corr,
            sampling_rate=1.0 / (step_size / sampling_rate),  # Effective sampling rate
            onset_time=trial_data.onset_time,
            offset_time=trial_data.offset_time,
            feature_type="correlation_matrix",
            preprocessing_method=self.preprocessing_method,
            task=trial_data.task,
            block_id=trial_data.block_id,
        )

        # Add matrix metadata as attributes (not constructor parameters)
        matrix_metadata = {
            "window_times": window_times,
            "window_length": window_length,
            "overlap_ratio": window_params['overlap_ratio'],
            "step_size": step_size,
            "n_windows": n_windows,
        }
        cov_trial_data.matrix_metadata = matrix_metadata
        corr_trial_data.matrix_metadata = matrix_metadata

        # Save covariance and correlation matrix data to CSV files
        cov_trial_data.save_to_csv(str(self.processed_csv_dir))
        corr_trial_data.save_to_csv(str(self.processed_csv_dir))

    def _compute_and_save_partial_correlation_gpu(self, trial_data: TrialData, electrode_sorted_signal: np.ndarray, window_params: dict, feature_type: str = "partial_correlation_matrix") -> None:
        """Compute and save partial correlation matrices using GPU optimization with window batching.
        
        Args:
            feature_type: Either "partial_correlation_matrix" (full) or "ventral_partial_correlation_matrix" (ventral-only)
        """
        # Import here to avoid issues if GPU not available
        from src.utils.correlation_utils import compute_partial_correlation_matrix
        
        # Extract parameters
        window_length = window_params['window_length']
        step_size = window_params['step_size']
        n_windows = window_params['n_windows']
        window_times = window_params['window_times']
        sampling_rate = window_params['sampling_rate']
        n_channels = window_params['n_channels']

        # Prepare all windows for aggressive GPU batching  
        all_windows = self._prepare_all_windows(electrode_sorted_signal, window_params)
        
        # Compute partial correlations for entire trial with aggressive batching
        partial_corr_data = compute_partial_correlation_matrix(all_windows)

        # Generate column names for partial correlation matrix
        column_names_pcorr = self._generate_matrix_column_names(n_channels, "pcor")

        # Create TrialData object for partial correlation matrix
        partial_corr_trial_data = TrialData(
            session_date=trial_data.session_date,
            trial_id=trial_data.trial_id,
            stimulus_name=trial_data.stimulus_name,
            repetition_idx=trial_data.repetition_idx,
            signal_data=partial_corr_data.T,  # Transpose to match TrialData convention
            channel_ids=column_names_pcorr,  # Use channel_names as channel_ids
            channel_names=column_names_pcorr,
            sampling_rate=1.0 / (step_size / sampling_rate),  # Effective sampling rate
            onset_time=trial_data.onset_time,
            offset_time=trial_data.offset_time,
            feature_type=feature_type,
            preprocessing_method=self.preprocessing_method,
            task=trial_data.task,
            block_id=trial_data.block_id,
        )

        # Add matrix metadata
        matrix_metadata = {
            "window_times": window_times,
            "window_length": window_length,
            "overlap_ratio": window_params['overlap_ratio'],
            "step_size": step_size,
            "n_windows": n_windows,
        }
        partial_corr_trial_data.matrix_metadata = matrix_metadata

        # Save partial correlation matrix data to CSV file
        partial_corr_trial_data.save_to_csv(str(self.processed_csv_dir))
        print("✅ Partial correlation matrix saved")

    def _prepare_all_windows(self, electrode_sorted_signal: np.ndarray, window_params: dict) -> np.ndarray:
        """
        Extract all windows from signal for batch processing.
        
        Args:
            electrode_sorted_signal: Shape (n_channels, n_timepoints)
            window_params: Dictionary with windowing parameters
            
        Returns:
            np.ndarray: Shape (n_windows, n_channels, window_length) - all windows for batch processing
        """
        window_length = window_params['window_length']
        step_size = window_params['step_size']
        n_windows = window_params['n_windows']
        n_channels = window_params['n_channels']
        
        # Pre-allocate array for all windows
        all_windows = np.zeros((n_windows, n_channels, window_length))
        
        # Extract each window
        for win_idx in range(n_windows):
            start_idx = win_idx * step_size
            end_idx = start_idx + window_length
            all_windows[win_idx] = electrode_sorted_signal[:, start_idx:end_idx]
        
        return all_windows

    def _generate_matrix_column_names(self, n_channels: int, prefix: str) -> List[str]:
        """
        Generate column names for flattened matrix data.

        Args:
            n_channels: Number of channels in the matrix
            prefix: Prefix for column names (e.g., "cov", "cor")

        Returns:
            List of column names for lower triangular matrix elements
        """
        column_names = []
        for i in range(n_channels):
            for j in range(i):  # Lower triangular (j < i)
                column_names.append(
                    f"{prefix}_{j+1}_{i+1}"
                )  # 1-indexed for readability
        return column_names

    def _extract_speech_statistics(
        self, feature_trial_data: TrialData, speech_stats: Dict
    ) -> Dict:
        """
        Extract speech statistics from processed trial data.

        Returns individual trial speech statistics and updates accumulated statistics.
        """
        # Initialize individual trial statistics
        trial_stats = {
            "speech_latency_s": None,
            "speech_duration_s": None,
            "speech_windows_count": None,
            "post_stimulus_windows_count": None,
            "speech_coverage_ratio": None,
        }

        if not hasattr(feature_trial_data, "envelope_metadata"):
            return trial_stats  # Return empty stats if no envelope metadata

        metadata = feature_trial_data.envelope_metadata
        vad_labels = metadata.get("vad_labels")
        window_times = metadata.get("window_times")

        if vad_labels is None or window_times is None:
            return trial_stats  # Return empty stats if no VAD data

        # Calculate valid_trial status
        valid_trial_status = feature_trial_data.get_valid_trial_status()

        # Update accumulated trial counts
        if valid_trial_status == "no speech":
            speech_stats["trials_no_speech"] += 1
        elif valid_trial_status == "speech cutoff":
            speech_stats["trials_speech_cutoff"] += 1
        elif valid_trial_status == "valid":
            speech_stats["trials_valid"] += 1

        # Find post-stimulus windows (from stimulus onset onwards)
        post_stimulus_mask = window_times >= feature_trial_data.onset_time
        post_stimulus_indices = np.where(post_stimulus_mask)[0]

        if len(post_stimulus_indices) == 0:
            return trial_stats  # No post-onset period

        # Check for speech in post-stimulus period (from onset onwards)
        post_stimulus_labels = vad_labels[post_stimulus_indices]
        speech_indices = np.where(post_stimulus_labels == 1)[0]

        trial_stats["post_stimulus_windows_count"] = len(post_stimulus_indices)
        trial_stats["speech_windows_count"] = len(speech_indices)
        trial_stats["speech_coverage_ratio"] = (
            len(speech_indices) / len(post_stimulus_indices)
            if len(post_stimulus_indices) > 0
            else 0.0
        )

        if len(speech_indices) > 0:
            # Calculate latency from stimulus offset to first speech
            first_speech_window_idx = post_stimulus_indices[speech_indices[0]]
            first_speech_time = window_times[first_speech_window_idx]
            latency_seconds = first_speech_time - feature_trial_data.onset_time
            trial_stats["speech_latency_s"] = latency_seconds
            speech_stats["speech_latencies"].append(
                latency_seconds
            )  # Still accumulate for summary

            # Calculate duration of speech (time between first and last speech window)
            last_speech_window_idx = post_stimulus_indices[speech_indices[-1]]
            last_speech_time = window_times[last_speech_window_idx]
            duration_seconds = last_speech_time - first_speech_time

            # Add one window length to include the last window duration
            window_length_seconds = metadata.get("window_length", 48) / 1000.0
            duration_seconds += window_length_seconds
            trial_stats["speech_duration_s"] = duration_seconds
            speech_stats["speech_durations"].append(
                duration_seconds
            )  # Still accumulate for summary

        return trial_stats

    def _display_speech_statistics_summary(self, speech_stats: Dict) -> None:
        """Display comprehensive speech statistics summary."""
        print("\n" + "=" * 60)
        print("SPEECH STATISTICS SUMMARY")
        print("=" * 60)

        total_trials = (
            speech_stats["trials_valid"]
            + speech_stats["trials_no_speech"]
            + speech_stats["trials_speech_cutoff"]
        )

        if total_trials == 0:
            print("No trials processed for speech statistics.")
            return

        # Trial validity statistics
        print("Trial Validity:")
        print(
            f"  Valid trials: {speech_stats['trials_valid']} ({speech_stats['trials_valid']/total_trials*100:.1f}%)"
        )
        print(
            f"  No speech: {speech_stats['trials_no_speech']} ({speech_stats['trials_no_speech']/total_trials*100:.1f}%)"
        )
        print(
            f"  Speech cutoff: {speech_stats['trials_speech_cutoff']} ({speech_stats['trials_speech_cutoff']/total_trials*100:.1f}%)"
        )
        print(f"  Total trials: {total_trials}")

        # Speech timing statistics (only for trials with speech)
        latencies = speech_stats["speech_latencies"]
        durations = speech_stats["speech_durations"]

        if len(latencies) > 0:
            print("\nSpeech Latency (stimulus offset to first speech):")
            print(f"  Trials with speech: {len(latencies)}")
            print(f"  Mean latency: {np.mean(latencies):.3f}s")
            print(f"  Median latency: {np.median(latencies):.3f}s")
            print(f"  Std latency: {np.std(latencies):.3f}s")
            print(f"  Range: {np.min(latencies):.3f}s to {np.max(latencies):.3f}s")

        if len(durations) > 0:
            print("\nSpeech Duration:")
            print(f"  Trials with speech: {len(durations)}")
            print(f"  Mean duration: {np.mean(durations):.3f}s")
            print(f"  Median duration: {np.median(durations):.3f}s")
            print(f"  Std duration: {np.std(durations):.3f}s")
            print(f"  Range: {np.min(durations):.3f}s to {np.max(durations):.3f}s")

        print("=" * 60)

    def _create_updated_database(self) -> None:
        """
        Create updated ecog_processed_metadata database in processed directory.
        Includes enhanced trials table with validity status and CSV filenames for all tasks.
        """
        # Define database paths - unified database name
        updated_db_path = self.processed_dir / "ecog_processed_metadata.db"

        # Create updated database with enhanced schema
        self._create_updated_database_schema(updated_db_path)

        # Copy and enhance data from interim database
        self._populate_updated_database(updated_db_path)

        print(f"✅ Updated database created: {updated_db_path}")

    def _create_updated_database_schema(self, db_path: Path) -> None:
        """Create database schema with enhanced trials table."""
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Sessions table (unchanged)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_date TEXT PRIMARY KEY,
                session_type TEXT,
                mat_file_path TEXT,
                csv_file_path TEXT,
                sampling_rate INTEGER,
                n_channels INTEGER,
                n_time_samples INTEGER,
                n_trials INTEGER,
                bad_channels TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        # Channels table (unchanged)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS channels (
                session_date TEXT,
                channel_id INTEGER,
                channel_name TEXT,
                channel_gain REAL,
                channel_offset REAL,
                is_bad_channel BOOLEAN,
                PRIMARY KEY (session_date, channel_id),
                FOREIGN KEY (session_date) REFERENCES sessions (session_date)
            )
        """
        )

        # Enhanced trials table with new columns
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS trials (
                session_date TEXT,
                trial_id INTEGER,
                stimulus_code INTEGER,
                stimulus_name TEXT,
                onset_sample INTEGER,
                offset_sample INTEGER,
                onset_time REAL,
                offset_time REAL,
                duration_samples INTEGER,
                duration_seconds REAL,
                valid_trial TEXT,
                trial_data_fname TEXT,
                covariance_fname TEXT,
                correlation_fname TEXT,
                speech_latency_s REAL,
                speech_duration_s REAL,
                speech_windows_count INTEGER,
                post_stimulus_windows_count INTEGER,
                speech_coverage_ratio REAL,
                PRIMARY KEY (session_date, trial_id),
                FOREIGN KEY (session_date) REFERENCES sessions (session_date)
            )
        """
        )

        # Stimuli table (unchanged)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS stimuli (
                stimulus_code INTEGER PRIMARY KEY,
                stimulus_name TEXT,
                audio_path TEXT
            )
        """
        )

        conn.commit()
        conn.close()

    def _populate_updated_database(self, db_path: Path) -> None:
        """Populate updated database with data from interim database and processed CSV files."""
        interim_conn = sqlite3.connect(self.interim_db_path)
        updated_conn = sqlite3.connect(db_path)

        try:
            # Copy sessions table
            sessions_df = pd.read_sql("SELECT * FROM sessions", interim_conn)
            sessions_df.to_sql(
                "sessions", updated_conn, if_exists="replace", index=False
            )

            # Copy channels table
            channels_df = pd.read_sql("SELECT * FROM channels", interim_conn)
            channels_df.to_sql(
                "channels", updated_conn, if_exists="replace", index=False
            )

            # Copy stimuli table
            stimuli_df = pd.read_sql("SELECT * FROM stimuli", interim_conn)
            stimuli_df.to_sql("stimuli", updated_conn, if_exists="replace", index=False)

            # Enhanced trials table processing
            trials_df = pd.read_sql("SELECT * FROM trials", interim_conn)
            enhanced_trials_df = self._enhance_trials_with_processed_data(trials_df)
            enhanced_trials_df.to_sql(
                "trials", updated_conn, if_exists="replace", index=False
            )

            print(f"  ✅ Copied {len(sessions_df)} sessions")
            print(f"  ✅ Copied {len(channels_df)} channel records")
            print(f"  ✅ Copied {len(stimuli_df)} stimuli")
            print(
                f"  ✅ Enhanced {len(enhanced_trials_df)} trials with validity, file references, and speech statistics"
            )

        finally:
            interim_conn.close()
            updated_conn.close()

    def _enhance_trials_with_processed_data(
        self, trials_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Enhance trials dataframe with validity status, filenames, and speech statistics.
        """
        enhanced_df = trials_df.copy()

        # Initialize new columns
        enhanced_df["valid_trial"] = "unknown"
        enhanced_df["trial_data_fname"] = ""
        enhanced_df["covariance_fname"] = ""
        enhanced_df["correlation_fname"] = ""
        enhanced_df["speech_latency_s"] = None
        enhanced_df["speech_duration_s"] = None
        enhanced_df["speech_windows_count"] = None
        enhanced_df["post_stimulus_windows_count"] = None
        enhanced_df["speech_coverage_ratio"] = None

        # Process each trial to extract data from CSV files
        for idx, trial_row in enhanced_df.iterrows():
            session_date = trial_row["session_date"]
            stimulus_name = trial_row["stimulus_name"]
            trial_id = trial_row["trial_id"]
            block_id = trial_row["block_id"]
            task = trial_row["task"]

            # Use stored repetition index from database
            repetition_idx = trial_row["repetition_index"]

            # Check for all feature types and populate appropriate filename columns

            feature_type_columns = [
                (self.feature_extraction_method, "trial_data_fname"),  # envelope
                ("covariance_matrix", "covariance_fname"),
                ("correlation_matrix", "correlation_fname"),
                ("partial_correlation_matrix", "partial_correlation_fname"),
                ("ventral_partial_correlation_matrix", "ventral_partial_correlation_fname"),
            ]

            # Track which CSV exists for extracting trial statistics (use envelope as primary)
            primary_csv_df = None

            for feature_type, column_name in feature_type_columns:
                csv_filename = TrialData.generate_filename(
                    session_date=session_date,
                    stimulus_name=stimulus_name,
                    repetition_idx=repetition_idx,
                    trial_id=trial_id,
                    feature_type=feature_type,
                    preprocessing_method=self.preprocessing_method,
                    block_id=block_id,
                    task=task,
                )
                csv_path = self.processed_csv_dir / csv_filename
                csv_gz_path = self.processed_csv_dir / (csv_filename + ".gz")

                # Check for both .csv and .csv.gz files
                if csv_path.exists():
                    enhanced_df.at[idx, column_name] = csv_filename
                    actual_path = csv_path
                elif csv_gz_path.exists():
                    enhanced_df.at[idx, column_name] = csv_filename + ".gz"
                    actual_path = csv_gz_path
                else:
                    actual_path = None

                if actual_path is not None:
                    # Use envelope CSV for extracting trial statistics
                    if (
                        feature_type == self.feature_extraction_method
                        and primary_csv_df is None
                    ):
                        try:
                            primary_csv_df = pd.read_csv(actual_path)
                        except Exception as e:
                            print(f"Warning: Could not read {actual_path.name}: {e}")

            # Extract trial data and statistics from envelope CSV if available
            if primary_csv_df is not None:
                try:

                    # Extract valid_trial status
                    if "valid_trial" in primary_csv_df.columns:
                        valid_trial_status = primary_csv_df["valid_trial"].iloc[0]
                        enhanced_df.at[idx, "valid_trial"] = str(valid_trial_status)
                    else:
                        enhanced_df.at[idx, "valid_trial"] = "unknown"

                    # Read pre-calculated speech statistics from CSV
                    if "speech_latency_s" in primary_csv_df.columns:
                        enhanced_df.at[idx, "speech_latency_s"] = primary_csv_df[
                            "speech_latency_s"
                        ].iloc[0]
                        enhanced_df.at[idx, "speech_duration_s"] = primary_csv_df[
                            "speech_duration_s"
                        ].iloc[0]
                        enhanced_df.at[idx, "speech_windows_count"] = (
                            int(primary_csv_df["speech_windows_count"].iloc[0])
                            if pd.notna(primary_csv_df["speech_windows_count"].iloc[0])
                            else None
                        )
                        enhanced_df.at[idx, "post_stimulus_windows_count"] = (
                            int(primary_csv_df["post_stimulus_windows_count"].iloc[0])
                            if pd.notna(
                                primary_csv_df["post_stimulus_windows_count"].iloc[0]
                            )
                            else None
                        )
                        enhanced_df.at[idx, "speech_coverage_ratio"] = primary_csv_df[
                            "speech_coverage_ratio"
                        ].iloc[0]

                except Exception as e:
                    print(f"    ⚠️  Warning: Could not read {csv_filename}: {e}")
                    enhanced_df.at[idx, "valid_trial"] = "unknown"
            else:
                print(f"    ⚠️  Warning: CSV file not found: {csv_filename}")
                enhanced_df.at[idx, "valid_trial"] = "unknown"

        # Report statistics
        validity_counts = enhanced_df["valid_trial"].value_counts()
        print("  📊 Trial validity distribution:")
        for status, count in validity_counts.items():
            print(f"      {status}: {count}")

        # Report speech statistics summary for trials with data
        valid_data_mask = enhanced_df["speech_latency_s"].notna()
        if valid_data_mask.sum() > 0:
            print(
                f"  📊 Speech statistics (from {valid_data_mask.sum()} trials with data):"
            )
            latencies = enhanced_df.loc[valid_data_mask, "speech_latency_s"]
            durations = enhanced_df.loc[valid_data_mask, "speech_duration_s"]
            coverage = enhanced_df.loc[valid_data_mask, "speech_coverage_ratio"]

            if len(latencies[latencies.notna()]) > 0:
                print(
                    f"      Latency: {latencies.mean():.3f}±{latencies.std():.3f}s (range: {latencies.min():.3f}-{latencies.max():.3f}s)"
                )
            if len(durations[durations.notna()]) > 0:
                print(
                    f"      Duration: {durations.mean():.3f}±{durations.std():.3f}s (range: {durations.min():.3f}-{durations.max():.3f}s)"
                )
            if len(coverage[coverage.notna()]) > 0:
                print(
                    f"      Coverage: {coverage.mean():.3f}±{coverage.std():.3f} (range: {coverage.min():.3f}-{coverage.max():.3f})"
                )

        return enhanced_df

    @staticmethod
    def get_available_methods() -> Dict[str, List[str]]:
        """Get available preprocessing and feature extraction methods."""
        return {
            "preprocessing": get_available_preprocessors(),
            "feature_extraction": get_available_extractors(),
        }
