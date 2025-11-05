"""
VAD Label Reprocessor for Post-ETL Updates

This module provides surgical VAD label updates without recomputing
expensive correlation matrices. Designed for targeted fixes to VAD algorithms.

Author: kag
Created: 2025-01-13
"""

import gzip
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.etl.feature_extractors.envelope_extractor import EnvelopeExtractor
from src.etl.trial_data import TrialData


class VADReprocessor:
    """
    Processor for updating VAD labels without recomputing correlation matrices.
    
    This class focuses on surgical VAD fixes while preserving expensive ETL outputs.
    """
    
    def __init__(self, processed_dir: str):
        """
        Initialize VAD reprocessor.
        
        Args:
            processed_dir: Directory containing processed ETL data
        """
        self.processed_dir = Path(processed_dir)
        self.trial_data_dir = self.processed_dir / "trial_data"
        self.vad_overrides_dir = self.trial_data_dir / "vad_overrides"
        self.database_path = self.processed_dir / "ecog_processed_metadata.db"
        
        # Ensure directories exist
        self.vad_overrides_dir.mkdir(exist_ok=True)
        
        # Initialize feature extractor for VAD computation
        self.feature_extractor = EnvelopeExtractor()
        
        # Track changes for summary
        self.changes_log = []
        
        print(f"VAD Reprocessor initialized:")
        print(f"  Trial data dir: {self.trial_data_dir}")
        print(f"  VAD overrides dir: {self.vad_overrides_dir}")
        print(f"  Database: {self.database_path}")
    
    def get_filtered_trials(
        self,
        session_dates: Optional[List[str]] = None,
        tasks: Optional[List[str]] = None,
        stimuli: Optional[List[str]] = None,
        repetitions: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """
        Query database for trials matching filters.
        
        Args:
            session_dates: List of session dates (e.g., ['2022_09_22'])
            tasks: List of task names (e.g., ['KRT', 'SRT'])
            stimuli: List of stimulus names (e.g., ['SILENCE', 'BACK'])
            repetitions: List of repetition indices (e.g., [1, 2, 3])
            
        Returns:
            DataFrame with filtered trial metadata
        """
        # Build query with filters
        query = """
        SELECT 
            session_date,
            block_id,
            task,
            trial_id,
            stimulus_name,
            repetition_index,
            stimulus_onset_time_seconds,
            stimulus_offset_time_seconds,
            speech_latency_s,
            speech_duration_s,
            session_type
        FROM trials
        WHERE 1=1
        """
        
        params = []
        
        if session_dates:
            placeholders = ','.join(['?' for _ in session_dates])
            query += f" AND session_date IN ({placeholders})"
            params.extend(session_dates)
            
        if tasks:
            placeholders = ','.join(['?' for _ in tasks])
            query += f" AND task IN ({placeholders})"
            params.extend(tasks)
            
        if stimuli:
            placeholders = ','.join(['?' for _ in stimuli])
            query += f" AND stimulus_name IN ({placeholders})"
            params.extend(stimuli)
            
        if repetitions:
            placeholders = ','.join(['?' for _ in repetitions])
            query += f" AND repetition_index IN ({placeholders})"
            params.extend(repetitions)
        
        query += " ORDER BY session_date, block_id, trial_id, repetition_index"
        
        # Execute query
        with sqlite3.connect(self.database_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)
        
        print(f"Found {len(df)} trials matching filters")
        if len(df) > 0:
            task_counts = df['task'].value_counts()
            stimulus_counts = df['stimulus_name'].value_counts()
            print(f"  Tasks: {dict(task_counts)}")
            print(f"  Stimuli: {dict(stimulus_counts)}")
            
        return df
    
    def load_trial_envelope_data(self, trial_row: pd.Series) -> Tuple[pd.DataFrame, str]:
        """
        Load existing envelope CSV file for a trial.
        
        Args:
            trial_row: Row from trials database
            
        Returns:
            Tuple of (envelope_dataframe, csv_file_path)
        """
        # Construct expected CSV filename
        filename = (
            f"{trial_row['session_date']}_{trial_row['task']}_"
            f"{trial_row['block_id']}_{trial_row['stimulus_name']}_"
            f"rep{trial_row['repetition_index']}_trial{trial_row['trial_id']}_envelope_high_gamma.csv"
        )
        
        # Try with .gz extension first (most common)
        csv_path = self.trial_data_dir / f"{filename}.gz"
        if not csv_path.exists():
            # Try without .gz extension
            csv_path = self.trial_data_dir / filename
            
        if not csv_path.exists():
            raise FileNotFoundError(f"Could not find envelope CSV: {filename}(.gz)")
        
        # Load CSV file
        if csv_path.suffix == '.gz':
            with gzip.open(csv_path, 'rt') as f:
                df = pd.read_csv(f)
        else:
            df = pd.read_csv(csv_path)
            
        return df, str(csv_path)
    
    def extract_microphone_data_from_csv(self, envelope_df: pd.DataFrame) -> Dict:
        """
        Extract microphone statistics from envelope CSV for VAD recomputation.
        
        Args:
            envelope_df: DataFrame from envelope CSV file
            
        Returns:
            Dictionary with microphone statistics
        """
        # Get unique windows (envelope CSV has one row per electrode-window)
        window_data = envelope_df.groupby('window_idx').first().sort_index()
        
        microphone_stats = {
            "mic_means": window_data['mic_mean'].values,
            "mic_rms": window_data['mic_rms'].values,  
            "mic_stds": window_data['mic_std'].values,
            "mic_envelopes": window_data['mic_envelope'].values,
            "mic_raw_values": window_data['mic_raw_value'].values,
        }
        
        # Add VAD calculation metadata if available
        if 'vad_window_count' in window_data.columns:
            microphone_stats["vad_window_counts"] = window_data['vad_window_count'].values
        if 'vad_threshold' in window_data.columns:
            microphone_stats["vad_thresholds"] = window_data['vad_threshold'].values
        if 'vad_signal_height' in window_data.columns:
            microphone_stats["vad_signal_heights"] = window_data['vad_signal_height'].values
            
        return microphone_stats
    
    def create_trial_data_for_vad(self, trial_row: pd.Series, envelope_df: pd.DataFrame) -> TrialData:
        """
        Create minimal TrialData object needed for VAD recomputation.
        
        Args:
            trial_row: Row from trials database
            envelope_df: DataFrame from envelope CSV
            
        Returns:
            TrialData object with minimal required fields
        """
        # Create minimal TrialData - we only need fields required for VAD
        trial_data = TrialData(
            session_date=trial_row['session_date'],
            trial_id=trial_row['trial_id'],
            stimulus_name=trial_row['stimulus_name'],
            repetition_idx=trial_row['repetition_index'],
            task=trial_row['task'],
            block_id=trial_row['block_id'],
            signal_data=np.zeros((128, 1000)),  # Dummy - not used for VAD
            channel_ids=list(range(1, 129)),  # Dummy - not used for VAD
            channel_names=[f"ch_{i}" for i in range(1, 129)],  # Dummy
            sampling_rate=1000,  # Will be updated from CSV
            onset_time=trial_row['stimulus_onset_time_seconds'],
            offset_time=trial_row['stimulus_offset_time_seconds'],
        )
        
        # Extract timing information from envelope CSV
        window_data = envelope_df.groupby('window_idx').first().sort_index()
        trial_data.window_times = window_data['window_start_time'].values
        
        return trial_data
    
    def compute_new_vad_labels(
        self, 
        trial_data: TrialData, 
        microphone_stats: Dict,
        old_vad_labels: np.ndarray
    ) -> np.ndarray:
        """
        Compute new VAD labels using improved algorithm.
        
        Args:
            trial_data: TrialData object
            microphone_stats: Microphone statistics dictionary
            old_vad_labels: Original VAD labels for comparison
            
        Returns:
            New VAD labels array
        """
        # Use the improved VAD computation from feature extractor
        if trial_data.task == "KRT":
            new_vad_labels = self.feature_extractor._compute_vad_labels_krt(
                microphone_stats=microphone_stats,
                window_times=trial_data.window_times,
                onset_time=trial_data.onset_time,
                offset_time=trial_data.offset_time,
                trial_data=trial_data
            )
        else:
            # SRT - use existing algorithm (should not be processed, but included for completeness)
            new_vad_labels = self.feature_extractor._compute_vad_labels_srt(
                microphone_stats=microphone_stats,
                window_times=trial_data.window_times,
                onset_time=trial_data.onset_time,
                offset_time=trial_data.offset_time,
                trial_data=trial_data
            )
            
        return new_vad_labels
    
    def save_vad_override(
        self, 
        trial_row: pd.Series,
        new_vad_labels: np.ndarray,
        old_vad_labels: np.ndarray,
        envelope_df: pd.DataFrame
    ) -> str:
        """
        Save VAD override file with new labels.
        
        Args:
            trial_row: Trial metadata
            new_vad_labels: New VAD labels
            old_vad_labels: Original VAD labels  
            envelope_df: Original envelope dataframe
            
        Returns:
            Path to saved override file
        """
        # Create override filename
        override_filename = (
            f"session_{trial_row['session_date']}_{trial_row['task']}_"
            f"{trial_row['block_id']}_{trial_row['stimulus_name']}_"
            f"rep_{trial_row['repetition_index']:02d}_trial_{trial_row['trial_id']:03d}_vad_v2.csv"
        )
        
        override_path = self.vad_overrides_dir / override_filename
        
        # Create override dataframe with just the VAD labels per window
        window_data = envelope_df.groupby('window_idx').first().sort_index()
        
        override_df = pd.DataFrame({
            'window_idx': window_data.index,
            'window_start_time': window_data['window_start_time'],
            'old_vad_label': old_vad_labels,
            'new_vad_label': new_vad_labels,
            'changed': old_vad_labels != new_vad_labels
        })
        
        # Save with compression
        with gzip.open(f"{override_path}.gz", 'wt') as f:
            override_df.to_csv(f, index=False)
            
        return str(override_path) + ".gz"
    
    def log_change_summary(
        self,
        trial_row: pd.Series,
        old_vad_labels: np.ndarray,
        new_vad_labels: np.ndarray,
        window_times: np.ndarray
    ) -> None:
        """
        Log one-line summary of VAD changes for this trial.
        
        Args:
            trial_row: Trial metadata
            old_vad_labels: Original VAD labels
            new_vad_labels: New VAD labels
            window_times: Window timing array
        """
        # Calculate statistics
        old_speech_windows = np.sum(old_vad_labels)
        new_speech_windows = np.sum(new_vad_labels)
        
        # Calculate speech duration (approximate from windows)
        window_duration = np.mean(np.diff(window_times)) if len(window_times) > 1 else 0.048  # Default 48ms
        old_duration = old_speech_windows * window_duration
        new_duration = new_speech_windows * window_duration
        
        # Determine change type
        change_type = "no_change"
        if trial_row['stimulus_name'] == "SILENCE" and old_speech_windows > 0:
            change_type = "silence_fix"
        elif trial_row['stimulus_name'] in ["Back", "Left", "Up"] and new_speech_windows < old_speech_windows:
            change_type = "conservative_tail"
        elif new_speech_windows != old_speech_windows:
            change_type = "other_change"
        
        # Log change
        change_record = {
            'session_date': trial_row['session_date'],
            'task': trial_row['task'],
            'stimulus': trial_row['stimulus_name'],
            'repetition': trial_row['repetition_index'],
            'trial_id': trial_row['trial_id'],
            'old_speech_windows': old_speech_windows,
            'new_speech_windows': new_speech_windows,
            'old_duration_s': f"{old_duration:.3f}",
            'new_duration_s': f"{new_duration:.3f}",
            'change_type': change_type
        }
        
        self.changes_log.append(change_record)
        
        # Print immediate feedback
        window_change = new_speech_windows - old_speech_windows
        duration_change = new_duration - old_duration
        print(f"    {trial_row['session_date']},{trial_row['task']},{trial_row['stimulus_name']},rep_{trial_row['repetition_index']:02d},"
              f"speech_windows: {old_speech_windows}→{new_speech_windows} ({window_change:+d}), "
              f"duration: {old_duration:.3f}s→{new_duration:.3f}s ({duration_change:+.3f}s)")
    
    def process_trial(self, trial_row: pd.Series, dry_run: bool = False) -> bool:
        """
        Process a single trial for VAD label updates.
        
        Args:
            trial_row: Trial metadata from database
            dry_run: If True, only preview changes without saving
            
        Returns:
            True if trial was processed successfully
        """
        try:
            print(f"\n🔄 Processing: {trial_row['session_date']} {trial_row['task']} {trial_row['stimulus_name']} "
                  f"rep_{trial_row['repetition_index']:02d} trial_{trial_row['trial_id']:03d}")
            
            # Load envelope data
            envelope_df, csv_path = self.load_trial_envelope_data(trial_row)
            print(f"    Loaded: {Path(csv_path).name}")
            
            # Extract microphone data and old VAD labels
            microphone_stats = self.extract_microphone_data_from_csv(envelope_df)
            old_vad_labels = envelope_df.groupby('window_idx')['target'].first().values
            
            # Create minimal trial data for VAD computation
            trial_data = self.create_trial_data_for_vad(trial_row, envelope_df)
            
            # Compute new VAD labels
            new_vad_labels = self.compute_new_vad_labels(trial_data, microphone_stats, old_vad_labels)
            
            # Check if any changes were made
            if np.array_equal(old_vad_labels, new_vad_labels):
                print(f"    ✅ No changes needed")
                return True
            
            # Log changes
            self.log_change_summary(trial_row, old_vad_labels, new_vad_labels, trial_data.window_times)
            
            if not dry_run:
                # Save override file
                override_path = self.save_vad_override(trial_row, new_vad_labels, old_vad_labels, envelope_df)
                print(f"    💾 Saved override: {Path(override_path).name}")
            else:
                print(f"    🔍 DRY RUN: Would save VAD override file")
                
            return True
            
        except Exception as e:
            print(f"    ❌ Error processing trial: {e}")
            return False
    
    def save_changes_summary(self, dry_run: bool = False) -> str:
        """
        Save summary of all VAD changes to CSV file.
        
        Args:
            dry_run: If True, save to temporary location
            
        Returns:
            Path to saved summary file
        """
        if not self.changes_log:
            print("No changes to summarize")
            return ""
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(self.changes_log)
        
        # Save summary
        summary_filename = "vad_changes_summary_preview.csv" if dry_run else "vad_changes_summary.csv"
        summary_path = self.vad_overrides_dir / summary_filename
        
        summary_df.to_csv(summary_path, index=False)
        print(f"\n📊 Changes summary saved: {summary_path}")
        
        # Print statistics
        total_changes = len(summary_df)
        change_types = summary_df['change_type'].value_counts()
        print(f"Total trials processed: {total_changes}")
        print(f"Change types: {dict(change_types)}")
        
        return str(summary_path)
