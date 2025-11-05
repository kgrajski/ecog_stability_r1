# -*- coding: utf-8 -*-
"""SyllableRepetitionTask data processing module.

This module contains the SyllableRepetitionTask class for processing
ECoG data from syllable repetition experiments.

Author: kag
Created: 2025-01-08
"""

import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import scipy.io
from plotly.subplots import make_subplots

from src.data.session_utils import (
    get_session_type,
    setup_channel_mappings,
    validate_session_date,
)
from src.data.database_schema import save_session_data, load_session_data


class SyllableRepetitionTask:
    """Class to represent and process syllable repetition task data.

    This class encapsulates all data from a single .mat file including:
    - Raw ECoG signal data
    - Channel metadata and electrode properties
    - Stimulus timing and trial segmentation
    - Session metadata and experimental parameters
    """

    def __init__(
        self, mat_file_path: Optional[str] = None, session_date: Optional[str] = None
    ):
        """Initialize SyllableRepetitionTask from .mat file.

        Args:
            mat_file_path: Path to SyllableRepetition_Overt.mat file
            session_date: Session date in YYYY_MM_DD format (extracted from path if None)
        """
        # Core attributes
        self.mat_file_path = mat_file_path
        self.csv_file_path = None
        self.session_date = session_date
        self.session_type = None
        self.block_id = "01"  # SRT always has single block per session
        self.task = "SRT"  # Task identifier

        # Signal data attributes
        self.signal = None  # Raw signal data (time_samples x channels)
        self.sampling_rate = None
        self.n_time_samples = None
        self.n_channels = None

        # Channel attributes
        self.channel_names = None
        self.channel_gains = None
        self.channel_offsets = None
        self.bad_channels = None

        # Stimulus attributes
        self.stimulus_codes = None
        self.stimulus_names = None
        self.stimulus_audio_paths = None

        # Trial attributes (populated after parsing stimulus codes)
        self.trials = None  # DataFrame with trial metadata
        self.n_trials = None

        # Parse .mat file if provided
        if mat_file_path is not None:
            self._load_mat_file()
            self._extract_session_info()
            self._set_session_type()

    def _load_mat_file(self) -> None:
        """Load and parse the .mat file data."""
        if not os.path.exists(self.mat_file_path):
            raise FileNotFoundError(f"Mat file not found: {self.mat_file_path}")

        print(f"Loading .mat file: {self.mat_file_path}")
        mat_data = scipy.io.loadmat(self.mat_file_path)

        # Extract signal data
        self.signal = mat_data["signal"]  # Shape: (time_samples, channels)
        self.n_time_samples, self.n_channels = self.signal.shape

        # Extract parameters
        params = mat_data["parameters"][0, 0]
        self.sampling_rate = int(params["SamplingRate"][0, 0]["NumericValue"][0, 0])

        # Extract channel information
        channel_names_data = params["ChannelNames"][0, 0]["Value"][0]  # Shape: (131,)
        self.channel_names = [
            str(ch_name[0]) for ch_name in channel_names_data
        ]  # Extract each channel name string

        self.channel_gains = params["SourceChGain"][0, 0]["NumericValue"][
            0
        ]  # Shape: (131,)
        self.channel_offsets = params["SourceChOffset"][0, 0]["NumericValue"][
            0
        ]  # Shape: (131,)

        # Extract bad channels - extract full channel names
        if "bad_channels" in mat_data:
            bad_ch_data = mat_data["bad_channels"]
            if bad_ch_data.size > 0:
                # Extract full channel names (not just first character)
                self.bad_channels = [str(ch) for ch in bad_ch_data.flat]
            else:
                self.bad_channels = []
        else:
            self.bad_channels = []

        # Extract stimulus information - handle both data formats
        # Format 1: states[0,0]["StimulusCode"][0] (structured)
        # Format 2: states[0,:] (direct array)
        states_data = mat_data["states"]

        if hasattr(states_data.dtype, "names") and states_data.dtype.names is not None:
            # Structured format (e.g., 2022_09_22)
            self.stimulus_codes = states_data[0, 0]["StimulusCode"][
                0
            ]  # Shape: (time_samples,)
            print("Using structured states format")
        else:
            # Direct array format (e.g., 2022_10_27)
            self.stimulus_codes = states_data[0, :]  # Shape: (time_samples,)
            print("Using direct array states format")

        stimuli_data = params["Stimuli"][0, 0]["Value"]  # Shape: (3, 13)
        # Extract stimulus names from row 0
        self.stimulus_names = [
            str(name[0]) for name in stimuli_data[0] if len(name) > 0
        ]
        # Extract audio paths from row 2
        try:
            self.stimulus_audio_paths = [
                str(path[0]) for path in stimuli_data[2] if len(path) > 0
            ]
        except (IndexError, TypeError):
            self.stimulus_audio_paths = []

        print(f"Loaded signal: {self.signal.shape}, SR: {self.sampling_rate} Hz")
        print(f"Channels: {len(self.channel_names)}, Bad channels: {self.bad_channels}")
        print(f"Stimuli: {self.stimulus_names}")

    def _extract_session_info(self) -> None:
        """Extract session date from file path if not provided."""
        if self.session_date is None and self.mat_file_path is not None:
            # Extract session date from path: /path/to/2022_09_28/SyllableRepetition_Overt.mat
            path_parts = Path(self.mat_file_path).parts
            for part in reversed(path_parts):
                if len(part) == 10 and part.count("_") == 2:  # YYYY_MM_DD format
                    if validate_session_date(part):
                        self.session_date = part
                        break

        if self.session_date is None:
            raise ValueError("Could not determine session_date from file path")

    def _set_session_type(self) -> None:
        """Set session type based on date mapping rules."""
        self.session_type = get_session_type(self.session_date)
        if self.session_type == "unknown":
            print(f"Warning: No session type mapping for {self.session_date}")

    def parse_trials(self) -> pd.DataFrame:
        """Parse stimulus codes to identify individual trials.

        Returns:
            DataFrame with trial metadata including start/end times, stimulus, etc.
        """
        # Find stimulus onsets (transitions from 0 to non-zero)
        stimulus_diff = np.diff(np.concatenate(([0], self.stimulus_codes)))
        onset_indices = np.where(stimulus_diff > 0)[0]
        offset_indices = np.where(stimulus_diff < 0)[0]

        trials_data = []
        # Track repetition counts for each stimulus
        stimulus_repetition_counts = {}
        
        for i, (onset, offset) in enumerate(zip(onset_indices, offset_indices)):
            stimulus_code = self.stimulus_codes[onset]

            # Map stimulus code to name (assuming 1-based indexing)
            if 1 <= stimulus_code <= len(self.stimulus_names):
                stimulus_name = self.stimulus_names[stimulus_code - 1]
            else:
                stimulus_name = f"unknown_{stimulus_code}"

            # Calculate repetition index for this stimulus
            if stimulus_name not in stimulus_repetition_counts:
                stimulus_repetition_counts[stimulus_name] = 0
            else:
                stimulus_repetition_counts[stimulus_name] += 1
            
            repetition_index = stimulus_repetition_counts[stimulus_name]

            trial_data = {
                "trial_id": i,
                "session_date": self.session_date,
                "stimulus_code": int(stimulus_code),
                "stimulus_name": stimulus_name,
                "repetition_index": repetition_index,
                "stimulus_onset_sample": int(onset),
                "stimulus_offset_sample": int(offset),
                "stimulus_onset_time_seconds": onset / self.sampling_rate,
                "stimulus_offset_time_seconds": offset / self.sampling_rate,
                "duration_samples": int(offset - onset),
                "stimulus_duration_seconds": (offset - onset) / self.sampling_rate,
            }
            trials_data.append(trial_data)

        self.trials = pd.DataFrame(trials_data)
        self.n_trials = len(self.trials)

        print(f"Parsed {self.n_trials} trials")
        return self.trials

    def get_trial_signal(
        self, trial_id: int, channel_subset: Optional[List[str]] = None
    ) -> np.ndarray:
        """Extract signal data for a specific trial.

        Args:
            trial_id: Trial index
            channel_subset: List of channel names to include (all if None)

        Returns:
            Signal array for the trial (time_samples x channels)
        """
        if self.trials is None:
            self.parse_trials()

        # Auto-load signal data if not available
        if self.signal is None:
            self.get_signal_efficiently()

        trial = self.trials.iloc[trial_id]
        start_idx = trial["stimulus_onset_sample"]
        end_idx = trial["stimulus_offset_sample"]

        trial_signal = self.signal[start_idx:end_idx, :]

        # Apply channel subset if specified
        if channel_subset is not None:
            channel_indices = [
                i for i, ch in enumerate(self.channel_names) if ch in channel_subset
            ]
            trial_signal = trial_signal[:, channel_indices]

        return trial_signal

    def create_database_tables(self, db_path: str) -> None:
        """Create database tables using unified schema.

        Args:
            db_path: Path to SQLite database file
        """
        from src.data.database_schema import create_unified_database
        create_unified_database(db_path)

    def save_to_database(
        self,
        db_path: str,
        export_csv: bool = True,
        csv_output_dir: Optional[str] = None,
    ) -> None:
        """Save this session's data to the database using unified schema.

        Args:
            db_path: Path to SQLite database file
            export_csv: Whether to export signal data to CSV (default: True)
            csv_output_dir: Directory for CSV files (default: same directory as database with '_sample_data' suffix)
        """
        # Ensure trials are parsed
        if self.trials is None:
            self.parse_trials()

        # Export signal data to CSV if requested
        csv_file_path = None
        if export_csv:
            if csv_output_dir is None:
                # Default: create 'syllable_repetition_sample_data' directory next to database
                db_dir = os.path.dirname(db_path)
                csv_output_dir = os.path.join(db_dir, "syllable_repetition_sample_data")

            csv_file_path = self.export_signal_to_csv(csv_output_dir)

        # Prepare session data for unified schema
        session_data = {
            "session_date": self.session_date,
            "session_type": self.session_type,
            "block_id": self.block_id,
            "task": self.task,
            "mat_file_path": self.mat_file_path,
            "csv_file_path": csv_file_path,
            "n_trials": self.n_trials,
            "n_channels": self.n_channels,
            "n_time_samples": self.n_time_samples,
            "sampling_rate": self.sampling_rate,
            "duration_seconds": self.n_time_samples / self.sampling_rate,
            "n_bad_channels": len(self.bad_channels),
            "bad_channels": ",".join(self.bad_channels),
        }

        # Prepare channel data
        channels_data = []
        for name, gain, offset in zip(
            self.channel_names, self.channel_gains, self.channel_offsets
        ):
            # Extract numeric portion from channel name as channel_id
            match = re.search(r"\d+", name)
            if match:
                channel_id = int(match.group())
            else:
                raise ValueError(
                    f"Cannot extract numeric channel ID from channel name: {name}"
                )

            is_bad = name in self.bad_channels
            channels_data.append({
                "channel_id": channel_id,
                "channel_name": name,
                "channel_gain": gain,
                "channel_offset": offset,
                "is_bad_channel": is_bad,
            })

        session_data["channels"] = channels_data

        # Prepare trials data
        trials_data = []
        for _, trial in self.trials.iterrows():
            trials_data.append({
                "trial_id": trial["trial_id"],
                "stimulus_code": trial["stimulus_code"],
                "stimulus_name": trial["stimulus_name"],
                "repetition_index": trial["repetition_index"],
                "stimulus_onset_sample": trial["stimulus_onset_sample"],
                "stimulus_offset_sample": trial["stimulus_offset_sample"],
                "stimulus_onset_time_seconds": trial["stimulus_onset_time_seconds"],
                "stimulus_offset_time_seconds": trial["stimulus_offset_time_seconds"],
                "stimulus_duration_seconds": trial["stimulus_duration_seconds"],
            })

        session_data["trials"] = trials_data

        # Prepare stimuli data
        stimuli_data = []
        for i, (name, audio_path) in enumerate(
            zip(self.stimulus_names, self.stimulus_audio_paths)
        ):
            stimuli_data.append({
                "stimulus_code": i + 1,
                "stimulus_name": name,
                "audio_path": audio_path,
            })

        session_data["stimuli"] = stimuli_data

        # Save using unified schema
        save_session_data(session_data, db_path)
        print(f"Saved session {self.session_date} to database: {db_path}")

    @classmethod
    def load_from_database(
        cls, db_path: str, session_date: str, block_id: str = "01", task: str = "SRT"
    ) -> "SyllableRepetitionTask":
        """Load a session from the database using unified schema.

        Args:
            db_path: Path to SQLite database file
            session_date: Session date to load
            block_id: Block identifier (default: "01" for SRT)
            task: Task identifier (default: "SRT")

        Returns:
            SyllableRepetitionTask instance populated from database
        """
        # Load using unified schema
        session_data = load_session_data(session_date, block_id, task, db_path)

        # Create instance
        task_instance = cls()

        # Populate attributes from database
        task_instance.session_date = session_data["session_date"]
        task_instance.session_type = session_data["session_type"]
        task_instance.block_id = session_data["block_id"]
        task_instance.task = session_data["task"]
        task_instance.mat_file_path = session_data["mat_file_path"]
        task_instance.csv_file_path = session_data.get("csv_file_path")
        task_instance.sampling_rate = session_data["sampling_rate"]
        task_instance.n_channels = session_data["n_channels"]
        task_instance.n_time_samples = session_data["n_time_samples"]
        task_instance.n_trials = session_data["n_trials"]
        task_instance.bad_channels = (
            session_data["bad_channels"].split(",")
            if session_data["bad_channels"]
            else []
        )

        # Load channels data
        if "channels" in session_data:
            channels = session_data["channels"]
            task_instance.channel_names = [ch["channel_name"] for ch in channels]
            task_instance.channel_gains = [ch["channel_gain"] for ch in channels]
            task_instance.channel_offsets = [ch["channel_offset"] for ch in channels]

        # Load trials data
        if "trials" in session_data:
            task_instance.trials = pd.DataFrame(session_data["trials"])

        print(f"Loaded session {session_date} (block {block_id}, task {task}) from database")
        return task_instance

    def load_signal_data(self) -> np.ndarray:
        """Load signal data from the original .mat file.

        This method loads the signal data when working with a task loaded from database.

        Returns:
            Signal array (n_time_samples, n_channels)

        Raises:
            FileNotFoundError: If mat_file_path doesn't exist
            ValueError: If task wasn't loaded with mat_file_path
        """
        if self.mat_file_path is None:
            raise ValueError("No mat_file_path available. Cannot load signal data.")

        if not os.path.exists(self.mat_file_path):
            raise FileNotFoundError(f"Mat file not found: {self.mat_file_path}")

        print(f"Loading signal data from: {self.mat_file_path}")
        mat_data = scipy.io.loadmat(self.mat_file_path)
        self.signal = mat_data["signal"]

        print(f"Loaded signal: {self.signal.shape}")
        return self.signal

    def export_signal_to_csv(self, output_dir: str) -> str:
        """Export signal data to CSV file with sample index structure.

        Args:
            output_dir: Directory to save CSV files

        Returns:
            Path to the created CSV file

        Raises:
            ValueError: If signal data not available
        """
        # Auto-load signal data if not available
        if self.signal is None:
            self.load_signal_data()

        if self.signal is None:
            raise ValueError("No signal data available for export")

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Create filename: {session_date}_{session_type}_signal.csv
        filename = f"{self.session_date}_{self.session_type}_signal.csv"
        csv_path = os.path.join(output_dir, filename)

        # Create DataFrame with sample index (relative time) and channel data
        print(f"Exporting signal data to CSV: {csv_path}")
        print(f"Signal shape: {self.signal.shape} (time_samples x channels)")

        # Create column names: sample_index + channel names
        columns = ["sample_index"] + self.channel_names

        # Create data array: sample indices + signal data
        sample_indices = np.arange(self.signal.shape[0])
        data = np.column_stack([sample_indices, self.signal])

        # Create DataFrame and export to CSV
        df = pd.DataFrame(data, columns=columns)
        df["sample_index"] = df["sample_index"].astype(
            int
        )  # Ensure sample indices are integers

        # Export to plain CSV
        df.to_csv(csv_path, index=False)

        # Report export details
        file_size_mb = os.path.getsize(csv_path) / (1024 * 1024)
        print(
            f"✓ Exported {self.signal.shape[0]} samples x {self.signal.shape[1]} channels"
        )
        print(f"  File size: {file_size_mb:.2f} MB")
        print(f"  Sample rate: {self.sampling_rate} Hz")
        print(f"  Duration: {self.signal.shape[0] / self.sampling_rate:.2f} seconds")

        return csv_path

    def load_signal_from_csv(self, csv_path: Optional[str] = None) -> np.ndarray:
        """Load signal data from CSV file for efficient access.

        Args:
            csv_path: Path to CSV file (uses self.csv_file_path if None)

        Returns:
            Signal array (n_time_samples, n_channels)

        Raises:
            FileNotFoundError: If CSV file doesn't exist
            ValueError: If no CSV path available
        """
        if csv_path is None:
            csv_path = self.csv_file_path

        if csv_path is None:
            raise ValueError(
                "No CSV file path available. Use load_signal_data() for .mat file loading."
            )

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        print(f"Loading signal data from CSV: {csv_path}")

        # Load CSV data
        df = pd.read_csv(csv_path)

        # Extract signal data (all columns except sample_index)
        signal_columns = [col for col in df.columns if col not in ["sample_index"]]
        self.signal = df[signal_columns].values

        # Verify dimensions match expected values
        if hasattr(self, "n_time_samples") and hasattr(self, "n_channels"):
            if self.signal.shape != (self.n_time_samples, self.n_channels):
                print(
                    f"⚠️  Warning: Signal shape {self.signal.shape} doesn't match expected ({self.n_time_samples}, {self.n_channels})"
                )

        print(f"Loaded signal from CSV: {self.signal.shape}")
        return self.signal

    def get_signal_efficiently(self) -> np.ndarray:
        """Load signal data using the most efficient method available.

        Tries CSV first (if available), falls back to .mat file.

        Returns:
            Signal array (n_time_samples, n_channels)
        """
        # Try CSV first if available
        if self.csv_file_path and os.path.exists(self.csv_file_path):
            return self.load_signal_from_csv()
        else:
            return self.load_signal_data()

    def generate_syllable_repetition_plots(
        self,
        output_dir: Optional[str] = None,
        scaling_types: List[str] = None,
        export_png: bool = True,
    ) -> Dict[str, List[str]]:
        """Generate 3x5 repetition plots for all stimulus types.

        Creates interactive heatmap visualizations showing:
        - Row 1: Dorsal ECoG Grid (channels 65-128)
        - Row 2: Ventral ECoG Grid (channels 1-64)
        - Row 3: Analog input (microphone)
        - Columns: 5 repetitions of each stimulus

        Args:
            output_dir: Directory to save plots. If None, uses default location.
            scaling_types: List of scaling types. Options: ['raw', 'percentile']
            export_png: Whether to export PNG files alongside HTML

        Returns:
            Dictionary mapping scaling_type to list of generated file paths
        """
        if scaling_types is None:
            scaling_types = ["raw", "percentile"]

        # Ensure signal is loaded
        if self.signal is None:
            self.get_signal_efficiently()

        # Parse trials if not already done
        if self.trials is None:
            self.parse_trials()

        # Set up output directory
        if output_dir is None:
            output_dir = Path("data/interim/angrick/syllable_repetition_visualizations")
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get all stimulus types
        stimulus_types = self.trials["stimulus_name"].unique()
        stimulus_counts = self.trials["stimulus_name"].value_counts()

        print(
            f"Generating plots for {self.session_date} ({len(stimulus_types)} stimulus types)"
        )
        for stim in sorted(stimulus_types):
            print(f"  {stim}: {stimulus_counts[stim]} repetitions")

        # Generate plots for each combination
        generated_files = {scaling_type: [] for scaling_type in scaling_types}
        total_plots = 0

        for stimulus_name in sorted(stimulus_types):
            print(f"\n--- Processing stimulus: {stimulus_name} ---")

            for scaling_type in scaling_types:
                print(f"Creating {scaling_type} scale plot for {stimulus_name}...")

                # Generate plot
                fig = self._create_full_repetition_plot(stimulus_name, scaling_type)

                # Save files
                html_file = (
                    output_dir
                    / f"{self.session_date}_{stimulus_name}_full_repetitions_{scaling_type}.html"
                )
                fig.write_html(str(html_file))
                generated_files[scaling_type].append(str(html_file))

                if export_png:
                    png_file = (
                        output_dir
                        / f"{self.session_date}_{stimulus_name}_full_repetitions_{scaling_type}.png"
                    )
                    fig.write_image(str(png_file))

                print(f"✅ {scaling_type.capitalize()} scale: {html_file}")
                total_plots += 1

        print("\n🎉 All plots generated successfully!")
        print(f"📁 Output directory: {output_dir}")
        print(
            f"📊 Generated {total_plots} plots total ({len(stimulus_types)} stimuli × {len(scaling_types)} scales)"
        )

        return generated_files

    def _create_full_repetition_plot(
        self, stimulus_name: str, scaling_type: str = "raw"
    ):
        """Create a 3x5 plot showing all repetitions of a stimulus.

        Args:
            stimulus_name: Name of stimulus (e.g., 'BAH')
            scaling_type: 'raw' or 'percentile' for colorscale scaling

        Returns:
            Plotly figure object
        """
        # Get all trials for this stimulus
        stimulus_trials = self.trials[self.trials["stimulus_name"] == stimulus_name]
        if len(stimulus_trials) < 5:
            print(
                f"Warning: Only {len(stimulus_trials)} trials found for {stimulus_name}"
            )

        # Take first 5 trials
        trials_to_plot = stimulus_trials.head(5)

        # Setup channel mappings
        (
            signal_columns,
            dorsal_channel_map,
            dorsal_channel_ids,
            ventral_channel_map,
            ventral_channel_ids,
            bad_channel_ids,
            ainp1_channel,
        ) = setup_channel_mappings(
            self.csv_file_path, self.channel_names, self.bad_channels
        )

        # Extract data for all trials
        all_dorsal_data = []
        all_ventral_data = []
        all_analog_data = []
        all_time_axes = []

        for idx, (_, trial) in enumerate(trials_to_plot.iterrows()):
            # Extract time window
            stimulus_onset_sample = int(trial["stimulus_onset_sample"])
            stimulus_offset_sample = int(trial["stimulus_offset_sample"])
            start_sample = max(0, stimulus_onset_sample - 100)  # 100ms before onset
            end_sample = min(
                self.signal.shape[0], stimulus_offset_sample + 1500
            )  # 1.5 seconds after offset

            signal_window = self.signal[start_sample:end_sample, :]
            time_axis = (
                np.arange(start_sample - stimulus_onset_sample, end_sample - stimulus_onset_sample)
                / self.sampling_rate
            )

            # Create dorsal matrix
            dorsal_matrix = []
            for ch_id in dorsal_channel_ids:
                if ch_id in bad_channel_ids:
                    dorsal_matrix.append(np.full(signal_window.shape[0], np.nan))
                elif ch_id in dorsal_channel_map:
                    col_idx = dorsal_channel_map[ch_id]
                    dorsal_matrix.append(signal_window[:, col_idx])
                else:
                    dorsal_matrix.append(np.full(signal_window.shape[0], np.nan))

            # Create ventral matrix
            ventral_matrix = []
            for ch_id in ventral_channel_ids:
                if ch_id in bad_channel_ids:
                    ventral_matrix.append(np.full(signal_window.shape[0], np.nan))
                elif ch_id in ventral_channel_map:
                    col_idx = ventral_channel_map[ch_id]
                    ventral_matrix.append(signal_window[:, col_idx])
                else:
                    ventral_matrix.append(np.full(signal_window.shape[0], np.nan))

            # Get analog data
            analog_data = None
            if ainp1_channel is not None:
                channel_idx, _, _ = ainp1_channel
                analog_data = signal_window[:, channel_idx]

            all_dorsal_data.append(np.array(dorsal_matrix))
            all_ventral_data.append(np.array(ventral_matrix))
            all_analog_data.append(analog_data)
            all_time_axes.append(time_axis)

        # Calculate colorscale range based on scaling_type
        all_ecog_data = []
        for dorsal_data, ventral_data in zip(all_dorsal_data, all_ventral_data):
            all_ecog_data.extend([dorsal_data, ventral_data])

        # Flatten all ECoG data and remove NaN values for min/max calculation
        all_values = []
        for data in all_ecog_data:
            valid_data = data[~np.isnan(data)]
            if len(valid_data) > 0:
                all_values.extend(valid_data)

        if len(all_values) > 0:
            if scaling_type == "raw":
                global_min = float(np.min(all_values))
                global_max = float(np.max(all_values))
                scale_label = "Raw"
            elif scaling_type == "percentile":
                global_min = float(np.percentile(all_values, 5))
                global_max = float(np.percentile(all_values, 95))
                scale_label = "Percentile (5th-95th)"
            else:
                raise ValueError(f"Unknown scaling_type: {scaling_type}")

            print(
                f"  ECoG range ({scaling_type}): {global_min:.1f} to {global_max:.1f} μV"
            )
        else:
            global_min, global_max = -400, 400
            scale_label = "Default"
            print("  Warning: No valid ECoG data found, using default range")

        # Create 3x5 subplot grid
        fig = make_subplots(
            rows=3,
            cols=5,
            shared_xaxes=True,
            shared_yaxes="rows",
            vertical_spacing=0.05,
            horizontal_spacing=0.02,
            row_heights=[0.4, 0.4, 0.2],
            subplot_titles=[f"Rep {i+1}" for i in range(5)]
            + [""] * 10,  # Only title the top row
        )

        # Add all subplots
        for rep_idx in range(len(all_dorsal_data)):
            col = rep_idx + 1

            # Get stimulus duration for this trial
            trial = trials_to_plot.iloc[rep_idx]
            stimulus_onset_sample = int(trial["stimulus_onset_sample"])
            stimulus_offset_sample = int(trial["stimulus_offset_sample"])
            stimulus_duration_s = (stimulus_offset_sample - stimulus_onset_sample) / self.sampling_rate

            # Row 1: Dorsal ECoG
            fig.add_trace(
                go.Heatmap(
                    z=all_dorsal_data[rep_idx],
                    x=all_time_axes[rep_idx],
                    y=[str(ch_id) for ch_id in dorsal_channel_ids],
                    colorscale="RdBu",
                    reversescale=True,  # Blue for positive, red for negative
                    showscale=(col == 5),  # Only show colorbar on last column
                    zmin=global_min,
                    zmax=global_max,
                    colorbar=(
                        dict(title="ECoG Amplitude (μV)", x=1.02, y=0.55, len=0.7)
                        if col == 5
                        else None
                    ),
                    hovertemplate="Channel: %{y}<br>Time: %{x:.3f}s<br>Amplitude: %{z:.1f}μV<extra></extra>",
                    zsmooth=False,
                ),
                row=1,
                col=col,
            )

            # Row 2: Ventral ECoG
            fig.add_trace(
                go.Heatmap(
                    z=all_ventral_data[rep_idx],
                    x=all_time_axes[rep_idx],
                    y=[str(ch_id) for ch_id in ventral_channel_ids],
                    colorscale="RdBu",
                    reversescale=True,  # Blue for positive, red for negative
                    showscale=False,  # No colorbar for ventral
                    zmin=global_min,
                    zmax=global_max,
                    hovertemplate="Channel: %{y}<br>Time: %{x:.3f}s<br>Amplitude: %{z:.1f}μV<extra></extra>",
                    zsmooth=False,
                ),
                row=2,
                col=col,
            )

            # Row 3: Analog Input
            if all_analog_data[rep_idx] is not None:
                fig.add_trace(
                    go.Scatter(
                        x=all_time_axes[rep_idx],
                        y=all_analog_data[rep_idx],
                        mode="lines",
                        name=f"Rep {rep_idx+1}",
                        line=dict(color="black", width=1.5),
                        hovertemplate=f"Rep {rep_idx+1}<br>Time: %{{x:.3f}}s<br>Amplitude: %{{y:.1f}}<extra></extra>",
                    ),
                    row=3,
                    col=col,
                )

            # Add vertical lines for stimulus timing
            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="red",
                line_width=1,
                opacity=0.6,
                row="all",
                col=col,
            )
            fig.add_vline(
                x=stimulus_duration_s,
                line_dash="dash",
                line_color="blue",
                line_width=1,
                opacity=0.6,
                row="all",
                col=col,
            )

        # Update axes labels
        fig.update_xaxes(
            title_text="Time (s)", row=3, col=3, tickmode="linear", dtick=0.5
        )  # Only middle bottom
        fig.update_yaxes(title_text="Channel ID", row=1, col=1)  # Only first dorsal
        fig.update_yaxes(title_text="Channel ID", row=2, col=1)  # Only first ventral
        fig.update_yaxes(title_text="Amplitude", row=3, col=1)  # Only first analog

        # Update layout
        fig.update_layout(
            title={
                "text": f"ECoG Syllable Repetition Analysis ({scale_label} Scale) | {self.session_date} | {stimulus_name}",
                "x": 0.5,
                "font": {"size": 16, "color": "#2C3E50"},
            },
            height=800,
            width=1600,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(t=120, b=60, l=80, r=120),
            font={"color": "#2C3E50"},
            showlegend=False,
        )

        return fig

    def _create_spatial_time_series_plot(
        self, stimulus_name: str, repetition_idx: int = 0, scaling_type: str = "raw"
    ):
        """Create a spatial time series plot for a single trial.

        Args:
            stimulus_name: Name of stimulus (e.g., 'BAH')
            repetition_idx: Which repetition to plot (0-based)
            scaling_type: 'raw' or 'percentile' for y-axis scaling

        Returns:
            Plotly figure object
        """
        # Get the specific trial
        stimulus_trials = self.trials[self.trials["stimulus_name"] == stimulus_name]
        if len(stimulus_trials) <= repetition_idx:
            raise ValueError(
                f"Only {len(stimulus_trials)} trials found for {stimulus_name}, requested repetition {repetition_idx}"
            )

        trial = stimulus_trials.iloc[repetition_idx]

        # Setup channel mappings
        (
            signal_columns,
            dorsal_channel_map,
            dorsal_channel_ids,
            ventral_channel_map,
            ventral_channel_ids,
            bad_channel_ids,
            ainp1_channel,
        ) = setup_channel_mappings(
            self.csv_file_path, self.channel_names, self.bad_channels
        )

        # Extract time window for this trial
        stimulus_onset_sample = int(trial["stimulus_onset_sample"])
        stimulus_offset_sample = int(trial["stimulus_offset_sample"])
        start_sample = max(0, stimulus_onset_sample - 100)  # 100ms before onset
        end_sample = min(
            self.signal.shape[0], stimulus_offset_sample + 1500
        )  # 1.5s after offset

        signal_window = self.signal[start_sample:end_sample, :]
        time_axis = (
            np.arange(start_sample - stimulus_onset_sample, end_sample - stimulus_onset_sample)
            / self.sampling_rate
        )

        # Create channel matrices
        def create_channel_matrix(channel_map, channel_ids):
            """Create matrix of channel data, handling bad channels."""
            matrix = []
            for ch_id in channel_ids:
                if ch_id in bad_channel_ids:
                    matrix.append(np.full(signal_window.shape[0], np.nan))
                elif ch_id in channel_map:
                    col_idx = channel_map[ch_id]
                    matrix.append(signal_window[:, col_idx])
                else:
                    matrix.append(np.full(signal_window.shape[0], np.nan))
            return np.array(matrix)

        dorsal_matrix = create_channel_matrix(dorsal_channel_map, dorsal_channel_ids)
        ventral_matrix = create_channel_matrix(ventral_channel_map, ventral_channel_ids)

        # Get analog data
        analog_data = None
        if ainp1_channel is not None:
            channel_idx, _, _ = ainp1_channel
            analog_data = signal_window[:, channel_idx]

        # Calculate unified y-axis range for both grids
        def calculate_unified_y_range(dorsal_matrix, ventral_matrix):
            """Calculate unified y-axis range based on scaling type for both grids."""
            # Combine all valid data from both grids
            dorsal_valid = dorsal_matrix[~np.isnan(dorsal_matrix)]
            ventral_valid = ventral_matrix[~np.isnan(ventral_matrix)]
            all_valid_data = np.concatenate([dorsal_valid, ventral_valid])

            if len(all_valid_data) == 0:
                return [-400, 400]

            if scaling_type == "raw":
                return [float(np.min(all_valid_data)), float(np.max(all_valid_data))]
            elif scaling_type == "percentile":
                return [
                    float(np.percentile(all_valid_data, 1)),
                    float(np.percentile(all_valid_data, 99)),
                ]
            else:
                raise ValueError(f"Unknown scaling_type: {scaling_type}")

        # Single y-axis range for both dorsal and ventral grids
        unified_y_range = calculate_unified_y_range(dorsal_matrix, ventral_matrix)

        # Create complex subplot layout: 8x8 grids for ventral and dorsal + analog
        # We'll create a 17x16 grid: 8x8 for ventral (left), 8x8 for dorsal (right), 1x16 for analog (bottom)

        # Create specs for the subplot layout
        specs = []

        # Rows 1-8: Ventral (cols 1-8) and Dorsal (cols 9-16)
        for row in range(8):
            row_spec = []
            for col in range(16):
                row_spec.append({"secondary_y": False})
            specs.append(row_spec)

        # Row 9: Analog signal spanning all columns
        analog_row = [{"secondary_y": False, "colspan": 16}] + [None] * 15
        specs.append(analog_row)

        fig = make_subplots(
            rows=9,
            cols=16,
            specs=specs,
            vertical_spacing=0.02,
            horizontal_spacing=0.02,
            subplot_titles=None,  # We'll add titles manually
            row_heights=[
                0.12,
                0.12,
                0.12,
                0.12,
                0.12,
                0.12,
                0.12,
                0.12,
                0.08,
            ],  # Smaller analog row, optimized heights
        )

        # Add dorsal grid (rows 1-8, cols 1-8) - LEFT side
        for i in range(8):
            for j in range(8):
                # Spatial organization: channel 65 in lower left (row 7, col 0)
                # So channel_id = (7-i)*8 + j + 65
                spatial_channel_id = (7 - i) * 8 + j + 65

                # Find this channel in our dorsal_channel_ids list
                if spatial_channel_id in dorsal_channel_ids:
                    ch_idx = dorsal_channel_ids.index(spatial_channel_id)
                    channel_data = dorsal_matrix[ch_idx]

                    # Skip if all NaN (bad channel)
                    if not np.all(np.isnan(channel_data)):
                        fig.add_trace(
                            go.Scatter(
                                x=time_axis,
                                y=channel_data,
                                mode="lines",
                                name=f"D{spatial_channel_id}",
                                line=dict(color="black", width=0.8),
                                showlegend=False,
                            ),
                            row=i + 1,
                            col=j + 1,
                        )

                        # Add channel ID text for confirmation
                        fig.add_annotation(
                            text=str(spatial_channel_id),
                            x=time_axis[
                                len(time_axis) // 4
                            ],  # 25% into the time series
                            y=unified_y_range[1] * 0.8,  # Near top of plot
                            showarrow=False,
                            font=dict(size=8, color="black"),
                            row=i + 1,
                            col=j + 1,
                        )

        # Add ventral grid (rows 1-8, cols 9-16) - RIGHT side
        for i in range(8):
            for j in range(8):
                # Spatial organization: channel 1 in lower left (row 7, col 0)
                # So channel_id = (7-i)*8 + j + 1
                spatial_channel_id = (7 - i) * 8 + j + 1

                # Find this channel in our ventral_channel_ids list
                if spatial_channel_id in ventral_channel_ids:
                    ch_idx = ventral_channel_ids.index(spatial_channel_id)
                    channel_data = ventral_matrix[ch_idx]

                    # Skip if all NaN (bad channel)
                    if not np.all(np.isnan(channel_data)):
                        fig.add_trace(
                            go.Scatter(
                                x=time_axis,
                                y=channel_data,
                                mode="lines",
                                name=f"V{spatial_channel_id}",
                                line=dict(color="blue", width=0.8),
                                showlegend=False,
                            ),
                            row=i + 1,
                            col=j + 9,
                        )

                        # Add channel ID text for confirmation
                        fig.add_annotation(
                            text=str(spatial_channel_id),
                            x=time_axis[
                                len(time_axis) // 4
                            ],  # 25% into the time series
                            y=unified_y_range[1] * 0.8,  # Near top of plot
                            showarrow=False,
                            font=dict(size=8, color="darkblue"),
                            row=i + 1,
                            col=j + 9,
                        )

        # Add analog trace (row 9, col 1 - spans all columns)
        if analog_data is not None:
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=analog_data,
                    mode="lines",
                    name="Analog Input",
                    line=dict(color="black", width=1),
                    showlegend=False,
                ),
                row=9,
                col=1,
            )

        # Update layout
        fig.update_layout(
            title=dict(
                text=f"ECoG Spatial Time Series Analysis ({scaling_type.title()} Scale) | {self.session_date} | {stimulus_name} Rep {repetition_idx + 1}",
                font=dict(size=18),  # Bigger main title font
            ),
            showlegend=False,
            height=1000,  # Slightly increased height
            width=1600,
            font=dict(size=8),
            margin=dict(t=100, b=60, l=50, r=50),  # Even more top margin for titles
        )

        # Update all ECoG subplot axes (minimize labels for clean look)
        stimulus_duration = (stimulus_offset_sample - stimulus_onset_sample) / self.sampling_rate

        for i in range(8):
            for j in range(16):
                row_idx = i + 1
                col_idx = j + 1

                # Set unified y-range for all ECoG plots
                fig.update_yaxes(range=unified_y_range, row=row_idx, col=col_idx)

                # Only show y-axis labels on leftmost columns
                if j == 0:
                    fig.update_yaxes(title_text="μV", row=row_idx, col=col_idx)
                else:
                    fig.update_yaxes(showticklabels=False, row=row_idx, col=col_idx)

                # Synchronize x-axes across all ECoG subplots for zooming
                if i == 0 and j == 0:
                    # First subplot - reference for matching
                    fig.update_xaxes(showticklabels=False, row=row_idx, col=col_idx)
                else:
                    # All other ECoG subplots match the first one
                    fig.update_xaxes(
                        matches="x", showticklabels=False, row=row_idx, col=col_idx
                    )

                # Add stimulus onset/offset markers to all ECoG plots (lighter weight)
                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="red",
                    opacity=0.3,
                    row=row_idx,
                    col=col_idx,
                )
                fig.add_vline(
                    x=stimulus_duration,
                    line_dash="dash",
                    line_color="red",
                    opacity=0.3,
                    row=row_idx,
                    col=col_idx,
                )

        # Update analog subplot (row 9, col 1) - synchronize with ECoG subplots for analysis
        fig.update_xaxes(title_text="Time (s)", matches="x", row=9, col=1)
        fig.update_yaxes(title_text="Microphone", row=9, col=1)

        # Add stimulus markers to analog plot (lighter weight)
        fig.add_vline(
            x=0, line_dash="dash", line_color="red", opacity=0.4, row=9, col=1
        )
        fig.add_vline(
            x=stimulus_duration,
            line_dash="dash",
            line_color="red",
            opacity=0.4,
            row=9,
            col=1,
        )

        # Add grid labels (switched positions, raised higher)
        fig.add_annotation(
            text="Dorsal Grid (65-128)",
            xref="paper",
            yref="paper",
            x=0.25,
            y=1.05,  # Raised higher above the plot area
            showarrow=False,
            font=dict(size=14, color="black"),
        )
        fig.add_annotation(
            text="Ventral Grid (1-64)",
            xref="paper",
            yref="paper",
            x=0.75,
            y=1.05,  # Raised higher above the plot area
            showarrow=False,
            font=dict(size=14, color="blue"),
        )

        return fig

    def generate_spatial_time_series_plots(
        self,
        output_dir: Optional[str] = None,
        scaling_types: List[str] = None,
        repetition_idx: int = 0,
        stimuli_subset: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """Generate spatial time series plots for stimulus types.

        Creates 8x8 grid visualizations showing individual electrode time series:
        - Left grid: Dorsal ECoG channels (65-128) in spatial layout
        - Right grid: Ventral ECoG channels (1-64) in spatial layout
        - Bottom: Analog input (microphone) with synchronized x-axis

        Args:
            output_dir: Directory to save plots. If None, uses default location.
            scaling_types: List of scaling types. Options: ['raw', 'percentile']
            repetition_idx: Which repetition to plot (0-based, default: first repetition)
            stimuli_subset: List of stimuli to process. If None, processes all available.

        Returns:
            Dictionary mapping scaling_type to list of generated file paths
        """
        if scaling_types is None:
            scaling_types = ["raw", "percentile"]

        # Ensure signal is loaded
        if self.signal is None:
            self.get_signal_efficiently()

        # Parse trials if not already done
        if self.trials is None:
            self.parse_trials()

        # Set up output directory (same as full repetitions)
        if output_dir is None:
            output_dir = Path("data/interim/angrick/syllable_repetition_visualizations")
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get stimulus types to process
        all_stimulus_types = self.trials["stimulus_name"].unique()
        stimulus_counts = self.trials["stimulus_name"].value_counts()

        if stimuli_subset is not None:
            stimulus_types = [s for s in stimuli_subset if s in all_stimulus_types]
            if len(stimulus_types) != len(stimuli_subset):
                missing = set(stimuli_subset) - set(stimulus_types)
                print(f"Warning: Stimuli not found: {missing}")
        else:
            stimulus_types = all_stimulus_types

        print(f"Generating spatial time series plots for {self.session_date}")
        print(
            f"Processing {len(stimulus_types)} stimulus types (repetition {repetition_idx + 1})"
        )
        for stim in sorted(stimulus_types):
            available_reps = stimulus_counts[stim]
            if repetition_idx >= available_reps:
                print(
                    f"  {stim}: ⚠️  Only {available_reps} repetitions available, skipping"
                )
            else:
                print(f"  {stim}: {available_reps} repetitions available")

        # Generate plots for each combination
        generated_files = {scaling_type: [] for scaling_type in scaling_types}
        total_plots = 0

        for stimulus_name in sorted(stimulus_types):
            # Check if requested repetition exists
            available_reps = stimulus_counts[stimulus_name]
            if repetition_idx >= available_reps:
                print(
                    f"Skipping {stimulus_name}: repetition {repetition_idx + 1} not available"
                )
                continue

            print(
                f"\n--- Processing stimulus: {stimulus_name} (Rep {repetition_idx + 1}) ---"
            )

            for scaling_type in scaling_types:
                print(
                    f"Creating {scaling_type} scale spatial plot for {stimulus_name}..."
                )

                try:
                    # Generate plot
                    fig = self._create_spatial_time_series_plot(
                        stimulus_name, repetition_idx, scaling_type
                    )

                    # Save HTML file
                    html_file = (
                        output_dir
                        / f"{self.session_date}_{stimulus_name}_rep{repetition_idx + 1}_spatial_{scaling_type}.html"
                    )
                    fig.write_html(str(html_file))
                    generated_files[scaling_type].append(str(html_file))

                    print(f"✅ {scaling_type.capitalize()} scale: {html_file.name}")
                    total_plots += 1

                except Exception as e:
                    print(
                        f"  ERROR creating {scaling_type} plot for {stimulus_name}: {str(e)}"
                    )
                    continue

        print("\n🎉 Spatial time series plots generated successfully!")
        print(f"📁 Output directory: {output_dir}")
        print(
            f"📊 Generated {total_plots} plots total ({len([s for s in stimulus_types if stimulus_counts[s] > repetition_idx])} stimuli × {len(scaling_types)} scales)"
        )

        return generated_files

    def _create_spatial_psd_plot(
        self, stimulus_name: str, repetition_idx: int = 0, scaling_type: str = "raw"
    ):
        """Create a spatial windowed spectra plot for a single trial (individual window overlays).

        Args:
            stimulus_name: Name of stimulus (e.g., 'BAH')
            repetition_idx: Which repetition to plot (0-based)
            scaling_type: 'raw' or 'percentile' for power scaling

        Returns:
            Plotly figure object with overlaid individual window spectra for each electrode
        """
        # Get the specific trial
        stimulus_trials = self.trials[self.trials["stimulus_name"] == stimulus_name]
        if len(stimulus_trials) <= repetition_idx:
            raise ValueError(
                f"Only {len(stimulus_trials)} trials found for {stimulus_name}, requested repetition {repetition_idx}"
            )

        trial = stimulus_trials.iloc[repetition_idx]

        # Setup channel mappings
        (
            signal_columns,
            dorsal_channel_map,
            dorsal_channel_ids,
            ventral_channel_map,
            ventral_channel_ids,
            bad_channel_ids,
            ainp1_channel,
        ) = setup_channel_mappings(
            self.csv_file_path, self.channel_names, self.bad_channels
        )

        # Track which legend entries we've added to avoid duplicates
        legend_added = {"grey": False, "blue": False, "red": False}

        # Extract time window for this trial
        stimulus_onset_sample = int(trial["stimulus_onset_sample"])
        stimulus_offset_sample = int(trial["stimulus_offset_sample"])
        start_sample = max(0, stimulus_onset_sample - 100)  # 100ms before onset
        end_sample = min(
            self.signal.shape[0], stimulus_offset_sample + 1500
        )  # 1.5s after offset

        # Calculate stimulus duration for color coding
        stimulus_duration = (stimulus_offset_sample - stimulus_onset_sample) / self.sampling_rate

        signal_window = self.signal[start_sample:end_sample, :]

        # Compute individual window spectra for all channels (debugging approach)
        def create_windowed_spectra_matrix(channel_map, channel_ids):
            """Create matrix of individual window spectra, handling bad channels."""
            all_channel_spectra = []
            freq_axis = None

            for ch_id in channel_ids:
                if ch_id in bad_channel_ids:
                    # Bad channel - store None
                    all_channel_spectra.append(None)
                elif ch_id in channel_map:
                    col_idx = channel_map[ch_id]
                    channel_signal = signal_window[:, col_idx]

                    # Compute individual window spectra with timing
                    (
                        f_axis,
                        window_spectra,
                        window_times,
                    ) = self.compute_windowed_spectra(channel_signal)
                    all_channel_spectra.append((window_spectra, window_times))

                    # Store frequency axis from first valid channel
                    if freq_axis is None:
                        freq_axis = f_axis
                else:
                    # Missing channel - store None
                    all_channel_spectra.append(None)

            return all_channel_spectra, freq_axis

        # Create windowed spectra matrices
        dorsal_spectra, freq_axis = create_windowed_spectra_matrix(
            dorsal_channel_map, dorsal_channel_ids
        )
        ventral_spectra, _ = create_windowed_spectra_matrix(
            ventral_channel_map, ventral_channel_ids
        )

        # Get analog data (same as spatial time series plot)
        analog_data = None
        if ainp1_channel is not None:
            channel_idx, _, _ = ainp1_channel
            analog_data = signal_window[:, channel_idx]

        # Calculate unified power range for global scaling
        def calculate_unified_power_range(dorsal_spectra, ventral_spectra):
            """Calculate unified power range based on scaling type for both grids."""
            all_valid_powers = []

            # Collect all valid power values from both grids
            for channel_data in dorsal_spectra + ventral_spectra:
                if channel_data is not None:
                    window_spectra, window_times = channel_data
                    for spectrum in window_spectra:
                        valid_powers = spectrum[~np.isnan(spectrum)]
                        if len(valid_powers) > 0:
                            all_valid_powers.extend(valid_powers)

            if len(all_valid_powers) == 0:
                return [-60, 0]  # Default dB range

            if scaling_type == "raw":
                return [
                    float(np.min(all_valid_powers)),
                    float(np.max(all_valid_powers)),
                ]
            elif scaling_type == "percentile":
                return [
                    float(np.percentile(all_valid_powers, 1)),
                    float(np.percentile(all_valid_powers, 99)),
                ]
            else:
                raise ValueError(f"Unknown scaling_type: {scaling_type}")

        # Single power range for both dorsal and ventral grids
        unified_power_range = calculate_unified_power_range(
            dorsal_spectra, ventral_spectra
        )

        # Create complex subplot layout: 8x8 grids for dorsal and ventral + analog
        specs = []

        # Rows 1-8: Dorsal (cols 1-8) and Ventral (cols 9-16)
        for row in range(8):
            row_spec = []
            for col in range(16):
                row_spec.append({"secondary_y": False})
            specs.append(row_spec)

        # Row 9: Analog signal spanning all columns
        analog_row = [{"secondary_y": False, "colspan": 16}] + [None] * 15
        specs.append(analog_row)

        fig = make_subplots(
            rows=9,
            cols=16,
            specs=specs,
            vertical_spacing=0.02,
            horizontal_spacing=0.02,
            subplot_titles=None,
            row_heights=[0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.08],
        )

        # Create original time axis for analog data (same as spatial time series plot)
        time_axis_original = (
            np.arange(start_sample - stimulus_onset_sample, end_sample - stimulus_onset_sample)
            / self.sampling_rate
        )

        # Add dorsal windowed spectra (rows 1-8, cols 1-8) - LEFT side
        for i in range(8):
            for j in range(8):
                # Spatial organization: channel 65 in lower left (row 7, col 0)
                spatial_channel_id = (7 - i) * 8 + j + 65

                if spatial_channel_id in dorsal_channel_ids:
                    ch_idx = dorsal_channel_ids.index(spatial_channel_id)
                    channel_data = dorsal_spectra[ch_idx]

                    if channel_data is not None:
                        window_spectra, window_times = channel_data

                        # Plot each window spectrum with color coding based on timing
                        for window_idx, (spectrum, win_start_sample) in enumerate(
                            zip(window_spectra, window_times)
                        ):
                            if not np.all(np.isnan(spectrum)):
                                # Calculate window start time relative to stimulus onset
                                # win_start_sample is relative to trial start, need to adjust for onset
                                relative_start_sample = (
                                    start_sample + win_start_sample - stimulus_onset_sample
                                )
                                relative_start_time = (
                                    relative_start_sample / self.sampling_rate
                                )

                                # Determine color based on timing
                                if relative_start_time < 0:
                                    # Pre-stimulus
                                    color = "grey"
                                    legend_name = "Pre-stimulus"
                                elif relative_start_time <= stimulus_duration:
                                    # Stimulus period
                                    color = "blue"
                                    legend_name = "Stimulus"
                                else:
                                    # Post-stimulus
                                    color = "red"
                                    legend_name = "Post-stimulus"

                                # Check if we should show this color in the legend
                                show_legend = not legend_added[color]
                                if show_legend:
                                    legend_added[color] = True

                                # Calculate window start time relative to stimulus onset
                                window_start_time = (
                                    start_sample + win_start_sample - stimulus_onset_sample
                                ) / self.sampling_rate

                                fig.add_trace(
                                    go.Scatter(
                                        x=freq_axis,
                                        y=spectrum,
                                        mode="lines",
                                        name=legend_name,
                                        legendgroup=legend_name,
                                        line=dict(color=color, width=0.8),
                                        opacity=0.7,
                                        showlegend=show_legend,
                                        hovertemplate=f"<b>Ch {spatial_channel_id}</b><br>"
                                        + f"Window start: {window_start_time:.3f}s<br>"
                                        + f"Window #{window_idx + 1}<br>"
                                        + "Frequency: %{x:.1f} Hz<br>"
                                        + "Power: %{y:.1f} dB<br>"
                                        + "<extra></extra>",
                                    ),
                                    row=i + 1,
                                    col=j + 1,
                                )

                        # Add channel ID text
                        fig.add_annotation(
                            text=str(spatial_channel_id),
                            x=freq_axis[
                                len(freq_axis) // 4
                            ],  # 25% into frequency range
                            y=unified_power_range[1] * 0.9,  # Near top of power range
                            showarrow=False,
                            font=dict(size=8, color="red"),
                            row=i + 1,
                            col=j + 1,
                        )

        # Add ventral windowed spectra (rows 1-8, cols 9-16) - RIGHT side
        for i in range(8):
            for j in range(8):
                # Spatial organization: channel 1 in lower left (row 7, col 0)
                spatial_channel_id = (7 - i) * 8 + j + 1

                if spatial_channel_id in ventral_channel_ids:
                    ch_idx = ventral_channel_ids.index(spatial_channel_id)
                    channel_data = ventral_spectra[ch_idx]

                    if channel_data is not None:
                        window_spectra, window_times = channel_data

                        # Plot each window spectrum with color coding based on timing
                        for window_idx, (spectrum, win_start_sample) in enumerate(
                            zip(window_spectra, window_times)
                        ):
                            if not np.all(np.isnan(spectrum)):
                                # Calculate window start time relative to stimulus onset
                                relative_start_sample = (
                                    start_sample + win_start_sample - stimulus_onset_sample
                                )
                                relative_start_time = (
                                    relative_start_sample / self.sampling_rate
                                )

                                # Determine color based on timing
                                if relative_start_time < 0:
                                    # Pre-stimulus
                                    color = "grey"
                                    legend_name = "Pre-stimulus"
                                elif relative_start_time <= stimulus_duration:
                                    # Stimulus period
                                    color = "blue"
                                    legend_name = "Stimulus"
                                else:
                                    # Post-stimulus
                                    color = "red"
                                    legend_name = "Post-stimulus"

                                # Check if we should show this color in the legend
                                show_legend = not legend_added[color]
                                if show_legend:
                                    legend_added[color] = True

                                # Calculate window start time relative to stimulus onset
                                window_start_time = (
                                    start_sample + win_start_sample - stimulus_onset_sample
                                ) / self.sampling_rate

                                fig.add_trace(
                                    go.Scatter(
                                        x=freq_axis,
                                        y=spectrum,
                                        mode="lines",
                                        name=legend_name,
                                        legendgroup=legend_name,
                                        line=dict(color=color, width=0.8),
                                        opacity=0.7,
                                        showlegend=show_legend,
                                        hovertemplate=f"<b>Ch {spatial_channel_id}</b><br>"
                                        + f"Window start: {window_start_time:.3f}s<br>"
                                        + f"Window #{window_idx + 1}<br>"
                                        + "Frequency: %{x:.1f} Hz<br>"
                                        + "Power: %{y:.1f} dB<br>"
                                        + "<extra></extra>",
                                    ),
                                    row=i + 1,
                                    col=j + 9,
                                )

                        # Add channel ID text
                        fig.add_annotation(
                            text=str(spatial_channel_id),
                            x=freq_axis[
                                len(freq_axis) // 4
                            ],  # 25% into frequency range
                            y=unified_power_range[1] * 0.9,  # Near top of power range
                            showarrow=False,
                            font=dict(size=8, color="blue"),
                            row=i + 1,
                            col=j + 9,
                        )

        # Add analog trace (row 9, col 1 - spans all columns) - same as spatial time series plot
        if analog_data is not None:
            fig.add_trace(
                go.Scatter(
                    x=time_axis_original,
                    y=analog_data,
                    mode="lines",
                    name="Analog Input",
                    line=dict(color="black", width=1),
                    showlegend=False,
                ),
                row=9,
                col=1,
            )

        # Update layout
        fig.update_layout(
            title=dict(
                text=f"ECoG Spatial Windowed Spectra Analysis ({scaling_type.title()} Scale) | {self.session_date} | {stimulus_name} Rep {repetition_idx + 1}",
                font=dict(size=18),
            ),
            showlegend=True,
            legend=dict(
                x=1.02, y=0.5, xanchor="left", yanchor="middle", font=dict(size=12)
            ),
            height=1000,
            width=1600,
            font=dict(size=8),
            margin=dict(t=100, b=60, l=50, r=50),
        )

        # Update all ECoG subplot axes
        for i in range(8):
            for j in range(16):
                row_idx = i + 1
                col_idx = j + 1

                # Set unified power range for all ECoG plots
                fig.update_yaxes(range=unified_power_range, row=row_idx, col=col_idx)

                # Set frequency range for all ECoG plots
                fig.update_xaxes(range=[0, freq_axis[-1]], row=row_idx, col=col_idx)

                # Only show y-axis labels on leftmost bottom subplot (row 8, col 1)
                if i == 7 and j == 0:  # Bottom left subplot only
                    fig.update_yaxes(title_text="Power (dB)", row=row_idx, col=col_idx)
                else:
                    fig.update_yaxes(showticklabels=False, row=row_idx, col=col_idx)

                # Only show x-axis labels on leftmost bottom subplot (row 8, col 1)
                if i == 7 and j == 0:  # Bottom left subplot only
                    fig.update_xaxes(
                        title_text="Frequency (Hz)", row=row_idx, col=col_idx
                    )
                    fig.update_xaxes(showticklabels=True, row=row_idx, col=col_idx)
                    # Show fewer tick marks for cleaner look
                    fig.update_xaxes(
                        dtick=25, row=row_idx, col=col_idx
                    )  # Show ticks every 25 Hz
                else:
                    fig.update_xaxes(showticklabels=False, row=row_idx, col=col_idx)

                # Synchronize axes across all ECoG subplots for zooming
                if i == 0 and j == 0:
                    # First subplot - reference for matching
                    pass
                else:
                    # All other ECoG subplots match the first one
                    fig.update_xaxes(matches="x", row=row_idx, col=col_idx)
                    fig.update_yaxes(matches="y", row=row_idx, col=col_idx)

        # Update analog subplot (row 9, col 1) - independent from ECoG subplots (different x-axis)
        fig.update_xaxes(title_text="Time (s)", row=9, col=1)
        fig.update_yaxes(title_text="Microphone", row=9, col=1)

        # Add stimulus markers to analog plot (lighter weight)
        fig.add_vline(
            x=0, line_dash="dash", line_color="red", opacity=0.4, row=9, col=1
        )
        fig.add_vline(
            x=stimulus_duration,
            line_dash="dash",
            line_color="red",
            opacity=0.4,
            row=9,
            col=1,
        )

        # Add grid labels
        fig.add_annotation(
            text="Dorsal Grid (65-128)",
            xref="paper",
            yref="paper",
            x=0.25,
            y=1.05,
            showarrow=False,
            font=dict(size=14, color="black"),
        )
        fig.add_annotation(
            text="Ventral Grid (1-64)",
            xref="paper",
            yref="paper",
            x=0.75,
            y=1.05,
            showarrow=False,
            font=dict(size=14, color="blue"),
        )

        return fig

    def generate_spatial_spectrogram_plots(
        self,
        output_dir: Optional[str] = None,
        scaling_types: List[str] = None,
        repetition_idx: int = 0,
        stimuli_subset: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """Generate spatial power spectral density plots for stimulus types using Welch's method.

        Creates 8x8 grid visualizations showing individual electrode power spectra:
        - Left grid: Dorsal ECoG channels (65-128) in spatial layout
        - Right grid: Ventral ECoG channels (1-64) in spatial layout
        - Bottom: Analog input (microphone) time series

        Args:
            output_dir: Directory to save plots. If None, uses default location.
            scaling_types: List of scaling types. Options: ['raw', 'percentile']. Default: ['raw']
            repetition_idx: Which repetition to plot (0-based, default: first repetition)
            stimuli_subset: List of stimuli to process. If None, processes all available.

        Returns:
            Dictionary mapping scaling_type to list of generated file paths
        """
        if scaling_types is None:
            scaling_types = ["raw"]

        # Ensure signal is loaded
        if self.signal is None:
            self.get_signal_efficiently()

        # Parse trials if not already done
        if self.trials is None:
            self.parse_trials()

        # Set up output directory (same as full repetitions)
        if output_dir is None:
            output_dir = Path("data/interim/angrick/syllable_repetition_visualizations")
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get stimulus types to process
        all_stimulus_types = self.trials["stimulus_name"].unique()
        stimulus_counts = self.trials["stimulus_name"].value_counts()

        if stimuli_subset is not None:
            stimulus_types = [s for s in stimuli_subset if s in all_stimulus_types]
            if len(stimulus_types) != len(stimuli_subset):
                missing = set(stimuli_subset) - set(stimulus_types)
                print(f"Warning: Stimuli not found: {missing}")
        else:
            stimulus_types = all_stimulus_types

        print(
            f"Generating spatial power spectral density plots for {self.session_date}"
        )
        print(
            f"Processing {len(stimulus_types)} stimulus types (repetition {repetition_idx + 1})"
        )
        for stim in sorted(stimulus_types):
            available_reps = stimulus_counts[stim]
            if repetition_idx >= available_reps:
                print(
                    f"  {stim}: ⚠️  Only {available_reps} repetitions available, skipping"
                )
            else:
                print(f"  {stim}: {available_reps} repetitions available")

        # Generate plots for each combination
        generated_files = {scaling_type: [] for scaling_type in scaling_types}
        total_plots = 0

        for stimulus_name in sorted(stimulus_types):
            # Check if requested repetition exists
            available_reps = stimulus_counts[stimulus_name]
            if repetition_idx >= available_reps:
                print(
                    f"Skipping {stimulus_name}: repetition {repetition_idx + 1} not available"
                )
                continue

            print(
                f"\n--- Processing stimulus: {stimulus_name} (Rep {repetition_idx + 1}) ---"
            )

            for scaling_type in scaling_types:
                print(
                    f"Creating {scaling_type} scale spatial power spectrum plot for {stimulus_name}..."
                )

                try:
                    # Generate plot
                    fig = self._create_spatial_psd_plot(
                        stimulus_name, repetition_idx, scaling_type
                    )

                    # Save HTML file
                    html_file = (
                        output_dir
                        / f"{self.session_date}_{stimulus_name}_rep{repetition_idx + 1}_spatial_spectrogram_{scaling_type}.html"
                    )
                    fig.write_html(str(html_file))
                    generated_files[scaling_type].append(str(html_file))

                    print(f"✅ {scaling_type.capitalize()} scale: {html_file.name}")
                    total_plots += 1

                except Exception as e:
                    print(
                        f"  ERROR creating {scaling_type} plot for {stimulus_name}: {str(e)}"
                    )
                    continue

        print("\n🎉 Spatial power spectrum plots generated successfully!")
        print(f"📁 Output directory: {output_dir}")
        print(
            f"📊 Generated {total_plots} plots total ({len([s for s in stimulus_types if stimulus_counts[s] > repetition_idx])} stimuli × {len(scaling_types)} scales)"
        )

        return generated_files

    def compute_welch_psd(
        self,
        signal: np.ndarray,
        sampling_rate: int = 1000,
        window_length: int = 48,
        overlap_ratio: float = 0.5,
        max_freq: int = 125,
    ) -> tuple:
        """Compute power spectral density using Welch's method.

        Args:
            signal: 1D numpy array of time series values
            sampling_rate: Sampling frequency in Hz (default: 1000)
            window_length: Window length in samples (default: 48, zero-padded to 64)
            overlap_ratio: Overlap ratio between windows (default: 0.5, gives 24ms steps)
            max_freq: Maximum frequency to include in Hz (default: 125)

        Returns:
            tuple: (freq_axis, psd_db)
                - freq_axis: Frequency bins up to max_freq
                - psd_db: Power spectral density in dB
        """
        # Use 50% overlap: 24 samples step size (24 samples at 1000 Hz = 24ms)
        hop_length = int(window_length * (1 - overlap_ratio))

        # Zero-pad window length for better frequency resolution
        fft_length = 64  # Zero-pad 48-sample window to 64 samples

        # Create Hann window for the FFT length (will be applied to zero-padded signal)
        hann_window = np.hanning(fft_length)

        # Calculate normalization factor for window
        window_norm = np.sum(hann_window**2)

        # Calculate number of windows
        n_windows = (len(signal) - window_length) // hop_length + 1

        if n_windows < 1:
            # Signal too short, use entire signal
            n_windows = 1
            hop_length = 0

        # Calculate frequency axis (positive frequencies only) using FFT length
        # Use rfftfreq for real signals - gives only positive frequencies
        freq_axis = np.fft.rfftfreq(fft_length, d=1 / sampling_rate)

        # Find frequency indices up to max_freq
        freq_mask = freq_axis <= max_freq
        freq_axis = freq_axis[freq_mask]

        # Initialize power accumulator
        power_sum = np.zeros(len(freq_axis))

        # Compute windowed periodograms and accumulate
        for i in range(n_windows):
            start_idx = i * hop_length
            end_idx = start_idx + window_length

            # Handle edge case for last window
            if end_idx > len(signal):
                end_idx = len(signal)
                start_idx = end_idx - window_length

            # Extract 48-sample window from signal
            signal_window = signal[start_idx:end_idx]

            # Zero-pad to 64 samples (8 zeros on each side)
            pad_left = (fft_length - window_length) // 2
            pad_right = fft_length - window_length - pad_left
            zero_padded_signal = np.pad(
                signal_window, (pad_left, pad_right), mode="constant"
            )

            # Apply Hann window to zero-padded signal
            windowed_signal = zero_padded_signal * hann_window

            # Compute real FFT (for real signals)
            fft_values = np.fft.rfft(windowed_signal)

            # Compute power spectral density
            fft_magnitude = np.abs(fft_values)
            periodogram = (fft_magnitude**2) / (sampling_rate * window_norm)

            # Double power for positive frequencies (except DC and Nyquist)
            if len(periodogram) > 1:
                periodogram[1:-1] *= 2

            # Extract frequencies up to max_freq and accumulate
            power_sum += periodogram[freq_mask]

        # Average across windows
        psd_linear = power_sum / n_windows

        # Convert to dB scale
        psd_db = 10 * np.log10(psd_linear + 1e-12)

        return freq_axis, psd_db

    def compute_windowed_spectra(
        self,
        signal: np.ndarray,
        sampling_rate: int = 1000,
        window_length: int = 48,
        overlap_ratio: float = 0.5,
        max_freq: int = 125,
    ) -> tuple:
        """Compute individual window spectra (periodograms) without averaging.

        Args:
            signal: 1D numpy array of time series values
            sampling_rate: Sampling frequency in Hz (default: 1000)
            window_length: Window length in samples (default: 48, zero-padded to 64)
            overlap_ratio: Overlap ratio between windows (default: 0.5, gives 24ms steps)
            max_freq: Maximum frequency to include in Hz (default: 125)

        Returns:
            tuple: (freq_axis, window_spectra, window_times)
                - freq_axis: Frequency bins up to max_freq (positive frequencies only)
                - window_spectra: List of power spectra in dB for each window
                - window_times: List of start times (in samples) for each window
        """
        # Use 50% overlap: 24 samples step size (24 samples at 1000 Hz = 24ms)
        hop_length = int(window_length * (1 - overlap_ratio))

        # Zero-pad window length for better frequency resolution
        fft_length = 64  # Zero-pad 48-sample window to 64 samples

        # Create Hann window for the FFT length (will be applied to zero-padded signal)
        hann_window = np.hanning(fft_length)

        # Calculate normalization factor for window
        window_norm = np.sum(hann_window**2)

        # Calculate number of windows
        n_windows = (len(signal) - window_length) // hop_length + 1

        if n_windows < 1:
            # Signal too short, use entire signal as single window
            n_windows = 1
            hop_length = 0

        # Calculate frequency axis (positive frequencies only) using FFT length
        # Use rfftfreq for real signals - gives only positive frequencies
        freq_axis = np.fft.rfftfreq(fft_length, d=1 / sampling_rate)

        # Find frequency indices up to max_freq
        freq_mask = freq_axis <= max_freq
        freq_axis = freq_axis[freq_mask]

        # Initialize lists to store individual window spectra and times
        window_spectra = []
        window_times = []

        # Compute windowed periodograms (no averaging)
        for i in range(n_windows):
            start_idx = i * hop_length
            end_idx = start_idx + window_length

            # Handle edge case for last window
            if end_idx > len(signal):
                end_idx = len(signal)
                start_idx = end_idx - window_length
                if start_idx < 0:
                    start_idx = 0
                    end_idx = window_length

            # Store window start time
            window_times.append(start_idx)

            # Extract 48-sample window from signal
            signal_window = signal[start_idx:end_idx]

            # Zero-pad to 64 samples (8 zeros on each side)
            pad_left = (fft_length - window_length) // 2
            pad_right = fft_length - window_length - pad_left
            zero_padded_signal = np.pad(
                signal_window, (pad_left, pad_right), mode="constant"
            )

            # Apply Hann window to zero-padded signal
            windowed_signal = zero_padded_signal * hann_window

            # Compute real FFT (for real signals)
            fft_values = np.fft.rfft(windowed_signal)

            # Compute power spectral density
            fft_magnitude = np.abs(fft_values)
            periodogram = (fft_magnitude**2) / (sampling_rate * window_norm)

            # Double power for positive frequencies (except DC and Nyquist)
            if len(periodogram) > 1:
                periodogram[1:-1] *= 2

            # Extract frequencies up to max_freq
            periodogram_subset = periodogram[freq_mask]

            # Convert to dB scale
            periodogram_db = 10 * np.log10(periodogram_subset + 1e-12)

            window_spectra.append(periodogram_db)

        return freq_axis, window_spectra, window_times

    def __repr__(self) -> str:
        """String representation of the task."""
        return (
            f"SyllableRepetitionTask(session_date='{self.session_date}', "
            f"session_type='{self.session_type}', n_trials={self.n_trials}, "
            f"n_channels={self.n_channels})"
        )
