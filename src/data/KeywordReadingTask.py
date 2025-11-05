# -*- coding: utf-8 -*-
"""KeywordReadingTask data processing module.

This module contains the KeywordReadingTask class for processing
ECoG data from keyword reading experiments.

Author: kag
Created: 2025-01-13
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


class KeywordReadingTask:
    """Class to represent and process keyword reading task data.

    This class encapsulates all data from a single .mat file including:
    - Raw ECoG signal data
    - Channel metadata and electrode properties
    - Stimulus timing and trial segmentation
    - Session metadata and experimental parameters
    """

    def __init__(
        self, mat_file_path: Optional[str] = None, session_id: Optional[str] = None
    ):
        """Initialize KeywordReadingTask from .mat file.

        Args:
            mat_file_path: Path to KeywordReading_Overt_*.mat file
            session_id: Session identifier in format YYYY_MM_DD_RXX (e.g., 2022_09_22_R01)
        """
        # Core attributes
        self.mat_file_path = mat_file_path
        self.csv_file_path = None
        self.session_date = None  # Just the date part (YYYY_MM_DD)
        self.session_id = session_id  # Full ID including run (YYYY_MM_DD_RXX)
        self.session_type = None
        self.block_id = None  # Numeric part of R01, R02, etc.
        self.task = "KRT"  # Task identifier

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
        self.channel_names = [str(name[0]) for name in channel_names_data]

        # Extract channel gains and offsets - KRT uses different field names
        self.channel_gains = params["SourceChGain"][0, 0]["NumericValue"].flatten()
        self.channel_offsets = params["SourceChOffset"][0, 0]["NumericValue"].flatten()

        # Extract bad channels - check if field exists in KRT data (same as SRT)
        if "bad_channels" in mat_data:
            bad_ch_data = mat_data["bad_channels"]
            if bad_ch_data.size > 0:
                # Extract full channel names (not just first character)
                self.bad_channels = [str(ch) for ch in bad_ch_data.flat]
            else:
                self.bad_channels = []
        else:
            self.bad_channels = []

        # Extract stimulus information
        self._extract_stimulus_info(mat_data)

        print(f"  Loaded {self.n_time_samples} samples × {self.n_channels} channels")
        print(f"  Sampling rate: {self.sampling_rate} Hz")
        print(f"  Duration: {self.n_time_samples / self.sampling_rate:.1f} seconds")
        print(f"  Bad channels: {len(self.bad_channels)}")

    def _extract_stimulus_info(self, mat_data: dict) -> None:
        """Extract stimulus codes and names from .mat file."""
        # Extract stimulus codes from states field - KRT structure can vary
        if 'states' in mat_data:
            states_raw = mat_data['states']
            
            # Check if it's a structured array or a simple array
            if states_raw.dtype.names is not None:
                # Structured array case (like in online_sessions)
                states = states_raw[0, 0]
                if 'StimulusCode' in states.dtype.names:
                    # Get stimulus codes as flattened array
                    stimulus_codes_2d = states['StimulusCode']
                    self.stimulus_codes = stimulus_codes_2d.flatten()
                else:
                    raise ValueError("StimulusCode not found in structured states field")
            else:
                # Simple array case (like in train sessions)
                # The states array IS the stimulus codes
                if states_raw.shape[0] == 1:
                    # Shape like (1, N) - flatten to get stimulus codes
                    self.stimulus_codes = states_raw.flatten()
                else:
                    # Unexpected shape - try first row
                    self.stimulus_codes = states_raw[0, :].flatten()
                    print(f"  Warning: Unexpected states shape {states_raw.shape}, using first row")
        else:
            raise ValueError("states field not found in .mat file")

        # Extract stimulus names from parameters field
        params = mat_data["parameters"][0, 0]
        if 'Stimuli' in params.dtype.names:
            stimuli_data = params['Stimuli'][0, 0]
            if 'Value' in stimuli_data.dtype.names:
                value_data = stimuli_data['Value'][0]
                self.stimulus_names = []
                for stimulus in value_data:
                    if hasattr(stimulus, '__iter__') and len(stimulus) > 0:
                        self.stimulus_names.append(str(stimulus[0]))
                    else:
                        self.stimulus_names.append(str(stimulus))
            else:
                raise ValueError("Value not found in Stimuli field")
        else:
            raise ValueError("Stimuli field not found in parameters")

        # Set stimulus audio paths to None (not available in KRT)
        self.stimulus_audio_paths = None

        print(f"  Stimulus codes shape: {self.stimulus_codes.shape}")
        unique_codes = np.unique(self.stimulus_codes[self.stimulus_codes > 0])
        print(f"  Unique stimulus codes: {len(unique_codes)} active codes: {unique_codes}")
        print(f"  Stimulus names: {len(self.stimulus_names)} total: {self.stimulus_names}")

    def _extract_session_info(self) -> None:
        """Extract session date and block ID from session_id or file path if not provided."""
        if self.session_id is None and self.mat_file_path is not None:
            # Extract date from path structure - KeywordReading has nested structure
            path_parts = Path(self.mat_file_path).parts
            
            # Look for date pattern in path
            date_part = None
            for part in reversed(path_parts):
                if re.match(r"^20\d{2}_\d{2}_\d{2}$", part):
                    date_part = part
                    break
            
            # Extract block ID from filename
            filename = os.path.basename(self.mat_file_path)
            run_match = re.search(r'_R(\d+)\.mat$', filename)
            if run_match and date_part:
                block_id = run_match.group(1)
                self.session_id = f"{date_part}_R{block_id}"
                self.session_date = date_part  # Just the date part
                self.block_id = block_id  # Just the numeric part
            elif date_part:
                self.session_id = f"{date_part}_R01"  # Default fallback
                self.session_date = date_part
                self.block_id = "01"

        elif self.session_id is not None:
            # Extract session_date and block_id from provided session_id
            run_match = re.search(r'^(20\d{2}_\d{2}_\d{2})_R(\d+)$', self.session_id)
            if run_match:
                self.session_date = run_match.group(1)
                self.block_id = run_match.group(2)
            else:
                raise ValueError(f"Invalid session_id format: {self.session_id}")

        if self.session_date is None:
            raise ValueError("Could not extract session date from file path or session_id")

        # Validate the date format
        validate_session_date(self.session_date)

    def _set_session_type(self) -> None:
        """Determine session type from session date."""
        self.session_type = get_session_type(self.session_date)

    def parse_trials(self) -> None:
        """Parse stimulus codes to identify individual trials."""
        if self.stimulus_codes is None:
            raise ValueError("Stimulus codes not loaded. Call _load_mat_file() first.")

        print("Parsing trials from stimulus codes...")

        # Find stimulus onset/offset events
        # Stimulus code > 0 indicates stimulus presentation
        stimulus_active = self.stimulus_codes > 0
        stimulus_changes = np.diff(stimulus_active.astype(int))

        # Find trial starts (transitions from 0 to positive code)
        trial_starts = np.where(stimulus_changes == 1)[0] + 1  # +1 for diff offset
        trial_ends = np.where(stimulus_changes == -1)[0] + 1

        # Handle edge cases
        if len(trial_starts) == 0:
            print("  No trials found in stimulus codes")
            self.trials = pd.DataFrame()
            self.n_trials = 0
            return

        # If first stimulus is already active at start, add start at index 0
        if stimulus_active[0]:
            trial_starts = np.concatenate([[0], trial_starts])

        # If last stimulus is still active at end, add end at last index
        if stimulus_active[-1]:
            trial_ends = np.concatenate([trial_ends, [len(stimulus_active) - 1]])

        # Ensure we have matching starts and ends
        min_length = min(len(trial_starts), len(trial_ends))
        trial_starts = trial_starts[:min_length]
        trial_ends = trial_ends[:min_length]

        # Create trials DataFrame
        trials_data = []
        # Track repetition counts for each stimulus
        stimulus_repetition_counts = {}
        
        for i, (start_idx, end_idx) in enumerate(zip(trial_starts, trial_ends)):
            # Get the stimulus code for this trial
            trial_codes = self.stimulus_codes[start_idx:end_idx + 1]
            stimulus_code = int(np.median(trial_codes[trial_codes > 0]))

            # Map stimulus code to name using 1-based indexing
            if self.stimulus_names and 1 <= stimulus_code <= len(self.stimulus_names):
                stimulus_name = self.stimulus_names[stimulus_code - 1]  # Convert to 0-based
            else:
                stimulus_name = f"KRT_WORD_{stimulus_code}"

            # Calculate repetition index for this stimulus
            if stimulus_name not in stimulus_repetition_counts:
                stimulus_repetition_counts[stimulus_name] = 0
            else:
                stimulus_repetition_counts[stimulus_name] += 1
            
            repetition_index = stimulus_repetition_counts[stimulus_name]

            # Calculate timing
            start_time = start_idx / self.sampling_rate
            end_time = end_idx / self.sampling_rate
            duration = end_time - start_time

            trials_data.append({
                "trial_id": i + 1,
                "stimulus_code": stimulus_code,
                "stimulus_name": stimulus_name,
                "repetition_index": repetition_index,
                "stimulus_onset_sample": start_idx,
                "stimulus_offset_sample": end_idx,
                "stimulus_onset_time_seconds": start_time,
                "stimulus_offset_time_seconds": end_time,
                "stimulus_duration_seconds": duration,
                "session_date": self.session_date,  # Just the date part
                "session_type": self.session_type,
                "block_id": self.block_id,
                "task": self.task,
            })

        self.trials = pd.DataFrame(trials_data)
        self.n_trials = len(self.trials)

        print(f"  Found {self.n_trials} trials")
        print(f"  Trial duration range: {self.trials['stimulus_duration_seconds'].min():.2f} - {self.trials['stimulus_duration_seconds'].max():.2f} seconds")
        
        # Display stimulus distribution
        stimulus_counts = self.trials['stimulus_name'].value_counts()
        print(f"  Stimulus distribution:")
        for stimulus, count in stimulus_counts.head(10).items():
            print(f"    {stimulus}: {count} trials")

    def create_database_tables(self, db_path: str) -> None:
        """Create database tables using unified schema.

        Args:
            db_path: Path to SQLite database file
        """
        from src.data.database_schema import create_unified_database
        create_unified_database(db_path)

    def export_signal_to_csv(self, output_dir: str) -> str:
        """Export signal data to CSV file with sample index structure.

        Args:
            output_dir: Directory to save CSV files

        Returns:
            Path to the created CSV file

        Raises:
            ValueError: If signal data not available
        """
        if self.signal is None:
            raise ValueError("No signal data available for export")

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Create filename: {session_date}_{block_id}_{session_type}_signal.csv
        filename = f"{self.session_date}_{self.block_id}_{self.session_type}_signal.csv"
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

        print(f"Loaded signal from CSV: {self.signal.shape}")
        return self.signal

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

    def save_to_database(
        self,
        db_path: str,
        export_csv: bool = True,
        csv_output_dir: Optional[str] = None,
    ) -> None:
        """Save session and trial data to SQLite database using unified schema.
        
        Args:
            db_path: Path to SQLite database file
            export_csv: Whether to export signal data to CSV (default: True)
            csv_output_dir: Directory for CSV files (default: same directory as database with '_sample_data' suffix)
        """
        if self.trials is None:
            raise ValueError("No trials parsed. Call parse_trials() first.")

        print(f"Saving to database: {db_path}")

        # Export signal data to CSV if requested
        csv_file_path = None
        if export_csv:
            if csv_output_dir is None:
                # Default: create 'keyword_reading_sample_data' directory next to database
                db_dir = os.path.dirname(db_path)
                csv_output_dir = os.path.join(db_dir, "keyword_reading_sample_data")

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
            "bad_channels": ",".join(map(str, self.bad_channels)) if self.bad_channels else "",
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
        for i, name in enumerate(self.stimulus_names):
            stimuli_data.append({
                "stimulus_code": i + 1,
                "stimulus_name": name,
                "audio_path": None,  # KRT doesn't have audio paths
            })

        session_data["stimuli"] = stimuli_data

        # Save using unified schema
        save_session_data(session_data, db_path)
        print(f"Saved session {self.session_date} to database: {db_path}")

    @classmethod
    def load_from_database(cls, db_path: str, session_date: str, block_id: str = "01", task: str = "KRT") -> 'KeywordReadingTask':
        """Load a session from the database using unified schema."""
        # Load using unified schema
        session_data = load_session_data(session_date, block_id, task, db_path)
        
        # Create instance
        instance = cls()
        instance.session_date = session_date
        instance.session_id = f"{session_date}_R{block_id}"
        instance.session_type = session_data["session_type"]
        instance.block_id = block_id
        instance.task = task
        instance.mat_file_path = session_data["mat_file_path"]
        instance.csv_file_path = session_data.get("csv_file_path")
        instance.n_trials = session_data["n_trials"]
        instance.n_channels = session_data["n_channels"]
        instance.n_time_samples = session_data["n_time_samples"]
        instance.sampling_rate = session_data["sampling_rate"]
        
        # Load trials data
        if "trials" in session_data:
            instance.trials = pd.DataFrame(session_data["trials"])
        
        # Load channels data
        if "channels" in session_data:
            channels = session_data["channels"]
            instance.channel_names = [ch["channel_name"] for ch in channels]
            instance.channel_gains = [ch["channel_gain"] for ch in channels]
            instance.channel_offsets = [ch["channel_offset"] for ch in channels]
        
        # Parse bad channels
        bad_channels_str = session_data["bad_channels"]
        if bad_channels_str:
            instance.bad_channels = [int(ch) for ch in bad_channels_str.split(",")]
        else:
            instance.bad_channels = []
        
        return instance

    def generate_keyword_reading_plots(
        self,
        output_dir: Optional[str] = None,
        scaling_types: List[str] = None,
        export_png: bool = True,
    ) -> Dict[str, List[str]]:
        """Generate 2×(3x5) repetition plots for all stimulus types.

        Creates interactive heatmap visualizations showing:
        - Grid 1 (Reps 1-5): Row 1: Dorsal ECoG Grid (channels 65-128), Row 2: Ventral ECoG Grid (channels 1-64), Row 3: Analog input (microphone)
        - Grid 2 (Reps 6-10): Row 1: Dorsal ECoG Grid (channels 65-128), Row 2: Ventral ECoG Grid (channels 1-64), Row 3: Analog input (microphone)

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
            output_dir = Path("data/interim/angrick/keyword_reading_visualizations")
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
                print(f"Creating {scaling_type} scale plots for {stimulus_name}...")

                # Generate plots for both repetition ranges
                for rep_range in ["1-5", "6-10"]:
                    fig = self._create_krt_repetition_plot(stimulus_name, rep_range, scaling_type)

                    # Save files
                    html_file = (
                        output_dir
                        / f"{self.session_date}_{stimulus_name}_reps{rep_range}_{scaling_type}.html"
                    )
                    fig.write_html(str(html_file))
                    generated_files[scaling_type].append(str(html_file))

                    if export_png:
                        png_file = (
                            output_dir
                            / f"{self.session_date}_{stimulus_name}_reps{rep_range}_{scaling_type}.png"
                        )
                        fig.write_image(str(png_file))

                    print(f"✅ {scaling_type.capitalize()} scale (reps {rep_range}): {html_file}")
                    total_plots += 1

        print("\n🎉 All KRT plots generated successfully!")
        print(f"📁 Output directory: {output_dir}")
        print(
            f"📊 Generated {total_plots} plots total ({len(stimulus_types)} stimuli × {len(scaling_types)} scales × 2 rep ranges)"
        )

        return generated_files

    def _create_krt_repetition_plot(
        self, stimulus_name: str, rep_range: str = "1-5", scaling_type: str = "raw"
    ):
        """Create a 3x5 plot showing specified repetitions of a stimulus.

        Args:
            stimulus_name: Name of stimulus (e.g., 'BAD')
            rep_range: Repetition range ('1-5' or '6-10')
            scaling_type: 'raw' or 'percentile' for colorscale scaling

        Returns:
            Plotly figure object
        """
        # Get all trials for this stimulus
        stimulus_trials = self.trials[self.trials["stimulus_name"] == stimulus_name]
        if len(stimulus_trials) < 10:
            print(
                f"Warning: Only {len(stimulus_trials)} trials found for {stimulus_name}, expected 10"
            )

        # Select repetition range
        if rep_range == "1-5":
            trials_to_plot = stimulus_trials.iloc[0:5]
            rep_titles = [f"Rep {i+1}" for i in range(5)]
        elif rep_range == "6-10":
            trials_to_plot = stimulus_trials.iloc[5:10]
            rep_titles = [f"Rep {i+6}" for i in range(5)]
        else:
            raise ValueError(f"Invalid rep_range: {rep_range}. Must be '1-5' or '6-10'")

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
                global_min = float(np.percentile(all_values, 1))
                global_max = float(np.percentile(all_values, 99))
                scale_label = "Percentile (1st-99th)"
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
            subplot_titles=rep_titles + [""] * 10,  # Only title the top row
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
                        name=f"Rep {rep_idx+1 if rep_range == '1-5' else rep_idx+6}",
                        line=dict(color="black", width=1.5),
                        hovertemplate=f"Rep {rep_idx+1 if rep_range == '1-5' else rep_idx+6}<br>Time: %{{x:.3f}}s<br>Amplitude: %{{y:.1f}}<extra></extra>",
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
                "text": f"ECoG Keyword Reading Analysis ({scale_label} Scale) | {self.session_date} | {stimulus_name} | Reps {rep_range}",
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

    def generate_spatial_time_series_plots(self, output_dir: str, 
                                         stimuli_subset: Optional[List[str]] = None,
                                         repetition_idx: int = 0) -> Dict[str, List[str]]:
        """Generate spatial time series plots (placeholder method)."""
        print("  Spatial time series plot generation not yet implemented")
        return {}

    def generate_spatial_spectrogram_plots(self, output_dir: str,
                                         stimuli_subset: Optional[List[str]] = None,
                                         repetition_idx: int = 0) -> Dict[str, List[str]]:
        """Generate spatial spectrogram plots (placeholder method)."""
        print("  Spatial spectrogram plot generation not yet implemented")
        return {}

    def __str__(self) -> str:
        """String representation of the KeywordReadingTask."""
        return (
            f"KeywordReadingTask(session_date='{self.session_date}', "
            f"session_type='{self.session_type}', "
            f"block_id='{self.block_id}', "
            f"task='{self.task}', "
            f"n_trials={self.n_trials}, "
            f"n_channels={self.n_channels})"
        )

    def __repr__(self) -> str:
        """Detailed representation of the KeywordReadingTask."""
        return self.__str__()
