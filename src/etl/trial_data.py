"""
TrialData container class for individual trial data.

This class encapsulates ECoG data from a single trial including:
- Raw or preprocessed signal data organized spatially
- Trial metadata (session, stimulus, repetition, timing)
- Channel mappings and spatial organization
- Methods for saving/loading trial-based feature data

Author: kag
Created: 2025-01-13
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class TrialData:
    """
    Container for individual trial ECoG data with spatial organization.

    This class represents a single trial's data extracted from a session,
    organized spatially and ready for feature extraction. It follows the
    pattern of the ElectrodeArray class from speechBCI but is specialized
    for trial-based processing.
    """

    def __init__(
        self,
        session_date: str,
        trial_id: int,
        stimulus_name: str,
        repetition_idx: int,
        signal_data: np.ndarray,
        channel_ids: List[int],
        channel_names: List[str],
        sampling_rate: int = 1000,
        onset_time: float = 0.0,
        offset_time: float = 0.0,
        preprocessing_method: str = "raw",
        feature_type: str = "signal",
        task: str = "SRT",
        block_id: str = "01",
    ):
        """
        Initialize TrialData container.

        Args:
            session_date: Session identifier in YYYY_MM_DD format
            trial_id: Trial identifier within session
            stimulus_name: Name of stimulus (e.g., "BAH", "TI")
            repetition_idx: Repetition index (0-4 typically)
            signal_data: ECoG signal data, shape (n_channels, n_timepoints)
            channel_ids: List of channel IDs corresponding to signal_data rows
            channel_names: List of channel names corresponding to channel_ids
            sampling_rate: Sampling rate in Hz
            onset_time: Stimulus onset time in seconds
            offset_time: Stimulus offset time in seconds
            preprocessing_method: Name of preprocessing method applied
            feature_type: Type of features ("signal", "envelope", "spatial", etc.)
            task: Task identifier ("SRT", "KRT")
            block_id: Block identifier within session (e.g., "01", "R01")
        """
        self.session_date = session_date
        self.trial_id = trial_id
        self.stimulus_name = stimulus_name
        self.repetition_idx = repetition_idx
        self.signal_data = signal_data
        self.channel_ids = channel_ids
        self.channel_names = channel_names
        self.sampling_rate = sampling_rate
        self.onset_time = onset_time
        self.offset_time = offset_time
        self.preprocessing_method = preprocessing_method
        self.feature_type = feature_type
        self.task = task
        self.block_id = block_id

        # Validate inputs
        self._validate_data()

    def _validate_data(self) -> None:
        """Validate input data consistency."""
        if self.signal_data.shape[0] != len(self.channel_ids):
            raise ValueError(
                f"Signal data has {self.signal_data.shape[0]} channels but "
                f"{len(self.channel_ids)} channel IDs provided"
            )

        if len(self.channel_ids) != len(self.channel_names):
            raise ValueError(
                f"Number of channel IDs ({len(self.channel_ids)}) does not match "
                f"number of channel names ({len(self.channel_names)})"
            )

    @property
    def n_channels(self) -> int:
        """Number of channels in the data."""
        return self.signal_data.shape[0]

    @property
    def n_timepoints(self) -> int:
        """Number of time points in the data."""
        return self.signal_data.shape[1]

    @property
    def duration_seconds(self) -> float:
        """Duration of trial in seconds."""
        return self.n_timepoints / self.sampling_rate

    @property
    def time_axis(self) -> np.ndarray:
        """Time axis in seconds relative to onset."""
        return np.arange(self.n_timepoints) / self.sampling_rate

    def get_channel_data(self, channel_id: int) -> np.ndarray:
        """
        Get data for a specific channel.

        Args:
            channel_id: Channel ID to retrieve

        Returns:
            1D array of signal data for the channel
        """
        try:
            channel_idx = self.channel_ids.index(channel_id)
            return self.signal_data[channel_idx, :]
        except ValueError:
            raise ValueError(f"Channel ID {channel_id} missing from trial data")

    def get_time_window(
        self, start_time: float, end_time: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract a time window from the trial data.

        Args:
            start_time: Start time in seconds (relative to trial start)
            end_time: End time in seconds (relative to trial start)

        Returns:
            Tuple of (windowed_data, time_axis) where windowed_data has
            shape (n_channels, n_timepoints_in_window)
        """
        start_idx = int(start_time * self.sampling_rate)
        end_idx = int(end_time * self.sampling_rate)

        # Ensure indices are within bounds
        start_idx = max(0, start_idx)
        end_idx = min(self.n_timepoints, end_idx)

        windowed_data = self.signal_data[:, start_idx:end_idx]
        time_axis = self.time_axis[start_idx:end_idx]

        return windowed_data, time_axis

    @staticmethod
    def generate_filename(
        session_date: str,
        stimulus_name: str,
        repetition_idx: int,
        trial_id: int,
        feature_type: str,
        preprocessing_method: str,
        block_id: str,
        task: str,
        extension: str = "csv",
    ) -> str:
        """
        Generate standardized filename for trial data.

        This is the single authoritative method for filename generation.

        Args:
            session_date: Session date in YYYY_MM_DD format
            stimulus_name: Name of the stimulus (e.g., "BAH", "ZOO")
            repetition_idx: Repetition index (0-based)
            trial_id: Trial ID number
            feature_type: Type of features (e.g., "envelope")
            preprocessing_method: Preprocessing method (e.g., "high_gamma")
            block_id: Block identifier (e.g., "01", "R01")
            task: Task identifier (e.g., "SRT", "KRT")
            extension: File extension without dot (default: "csv")

        Returns:
            Standardized filename following the convention:
            {session_date}_{task}_{block_id}_{stimulus_name}_rep{repetition_idx}_trial{trial_id}_{feature_type}_{preprocessing_method}.{extension}
        """
        return (
            f"{session_date}_{task}_{block_id}_{stimulus_name}_rep{repetition_idx}_"
            f"trial{trial_id}_{feature_type}_{preprocessing_method}.{extension}"
        )

    def create_filename(self, output_dir: str = "", extension: str = "csv") -> str:
        """
        Create standardized filename for this trial data.

        Args:
            output_dir: Output directory path
            extension: File extension (without dot)

        Returns:
            Full file path with standardized naming convention
        """
        # Use the static method for consistent filename generation
        filename = self.generate_filename(
            session_date=self.session_date,
            stimulus_name=self.stimulus_name,
            repetition_idx=self.repetition_idx,
            trial_id=self.trial_id,
            feature_type=self.feature_type,
            preprocessing_method=self.preprocessing_method,
            block_id=self.block_id,
            task=self.task,
            extension=extension,
        )

        if output_dir:
            return os.path.join(output_dir, filename)
        return filename

    def save_to_csv(self, output_dir: str) -> str:
        """
        Save trial data to CSV file in self-contained row-per-sample format.

        Args:
            output_dir: Directory to save the CSV file

        Returns:
            Path to saved CSV file
        """
        # Create output directory if it doesn't exist
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        if self.feature_type == "envelope":
            df = self._create_envelope_dataframe()
        elif self.feature_type.endswith("_matrix"):
            df = self._create_matrix_dataframe()
        else:
            df = self._create_signal_dataframe()

        # Create filename and save
        filepath = self.create_filename(output_dir, "csv.gz")
        df.to_csv(filepath, index=False, compression="gzip")

        return filepath

    def _create_signal_dataframe(self) -> pd.DataFrame:
        """Create DataFrame for signal data (row per electrode-timepoint)."""
        rows = []

        for timepoint_idx, time_val in enumerate(self.time_axis):
            # Determine period relative to stimulus
            if time_val < self.onset_time:
                period = "pre_stimulus"
            elif time_val >= self.onset_time and time_val < self.offset_time:
                period = "stimulus"
            else:
                period = "post_stimulus"

            for ch_idx, (ch_id, ch_name) in enumerate(
                zip(self.channel_ids, self.channel_names)
            ):
                row = {
                    "session_date": self.session_date,
                    "stimulus_name": self.stimulus_name,
                    "repetition_idx": self.repetition_idx,
                    "trial_id": self.trial_id,
                    "electrode_id": ch_id,
                    "electrode_name": ch_name,
                    "timepoint_idx": timepoint_idx,
                    "time": time_val,
                    "period": period,
                    "onset_time": self.onset_time,
                    "offset_time": self.offset_time,
                    "sampling_rate": self.sampling_rate,
                    "preprocessing_method": self.preprocessing_method,
                    "feature_type": self.feature_type,
                    "task": self.task,
                    "block_id": self.block_id,
                    "signal_value": self.signal_data[ch_idx, timepoint_idx],
                }
                rows.append(row)

        return pd.DataFrame(rows)

    def _create_envelope_dataframe(self) -> pd.DataFrame:
        """Create DataFrame for envelope features (row per electrode-window)."""
        if not hasattr(self, "envelope_metadata"):
            raise ValueError(
                "Envelope metadata not found. Use EnvelopeExtractor to create envelope features."
            )

        metadata = self.envelope_metadata
        window_times = metadata["window_times"]

        rows = []

        # Extract envelope information
        n_channels, n_windows = self.signal_data.shape

        for window_idx, window_center_time in enumerate(window_times):
            # Convert window center time to actual window start time
            # window_times contains centers, but we need starts for CSV
            half_window_duration = metadata["window_length"] / 1000.0 / 2  # Convert ms to seconds, then half
            window_start_time = window_center_time - half_window_duration
            
            # Calculate window timing and period
            window_end_time = window_start_time + (
                metadata["window_length"] / 1000.0
            )  # Convert ms to seconds

            # Determine period relative to stimulus
            if window_start_time < self.onset_time:
                period = "pre_stimulus"
            elif (
                window_start_time >= self.onset_time
                and window_start_time < self.offset_time
            ):
                period = "stimulus"
            else:
                period = "post_stimulus"

            for ch_idx, (ch_id, ch_name) in enumerate(
                zip(self.channel_ids, self.channel_names)
            ):
                # Extract envelope power for this electrode and window
                envelope_power = self.signal_data[ch_idx, window_idx]

                # Create row with metadata + envelope data
                row = {
                    "session_date": self.session_date,
                    "stimulus_name": self.stimulus_name,
                    "repetition_idx": self.repetition_idx,
                    "trial_id": self.trial_id,
                    "electrode_id": ch_id,
                    "electrode_name": ch_name,
                    "window_idx": window_idx,
                    "window_start_time": window_start_time,
                    "window_end_time": window_end_time,
                    "period": period,
                    "onset_time": self.onset_time,
                    "offset_time": self.offset_time,
                    "sampling_rate": self.sampling_rate,
                    "preprocessing_method": self.preprocessing_method,
                    "feature_type": self.feature_type,
                    "task": self.task,
                    "block_id": self.block_id,
                    "envelope_power": envelope_power,
                }

                # Add microphone statistics if available
                microphone_stats = metadata.get("microphone_stats")
                if microphone_stats is not None:
                    row["mic_mean"] = microphone_stats["mic_means"][window_idx]
                    row["mic_rms"] = microphone_stats["mic_rms"][window_idx]
                    row["mic_std"] = microphone_stats["mic_stds"][window_idx]
                    row["mic_envelope"] = microphone_stats["mic_envelopes"][window_idx]
                    row["mic_raw_value"] = microphone_stats["mic_raw_values"][
                        window_idx
                    ]

                    # Add detailed VAD calculation information for hover data
                    if "vad_window_counts" in microphone_stats:
                        row["vad_window_count"] = microphone_stats["vad_window_counts"][
                            window_idx
                        ]
                        row["vad_threshold"] = microphone_stats["vad_thresholds"][
                            window_idx
                        ]
                        row["vad_signal_height"] = microphone_stats[
                            "vad_signal_heights"
                        ][window_idx]
                    else:
                        row["vad_window_count"] = window_idx
                        row["vad_threshold"] = None
                        row["vad_signal_height"] = None
                else:
                    row["mic_mean"] = None
                    row["mic_rms"] = None
                    row["mic_std"] = None
                    row["mic_envelope"] = None
                    row["mic_raw_value"] = None
                    row["vad_window_count"] = window_idx
                    row["vad_threshold"] = None
                    row["vad_signal_height"] = None

                # Add VAD label if available
                vad_labels = metadata.get("vad_labels")
                if vad_labels is not None:
                    row["target"] = vad_labels[window_idx]
                else:
                    row["target"] = None

                rows.append(row)

        # Calculate valid_trial status after processing all rows
        valid_trial_status = self._calculate_valid_trial_status(metadata, window_times, self.task)

        # Add valid_trial column to all rows
        for row in rows:
            row["valid_trial"] = valid_trial_status

        # Add speech statistics columns if available
        if hasattr(self, "speech_statistics") and self.speech_statistics is not None:
            for row in rows:
                row["speech_latency_s"] = self.speech_statistics["speech_latency_s"]
                row["speech_duration_s"] = self.speech_statistics["speech_duration_s"]
                row["speech_windows_count"] = self.speech_statistics[
                    "speech_windows_count"
                ]
                row["post_stimulus_windows_count"] = self.speech_statistics[
                    "post_stimulus_windows_count"
                ]
                row["speech_coverage_ratio"] = self.speech_statistics[
                    "speech_coverage_ratio"
                ]

        return pd.DataFrame(rows)

    def _create_matrix_dataframe(self) -> pd.DataFrame:
        """Create DataFrame for matrix features (row per window)."""
        if not hasattr(self, "matrix_metadata"):
            raise ValueError(
                "Matrix metadata not found. Cannot create matrix DataFrame."
            )

        metadata = self.matrix_metadata
        window_times = metadata["window_times"]
        n_windows = len(window_times)

        rows = []

        for window_idx in range(n_windows):
            # Convert window center time to actual window start time
            # window_times contains centers, but we need starts for CSV
            window_center_time = window_times[window_idx]
            half_window_duration = metadata["window_length"] / 1000.0 / 2  # Convert ms to seconds, then half
            window_start_time = window_center_time - half_window_duration

            # Determine period relative to stimulus
            if window_start_time < self.onset_time:
                period = "pre_stimulus"
            elif (
                window_start_time >= self.onset_time
                and window_start_time < self.offset_time
            ):
                period = "stimulus"
            else:
                period = "post_stimulus"

            # Create base row with metadata
            row = {
                "session_date": self.session_date,
                "stimulus_name": self.stimulus_name,
                "repetition_idx": self.repetition_idx,
                "trial_id": self.trial_id,
                "window_idx": window_idx,
                "window_start_time": window_start_time,
                "period": period,
                "onset_time": self.onset_time,
                "offset_time": self.offset_time,
                "sampling_rate": self.sampling_rate,
                "preprocessing_method": getattr(
                    self, "preprocessing_method", "unknown"
                ),
                "feature_type": self.feature_type,
                "task": self.task,
                "block_id": self.block_id,
                "window_length": metadata["window_length"],
                "overlap_ratio": metadata["overlap_ratio"],
                "step_size": metadata["step_size"],
            }

            # Add matrix values as separate columns
            for ch_idx, column_name in enumerate(self.channel_names):
                matrix_value = self.signal_data[ch_idx, window_idx]
                row[column_name] = matrix_value

            rows.append(row)

        return pd.DataFrame(rows)

    def _calculate_valid_trial_status(
        self, metadata: Dict, window_times: np.ndarray, task: str
    ) -> str:
        """
        Calculate the valid_trial status based on VAD labels and window timing.
        Uses task-specific algorithms to handle different speech timing expectations.

        Args:
            metadata: Envelope metadata containing VAD labels and config
            window_times: Array of window start times
            task: Task type ("SRT", "KRT", etc.)

        Returns:
            String indicating trial validity status
        """
        # Dispatch to task-specific algorithm
        if task == "SRT":
            return self._calculate_valid_trial_status_srt(metadata, window_times)
        elif task == "KRT":
            return self._calculate_valid_trial_status_krt(metadata, window_times)
        else:
            # Default to SRT behavior for unknown tasks
            return self._calculate_valid_trial_status_srt(metadata, window_times)

    def _calculate_valid_trial_status_srt(
        self, metadata: Dict, window_times: np.ndarray
    ) -> str:
        """
        Calculate valid_trial status for Syllable Repetition Task (SRT).
        
        SRT Logic: Speech should occur in post-stimulus period (after stimulus ends).
        - "no speech": No speech detected in post-stimulus period
        - "speech cutoff": Speech continues too close to trial end (within buffer windows)
        - "valid": Otherwise (has speech with sufficient buffer at end)
        """
        vad_labels = metadata.get("vad_labels")
        vad_config = metadata.get("vad_config", {})
        buffer_windows = vad_config.get("valid_trial_buffer_windows", 3)

        if vad_labels is None:
            return "no speech"

        # Find post-stimulus windows
        post_stimulus_mask = window_times >= self.offset_time
        post_stimulus_indices = np.where(post_stimulus_mask)[0]

        if len(post_stimulus_indices) == 0:
            return "no speech"

        # Check for speech in post-stimulus period
        post_stimulus_labels = vad_labels[post_stimulus_indices]
        has_speech = np.any(post_stimulus_labels == 1)

        if not has_speech:
            return "no speech"

        # Check if speech continues too close to trial end
        speech_windows = post_stimulus_indices[post_stimulus_labels == 1]
        last_speech_idx = speech_windows[-1]

        total_windows = len(window_times)
        windows_after_last_speech = total_windows - last_speech_idx - 1

        if windows_after_last_speech < buffer_windows:
            return "speech cutoff"

        return "valid"

    def _calculate_valid_trial_status_krt(
        self, metadata: Dict, window_times: np.ndarray
    ) -> str:
        """
        Calculate valid_trial status for Keyword Reading Task (KRT).
        
        KRT Logic: Speech can begin during stimulus (reading aloud).
        Speech detection starts 100ms after stimulus onset (aligns with KRT VAD reference period).
        - "no speech": No speech detected in speech detection period
        - "speech cutoff": Speech continues too close to trial end (within buffer windows)
        - "valid": Otherwise (has speech with sufficient buffer at end)
        """
        vad_labels = metadata.get("vad_labels")
        vad_config = metadata.get("vad_config", {})
        buffer_windows = vad_config.get("valid_trial_buffer_windows", 3)

        if vad_labels is None:
            return "no speech"

        # KRT-specific: Speech detection starts 100ms after stimulus onset
        speech_detection_start = self.onset_time + 0.1
        speech_detection_mask = window_times >= speech_detection_start
        speech_detection_indices = np.where(speech_detection_mask)[0]

        if len(speech_detection_indices) == 0:
            return "no speech"

        # Check for speech in detection period
        speech_detection_labels = vad_labels[speech_detection_indices]
        has_speech = np.any(speech_detection_labels == 1)

        if not has_speech:
            return "no speech"

        # Check if speech continues too close to trial end
        speech_windows = speech_detection_indices[speech_detection_labels == 1]
        last_speech_idx = speech_windows[-1]

        total_windows = len(window_times)
        windows_after_last_speech = total_windows - last_speech_idx - 1

        if windows_after_last_speech < buffer_windows:
            return "speech cutoff"

        return "valid"

    def get_valid_trial_status(self) -> str:
        """
        Get the valid_trial status for this trial.

        Returns:
            String indicating trial validity status
        """
        if not hasattr(self, "envelope_metadata"):
            return "no speech"  # Default if no envelope metadata

        metadata = self.envelope_metadata
        window_times = metadata.get("window_times")

        if window_times is None:
            return "no speech"

        return self._calculate_valid_trial_status(metadata, window_times, self.task)

    def save_metadata_to_csv(self, output_dir: str) -> str:
        """
        Save trial metadata to separate CSV file.

        Args:
            output_dir: Directory to save the metadata CSV

        Returns:
            Path to saved metadata CSV file
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        metadata = {
            "session_date": [self.session_date],
            "trial_id": [self.trial_id],
            "stimulus_name": [self.stimulus_name],
            "repetition_idx": [self.repetition_idx],
            "n_channels": [self.n_channels],
            "n_timepoints": [self.n_timepoints],
            "sampling_rate": [self.sampling_rate],
            "duration_seconds": [self.duration_seconds],
            "onset_time": [self.onset_time],
            "offset_time": [self.offset_time],
            "preprocessing_method": [self.preprocessing_method],
            "feature_type": [self.feature_type],
        }

        df = pd.DataFrame(metadata)

        # Create metadata filename
        filename = (
            f"{self.session_date}_{self.stimulus_name}_rep{self.repetition_idx}_"
            f"trial{self.trial_id}_{self.feature_type}_{self.preprocessing_method}_metadata.csv"
        )
        filepath = os.path.join(output_dir, filename)

        df.to_csv(filepath, index=False)
        return filepath

    def __repr__(self) -> str:
        """String representation of TrialData."""
        return (
            f"TrialData(session={self.session_date}, trial={self.trial_id}, "
            f"stimulus={self.stimulus_name}, rep={self.repetition_idx}, "
            f"channels={self.n_channels}, timepoints={self.n_timepoints}, "
            f"type={self.feature_type}, preprocessing={self.preprocessing_method})"
        )
