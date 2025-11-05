"""
Envelope feature extractor implementation.

This module implements time-domain envelope extraction for high-gamma ECoG data:
- Hilbert transform or RMS-based envelope computation
- Sliding window power extraction
- Compatible with VAD labeling and correlation analysis

This approach follows the time-domain analysis used in Angrick et al. and
other ECoG speech studies focusing on high-gamma power modulation.

Author: kag
Created: 2025-01-14
"""

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal

from src.etl.feature_extractors.base_extractor import (
    BaseFeatureExtractor,
    register_feature_extractor,
)
from src.etl.trial_data import TrialData


@register_feature_extractor("envelope")
class EnvelopeExtractor(BaseFeatureExtractor):
    """
    Envelope feature extraction for time-domain analysis of ECoG data.

    This extractor computes power envelope features using sliding windows:
    - Hilbert transform for instantaneous amplitude
    - Sliding window power computation
    - Optional smoothing and normalization

    This is designed for high-gamma filtered ECoG data and provides
    time-domain features suitable for correlation analysis and VAD.
    """

    def __init__(
        self,
        window_length: int = 48,
        overlap_ratio: float = 0.5,
        envelope_method: str = "hilbert",
        smoothing_window: Optional[int] = None,
        log_transform: bool = True,
        enable_vad_labeling: bool = False,
        vad_threshold_k: float = 2.0,
        valid_trial_buffer_windows: int = 3,
        **kwargs,
    ):
        """
        Initialize EnvelopeExtractor.

        Args:
            window_length: Length of each window in samples
            overlap_ratio: Overlap between windows (0.0 to 1.0)
            envelope_method: Method for envelope extraction ('hilbert' or 'rms')
            smoothing_window: Optional smoothing window length in samples
            log_transform: Whether to apply log transform to envelope
            enable_vad_labeling: Whether to enable Voice Activity Detection labeling
            vad_threshold_k: Number of standard deviations above reference for VAD
            valid_trial_buffer_windows: Number of buffer windows required at end of trial
            **kwargs: Additional configuration parameters
        """
        super().__init__(
            window_length=window_length,
            overlap_ratio=overlap_ratio,
            envelope_method=envelope_method,
            smoothing_window=smoothing_window,
            log_transform=log_transform,
            enable_vad_labeling=enable_vad_labeling,
            vad_threshold_k=vad_threshold_k,
            valid_trial_buffer_windows=valid_trial_buffer_windows,
            **kwargs,
        )

        self.window_length = window_length
        self.overlap_ratio = overlap_ratio
        self.envelope_method = envelope_method
        self.smoothing_window = smoothing_window
        self.log_transform = log_transform
        self.enable_vad_labeling = enable_vad_labeling
        self.vad_threshold_k = vad_threshold_k
        self.valid_trial_buffer_windows = valid_trial_buffer_windows

    def extract_features(self, trial_data: TrialData) -> TrialData:
        """
        Extract envelope features from trial data.

        Args:
            trial_data: Input TrialData object with high-gamma filtered signal data

        Returns:
            New TrialData object with envelope features
        """
        # Extract microphone data if VAD is enabled
        microphone_data = None
        if self.enable_vad_labeling and hasattr(trial_data, "microphone_data"):
            microphone_data = trial_data.microphone_data
            print(
                f"      🎤 EnvelopeExtractor: Using microphone data ({len(microphone_data)} samples) for VAD"
            )
        elif self.enable_vad_labeling:
            print(
                "      ⚠️  EnvelopeExtractor: VAD enabled but no microphone data found"
            )
        else:
            print(
                "      ℹ️  EnvelopeExtractor: VAD disabled, skipping microphone processing"
            )

        # Extract windowed envelope features for all channels
        (
            envelope_data,
            window_times,
            microphone_stats,
        ) = self._compute_windowed_envelopes(
            trial_data.signal_data, trial_data.sampling_rate, microphone_data
        )

        # Create new TrialData object with envelope features
        envelope_trial_data = TrialData(
            session_date=trial_data.session_date,
            trial_id=trial_data.trial_id,
            stimulus_name=trial_data.stimulus_name,
            repetition_idx=trial_data.repetition_idx,
            signal_data=envelope_data,
            channel_ids=trial_data.channel_ids,
            channel_names=trial_data.channel_names,
            sampling_rate=(
                int(1.0 / (window_times[1] - window_times[0]))
                if len(window_times) > 1
                else trial_data.sampling_rate
            ),
            onset_time=trial_data.onset_time,
            offset_time=trial_data.offset_time,
            preprocessing_method=trial_data.preprocessing_method,
            feature_type=self.get_feature_type(),
            task=trial_data.task,
            block_id=trial_data.block_id,
        )

        # Compute VAD labels if microphone data available
        vad_labels = None
        if microphone_stats is not None:
            vad_labels = self._compute_vad_labels(
                microphone_stats,
                window_times,
                trial_data.onset_time,
                trial_data.offset_time,
                trial_data,  # Pass trial data for logging
            )

        # Store additional metadata about envelope features
        envelope_trial_data.envelope_metadata = {
            "window_times": window_times,
            "window_length": self.window_length,
            "overlap_ratio": self.overlap_ratio,
            "envelope_method": self.envelope_method,
            "smoothing_window": self.smoothing_window,
            "log_transform": self.log_transform,
            "microphone_stats": microphone_stats,
            "vad_labels": vad_labels,
            "vad_config": {
                "enable_vad_labeling": self.enable_vad_labeling,
                "vad_threshold_k": self.vad_threshold_k,
                "valid_trial_buffer_windows": self.valid_trial_buffer_windows,
            },
        }

        return envelope_trial_data

    def _compute_windowed_envelopes(
        self,
        signal: np.ndarray,
        sampling_rate: int,
        microphone_data: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
        """
        Compute windowed envelope features for multi-channel signal data.

        Args:
            signal: High-gamma filtered signal data with shape (n_channels, n_timepoints)
            sampling_rate: Sampling rate in Hz
            microphone_data: Optional microphone signal data with shape (n_timepoints,)

        Returns:
            Tuple of (envelope_data, window_times, microphone_stats) where:
            - envelope_data: Shape (n_channels, n_windows)
            - window_times: Center time of each window in seconds
            - microphone_stats: Dict with microphone window statistics (if microphone_data provided), else None
        """
        n_channels, n_timepoints = signal.shape

        # Calculate window parameters
        step_size = int(self.window_length * (1 - self.overlap_ratio))

        # Calculate number of windows
        n_windows = (n_timepoints - self.window_length) // step_size + 1

        if n_windows <= 0:
            raise ValueError(
                f"Signal too short ({n_timepoints} samples) for window length "
                f"{self.window_length} with step size {step_size}"
            )

        # Window timing
        window_centers = np.arange(n_windows) * step_size + self.window_length // 2
        window_times = window_centers / sampling_rate

        # Initialize output arrays
        envelope_data = np.zeros((n_channels, n_windows))

        # Compute envelope for each channel and window
        for ch_idx in range(n_channels):
            channel_signal = signal[ch_idx, :]

            # Skip bad channels (NaN)
            if np.any(np.isnan(channel_signal)):
                envelope_data[ch_idx, :] = np.nan
                continue

            # Compute envelope using selected method
            if self.envelope_method == "hilbert":
                channel_envelope = self._compute_hilbert_envelope(channel_signal)
            elif self.envelope_method == "rms":
                channel_envelope = np.abs(channel_signal)  # RMS computed per window
            else:
                raise ValueError(f"Unknown envelope method: {self.envelope_method}")

            # Apply optional smoothing
            if self.smoothing_window is not None and self.smoothing_window > 1:
                channel_envelope = self._apply_smoothing(
                    channel_envelope, self.smoothing_window
                )

            # Extract windowed envelope values
            for win_idx in range(n_windows):
                start_idx = win_idx * step_size
                end_idx = start_idx + self.window_length

                window_envelope = channel_envelope[start_idx:end_idx]

                # Compute window power (mean of envelope squared for true power)
                window_power = np.mean(window_envelope**2)

                # Apply log transform if requested
                if self.log_transform:
                    # Add small epsilon to avoid log(0)
                    epsilon = 1e-12
                    window_power = np.log(window_power + epsilon)

                envelope_data[ch_idx, win_idx] = window_power

        # Process microphone data if provided
        microphone_stats = None
        if microphone_data is not None:
            microphone_stats = self._compute_microphone_statistics(
                microphone_data, step_size, n_windows
            )

        return envelope_data, window_times, microphone_stats

    def _compute_hilbert_envelope(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Compute envelope using Hilbert transform.

        Args:
            signal_data: 1D signal data

        Returns:
            Envelope (instantaneous amplitude) of the signal
        """
        try:
            # Compute analytic signal using Hilbert transform
            analytic_signal = signal.hilbert(signal_data)
            # Extract envelope (magnitude of analytic signal)
            envelope = np.abs(analytic_signal)
            return envelope
        except Exception as e:
            print(f"Warning: Hilbert transform failed: {e}. Using absolute value.")
            return np.abs(signal_data)

    def _apply_smoothing(self, envelope: np.ndarray, window_length: int) -> np.ndarray:
        """
        Apply smoothing to envelope using moving average.

        Args:
            envelope: Envelope signal
            window_length: Smoothing window length

        Returns:
            Smoothed envelope
        """
        try:
            # Use convolution for moving average
            kernel = np.ones(window_length) / window_length
            smoothed = np.convolve(envelope, kernel, mode="same")
            return smoothed
        except Exception as e:
            print(f"Warning: Smoothing failed: {e}. Using original envelope.")
            return envelope

    def _compute_microphone_statistics(
        self, microphone_data: np.ndarray, step_size: int, n_windows: int
    ) -> Dict:
        """
        Compute windowed statistics and continuous data for microphone.

        Args:
            microphone_data: 1D microphone signal data
            step_size: Step size between windows in samples
            n_windows: Number of windows to process

        Returns:
            Dictionary with microphone window statistics and continuous data
        """
        mic_means = []
        mic_rms_values = []
        mic_stds = []
        mic_envelopes = []
        mic_raw_values = []

        # Compute continuous microphone envelope for visualization
        mic_envelope_continuous = self._compute_hilbert_envelope(microphone_data)

        # Normalize raw microphone data for visualization (z-score normalization)
        mic_normalized = (microphone_data - np.mean(microphone_data)) / (
            np.std(microphone_data) + 1e-8
        )

        for win_idx in range(n_windows):
            start_idx = win_idx * step_size
            end_idx = start_idx + self.window_length

            # Handle edge case for last window
            if end_idx > len(microphone_data):
                end_idx = len(microphone_data)
                start_idx = end_idx - self.window_length
                if start_idx < 0:
                    start_idx = 0
                    end_idx = self.window_length

            mic_window = microphone_data[start_idx:end_idx]
            mic_envelope_window = mic_envelope_continuous[start_idx:end_idx]
            mic_normalized_window = mic_normalized[start_idx:end_idx]

            # Compute statistics
            mic_mean = np.mean(mic_window)
            mic_rms = np.sqrt(np.mean(mic_window**2))
            mic_std = np.std(mic_window)

            # Compute envelope and normalized values for this window
            mic_envelope_mean = np.mean(mic_envelope_window)
            mic_raw_mean = np.mean(mic_normalized_window)

            mic_means.append(mic_mean)
            mic_rms_values.append(mic_rms)
            mic_stds.append(mic_std)
            mic_envelopes.append(mic_envelope_mean)
            mic_raw_values.append(mic_raw_mean)

        return {
            "mic_means": np.array(mic_means),
            "mic_rms": np.array(mic_rms_values),
            "mic_stds": np.array(mic_stds),
            "mic_envelopes": np.array(
                mic_envelopes
            ),  # New: continuous envelope per window
            "mic_raw_values": np.array(
                mic_raw_values
            ),  # New: normalized raw signal per window
        }

    def _compute_vad_labels(
        self,
        microphone_stats: Dict,
        window_times: np.ndarray,
        onset_time: float,
        offset_time: float,
        trial_data: "TrialData",  # Pass trial data for logging
    ) -> np.ndarray:
        """
        Compute Voice Activity Detection labels using task-aware acoustic envelope method.

        This method dispatches to task-specific VAD algorithms to handle different
        experimental paradigms (SRT vs KRT) which have different constraints on
        when speech can occur relative to stimulus presentation.

        Args:
            microphone_stats: Dictionary with mic_envelopes, mic_means, etc.
            window_times: Array of window start times in seconds
            onset_time: Stimulus onset time in seconds
            offset_time: Stimulus offset time in seconds
            trial_data: TrialData object for logging and task identification

        Returns:
            Array of VAD labels (0=non-speech, 1=speech)
        """
        # Dispatch to task-specific VAD algorithm
        if trial_data.task == "SRT":
            return self._compute_vad_labels_srt(
                microphone_stats, window_times, onset_time, offset_time, trial_data
            )
        elif trial_data.task == "KRT":
            return self._compute_vad_labels_krt(
                microphone_stats, window_times, onset_time, offset_time, trial_data
            )
        else:
            # Default to SRT behavior for unknown tasks (backward compatibility)
            print(f"      ⚠️  Unknown task '{trial_data.task}', defaulting to SRT VAD algorithm")
            return self._compute_vad_labels_srt(
                microphone_stats, window_times, onset_time, offset_time, trial_data
            )

    def _compute_vad_labels_srt(
        self,
        microphone_stats: Dict,
        window_times: np.ndarray,
        onset_time: float,
        offset_time: float,
        trial_data: "TrialData",
    ) -> np.ndarray:
        """
        Compute VAD labels for Syllable Repetition Task (SRT).
        
        SRT-specific algorithm:
        1. Use pre-stimulus + stimulus period as reference (non-speech by definition)
        2. Calculate reference mean and std from microphone envelope in these windows
        3. For post-stimulus period: label as speech (1) if mic_envelope > reference_mean + k * reference_std
        4. Pre-stimulus and stimulus periods are always labeled as 0 (non-speech)
        5. Post-process: Fill gaps between first and last speech labels

        Args:
            microphone_stats: Dictionary with mic_envelopes, mic_means, etc.
            window_times: Array of window start times in seconds
            onset_time: Stimulus onset time in seconds
            offset_time: Stimulus offset time in seconds
            trial_data: TrialData object for logging

        Returns:
            Array of VAD labels (0=non-speech, 1=speech)
        """
        mic_envelopes = microphone_stats["mic_envelopes"]  # Use envelope, not raw mean
        n_windows = len(mic_envelopes)

        # Initialize all labels as non-speech
        vad_labels = np.zeros(n_windows, dtype=int)

        # Identify reference windows: pre-stimulus + entire stimulus period (non-speech by definition)
        reference_mask = window_times < offset_time  # Everything before stimulus offset
        reference_envelopes = mic_envelopes[reference_mask]

        if len(reference_envelopes) == 0:
            print(
                "      ⚠️  No reference windows found for VAD - returning all non-speech"
            )
            # Store empty VAD calculation details
            microphone_stats["vad_window_counts"] = np.arange(n_windows)
            microphone_stats["vad_thresholds"] = np.zeros(n_windows)
            microphone_stats["vad_signal_heights"] = np.zeros(n_windows)
            return vad_labels

        # Calculate reference statistics from envelope
        reference_mean = np.mean(reference_envelopes)
        reference_std = np.std(reference_envelopes)

        # Compute VAD threshold (constant for all windows)
        vad_threshold = reference_mean + (self.vad_threshold_k * reference_std)

        print(
            f"      📊 VAD reference: mean={reference_mean:.3f}, std={reference_std:.3f}, threshold={vad_threshold:.3f}"
        )

        # Store detailed VAD calculation data for hover information
        microphone_stats["vad_window_counts"] = np.arange(n_windows)
        microphone_stats["vad_thresholds"] = np.full(n_windows, vad_threshold)
        microphone_stats["vad_signal_heights"] = mic_envelopes - vad_threshold

        # Apply threshold ONLY to post-stimulus windows
        post_stimulus_mask = window_times >= offset_time
        post_stimulus_indices = np.where(post_stimulus_mask)[0]

        if len(post_stimulus_indices) > 0:
            post_stimulus_envelopes = mic_envelopes[post_stimulus_mask]
            post_stimulus_labels = (post_stimulus_envelopes > vad_threshold).astype(int)
            vad_labels[post_stimulus_indices] = post_stimulus_labels

            n_speech_windows = np.sum(post_stimulus_labels)
            print(
                f"      🎤 VAD results: {n_speech_windows}/{len(post_stimulus_labels)} post-stimulus windows labeled as speech"
            )

        # POST-PROCESSING: Fill gaps between first and last speech labels
        speech_indices = np.where(vad_labels == 1)[0]
        if len(speech_indices) > 0:
            first_speech_idx = speech_indices[0]
            last_speech_idx = speech_indices[-1]

            # Count windows that will be filled
            gap_indices = np.where(
                (np.arange(len(vad_labels)) > first_speech_idx)
                & (np.arange(len(vad_labels)) < last_speech_idx)
                & (vad_labels == 0)
            )[0]

            if len(gap_indices) > 0:
                # Fill the gaps
                vad_labels[first_speech_idx : last_speech_idx + 1] = 1

                # Generate file name for logging
                filename = f"{trial_data.session_date}_{trial_data.stimulus_name}_rep{trial_data.repetition_idx:02d}_trial{trial_data.trial_id:03d}.csv"

                print(
                    f"      🔧 Post-processing: Filled {len(gap_indices)} gap windows between speech segments in {filename}"
                )
                print(
                    f"           Speech range: window {first_speech_idx} to {last_speech_idx} ({window_times[first_speech_idx]:.3f}s to {window_times[last_speech_idx]:.3f}s)"
                )

        return vad_labels

    def _compute_vad_labels_krt(
        self,
        microphone_stats: Dict,
        window_times: np.ndarray,
        onset_time: float,
        offset_time: float,
        trial_data: "TrialData",
    ) -> np.ndarray:
        """
        Compute VAD labels for Keyword Reading Task (KRT).
        
        KRT-specific algorithm:
        1. Use pre-stimulus + first 100ms of stimulus as reference (subject sees word, starts reading)
        2. Calculate reference mean and std from microphone envelope in these windows
        3. From 100ms after stimulus onset: label as speech (1) if mic_envelope > reference_mean + k * reference_std
        4. Pre-stimulus and first 100ms of stimulus are always labeled as 0 (non-speech)
        5. Post-process: Fill gaps between first and last speech labels

        Args:
            microphone_stats: Dictionary with mic_envelopes, mic_means, etc.
            window_times: Array of window start times in seconds
            onset_time: Stimulus onset time in seconds
            offset_time: Stimulus offset time in seconds
            trial_data: TrialData object for logging

        Returns:
            Array of VAD labels (0=non-speech, 1=speech)
        """
        mic_envelopes = microphone_stats["mic_envelopes"]  # Use envelope, not raw mean
        n_windows = len(mic_envelopes)

        # Initialize all labels as non-speech
        vad_labels = np.zeros(n_windows, dtype=int)

        # Handle SILENCE stimuli - no speech by definition
        if trial_data.stimulus_name.upper() == "SILENCE":
            print(f"      🔇 SILENCE stimulus: All {n_windows} windows labeled as non-speech")
            # Still populate metadata for consistency
            microphone_stats["vad_window_counts"] = np.arange(n_windows)
            microphone_stats["vad_thresholds"] = np.zeros(n_windows) 
            microphone_stats["vad_signal_heights"] = np.zeros(n_windows)
            return vad_labels  # Already all zeros

        # KRT-specific: Reference period is pre-stimulus + first 100ms of stimulus
        reference_cutoff_time = onset_time + 0.1  # 100ms after stimulus onset
        reference_mask = window_times < reference_cutoff_time
        reference_envelopes = mic_envelopes[reference_mask]

        if len(reference_envelopes) == 0:
            print(
                "      ⚠️  No reference windows found for KRT VAD - returning all non-speech"
            )
            # Store empty VAD calculation details
            microphone_stats["vad_window_counts"] = np.arange(n_windows)
            microphone_stats["vad_thresholds"] = np.zeros(n_windows)
            microphone_stats["vad_signal_heights"] = np.zeros(n_windows)
            return vad_labels

        # Calculate reference statistics from envelope
        reference_mean = np.mean(reference_envelopes)
        reference_std = np.std(reference_envelopes)

        # KRT-specific: Use higher threshold factor to reduce false positives
        krt_threshold_k = 3.25  # Higher than standard 1.5 for KRT
        vad_threshold = reference_mean + (krt_threshold_k * reference_std)

        # Calculate quantiles for potential percentile-based approach
        mic_quantiles = np.percentile(mic_envelopes, [10, 20, 50, 80, 90])

        print(
            f"      📊 KRT VAD reference: mean={reference_mean:.3f}, std={reference_std:.3f}, threshold={vad_threshold:.3f} (k={krt_threshold_k})"
        )
        print(
            f"      📊 KRT microphone quantiles: 10%={mic_quantiles[0]:.3f}, 20%={mic_quantiles[1]:.3f}, 50%={mic_quantiles[2]:.3f}, 80%={mic_quantiles[3]:.3f}, 90%={mic_quantiles[4]:.3f}"
        )
        print(
            f"      📊 KRT reference period: pre-stimulus + first 100ms ({len(reference_envelopes)} windows)"
        )

        # Store detailed VAD calculation data for hover information
        microphone_stats["vad_window_counts"] = np.arange(n_windows)
        microphone_stats["vad_thresholds"] = np.full(n_windows, vad_threshold)
        microphone_stats["vad_signal_heights"] = mic_envelopes - vad_threshold

        # KRT-specific: Apply threshold from 100ms after stimulus onset onward
        speech_detection_mask = window_times >= reference_cutoff_time
        speech_detection_indices = np.where(speech_detection_mask)[0]

        if len(speech_detection_indices) > 0:
            speech_detection_envelopes = mic_envelopes[speech_detection_mask]
            speech_detection_labels = (speech_detection_envelopes > vad_threshold).astype(int)
            vad_labels[speech_detection_indices] = speech_detection_labels

            n_speech_windows = np.sum(speech_detection_labels)
            print(
                f"      🎤 KRT VAD results: {n_speech_windows}/{len(speech_detection_labels)} windows (from 100ms after onset) labeled as speech"
            )

        # POST-PROCESSING: Intelligent speech segment consolidation
        speech_indices = np.where(vad_labels == 1)[0]
        
        if len(speech_indices) > 0:
            # Step 1: Find all continuous speech segments
            segments = []
            current_start = speech_indices[0]
            current_end = speech_indices[0]
            
            for i in range(1, len(speech_indices)):
                if speech_indices[i] == current_end + 1:
                    # Continue current segment
                    current_end = speech_indices[i]
                else:
                    # End current segment, start new one
                    segments.append((current_start, current_end))
                    current_start = speech_indices[i]
                    current_end = speech_indices[i]
            
            # Add final segment
            segments.append((current_start, current_end))
            
            print(f"      📊 KRT Raw VAD: Found {len(segments)} speech segments")
            
            if len(segments) > 1:
                # Step 2: Calculate durations and sort by length (longest first)
                segment_durations = [(end - start + 1, start, end) for start, end in segments]
                segment_durations.sort(reverse=True, key=lambda x: x[0])
                
                longest_duration, longest_start, longest_end = segment_durations[0]
                
                print(f"      🔧 KRT Post-processing: Longest segment has {longest_duration} windows ({window_times[longest_start]:.3f}s to {window_times[longest_end]:.3f}s)")
                
                # Step 3 & 4: Filter segments by proximity to longest segment
                proximity_threshold = 5  # n window segments
                valid_segments = [(longest_start, longest_end)]  # Start with longest segment
                discarded_segments = []
                
                for duration, start, end in segment_durations[1:]:
                    # Check if segment is close enough to the longest segment
                    starts_close = start >= (longest_start - proximity_threshold)
                    ends_close = end <= (longest_end + proximity_threshold)
                    
                    if starts_close and ends_close:
                        valid_segments.append((start, end))
                        print(f"           Keeping segment: {duration} windows ({window_times[start]:.3f}s to {window_times[end]:.3f}s)")
                    else:
                        discarded_segments.append((start, end))
                        print(f"           Discarding distant segment: {duration} windows ({window_times[start]:.3f}s to {window_times[end]:.3f}s)")
                
                # Clear ALL VAD labels first
                vad_labels.fill(0)
                
                # Step 5: Rebuild VAD labels using only valid segments
                if len(valid_segments) > 1:
                    # Fill the entire span from earliest start to latest end (including gaps)
                    final_start = min(seg[0] for seg in valid_segments)
                    final_end = max(seg[1] for seg in valid_segments)
                    
                    # Fill ALL windows in the consolidated range
                    vad_labels[final_start:final_end + 1] = 1
                    total_speech_windows = final_end - final_start + 1
                    
                    print(f"      ✅ KRT Consolidated speech: {total_speech_windows} windows from {final_start} to {final_end} ({window_times[final_start]:.3f}s to {window_times[final_end]:.3f}s)")
                    print(f"           Filled gaps between {len(valid_segments)} segments")
                else:
                    # Only the longest segment is valid - set it (fill entire segment including any internal gaps)
                    vad_labels[longest_start:longest_end + 1] = 1
                    print(f"      ✅ KRT Single valid segment: {longest_duration} windows (all gaps filled)")
                
                # Clear discarded segments (already done above, but explicit logging)
                if discarded_segments:
                    print(f"      🗑️  Cleared {len(discarded_segments)} discarded segments from VAD labels")
            else:
                print(f"      ✅ KRT Single speech segment: {segments[0][1] - segments[0][0] + 1} windows")
                
            # POST-POST-PROCESSING: Tail trimming with higher threshold
            speech_indices = np.where(vad_labels == 1)[0]
            if len(speech_indices) > 5:  # Only if we have enough speech windows
                # Use stimulus-aware threshold for tail trimming
                directional_stimuli = {"Back", "Left", "Up"}
                if trial_data.stimulus_name in directional_stimuli:
                    tail_threshold_k = 5.0  # More conservative for directional stimuli
                    print(f"      🎯 Directional stimulus '{trial_data.stimulus_name}': Using conservative tail threshold (k={tail_threshold_k})")
                else:
                    tail_threshold_k = 4.0  # Standard threshold
                    
                tail_threshold = reference_mean + (tail_threshold_k * reference_std)
                
                # Work backwards from the end to find where speech truly ends
                speech_start = speech_indices[0]
                speech_end = speech_indices[-1]
                
                # Check last 20% of speech segment for tail trimming
                speech_length = speech_end - speech_start + 1
                tail_start_idx = speech_start + int(0.8 * speech_length)
                
                # Find last window that exceeds the higher threshold
                last_strong_speech = speech_end
                for idx in range(speech_end, max(tail_start_idx - 1, speech_start - 1), -1):
                    if mic_envelopes[idx] > tail_threshold:
                        last_strong_speech = idx
                        break
                
                # STEP 2: Look for local prominence beyond the high-threshold endpoint
                # Scan forward up to 30 windows (~300ms) for significant bumps
                max_forward_windows = 30  # Simple window count approach
                min_prominence_duration = 10  # Minimum windows for a valid bump
                
                # Define search range
                scan_start = last_strong_speech + 1
                scan_end = min(speech_end + 1, scan_start + max_forward_windows, len(mic_envelopes))
                
                final_speech_end = last_strong_speech
                
                if scan_end > scan_start:
                    # Look for prominent bumps in the forward scan region
                    medium_threshold_k = 3.0  # Lower threshold for prominence detection
                    medium_threshold = reference_mean + (medium_threshold_k * reference_std)
                    
                    # Find continuous segments above medium threshold
                    scan_region = mic_envelopes[scan_start:scan_end]
                    above_medium = scan_region > medium_threshold
                    
                    # Find continuous segments
                    if np.any(above_medium):
                        # Find start and end of continuous segments
                        segment_starts = []
                        segment_ends = []
                        in_segment = False
                        
                        for i, is_above in enumerate(above_medium):
                            if is_above and not in_segment:
                                segment_starts.append(scan_start + i)
                                in_segment = True
                            elif not is_above and in_segment:
                                segment_ends.append(scan_start + i - 1)
                                in_segment = False
                        
                        # Close final segment if needed
                        if in_segment:
                            segment_ends.append(scan_end - 1)
                        
                        # Check each segment for prominence and duration
                        for start_idx, end_idx in zip(segment_starts, segment_ends):
                            segment_duration = end_idx - start_idx + 1
                            
                            if segment_duration >= min_prominence_duration:
                                # Check local prominence: segment mean vs surrounding noise
                                segment_mean = np.mean(mic_envelopes[start_idx:end_idx + 1])
                                
                                # Get noise floor from nearby regions (±5 windows)
                                noise_samples = []
                                # Before segment
                                noise_start = max(0, start_idx - 5)
                                if noise_start < start_idx:
                                    noise_samples.extend(mic_envelopes[noise_start:start_idx])
                                # After segment  
                                noise_end = min(len(mic_envelopes), end_idx + 6)
                                if end_idx + 1 < noise_end:
                                    noise_samples.extend(mic_envelopes[end_idx + 1:noise_end])
                                
                                if len(noise_samples) > 0:
                                    local_noise_mean = np.mean(noise_samples)
                                    local_noise_std = np.std(noise_samples)
                                    
                                    # Prominence: segment must be significantly above local noise
                                    prominence_threshold = local_noise_mean + (2.0 * local_noise_std)
                                    
                                    if segment_mean > prominence_threshold:
                                        final_speech_end = end_idx
                                        print(f"      🔍 KRT Prominence: Found significant bump at {window_times[start_idx]:.3f}s-{window_times[end_idx]:.3f}s")
                                        print(f"           Duration: {segment_duration} windows, prominence: {segment_mean:.1f} vs {prominence_threshold:.1f}")
                
                # Apply final trimming
                if final_speech_end < speech_end:
                    trimmed_windows = speech_end - final_speech_end
                    vad_labels[final_speech_end + 1:speech_end + 1] = 0
                    
                    print(f"      ✂️  KRT Final trimming: Removed {trimmed_windows} windows")
                    print(f"           New end: {window_times[final_speech_end]:.3f}s (was {window_times[speech_end]:.3f}s)")
                else:
                    print(f"      ✂️  KRT Tail analysis: No trimming needed (threshold k={tail_threshold_k})")
        else:
            print("      📊 KRT Raw VAD: No speech detected")

        return vad_labels

    def get_feature_type(self) -> str:
        """Get the feature type name for envelope features."""
        return "envelope"

    def get_description(self) -> str:
        """Get description of the envelope feature extraction method."""
        method_text = f"{self.envelope_method} envelope"
        smooth_text = (
            f", smoothed ({self.smoothing_window})" if self.smoothing_window else ""
        )
        scale_text = ", log scale" if self.log_transform else ", linear scale"
        vad_text = (
            f", VAD enabled (k={self.vad_threshold_k})"
            if self.enable_vad_labeling
            else ""
        )

        return (
            f"EnvelopeExtractor: {self.window_length}-sample windows, "
            f"{self.overlap_ratio*100:.0f}% overlap, {method_text}"
            f"{smooth_text}{scale_text}{vad_text}"
        )

    def create_debug_plot(
        self, csv_filepath: str, output_dir: Optional[str] = None
    ) -> str:
        """
        Create debug visualization of envelope features from self-contained CSV.

        Shows envelope time series color-coded by period:
        - Grey: Pre-stimulus
        - Blue: Stimulus
        - Red: Post-stimulus

        Args:
            csv_filepath: Path to self-contained envelope CSV
            output_dir: Directory to save plot (default: same as CSV)

        Returns:
            Path to saved HTML plot
        """
        # Load self-contained CSV
        df = pd.read_csv(csv_filepath)

        # Extract trial metadata from first row
        first_row = df.iloc[0]
        session_date = first_row["session_date"]
        stimulus_name = first_row["stimulus_name"]
        repetition_idx = int(first_row["repetition_idx"])
        trial_id = int(first_row["trial_id"])
        preprocessing_method = first_row["preprocessing_method"]

        # Get unique electrodes
        unique_electrodes = (
            df[["electrode_id", "electrode_name"]]
            .drop_duplicates()
            .sort_values("electrode_id")
        )

        # Track legend entries to avoid duplicates
        legend_added = {"grey": False, "blue": False, "red": False}

        # Create figure with subplots for each electrode
        n_electrodes = len(unique_electrodes)
        n_cols = 8  # Following repo pattern
        n_rows = int(np.ceil(n_electrodes / n_cols))

        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=[
                f"Ch {row['electrode_id']}" for _, row in unique_electrodes.iterrows()
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.05,
        )

        # Process each electrode
        for idx, (_, electrode_row) in enumerate(unique_electrodes.iterrows()):
            electrode_id = electrode_row["electrode_id"]
            row_idx = (idx // n_cols) + 1
            col_idx = (idx % n_cols) + 1

            # Get data for this electrode
            electrode_data = df[df["electrode_id"] == electrode_id].sort_values(
                "window_start_time"
            )

            # Extract time series
            times = electrode_data["window_start_time"].values
            envelope_values = electrode_data["envelope_power"].values
            periods = electrode_data["period"].values

            # Plot time series with color coding
            for i, (time_val, env_val, period) in enumerate(
                zip(times, envelope_values, periods)
            ):
                # Determine color based on period
                if period == "pre_stimulus":
                    color = "grey"
                    legend_name = "Pre-stimulus"
                elif period == "stimulus":
                    color = "blue"
                    legend_name = "Stimulus"
                else:  # post_stimulus
                    color = "red"
                    legend_name = "Post-stimulus"

                # Check if we should show this color in the legend
                show_legend = not legend_added[color]
                if show_legend:
                    legend_added[color] = True

                fig.add_trace(
                    go.Scatter(
                        x=[time_val],
                        y=[env_val],
                        mode="markers",
                        name=legend_name,
                        legendgroup=legend_name,
                        marker=dict(color=color, size=4),
                        showlegend=show_legend,
                        hovertemplate=f"<b>Ch {electrode_id}</b><br>"
                        + f"Time: {time_val:.3f}s<br>"
                        + f"Envelope: {env_val:.2f}<br>"
                        + f"Period: {period}<br>"
                        + "<extra></extra>",
                    ),
                    row=row_idx,
                    col=col_idx,
                )

        # Update layout following repo style
        power_unit = "log power" if self.log_transform else "power"
        fig.update_layout(
            title=dict(
                text=f"Envelope Features Debug Plot | {session_date} | {stimulus_name} Rep {repetition_idx} | Trial {trial_id} | {preprocessing_method}",
                font=dict(size=16),
                x=0.5,
            ),
            showlegend=True,
            legend=dict(
                x=1.02, y=0.5, xanchor="left", yanchor="middle", font=dict(size=12)
            ),
            height=max(600, n_rows * 150),
            width=1600,
            font=dict(size=8),
            margin=dict(t=100, b=60, l=50, r=120),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )

        # Update axes
        for i in range(n_rows):
            for j in range(n_cols):
                row_idx = i + 1
                col_idx = j + 1

                # Only show labels on bottom-left subplot
                if i == n_rows - 1 and j == 0:
                    fig.update_xaxes(title_text="Time (s)", row=row_idx, col=col_idx)
                    fig.update_yaxes(
                        title_text=f"Envelope, {power_unit}", row=row_idx, col=col_idx
                    )
                else:
                    fig.update_xaxes(showticklabels=False, row=row_idx, col=col_idx)
                    fig.update_yaxes(showticklabels=False, row=row_idx, col=col_idx)

        # Set output directory and filename
        if output_dir is None:
            output_dir = Path(csv_filepath).parent
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        # Create output filename
        csv_stem = Path(csv_filepath).stem
        html_file = output_dir / f"{csv_stem}_debug_plot.html"

        # Save plot
        fig.write_html(str(html_file))

        print(f"✅ Debug plot saved: {html_file}")
        return str(html_file)
