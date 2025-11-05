"""
Basic signal preprocessor implementation.

This module implements basic signal preprocessing including:
- Zero-mean centering
- Basic time-domain filtering
- Simple outlier handling

Author: kag
Created: 2025-01-13
"""

import numpy as np
from scipy import signal

from src.etl.preprocessors.base_preprocessor import (
    BasePreprocessor,
    register_preprocessor,
)


@register_preprocessor("basic")
class BasicPreprocessor(BasePreprocessor):
    """
    Basic signal preprocessing with zero-mean and optional filtering.

    This preprocessor performs:
    1. Zero-mean centering (removes DC component)
    2. Optional high-pass filtering to remove low-frequency drift
    3. Optional outlier clipping
    """

    def __init__(
        self,
        apply_zero_mean: bool = True,
        apply_highpass: bool = True,
        highpass_freq: float = 1.0,
        apply_outlier_clipping: bool = False,
        outlier_std_threshold: float = 5.0,
        **kwargs,
    ):
        """
        Initialize BasicPreprocessor.

        Args:
            apply_zero_mean: Whether to apply zero-mean centering
            apply_highpass: Whether to apply high-pass filtering
            highpass_freq: High-pass filter cutoff frequency in Hz
            apply_outlier_clipping: Whether to clip extreme outliers
            outlier_std_threshold: Number of standard deviations for outlier threshold
            **kwargs: Additional configuration parameters
        """
        super().__init__(
            apply_zero_mean=apply_zero_mean,
            apply_highpass=apply_highpass,
            highpass_freq=highpass_freq,
            apply_outlier_clipping=apply_outlier_clipping,
            outlier_std_threshold=outlier_std_threshold,
            **kwargs,
        )

        self.apply_zero_mean = apply_zero_mean
        self.apply_highpass = apply_highpass
        self.highpass_freq = highpass_freq
        self.apply_outlier_clipping = apply_outlier_clipping
        self.outlier_std_threshold = outlier_std_threshold

    def preprocess(
        self, signal_data: np.ndarray, sampling_rate: int = 1000
    ) -> np.ndarray:
        """
        Apply basic preprocessing to signal data.

        Args:
            signal_data: 1D numpy array of signal data
            sampling_rate: Sampling rate in Hz

        Returns:
            Preprocessed 1D numpy array of same length as input
        """
        processed_signal = signal_data.copy().astype(np.float64)

        # Step 1: Zero-mean centering
        if self.apply_zero_mean:
            processed_signal = self._apply_zero_mean(processed_signal)

        # Step 2: High-pass filtering
        if self.apply_highpass:
            processed_signal = self._apply_highpass_filter(
                processed_signal, sampling_rate
            )

        # Step 3: Outlier clipping
        if self.apply_outlier_clipping:
            processed_signal = self._apply_outlier_clipping(processed_signal)

        return processed_signal

    def _apply_zero_mean(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply zero-mean centering to remove DC component.

        Args:
            signal_data: Input signal data

        Returns:
            Zero-mean centered signal
        """
        return signal_data - np.mean(signal_data)

    def _apply_highpass_filter(
        self, signal_data: np.ndarray, sampling_rate: int
    ) -> np.ndarray:
        """
        Apply high-pass filter to remove low-frequency drift.

        Args:
            signal_data: Input signal data
            sampling_rate: Sampling rate in Hz

        Returns:
            High-pass filtered signal
        """
        # Design 4th-order Butterworth high-pass filter
        nyquist_freq = sampling_rate / 2
        normalized_cutoff = self.highpass_freq / nyquist_freq

        # Ensure cutoff frequency is valid
        if normalized_cutoff >= 1.0:
            print(
                f"Warning: High-pass cutoff {self.highpass_freq} Hz is too high "
                f"for sampling rate {sampling_rate} Hz. Skipping filtering."
            )
            return signal_data

        try:
            b, a = signal.butter(4, normalized_cutoff, btype="high")

            # Apply filter using filtfilt to avoid phase distortion
            filtered_signal = signal.filtfilt(b, a, signal_data)

            return filtered_signal

        except Exception as e:
            print(
                f"Warning: High-pass filtering failed: {e}. "
                f"Returning original signal."
            )
            return signal_data

    def _apply_outlier_clipping(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Clip extreme outliers based on standard deviation threshold.

        Args:
            signal_data: Input signal data

        Returns:
            Signal with outliers clipped
        """
        mean_val = np.mean(signal_data)
        std_val = np.std(signal_data)

        threshold = self.outlier_std_threshold * std_val
        lower_bound = mean_val - threshold
        upper_bound = mean_val + threshold

        clipped_signal = np.clip(signal_data, lower_bound, upper_bound)

        return clipped_signal

    def get_description(self) -> str:
        """Get description of the basic preprocessing method."""
        steps = []
        if self.apply_zero_mean:
            steps.append("zero-mean")
        if self.apply_highpass:
            steps.append(f"high-pass ({self.highpass_freq} Hz)")
        if self.apply_outlier_clipping:
            steps.append(f"outlier clipping ({self.outlier_std_threshold} std)")

        if not steps:
            return "BasicPreprocessor (no operations enabled)"

        return f"BasicPreprocessor: {', '.join(steps)}"
