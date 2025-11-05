"""
Notch filter preprocessor implementation.

This module implements cascade notch filtering to remove power line interference:
- 60Hz fundamental frequency
- 120Hz first harmonic
- 4th-order Butterworth notch filters
- Configurable notch frequencies and bandwidths

Author: kag
Created: 2025-01-14
"""

from typing import List, Tuple

import numpy as np
from scipy import signal

from src.etl.preprocessors.base_preprocessor import (
    BasePreprocessor,
    register_preprocessor,
)


@register_preprocessor("notch")
class NotchFilterPreprocessor(BasePreprocessor):
    """
    Notch filter preprocessor for removing power line interference.

    This preprocessor applies cascade notch filters to remove specific
    frequency components (typically 60Hz and 120Hz power line noise).
    Each notch is implemented as a 4th-order Butterworth band-stop filter.
    """

    def __init__(
        self,
        notch_frequencies: List[float] = [60.0, 120.0],
        notch_bandwidth: float = 4.0,
        filter_order: int = 4,
        enable_60hz: bool = True,
        enable_120hz: bool = True,
        apply_zero_mean: bool = True,
        **kwargs,
    ):
        """
        Initialize NotchFilterPreprocessor.

        Args:
            notch_frequencies: List of frequencies to notch out (Hz)
            notch_bandwidth: Total bandwidth of each notch (Hz), centered on notch frequency
            filter_order: Order of each Butterworth notch filter
            enable_60hz: Whether to enable 60Hz notch filter
            enable_120hz: Whether to enable 120Hz notch filter
            apply_zero_mean: Whether to apply zero-mean centering before notch filtering
            **kwargs: Additional configuration parameters
        """
        super().__init__(
            notch_frequencies=notch_frequencies,
            notch_bandwidth=notch_bandwidth,
            filter_order=filter_order,
            enable_60hz=enable_60hz,
            enable_120hz=enable_120hz,
            apply_zero_mean=apply_zero_mean,
            **kwargs,
        )

        # Store configuration
        self.notch_frequencies = notch_frequencies
        self.notch_bandwidth = notch_bandwidth
        self.filter_order = filter_order
        self.enable_60hz = enable_60hz
        self.enable_120hz = enable_120hz
        self.apply_zero_mean = apply_zero_mean

        # Filter coefficients will be computed during first call
        self._filter_coefficients = {}
        self._filters_initialized = False

    def preprocess(
        self, signal_data: np.ndarray, sampling_rate: int = 1000
    ) -> np.ndarray:
        """
        Apply cascade notch filtering to signal data.

        Args:
            signal_data: 1D numpy array of signal data
            sampling_rate: Sampling rate in Hz

        Returns:
            Notch-filtered 1D numpy array of same length as input
        """
        # Initialize filters if not already done
        if not self._filters_initialized:
            self._initialize_filters(sampling_rate)

        processed_signal = signal_data.copy().astype(np.float64)

        # Step 1: Apply zero-mean centering if requested
        if self.apply_zero_mean:
            processed_signal = self._apply_zero_mean(processed_signal)

        # Step 2: Apply each notch filter in cascade
        for freq, (sos, enabled) in self._filter_coefficients.items():
            if enabled and sos is not None:
                try:
                    # Apply notch filter using SOS format for numerical stability
                    processed_signal = signal.sosfiltfilt(sos, processed_signal)
                except Exception as e:
                    print(
                        f"Warning: Notch filter at {freq} Hz failed: {e}. "
                        f"Skipping this filter."
                    )
                    continue

        return processed_signal

    def _initialize_filters(self, sampling_rate: int) -> None:
        """
        Initialize notch filter coefficients for given sampling rate.

        Args:
            sampling_rate: Sampling rate in Hz
        """
        self._filter_coefficients = {}
        nyquist_freq = sampling_rate / 2

        # Process each configured notch frequency
        active_frequencies = []
        if self.enable_60hz and 60.0 in self.notch_frequencies:
            active_frequencies.append(60.0)
        if self.enable_120hz and 120.0 in self.notch_frequencies:
            active_frequencies.append(120.0)

        for notch_freq in active_frequencies:
            # Calculate notch filter band edges
            half_bandwidth = self.notch_bandwidth / 2
            low_freq = notch_freq - half_bandwidth
            high_freq = notch_freq + half_bandwidth

            # Normalize frequencies to Nyquist frequency
            low_normalized = low_freq / nyquist_freq
            high_normalized = high_freq / nyquist_freq

            # Validate frequency range
            if low_normalized <= 0 or high_normalized >= 1.0:
                print(
                    f"Warning: Notch filter at {notch_freq} Hz with bandwidth "
                    f"{self.notch_bandwidth} Hz is outside valid range for "
                    f"sampling rate {sampling_rate} Hz. Skipping this filter."
                )
                self._filter_coefficients[notch_freq] = (None, True)
                continue

            try:
                # Design 4th-order Butterworth band-stop (notch) filter
                # Using SOS (second-order sections) format for numerical stability
                sos = signal.butter(
                    self.filter_order,
                    [low_normalized, high_normalized],
                    btype="bandstop",
                    output="sos",
                )

                # Verify filter stability
                if self._check_filter_stability(sos):
                    enabled = (notch_freq == 60.0 and self.enable_60hz) or (
                        notch_freq == 120.0 and self.enable_120hz
                    )
                    self._filter_coefficients[notch_freq] = (sos, enabled)
                    print(
                        f"✅ Initialized {self.filter_order}th-order notch filter: "
                        f"{notch_freq} Hz ± {half_bandwidth} Hz "
                        f"({'enabled' if enabled else 'disabled'})"
                    )
                else:
                    print(
                        f"Warning: Unstable notch filter at {notch_freq} Hz. "
                        f"Skipping this filter."
                    )
                    self._filter_coefficients[notch_freq] = (None, True)

            except Exception as e:
                print(
                    f"Warning: Failed to design notch filter at {notch_freq} Hz: {e}. "
                    f"Skipping this filter."
                )
                self._filter_coefficients[notch_freq] = (None, True)

        self._filters_initialized = True

    def _check_filter_stability(self, sos: np.ndarray) -> bool:
        """
        Check if the filter is stable by verifying poles are inside unit circle.

        Args:
            sos: Second-order sections filter coefficients

        Returns:
            True if filter is stable, False otherwise
        """
        try:
            # Convert SOS to transfer function to get poles
            b, a = signal.sos2tf(sos)
            poles = np.roots(a)

            # Check if all poles are inside unit circle
            pole_magnitudes = np.abs(poles)
            is_stable = np.all(pole_magnitudes < 1.0)

            return is_stable

        except Exception:
            # If pole analysis fails, assume unstable
            return False

    def get_frequency_response(
        self, sampling_rate: int = 1000, n_points: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute frequency response of the cascade notch filter.

        Args:
            sampling_rate: Sampling rate in Hz
            n_points: Number of frequency points to compute

        Returns:
            Tuple of (frequencies, magnitude_response) in Hz and linear scale
        """
        if not self._filters_initialized:
            self._initialize_filters(sampling_rate)

        # Frequency vector
        frequencies = np.linspace(0, sampling_rate / 2, n_points)

        # Initialize with unity response
        total_response = np.ones(n_points, dtype=complex)

        # Multiply responses of all active filters
        for freq, (sos, enabled) in self._filter_coefficients.items():
            if enabled and sos is not None:
                _, h = signal.sosfreqz(sos, worN=frequencies, fs=sampling_rate)
                total_response *= h

        # Return magnitude response
        magnitude_response = np.abs(total_response)

        return frequencies, magnitude_response

    def _apply_zero_mean(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply zero-mean centering to remove DC component.

        Args:
            signal_data: Input signal data

        Returns:
            Zero-mean centered signal
        """
        return signal_data - np.mean(signal_data)

    def get_description(self) -> str:
        """Get description of the notch filter preprocessing method."""
        steps = []

        if self.apply_zero_mean:
            steps.append("zero-mean")

        active_filters = []
        if self.enable_60hz:
            active_filters.append("60Hz")
        if self.enable_120hz:
            active_filters.append("120Hz")

        if active_filters:
            filter_desc = ", ".join(active_filters)
            steps.append(
                f"{self.filter_order}th-order notch at {filter_desc} (±{self.notch_bandwidth/2:.1f} Hz)"
            )

        if not steps:
            return "NotchFilterPreprocessor (no operations enabled)"

        return f"NotchFilterPreprocessor: {', '.join(steps)}"
