"""
High-gamma preprocessor implementation for ECoG speech data.

This module implements the preprocessing pipeline used in Angrick et al.:
- Band-pass filtering (70-170Hz) to extract high-gamma activity
- Notch filtering (120Hz) to remove power line harmonic
- Optional zero-mean centering

This preprocessor focuses on the high-gamma frequency band that is most
relevant for speech production and perception in ECoG studies.

Author: kag
Created: 2025-01-14
"""

from typing import Tuple

import numpy as np
from scipy import signal

from src.etl.preprocessors.base_preprocessor import (
    BasePreprocessor,
    register_preprocessor,
)


@register_preprocessor("high_gamma")
class HighGammaPreprocessor(BasePreprocessor):
    """
    High-gamma preprocessor for ECoG speech data.

    This preprocessor implements the standard high-gamma extraction pipeline:
    1. Optional zero-mean centering
    2. Band-pass filtering (70-170Hz) to extract high-gamma activity
    3. Notch filtering (120Hz) to remove power line interference

    This approach follows Angrick et al. and other ECoG speech studies.
    """

    def __init__(
        self,
        apply_zero_mean: bool = True,
        bandpass_low: float = 70.0,
        bandpass_high: float = 170.0,
        bandpass_order: int = 4,
        enable_notch_120hz: bool = True,
        notch_bandwidth: float = 4.0,
        notch_order: int = 4,
        **kwargs,
    ):
        """
        Initialize HighGammaPreprocessor.

        Args:
            apply_zero_mean: Whether to apply zero-mean centering
            bandpass_low: Low cutoff frequency for band-pass filter (Hz)
            bandpass_high: High cutoff frequency for band-pass filter (Hz)
            bandpass_order: Order of band-pass Butterworth filter
            enable_notch_120hz: Whether to enable 120Hz notch filter
            notch_bandwidth: Total bandwidth of notch filter (Hz)
            notch_order: Order of notch Butterworth filter
            **kwargs: Additional configuration parameters
        """
        super().__init__(
            apply_zero_mean=apply_zero_mean,
            bandpass_low=bandpass_low,
            bandpass_high=bandpass_high,
            bandpass_order=bandpass_order,
            enable_notch_120hz=enable_notch_120hz,
            notch_bandwidth=notch_bandwidth,
            notch_order=notch_order,
            **kwargs,
        )

        # Store configuration
        self.apply_zero_mean = apply_zero_mean
        self.bandpass_low = bandpass_low
        self.bandpass_high = bandpass_high
        self.bandpass_order = bandpass_order
        self.enable_notch_120hz = enable_notch_120hz
        self.notch_bandwidth = notch_bandwidth
        self.notch_order = notch_order

        # Filter coefficients will be computed during first call
        self._bandpass_sos = None
        self._notch_sos = None
        self._filters_initialized = False

    def preprocess(
        self, signal_data: np.ndarray, sampling_rate: int = 1000
    ) -> np.ndarray:
        """
        Apply high-gamma preprocessing to signal data.

        Args:
            signal_data: 1D numpy array of signal data
            sampling_rate: Sampling rate in Hz

        Returns:
            Preprocessed 1D numpy array of same length as input
        """
        # Initialize filters if not already done
        if not self._filters_initialized:
            self._initialize_filters(sampling_rate)

        processed_signal = signal_data.copy().astype(np.float64)

        # Step 1: Apply zero-mean centering if requested
        if self.apply_zero_mean:
            processed_signal = self._apply_zero_mean(processed_signal)

        # Step 2: Apply band-pass filter (70-170Hz)
        if self._bandpass_sos is not None:
            try:
                processed_signal = signal.sosfiltfilt(
                    self._bandpass_sos, processed_signal
                )
            except Exception as e:
                print(
                    f"Warning: Band-pass filter failed: {e}. Skipping band-pass filtering."
                )

        # Step 3: Apply 120Hz notch filter
        if self.enable_notch_120hz and self._notch_sos is not None:
            try:
                processed_signal = signal.sosfiltfilt(self._notch_sos, processed_signal)
            except Exception as e:
                print(
                    f"Warning: 120Hz notch filter failed: {e}. Skipping notch filtering."
                )

        return processed_signal

    def _initialize_filters(self, sampling_rate: int) -> None:
        """
        Initialize filter coefficients for given sampling rate.

        Args:
            sampling_rate: Sampling rate in Hz
        """
        nyquist_freq = sampling_rate / 2

        # Initialize band-pass filter (70-170Hz)
        low_normalized = self.bandpass_low / nyquist_freq
        high_normalized = self.bandpass_high / nyquist_freq

        # Validate band-pass frequency range
        if low_normalized <= 0 or high_normalized >= 1.0:
            print(
                f"Warning: Band-pass filter range {self.bandpass_low}-{self.bandpass_high} Hz "
                f"is outside valid range for sampling rate {sampling_rate} Hz. "
                f"Skipping band-pass filtering."
            )
            self._bandpass_sos = None
        else:
            try:
                self._bandpass_sos = signal.butter(
                    self.bandpass_order,
                    [low_normalized, high_normalized],
                    btype="bandpass",
                    output="sos",
                )

                if self._check_filter_stability(self._bandpass_sos):
                    print(
                        f"✅ Initialized {self.bandpass_order}th-order band-pass filter: "
                        f"{self.bandpass_low}-{self.bandpass_high} Hz"
                    )
                else:
                    print(
                        "Warning: Unstable band-pass filter. Skipping band-pass filtering."
                    )
                    self._bandpass_sos = None

            except Exception as e:
                print(
                    f"Warning: Failed to design band-pass filter: {e}. "
                    f"Skipping band-pass filtering."
                )
                self._bandpass_sos = None

        # Initialize 120Hz notch filter
        if self.enable_notch_120hz:
            notch_freq = 120.0
            half_bandwidth = self.notch_bandwidth / 2
            low_freq = notch_freq - half_bandwidth
            high_freq = notch_freq + half_bandwidth

            low_notch_normalized = low_freq / nyquist_freq
            high_notch_normalized = high_freq / nyquist_freq

            # Validate notch frequency range
            if low_notch_normalized <= 0 or high_notch_normalized >= 1.0:
                print(
                    f"Warning: 120Hz notch filter with bandwidth {self.notch_bandwidth} Hz "
                    f"is outside valid range for sampling rate {sampling_rate} Hz. "
                    f"Skipping notch filtering."
                )
                self._notch_sos = None
            else:
                try:
                    self._notch_sos = signal.butter(
                        self.notch_order,
                        [low_notch_normalized, high_notch_normalized],
                        btype="bandstop",
                        output="sos",
                    )

                    if self._check_filter_stability(self._notch_sos):
                        print(
                            f"✅ Initialized {self.notch_order}th-order notch filter: "
                            f"120 Hz ± {half_bandwidth} Hz"
                        )
                    else:
                        print(
                            "Warning: Unstable 120Hz notch filter. Skipping notch filtering."
                        )
                        self._notch_sos = None

                except Exception as e:
                    print(
                        f"Warning: Failed to design 120Hz notch filter: {e}. "
                        f"Skipping notch filtering."
                    )
                    self._notch_sos = None
        else:
            self._notch_sos = None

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

    def _apply_zero_mean(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply zero-mean centering to remove DC component.

        Args:
            signal_data: Input signal data

        Returns:
            Zero-mean centered signal
        """
        return signal_data - np.mean(signal_data)

    def get_frequency_response(
        self, sampling_rate: int = 1000, n_points: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute frequency response of the combined preprocessing filters.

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

        # Apply band-pass filter response
        if self._bandpass_sos is not None:
            _, h_bandpass = signal.sosfreqz(
                self._bandpass_sos, worN=frequencies, fs=sampling_rate
            )
            total_response *= h_bandpass

        # Apply notch filter response
        if self._notch_sos is not None:
            _, h_notch = signal.sosfreqz(
                self._notch_sos, worN=frequencies, fs=sampling_rate
            )
            total_response *= h_notch

        # Return magnitude response
        magnitude_response = np.abs(total_response)

        return frequencies, magnitude_response

    def get_description(self) -> str:
        """Get description of the high-gamma preprocessing method."""
        steps = []

        if self.apply_zero_mean:
            steps.append("zero-mean")

        steps.append(
            f"{self.bandpass_order}th-order band-pass ({self.bandpass_low}-{self.bandpass_high} Hz)"
        )

        if self.enable_notch_120hz:
            steps.append(
                f"{self.notch_order}th-order notch at 120 Hz (±{self.notch_bandwidth/2:.1f} Hz)"
            )

        return f"HighGammaPreprocessor: {', '.join(steps)}"
