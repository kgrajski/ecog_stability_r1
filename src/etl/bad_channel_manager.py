"""
Bad channel detection and management for ECoG data.

This module provides systematic detection of problematic channels including:
- Constant/zero value channels
- Amplitude outlier channels
- Signal quality assessment
- Spatial neighbor imputation

Author: kag
Created: 2025-01-29
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.spatial_utils import get_spatial_neighbors


class BadChannelManager:
    """
    Systematic bad channel detection and management for ECoG signals.

    Detects problematic channels using multiple configurable criteria:
    - Constant values (near-zero standard deviation)
    - Amplitude outliers (extreme RMS values)
    - Zero signals (essentially no signal)

    Provides spatial neighbor imputation for bad channels:
    - Nearest neighbor interpolation
    - Distance-weighted interpolation
    """

    # Default detection configuration
    DEFAULT_CONFIG = {
        "constant_std_threshold": 1e-6,  # Standard deviation threshold for constant channels
        "amplitude_outlier_factor": 10.0,  # Factor above median RMS for outlier detection
        "zero_signal_threshold": 1e-9,  # Threshold for zero signal detection
        "enable_constant_detection": True,  # Enable constant value detection
        "enable_amplitude_detection": True,  # Enable amplitude outlier detection
        "enable_zero_detection": True,  # Enable zero signal detection
        # Imputation settings
        "enable_imputation": True,  # Enable bad channel imputation
        "imputation_method": "simple_average",  # Simple average of immediate neighbors
        "max_imputation_distance": 1,  # Maximum electrode distance for neighbors (immediate neighbors only)
        "min_neighbors_required": 2,  # Minimum neighbors needed for imputation
    }

    def __init__(self, detection_config: Optional[Dict] = None):
        """
        Initialize BadChannelManager with detection configuration.

        Args:
            detection_config: Dictionary with detection parameters (uses defaults if None)
        """
        self.config = self.DEFAULT_CONFIG.copy()
        if detection_config:
            self.config.update(detection_config)

    # ========================================================================
    # BAD CHANNEL DETECTION METHODS
    # ========================================================================

    def detect_bad_channels(
        self, signal_data: np.ndarray, channel_ids: List[int]
    ) -> Dict:
        """
        Detect bad channels in multi-channel signal data.

        Args:
            signal_data: Signal array of shape (n_channels, n_timepoints)
            channel_ids: List of channel IDs corresponding to signal rows

        Returns:
            Dictionary containing:
            - 'detected_channels': List of bad channel IDs
            - 'detection_details': Details for each detection method
            - 'summary': Summary statistics
        """
        if signal_data.shape[0] != len(channel_ids):
            raise ValueError(
                f"Signal shape {signal_data.shape} doesn't match channel count {len(channel_ids)}"
            )

        results = {"detected_channels": [], "detection_details": {}, "summary": {}}

        # Run constant value detection
        if self.config["enable_constant_detection"]:
            constant_channels = self._detect_constant_channels(signal_data, channel_ids)
            results["detection_details"]["constant_channels"] = constant_channels
            results["detected_channels"].extend(constant_channels["channel_ids"])

        # Run amplitude outlier detection
        if self.config["enable_amplitude_detection"]:
            amplitude_outliers = self._detect_amplitude_outliers(
                signal_data, channel_ids
            )
            results["detection_details"]["amplitude_outliers"] = amplitude_outliers
            results["detected_channels"].extend(amplitude_outliers["channel_ids"])

        # Run zero signal detection
        if self.config["enable_zero_detection"]:
            zero_channels = self._detect_zero_signals(signal_data, channel_ids)
            results["detection_details"]["zero_signals"] = zero_channels
            results["detected_channels"].extend(zero_channels["channel_ids"])

        # Remove duplicates and sort
        results["detected_channels"] = sorted(list(set(results["detected_channels"])))

        # Generate summary statistics
        results["summary"] = {
            "total_channels": len(channel_ids),
            "bad_channels_detected": len(results["detected_channels"]),
            "detection_rate": (
                len(results["detected_channels"]) / len(channel_ids)
                if channel_ids
                else 0.0
            ),
        }

        return results

    def _detect_constant_channels(
        self, signal_data: np.ndarray, channel_ids: List[int]
    ) -> Dict:
        """
        Detect channels with constant or near-constant values.

        Args:
            signal_data: Signal array of shape (n_channels, n_timepoints)
            channel_ids: List of channel IDs

        Returns:
            Dictionary with detected channel IDs and their standard deviations
        """
        threshold = self.config["constant_std_threshold"]
        detected_channels = []
        channel_details = {}

        for idx, ch_id in enumerate(channel_ids):
            # Skip channels that are already NaN (previously detected bad channels)
            if np.all(np.isnan(signal_data[idx, :])):
                continue

            # Calculate standard deviation for this channel
            channel_std = np.std(signal_data[idx, :])

            if channel_std < threshold:
                detected_channels.append(ch_id)
                channel_details[ch_id] = {
                    "std_dev": channel_std,
                    "mean_value": np.mean(signal_data[idx, :]),
                    "reason": "constant_value",
                }

        return {
            "channel_ids": detected_channels,
            "threshold_used": threshold,
            "channel_details": channel_details,
            "detection_method": "constant_channels",
        }

    def _detect_amplitude_outliers(
        self, signal_data: np.ndarray, channel_ids: List[int]
    ) -> Dict:
        """
        Detect channels with extreme amplitude values (outliers).

        Args:
            signal_data: Signal array of shape (n_channels, n_timepoints)
            channel_ids: List of channel IDs

        Returns:
            Dictionary with detected outlier channel IDs and their RMS values
        """
        outlier_factor = self.config["amplitude_outlier_factor"]
        detected_channels = []
        channel_details = {}

        # Calculate RMS for all channels (excluding NaN channels)
        rms_values = []
        valid_indices = []

        for idx, ch_id in enumerate(channel_ids):
            if not np.all(np.isnan(signal_data[idx, :])):
                rms_value = np.sqrt(np.mean(signal_data[idx, :] ** 2))
                rms_values.append(rms_value)
                valid_indices.append((idx, ch_id))

        if len(rms_values) == 0:
            return {
                "channel_ids": [],
                "threshold_used": None,
                "channel_details": {},
                "detection_method": "amplitude_outliers",
                "median_rms": None,
            }

        # Calculate median RMS and outlier threshold
        median_rms = np.median(rms_values)
        threshold = median_rms * outlier_factor

        # Detect outliers
        for (idx, ch_id), rms_value in zip(valid_indices, rms_values):
            if rms_value > threshold:
                detected_channels.append(ch_id)
                channel_details[ch_id] = {
                    "rms_value": rms_value,
                    "median_rms": median_rms,
                    "outlier_factor": rms_value / median_rms,
                    "reason": "amplitude_outlier",
                }

        return {
            "channel_ids": detected_channels,
            "threshold_used": threshold,
            "channel_details": channel_details,
            "detection_method": "amplitude_outliers",
            "median_rms": median_rms,
        }

    def _detect_zero_signals(
        self, signal_data: np.ndarray, channel_ids: List[int]
    ) -> Dict:
        """
        Detect channels with essentially zero signal (very low maximum amplitude).

        Args:
            signal_data: Signal array of shape (n_channels, n_timepoints)
            channel_ids: List of channel IDs

        Returns:
            Dictionary with detected zero signal channel IDs
        """
        threshold = self.config["zero_signal_threshold"]
        detected_channels = []
        channel_details = {}

        for idx, ch_id in enumerate(channel_ids):
            # Skip channels that are already NaN
            if np.all(np.isnan(signal_data[idx, :])):
                continue

            # Calculate maximum absolute amplitude
            max_amplitude = np.max(np.abs(signal_data[idx, :]))

            if max_amplitude < threshold:
                detected_channels.append(ch_id)
                channel_details[ch_id] = {
                    "max_amplitude": max_amplitude,
                    "reason": "zero_signal",
                }

        return {
            "channel_ids": detected_channels,
            "threshold_used": threshold,
            "channel_details": channel_details,
            "detection_method": "zero_signals",
        }

    def generate_detection_report(
        self, session_date: str, results: Dict, db_bad_channels: List[int] = None
    ) -> str:
        """
        Generate a focused detection report comparing detected vs database bad channels.

        Args:
            session_date: Session identifier
            results: Detection results from detect_bad_channels()
            db_bad_channels: Bad channels from database

        Returns:
            Formatted string report focused on differences from expectations
        """
        if db_bad_channels is None:
            db_bad_channels = []

        detected_channels = results["detected_channels"]
        new_bad_channels = [ch for ch in detected_channels if ch not in db_bad_channels]

        lines = []
        lines.append(f"Bad Channel Analysis - {session_date}")
        lines.append("=" * 40)

        lines.append(
            f"Database flagged: {len(db_bad_channels)} channels {db_bad_channels if db_bad_channels else '(none)'}"
        )
        lines.append(
            f"Additional detected: {len(new_bad_channels)} channels {new_bad_channels if new_bad_channels else '(none)'}"
        )

        if len(new_bad_channels) == 0:
            lines.append("✅ No additional bad channels found - database was accurate")
        else:
            lines.append(
                f"⚠️  Found {len(new_bad_channels)} unexpected bad channels: {new_bad_channels}"
            )

            # Brief explanation of what made them bad
            for ch_id in new_bad_channels:
                reasons = []
                details = results["detection_details"]

                if (
                    "constant_channels" in details
                    and ch_id in details["constant_channels"]["channel_ids"]
                ):
                    reasons.append("constant")
                if (
                    "amplitude_outliers" in details
                    and ch_id in details["amplitude_outliers"]["channel_ids"]
                ):
                    reasons.append("outlier")
                if (
                    "zero_signals" in details
                    and ch_id in details["zero_signals"]["channel_ids"]
                ):
                    reasons.append("zero")

                lines.append(f"   Ch{ch_id}: {', '.join(reasons)}")

        return "\n".join(lines)

    # ========================================================================
    # SPATIAL NEIGHBOR IMPUTATION METHODS
    # ========================================================================

    def _impute_simple_average(
        self, bad_channel_signal: np.ndarray, neighbor_signals: List[np.ndarray]
    ) -> np.ndarray:
        """
        Impute using simple average of all neighbor signals.

        Args:
            bad_channel_signal: Original signal (with NaNs)
            neighbor_signals: List of neighbor signals

        Returns:
            Imputed signal array
        """
        if len(neighbor_signals) == 0:
            return bad_channel_signal  # No neighbors available

        # Average all neighbor signals
        neighbor_array = np.array(
            neighbor_signals
        )  # Shape: (n_neighbors, n_timepoints)
        imputed_signal = np.mean(neighbor_array, axis=0)

        # Only replace NaN values, keep any existing valid data
        nan_mask = np.isnan(bad_channel_signal)
        bad_channel_signal[nan_mask] = imputed_signal[nan_mask]

        return bad_channel_signal

    def impute_bad_channels(
        self,
        signal_data: np.ndarray,
        channel_ids: List[int],
        bad_channel_ids: List[int],
    ) -> Tuple[np.ndarray, Dict]:
        """
        Impute bad channels using spatial neighbor interpolation.

        Args:
            signal_data: Signal array of shape (n_channels, n_timepoints)
            channel_ids: List of channel IDs corresponding to signal rows
            bad_channel_ids: List of bad channel IDs to impute

        Returns:
            Tuple of (imputed_signal_data, imputation_report)
        """
        if (
            not self.config["enable_imputation"]
            or self.config["imputation_method"] == "none"
        ):
            return signal_data.copy(), {"imputed_channels": [], "method": "none"}

        imputed_data = signal_data.copy()
        imputation_report = {
            "imputed_channels": [],
            "failed_channels": [],
            "method": self.config["imputation_method"],
            "details": {},
        }

        for bad_ch_id in bad_channel_ids:
            if bad_ch_id not in channel_ids:
                continue  # Channel not in this trial's data

            bad_ch_idx = channel_ids.index(bad_ch_id)

            # Find spatial neighbors (using physical distance to respect grid separation)
            max_distance = self.config["max_imputation_distance"]
            neighbors = get_spatial_neighbors(
                bad_ch_id, channel_ids, max_distance, "physical"
            )

            # Filter to good channels only (not NaN and not in bad list)
            good_neighbors = []
            good_distances = []

            for neighbor_id, distance in neighbors:
                neighbor_idx = channel_ids.index(neighbor_id)
                neighbor_signal = imputed_data[neighbor_idx, :]

                # Skip if neighbor is also bad or all NaN
                if neighbor_id in bad_channel_ids or np.all(np.isnan(neighbor_signal)):
                    continue

                good_neighbors.append(neighbor_signal)
                good_distances.append(distance)

            # Check if we have enough neighbors
            min_neighbors = self.config["min_neighbors_required"]
            if len(good_neighbors) < min_neighbors:
                imputation_report["failed_channels"].append(bad_ch_id)
                imputation_report["details"][bad_ch_id] = {
                    "reason": "insufficient_neighbors",
                    "neighbors_found": len(good_neighbors),
                    "neighbors_required": min_neighbors,
                }
                continue

            # Perform imputation
            original_signal = imputed_data[bad_ch_idx, :].copy()

            if self.config["imputation_method"] == "simple_average":
                imputed_signal = self._impute_simple_average(
                    original_signal, good_neighbors
                )
            else:
                imputation_report["failed_channels"].append(bad_ch_id)
                imputation_report["details"][bad_ch_id] = {
                    "reason": "unknown_method",
                    "method": self.config["imputation_method"],
                }
                continue

            # Update the signal data
            imputed_data[bad_ch_idx, :] = imputed_signal

            # Record successful imputation
            imputation_report["imputed_channels"].append(bad_ch_id)
            imputation_report["details"][bad_ch_id] = {
                "neighbors_used": len(good_neighbors),
                "neighbor_distances": good_distances[: len(good_neighbors)],
                "neighbor_ids": [neighbors[i][0] for i in range(len(good_neighbors))],
            }

        return imputed_data, imputation_report

    def generate_imputation_report(
        self, session_date: str, imputation_results: Dict, total_bad_channels: int
    ) -> str:
        """
        Generate a focused imputation report on success/failure rates.

        Args:
            session_date: Session identifier
            imputation_results: Results from impute_bad_channels()
            total_bad_channels: Total number of bad channels that needed imputation

        Returns:
            Formatted string report focused on imputation success
        """
        method = imputation_results["method"]
        imputed = imputation_results["imputed_channels"]
        failed = imputation_results["failed_channels"]

        lines = []
        lines.append(f"Imputation Results - {session_date}")
        lines.append("=" * 35)

        if method == "none":
            lines.append("📝 Imputation disabled - bad channels remain as NaN")
            return "\n".join(lines)

        lines.append(f"Bad channels requiring imputation: {total_bad_channels}")
        lines.append(f"Successfully imputed: {len(imputed)}")
        lines.append(f"Failed imputation: {len(failed)}")

        if len(failed) == 0:
            lines.append("✅ All bad channels successfully imputed")
        else:
            lines.append(f"⚠️  {len(failed)} channels could not be imputed: {failed}")

            # Brief explanation of failures
            for ch_id in failed:
                details = imputation_results["details"][ch_id]
                reason = details["reason"]
                if reason == "insufficient_neighbors":
                    lines.append(
                        f"   Ch{ch_id}: insufficient neighbors ({details['neighbors_found']}/{details['neighbors_required']})"
                    )
                else:
                    lines.append(f"   Ch{ch_id}: {reason}")

        return "\n".join(lines)
