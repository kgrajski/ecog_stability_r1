#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trial Data Visualizer

Creates comprehensive trial visualizations from processed envelope CSV data.

Classes:
    TrialDataVisualizer: Main visualization class for creating 2x2 subplot visualizations

Author: kag
Created: 2025-01-27 (Refactored from 02-kag-visualize-trial-data.py)
"""

import gzip
import os
import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import curve_fit

from src.etl.trial_data import TrialData
from src.utils.correlation_utils import fisher_z_transform, inverse_fisher_z_transform
from src.utils.spatial_utils import (
    calculate_logical_distance,
    create_spatially_ordered_pairs,
    electrode_to_grid_position,
    electrode_to_logical_position,
)

from .professional_theme import ProfessionalTheme


class TrialDataVisualizer:
    """Creates comprehensive trial visualizations from processed envelope CSV data."""

    def __init__(
        self,
        processed_dir: str,
        enable_compression: bool = True,
        compression_level: int = 6,
        output_dir_name: str = None,
    ):
        """
        Initialize visualizer.

        Args:
            processed_dir: Directory containing processed envelope CSV files
            enable_compression: Whether to compress HTML files with gzip (default: True)
            compression_level: Gzip compression level 1-9 (default: 6, good balance of speed/size)
            output_dir_name: Custom output directory name (if None, auto-detects from processed_dir)
        """
        self.processed_dir = Path(processed_dir)
        
        # Use consistent generic output directory name
        if output_dir_name is None:
            output_dir_name = "trial_visualizations"
        
        # Create output directory at same level as feature data folder
        self.output_dir = self.processed_dir.parent / output_dir_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Compression settings
        self.enable_compression = enable_compression
        self.compression_level = compression_level

        print(f"Output directory: {self.output_dir}")
        if enable_compression:
            print(f"HTML compression: enabled (level {compression_level})")
        else:
            print("HTML compression: disabled")

    def _save_html_with_compression(self, fig: go.Figure, output_path: Path) -> None:
        """
        Save plotly figure as HTML with optional gzip compression and optimization.

        Args:
            fig: Plotly figure to save
            output_path: Path to save file (without .gz extension)
        """
        # Plotly optimization settings for smaller file sizes
        html_config = {
            "include_plotlyjs": "cdn",  # Use CDN instead of embedding full plotly.js (~3MB savings)
            "div_id": None,  # Use auto-generated div ID
            "config": {
                "displayModeBar": True,
                "modeBarButtonsToRemove": [
                    "lasso2d",
                    "select2d",
                ],  # Remove unused tools
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": "plot",
                    "scale": 2,
                },
            },
        }

        if self.enable_compression:
            # Save as compressed .html.gz file
            compressed_path = output_path.with_suffix(output_path.suffix + ".gz")

            # Generate HTML content
            html_content = fig.to_html(**html_config)

            # Compress and save
            with gzip.open(
                compressed_path,
                "wt",
                compresslevel=self.compression_level,
                encoding="utf-8",
            ) as f:
                f.write(html_content)

            # Report compression ratio
            original_size = len(html_content.encode("utf-8"))
            compressed_size = compressed_path.stat().st_size
            ratio = (1 - compressed_size / original_size) * 100

            print(f"    Saved (compressed {ratio:.1f}%): {compressed_path.name}")
        else:
            # Save as regular HTML file
            fig.write_html(str(output_path), **html_config)
            print(f"    Saved: {output_path.name}")

    @staticmethod
    def _parse_csv_filename(csv_file: Path) -> Optional[dict]:
        """
        Parse CSV filename to extract trial metadata.

        Uses the same format as TrialData.generate_filename() for consistency.
        Expected format: {session_date}_{task}_{block_id}_{stimulus_name}_rep{repetition_idx}_trial{trial_id}_{feature_type}_{preprocessing_method}.csv

        Args:
            csv_file: Path to the CSV file

        Returns:
            Dictionary with parsed metadata or None if parsing fails
        """
        try:
            name_parts = csv_file.stem.split("_")

            # New format: YYYY_MM_DD_TASK_BLOCKID_STIMULUS_repN_trialN_FEATURE[_TYPE]_PREPROCESSING[_METHOD]
            # Legacy format: YYYY_MM_DD_STIMULUS_repN_trialN_FEATURE[_TYPE]_PREPROCESSING[_METHOD]
            
            if len(name_parts) >= 10:  # New format with task and block_id
                session_date = f"{name_parts[0]}_{name_parts[1]}_{name_parts[2]}"
                task = name_parts[3]
                block_id = name_parts[4]
                stimulus_name = name_parts[5]
                rep_str = name_parts[6]  # "rep0", "rep1", etc.
                trial_str = name_parts[7]  # "trial0", "trial1", etc.
                
                # Known preprocessing methods (with underscores)
                known_preprocessing = ["high_gamma", "raw", "basic", "notch"]

                # Find where preprocessing method starts by checking known patterns
                preprocessing_method = None
                feature_type = None

                # Try to match known preprocessing methods starting from the end
                for i in range(len(name_parts) - 1, 7, -1):  # Work backwards from the end
                    for method in known_preprocessing:
                        method_parts = method.split("_")
                        if i + len(method_parts) == len(name_parts):
                            candidate = "_".join(name_parts[i:])
                            if candidate == method:
                                preprocessing_method = candidate
                                feature_type = "_".join(name_parts[8:i])
                                break
                    if preprocessing_method:
                        break

                # Fallback: assume last part is preprocessing (for single-word methods)
                if not preprocessing_method:
                    preprocessing_method = name_parts[-1]
                    feature_type = "_".join(name_parts[8:-1])

            elif len(name_parts) >= 8:  # Legacy format (backward compatibility)
                session_date = f"{name_parts[0]}_{name_parts[1]}_{name_parts[2]}"
                task = "SRT"  # Default for legacy files
                block_id = "01"  # Default for legacy files
                stimulus_name = name_parts[3]
                rep_str = name_parts[4]  # "rep0", "rep1", etc.
                trial_str = name_parts[5]  # "trial0", "trial1", etc.

                # Known preprocessing methods (with underscores)
                known_preprocessing = ["high_gamma", "raw", "basic", "notch"]

                # Find where preprocessing method starts by checking known patterns
                preprocessing_method = None
                feature_type = None

                # Try to match known preprocessing methods starting from the end
                for i in range(len(name_parts) - 1, 5, -1):  # Work backwards from the end
                    for method in known_preprocessing:
                        method_parts = method.split("_")
                        if i + len(method_parts) == len(name_parts):
                            candidate = "_".join(name_parts[i:])
                            if candidate == method:
                                preprocessing_method = candidate
                                feature_type = "_".join(name_parts[6:i])
                                break
                    if preprocessing_method:
                        break

                # Fallback: assume last part is preprocessing (for single-word methods)
                if not preprocessing_method:
                    preprocessing_method = name_parts[-1]
                    feature_type = "_".join(name_parts[6:-1])
            else:
                return None

            # Extract repetition index
            if rep_str.startswith("rep"):
                repetition_idx = int(rep_str[3:])
            else:
                return None

            # Extract trial ID
            if trial_str.startswith("trial"):
                trial_id = int(trial_str[5:])
            else:
                return None

            return {
                "session_date": session_date,
                "stimulus_name": stimulus_name,
                "repetition_idx": repetition_idx,
                "trial_id": trial_id,
                "feature_type": feature_type,
                "preprocessing_method": preprocessing_method,
                "task": task,
                "block_id": block_id,
            }
        except (ValueError, IndexError):
            pass

        return None

    def visualize_trials(
        self,
        session_filter: Optional[str] = None,
        stimulus_filter: Optional[str] = None,
        rep_filter: Optional[int] = None,
        task_filter: Optional[str] = None,
    ) -> None:
        """
        Create visualizations for filtered trials.

        Args:
            session_filter: Session date filter (None = all sessions)
            stimulus_filter: Stimulus name filter (None = all stimuli)
            rep_filter: Repetition index filter (None = all repetitions, int 0-4, or list of ints)
            task_filter: Task filter (None = all tasks, "SRT", "KRT", or list of strings)
        """
        # Find matching CSV files
        csv_files = self._find_matching_csvs(
            session_filter, stimulus_filter, rep_filter, task_filter
        )

        if not csv_files:
            print("No matching CSV files found!")
            return

        print(f"Found {len(csv_files)} matching trials to visualize")

        # Process each trial
        for csv_file in csv_files:
            try:
                self._create_trial_visualization(csv_file)
            except Exception as e:
                print(f"Error processing {csv_file.name}: {e}")

    def _find_matching_csvs(
        self,
        session_filter: Optional[str],
        stimulus_filter: Optional[str],
        rep_filter: Optional[int],
        task_filter: Optional[str],
    ) -> List[Path]:
        """Find CSV files matching the specified filters."""
        csv_files = []

        # Find all envelope CSV files (both compressed and uncompressed)
        patterns = ["*_envelope_*.csv", "*_envelope_*.csv.gz"]
        for pattern in patterns:
            for csv_file in self.processed_dir.glob(pattern):
                # Parse filename using centralized method
                metadata = self._parse_csv_filename(csv_file)
                if metadata is None:
                    continue

                # Apply filters
                if session_filter:
                    sessions = (
                        session_filter
                        if isinstance(session_filter, list)
                        else [session_filter]
                    )
                    if metadata["session_date"] not in sessions:
                        continue
                if stimulus_filter:
                    stimuli = (
                        stimulus_filter
                        if isinstance(stimulus_filter, list)
                        else [stimulus_filter]
                    )
                    if metadata["stimulus_name"] not in stimuli:
                        continue
                if rep_filter is not None:
                    reps = rep_filter if isinstance(rep_filter, list) else [rep_filter]
                    if metadata["repetition_idx"] not in reps:
                        continue
                if task_filter:
                    tasks = (
                        task_filter
                        if isinstance(task_filter, list)
                        else [task_filter]
                    )
                    if metadata["task"] not in tasks:
                        continue

                csv_files.append(csv_file)

        return sorted(csv_files)

    def _create_trial_visualization(self, csv_file: Path) -> None:
        """Create 2x2 visualization for a single trial."""
        print(f"  Creating visualization for {csv_file.name}")

        # Load data
        df = pd.read_csv(csv_file)

        # Extract trial metadata
        trial_info = self._extract_trial_info(df)

        # Prepare ECoG data
        dorsal_data, ventral_data = self._prepare_ecog_data(df)

        # Prepare speech data
        speech_data = self._prepare_speech_data(df)

        # Create figure
        fig = self._create_figure(dorsal_data, ventral_data, speech_data, trial_info)

        # Save figure
        self._save_figure(fig, csv_file, trial_info)

    def _extract_trial_info(self, df: pd.DataFrame) -> dict:
        """Extract trial metadata from DataFrame."""
        first_row = df.iloc[0]
        return {
            "session_date": first_row["session_date"],
            "stimulus_name": first_row["stimulus_name"],
            "repetition_idx": int(first_row["repetition_idx"]),
            "trial_id": int(first_row["trial_id"]),
            "onset_time": first_row["onset_time"],
            "offset_time": first_row["offset_time"],
            "preprocessing_method": first_row["preprocessing_method"],
            "task": first_row.get("task", "SRT"),  # Default to SRT for backward compatibility
            "block_id": f"{first_row.get('block_id', 1):02d}",  # Ensure zero-padded string format
        }

    def _prepare_ecog_data(self, df: pd.DataFrame) -> Tuple[dict, dict]:
        """Prepare ECoG data separated by dorsal/ventral grids."""
        # Get stimulus timing info for relative time calculation
        onset_time = df["onset_time"].iloc[0]
        
        # Separate electrodes by grid
        dorsal_df = df[df["electrode_id"].between(65, 128)].copy()
        ventral_df = df[df["electrode_id"].between(1, 64)].copy()

        # Organize data by electrode
        def organize_grid_data(grid_df):
            grid_data = {}
            for electrode_id in sorted(grid_df["electrode_id"].unique()):
                electrode_df = grid_df[grid_df["electrode_id"] == electrode_id]
                electrode_df = electrode_df.sort_values("window_start_time")

                # Adjust times to be relative to stimulus onset
                relative_times = electrode_df["window_start_time"].values - onset_time
                
                grid_data[electrode_id] = {
                    "times": relative_times,
                    "envelope": electrode_df["envelope_power"].values,
                    "periods": electrode_df["period"].values,
                }
            return grid_data

        dorsal_data = organize_grid_data(dorsal_df)
        ventral_data = organize_grid_data(ventral_df)

        return dorsal_data, ventral_data

    def _prepare_speech_data(self, df: pd.DataFrame) -> dict:
        """Prepare speech-related data from any electrode (they should be identical)."""
        # Get speech data from first electrode (all electrodes have same microphone data)
        first_electrode = df["electrode_id"].iloc[0]
        speech_df = df[df["electrode_id"] == first_electrode].copy()
        speech_df = speech_df.sort_values("window_start_time")

        # Get stimulus timing info
        onset_time = speech_df["onset_time"].iloc[0]
        offset_time = speech_df["offset_time"].iloc[0]
        
        # Adjust times to be relative to stimulus onset (onset becomes t=0)
        relative_times = speech_df["window_start_time"].values - onset_time

        return {
            "times": relative_times,
            "mic_envelope": (
                speech_df["mic_envelope"].values
                if "mic_envelope" in speech_df
                else None
            ),
            "mic_raw_value": (
                speech_df["mic_raw_value"].values
                if "mic_raw_value" in speech_df
                else None
            ),
            "vad_labels": speech_df["target"].values if "target" in speech_df else None,
            "periods": speech_df["period"].values,
            "onset_time": 0.0,  # Onset is now at t=0
            "offset_time": offset_time - onset_time,  # Offset relative to onset
            # Add detailed VAD calculation data for enhanced hover information
            "vad_window_counts": (
                speech_df["vad_window_count"].values
                if "vad_window_count" in speech_df
                else None
            ),
            "vad_thresholds": (
                speech_df["vad_threshold"].values
                if "vad_threshold" in speech_df
                else None
            ),
            "vad_signal_heights": (
                speech_df["vad_signal_height"].values
                if "vad_signal_height" in speech_df
                else None
            ),
        }

    def _create_figure(
        self, dorsal_data: dict, ventral_data: dict, speech_data: dict, trial_info: dict
    ) -> go.Figure:
        """Create 2x2 subplot figure."""
        # Calculate unified color scale for both ECoG heatmaps
        global_min, global_max = self._calculate_global_envelope_range(
            dorsal_data, ventral_data
        )

        # Create subplots with synchronized x-axes for coordinated zooming
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[
                "Dorsal ECoG Envelope (Ch 65-128)",
                "Ventral ECoG Envelope (Ch 1-64)",
                "Microphone Envelope + VAD + Stimulus",
                "Microphone Envelope + VAD + Stimulus (Duplicate)",
            ],
            vertical_spacing=0.15,
            horizontal_spacing=0.08,
            shared_xaxes=True,  # Enable synchronized x-axis zooming
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}],
            ],
        )

        # Add ECoG data (top row) with unified color scale
        self._add_ecog_grid(
            fig,
            dorsal_data,
            row=1,
            col=1,
            grid_name="Dorsal",
            color_range=(global_min, global_max),
        )
        self._add_ecog_grid(
            fig,
            ventral_data,
            row=1,
            col=2,
            grid_name="Ventral",
            color_range=(global_min, global_max),
        )

        # Add speech data (bottom row - duplicated)
        self._add_speech_data(fig, speech_data, trial_info, row=2, col=1)
        self._add_speech_data(
            fig, speech_data, trial_info, row=2, col=2, show_legend=False
        )

        # Update layout
        self._update_layout(fig, trial_info)

        return fig

    def _calculate_global_envelope_range(
        self, dorsal_data: dict, ventral_data: dict
    ) -> Tuple[float, float]:
        """Calculate unified color scale range for both ECoG grids."""
        all_values = []

        # Collect all valid envelope values from both grids
        for grid_data in [dorsal_data, ventral_data]:
            for ch_id, ch_data in grid_data.items():
                envelope = ch_data["envelope"]
                valid_values = envelope[~np.isnan(envelope)]
                if len(valid_values) > 0:
                    all_values.extend(valid_values)

        if len(all_values) == 0:
            return 0.0, 1.0  # Default range

        # Use percentile-based scaling for better visualization
        global_min = float(np.percentile(all_values, 5))  # 5th percentile
        global_max = float(np.percentile(all_values, 95))  # 95th percentile

        return global_min, global_max

    def _add_ecog_grid(
        self,
        fig: go.Figure,
        grid_data: dict,
        row: int,
        col: int,
        grid_name: str,
        color_range: Tuple[float, float] = None,
    ) -> None:
        """Add ECoG grid data as heatmap."""
        if not grid_data:
            return

        # Sort channels by ID for consistent ordering
        sorted_channels = sorted(grid_data.keys())

        # Prepare heatmap data
        heatmap_data = []
        channel_labels = []
        times = None

        for ch_id in sorted_channels:
            ch_data = grid_data[ch_id]

            # Skip if no valid data
            if len(ch_data["times"]) == 0:
                continue

            # Get times from first valid channel
            if times is None:
                times = ch_data["times"]

            # Get envelope data
            envelope = ch_data["envelope"]

            # Handle bad channels (fill with NaN)
            if np.all(np.isnan(envelope)):
                envelope = np.full_like(times, np.nan)

            heatmap_data.append(envelope)
            channel_labels.append(f"Ch{ch_id}")

        if len(heatmap_data) == 0 or times is None:
            return

        # Check for consistent array lengths before creating numpy array
        if heatmap_data:
            expected_length = len(heatmap_data[0])
            for i, envelope in enumerate(heatmap_data):
                if len(envelope) != expected_length:
                    print(f"Warning: Channel {i} has inconsistent data length ({len(envelope)} vs {expected_length})")
                    # Pad or truncate to match expected length
                    if len(envelope) < expected_length:
                        # Pad with NaN
                        padded = np.full(expected_length, np.nan)
                        padded[:len(envelope)] = envelope
                        heatmap_data[i] = padded
                    else:
                        # Truncate
                        heatmap_data[i] = envelope[:expected_length]

        # Convert to numpy array
        heatmap_matrix = np.array(heatmap_data)

        # Add heatmap trace
        heatmap_kwargs = {
            "z": heatmap_matrix,
            "x": times,
            "y": channel_labels,
            "colorscale": "RdBu_r",  # Red-Blue reversed (similar to reference)
            "showscale": (col == 2),  # Only show colorbar on right subplot
            "colorbar": (
                dict(title="Envelope Power<br>(log μV²)", x=1.02, y=0.75, len=0.4)
                if col == 2
                else None
            ),
            "hovertemplate": "<b>%{y}</b><br>"
            + "Time: %{x:.3f}s<br>"
            + "Envelope: %{z:.2f}<br>"
            + "<extra></extra>",
            "zsmooth": False,  # No smoothing for crisp visualization
        }

        # Apply unified color range if provided
        if color_range is not None:
            heatmap_kwargs["zmin"] = color_range[0]
            heatmap_kwargs["zmax"] = color_range[1]

        fig.add_trace(go.Heatmap(**heatmap_kwargs), row=row, col=col)

        # Configure y-axis to show only min and max channel labels
        if len(channel_labels) > 0:
            # Get min and max channel IDs
            channel_ids = [int(label.replace("Ch", "")) for label in channel_labels]
            min_ch_id = min(channel_ids)
            max_ch_id = max(channel_ids)

            # Set y-axis to show only min and max
            fig.update_yaxes(
                tickmode="array",
                tickvals=[f"Ch{min_ch_id}", f"Ch{max_ch_id}"],
                ticktext=[f"Ch{min_ch_id}", f"Ch{max_ch_id}"],
                row=row,
                col=col,
            )

    def _add_speech_data(
        self,
        fig: go.Figure,
        speech_data: dict,
        trial_info: dict,
        row: int,
        col: int,
        show_legend: bool = True,
    ) -> None:
        """Add speech-related data to subplot."""
        times = speech_data["times"]
        onset_time = speech_data["onset_time"]
        offset_time = speech_data["offset_time"]

        # Add microphone envelope if available
        if speech_data["mic_envelope"] is not None:
            # Prepare enhanced hover data for VAD fine-tuning
            hover_template = "<b>Microphone Envelope</b><br>"
            hover_template += "Time: %{x:.3f}s<br>"
            hover_template += "Envelope: %{y:.2f}<br>"

            # Add VAD calculation details if available
            custom_data = []
            if (
                speech_data["vad_window_counts"] is not None
                and speech_data["vad_thresholds"] is not None
                and speech_data["vad_signal_heights"] is not None
            ):
                # Prepare custom data array for hover
                custom_data = [
                    speech_data["vad_window_counts"],
                    speech_data["vad_thresholds"],
                    speech_data["vad_signal_heights"],
                ]

                # Enhanced hover template with VAD details
                hover_template += "Window: %{customdata[0]}<br>"
                hover_template += "VAD Threshold: %{customdata[1]:.3f}<br>"
                hover_template += "Signal Height: %{customdata[2]:.3f}<br>"
                hover_template += "(Height = Envelope - Threshold)"

            hover_template += "<extra></extra>"

            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=speech_data["mic_envelope"],
                    mode="lines",
                    name="Microphone Envelope",
                    line=dict(color="green", width=2),
                    showlegend=show_legend,
                    yaxis="y",
                    customdata=np.column_stack(custom_data) if custom_data else None,
                    hovertemplate=hover_template,
                ),
                row=row,
                col=col,
            )

        # Add VAD labels if available
        if speech_data["vad_labels"] is not None:
            # Convert to continuous signal for visualization
            # Scale to match microphone envelope range for better visibility
            if speech_data["mic_envelope"] is not None:
                vad_scale = np.max(speech_data["mic_envelope"]) * 0.8
            else:
                vad_scale = 800  # Default scale
            vad_signal = speech_data["vad_labels"] * vad_scale

            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=vad_signal,
                    mode="lines",
                    name="VAD Labels (Speech=1)",
                    line=dict(color="orange", width=2),
                    showlegend=show_legend,
                ),
                row=row,
                col=col,
            )

        # Add stimulus onset/offset markers
        fig.add_vline(
            x=onset_time,
            line=dict(color="red", width=2, dash="dash"),
            annotation_text="Stimulus Onset",
            row=row,
            col=col,
        )

        fig.add_vline(
            x=offset_time,
            line=dict(color="red", width=2, dash="dash"),
            annotation_text="Stimulus Offset",
            row=row,
            col=col,
        )

    def _update_layout(self, fig: go.Figure, trial_info: dict) -> None:
        """Update figure layout."""
        fig.update_layout(
            title=dict(
                text=(
                    f"Trial Visualization | {trial_info['session_date']} | "
                    f"{trial_info['stimulus_name']} Rep {trial_info['repetition_idx']} | "
                    f"Trial {trial_info['trial_id']} | {trial_info['preprocessing_method']}"
                ),
                font=dict(size=16),
                x=0.5,
            ),
            height=800,
            width=1600,
            showlegend=True,
            legend=dict(
                x=1.02, y=0.5, xanchor="left", yanchor="middle", font=dict(size=10)
            ),
            margin=dict(t=100, b=60, l=60, r=150),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )

        # Update axes labels (x-axes are synchronized for coordinated zooming)
        # Only show x-axis labels and title on bottom row due to shared_xaxes
        fig.update_xaxes(showticklabels=False, row=1, col=1)  # Hide x-labels on top row
        fig.update_xaxes(showticklabels=False, row=1, col=2)
        fig.update_xaxes(
            title_text="Time (s)", showticklabels=True, row=2, col=1
        )  # Show on bottom row
        fig.update_xaxes(title_text="Time (s)", showticklabels=True, row=2, col=2)

        fig.update_yaxes(
            title_text="Channel", row=1, col=1
        )  # Only show y-axis title on left subplot
        fig.update_yaxes(title_text="", row=1, col=2)  # No title on right subplot
        fig.update_yaxes(
            title_text="Microphone Envelope", row=2, col=1
        )  # Only show y-axis title on left bottom
        fig.update_yaxes(title_text="", row=2, col=2)  # No title on right bottom

    def _save_figure(self, fig: go.Figure, csv_file: Path, trial_info: dict) -> None:
        """Save figure as interactive HTML."""
        # Create output filename using centralized method
        # Replace .csv extension with _visualization.html
        output_filename = TrialData.generate_filename(
            session_date=trial_info["session_date"],
            stimulus_name=trial_info["stimulus_name"],
            repetition_idx=trial_info["repetition_idx"],
            trial_id=trial_info["trial_id"],
            feature_type="envelope",  # From CSV data
            preprocessing_method=trial_info["preprocessing_method"],
            block_id=trial_info["block_id"],
            task=trial_info["task"],
            extension="html",
        ).replace(".html", "_visualization.html")

        output_path = self.output_dir / output_filename

        # Save figure
        self._save_html_with_compression(fig, output_path)

    def visualize_trial_matrices(
        self,
        feature_type: str = "correlation_matrix",
        session_filter: Optional[str] = None,
        stimulus_filter: Optional[str] = None,
        rep_filter: Optional[int] = None,
        task_filter: Optional[str] = None,
    ) -> None:
        """
        Create single-repetition matrix visualizations.

        Args:
            feature_type: Type of matrix ("correlation_matrix" for HG-C, "partial_correlation_matrix" for HG-PC)
            session_filter: Session date filter (None = all sessions)
            stimulus_filter: Stimulus name filter (None = all stimuli)
            rep_filter: Repetition index filter (None = all repetitions, int 0-4, or list of ints)
            task_filter: Task filter (None = all tasks, "SRT", "KRT", or list of strings)
        """
        # Find matching matrix CSV files
        csv_files = self._find_matching_matrix_csvs(
            feature_type, session_filter, stimulus_filter, rep_filter, task_filter
        )

        if not csv_files:
            print(f"No matching {feature_type} CSV files found!")
            return

        print(f"Found {len(csv_files)} {feature_type} trials to visualize")

        # Process each trial
        for csv_file in csv_files:
            try:
                self._create_matrix_visualization(csv_file)
            except Exception as e:
                print(f"Error processing matrix {csv_file.name}: {e}")

    def visualize_trial_matrices_spatial(
        self,
        feature_type: str = "correlation_matrix",
        session_filter: Optional[str] = None,
        stimulus_filter: Optional[str] = None,
        rep_filter: Optional[int] = None,
        task_filter: Optional[str] = None,
    ) -> None:
        """
        Create single-repetition matrix visualizations with spatial electrode ordering.

        Reorders electrode pairs by logical distance in a 16x8 grid (ventral + dorsal):
        - Distance 1: Immediate neighbors (horizontal/vertical)
        - Distance 2: Diagonal neighbors
        - Distance 3+: Increasing spatial separation
        - Distance 8+: Cross-grid (ventral ↔ dorsal) correlations

        Args:
            feature_type: Type of matrix ("correlation_matrix" for HG-C, "partial_correlation_matrix" for HG-PC)
            session_filter: Session date filter (None = all sessions)
            stimulus_filter: Stimulus name filter (None = all stimuli)
            rep_filter: Repetition index filter (None = all repetitions, int 0-4, or list of ints)
            task_filter: Task filter (None = all tasks, "SRT", "KRT", or list of strings)
        """
        # Find matching matrix CSV files
        csv_files = self._find_matching_matrix_csvs(
            feature_type, session_filter, stimulus_filter, rep_filter, task_filter
        )

        if not csv_files:
            print(f"No matching {feature_type} CSV files found!")
            return

        print(
            f"Found {len(csv_files)} {feature_type} trials to visualize (spatial ordering)"
        )

        # Process each trial
        for csv_file in csv_files:
            try:
                self._create_matrix_visualization_spatial(csv_file, feature_type)
            except Exception as e:
                print(f"Error processing spatial matrix {csv_file.name}: {e}")

    def visualize_correlation_distance_decay(
        self,
        feature_type: str = "correlation_matrix",
        session_filter: Optional[str] = None,
        stimulus_filter: Optional[str] = None,
        rep_filter: Optional[int] = None,  # Ignored - distance decay uses all reps
        task_filter: Optional[str] = None,
        grid_separation_mm: float = 40.0,
        distance_bin_size_mm: float = 2.0,  # Changed from 4.0 to 2.0 for better resolution
        max_distance_mm: float = 60.0,
        use_fisher_z: bool = True,
        correlation_aggregation: str = "absolute",  # Options: "absolute", "squared", "raw"
    ) -> None:
        """
        Create distance vs. correlation decay analysis for all repetitions of a session+stimulus.

        Analyzes how correlation strength decays with physical distance between electrodes,
        comparing pre-stimulus, during-stimulus, and post-stimulus epochs across all 5 repetitions.
        Uses exact distance values from the fixed electrode grid (no binning required).

        Args:
            feature_type: Type of correlation matrix ("correlation_matrix" for HG-C, "partial_correlation_matrix" for HG-PC)
            session_filter: Session date filter (None = all sessions, but may be too much data)
            stimulus_filter: Stimulus name filter (None = all stimuli, but may be too much data)
            rep_filter: Repetition filter (ignored - distance decay analyzes all reps together)
            task_filter: Task filter (None = all tasks, "SRT", "KRT", or list of strings)
            grid_separation_mm: Distance between ventral and dorsal grid centers (default: 40mm)
            distance_bin_size_mm: Unused parameter (kept for compatibility)
            max_distance_mm: Maximum distance to analyze (default: 60mm)
            use_fisher_z: Apply Fisher Z-transform for statistically valid correlation averaging
            correlation_aggregation: How to aggregate correlations ("absolute", "squared", or "raw")
        """
        # Note: rep_filter is ignored - distance decay analysis requires all repetitions for statistics

        # Find all matching matrix CSV files (same pattern as other visualization methods)
        csv_files = self._find_matching_matrix_csvs(
            feature_type, session_filter, stimulus_filter, rep_filter=None, task_filter=task_filter
        )

        if not csv_files:
            print(f"No matching {feature_type} CSV files found!")
            return

        # Group CSV files by session+stimulus combinations
        session_stimulus_groups = {}
        for csv_file in csv_files:
            metadata = self._parse_csv_filename(csv_file)
            if metadata is None:
                continue

            key = (metadata["session_date"], metadata["stimulus_name"])
            if key not in session_stimulus_groups:
                session_stimulus_groups[key] = []
            session_stimulus_groups[key].append(csv_file)

        print(
            f"Found {len(csv_files)} correlation matrix trials across {len(session_stimulus_groups)} session+stimulus combinations"
        )
        print(f"  Grid separation: {grid_separation_mm}mm")
        print(f"  Fisher Z-transform: {'enabled' if use_fisher_z else 'disabled'}")

        # Process each session+stimulus combination
        for (
            session_date,
            stimulus_name,
        ), group_files in session_stimulus_groups.items():
            print(
                f"\nProcessing {session_date} - {stimulus_name} ({len(group_files)} repetitions)"
            )

            try:
                self._create_distance_decay_visualization(
                    group_files,
                    session_date,
                    stimulus_name,
                    grid_separation_mm,
                    distance_bin_size_mm,
                    max_distance_mm,
                    use_fisher_z,
                    feature_type,
                    correlation_aggregation,
                )
            except Exception as e:
                print(
                    f"❌ Error creating distance decay visualization for {session_date}-{stimulus_name}: {e}"
                )

    def _create_distance_decay_visualization(
        self,
        csv_files: List[Path],
        session_filter: str,
        stimulus_filter: str,
        grid_separation_mm: float,
        distance_bin_size_mm: float,
        max_distance_mm: float,
        use_fisher_z: bool,
        feature_type: str = "correlation_matrix",
        correlation_aggregation: str = "absolute",
    ) -> None:
        """Create the distance decay analysis visualization."""
        print(f"  Analyzing distance decay for {len(csv_files)} repetitions...")

        # Analyze both grids
        dorsal_results = self._analyze_grid_distance_decay(
            "dorsal", csv_files, distance_bin_size_mm, max_distance_mm, use_fisher_z, feature_type, correlation_aggregation
        )
        ventral_results = self._analyze_grid_distance_decay(
            "ventral", csv_files, distance_bin_size_mm, max_distance_mm, use_fisher_z, feature_type, correlation_aggregation
        )

        # Calculate decay constants for CSV export
        dorsal_decay_constants = self._calculate_decay_constants_for_export(
            dorsal_results
        )
        ventral_decay_constants = self._calculate_decay_constants_for_export(
            ventral_results
        )

        # TODO: Save the processed correlation vs distance data as CSV
        # self._save_distance_decay_data(
        #     session_filter,
        #     stimulus_filter,
        #     dorsal_results,
        #     ventral_results,
        #     dorsal_decay_constants,
        #     ventral_decay_constants,
        #     feature_type,
        # )

        # Create 2x3 visualization
        fig = self._create_grid_comparison_figure(
            dorsal_results, ventral_results, session_filter, stimulus_filter, feature_type
        )

        # Save figure
        self._save_distance_decay_figure(fig, session_filter, stimulus_filter, feature_type)

    def _discover_periods(self, csv_file: Path) -> List[str]:
        """Discover available periods from a CSV file in temporal order."""
        df = pd.read_csv(csv_file)
        if "period" not in df.columns:
            raise ValueError(f"No 'period' column found in {csv_file.name}")

        # Define expected temporal order
        expected_order = ["pre_stimulus", "stimulus", "post_stimulus"]
        available_periods = df["period"].unique()

        # Return periods in temporal order
        return [period for period in expected_order if period in available_periods]

    def _filter_correlation_columns_by_grid(
        self, df: pd.DataFrame, grid: str, feature_type: str = "correlation_matrix"
    ) -> List[str]:
        """Filter correlation columns to only include pairs within specified grid."""
        if grid == "dorsal":
            grid_range = range(65, 129)  # Electrodes 65-128
        elif grid == "ventral":
            grid_range = range(1, 65)  # Electrodes 1-64
        else:
            raise ValueError(f"Invalid grid '{grid}'. Must be 'dorsal' or 'ventral'")

        # Determine column prefix based on feature type
        if feature_type == "partial_correlation_matrix":
            prefix = "pcor_"
        else:
            prefix = "cor_"

        # Find correlation columns where both electrodes are in the grid
        grid_columns = []
        for col in df.columns:
            if col.startswith(prefix):
                # Extract electrode numbers from column name (e.g., 'cor_5_67' or 'pcor_5_67')
                try:
                    parts = col.split("_")
                    elec1, elec2 = int(parts[1]), int(parts[2])
                    if elec1 in grid_range and elec2 in grid_range:
                        grid_columns.append(col)
                except (IndexError, ValueError):
                    continue  # Skip malformed column names

        return grid_columns

    def _compute_grid_distances(
        self, grid: str, grid_cor_columns: List[str]
    ) -> np.ndarray:
        """Compute physical distances for electrode pairs in the same order as correlation columns."""
        distances = []

        for col in grid_cor_columns:
            # Extract electrode numbers from column name (e.g., 'cor_65_67')
            try:
                parts = col.split("_")
                elec1, elec2 = int(parts[1]), int(parts[2])

                # Get grid positions (both electrodes are in same grid)
                pos1 = electrode_to_grid_position(elec1)
                pos2 = electrode_to_grid_position(elec2)

                # 2D Euclidean distance with 4mm spacing (no cross-grid separation)
                dx = pos1["row"] - pos2["row"]
                dy = pos1["col"] - pos2["col"]
                distance = 4.0 * np.sqrt(dx**2 + dy**2)

                distances.append(distance)
            except (IndexError, ValueError):
                # Skip malformed column names
                continue

        return np.array(distances)

    @staticmethod
    def _exponential_decay(distance, rho_0, lambda_param):
        """
        Exponential decay model: ρ(d) = ρ₀ · e^(-d/λ)

        Args:
            distance: Distance values
            rho_0: Correlation at zero distance
            lambda_param: Spatial decay constant

        Returns:
            Expected correlation values
        """
        return rho_0 * np.exp(-distance / lambda_param)
    
    def _fit_linear_slope(self, distances, correlations):
        """
        Fit linear model to extract slope: ρ(d) = intercept + slope * d
        
        Args:
            distances: Array of distance values
            correlations: Array of correlation values
            
        Returns:
            dict with 'slope', 'intercept', 'r_squared', 'success' keys
        """
        try:
            # Remove NaN values
            valid_mask = ~(np.isnan(distances) | np.isnan(correlations))
            if np.sum(valid_mask) < 2:
                return {"slope": 0, "intercept": 0, "r_squared": 0, "success": False}
            
            valid_distances = distances[valid_mask]
            valid_correlations = correlations[valid_mask]
            
            # Linear regression using numpy polyfit (degree 1)
            coeffs = np.polyfit(valid_distances, valid_correlations, 1)
            slope, intercept = coeffs[0], coeffs[1]
            
            # Calculate R²
            y_pred = slope * valid_distances + intercept
            ss_res = np.sum((valid_correlations - y_pred) ** 2)
            ss_tot = np.sum((valid_correlations - np.mean(valid_correlations)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            return {
                "slope": slope,
                "intercept": intercept, 
                "r_squared": r_squared,
                "success": True
            }
        except Exception:
            return {"slope": 0, "intercept": 0, "r_squared": 0, "success": False}

    def _fit_spatial_decay_constant(self, distances, correlations):
        """
        Fit exponential decay model to extract spatial decay constant λ.

        Args:
            distances: Array of distance values
            correlations: Array of correlation values

        Returns:
            dict with 'lambda', 'rho_0', 'r_squared', 'success' keys
        """
        try:
            # Remove NaN values
            valid_mask = ~np.isnan(correlations) & ~np.isnan(distances)
            if np.sum(valid_mask) < 3:  # Need at least 3 points for fitting
                return {
                    "lambda": np.nan,
                    "rho_0": np.nan,
                    "r_squared": np.nan,
                    "success": False,
                }

            valid_distances = distances[valid_mask]
            valid_correlations = correlations[valid_mask]

            # Initial parameter estimates
            rho_0_init = np.max(valid_correlations)  # Correlation at minimum distance
            lambda_init = 10.0  # Initial guess for decay constant

            # Fit exponential decay: ρ(d) = ρ₀ · e^(-d/λ)
            popt, pcov = curve_fit(
                self._exponential_decay,
                valid_distances,
                valid_correlations,
                p0=[rho_0_init, lambda_init],
                bounds=([0, 0.1], [1.0, 100.0]),  # Reasonable bounds
                maxfev=1000,
            )

            rho_0_fit, lambda_fit = popt

            # Calculate R-squared
            y_pred = self._exponential_decay(valid_distances, *popt)
            ss_res = np.sum((valid_correlations - y_pred) ** 2)
            ss_tot = np.sum((valid_correlations - np.mean(valid_correlations)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            return {
                "lambda": lambda_fit,
                "rho_0": rho_0_fit,
                "r_squared": r_squared,
                "success": True,
            }

        except Exception:
            # Fitting failed
            return {
                "lambda": np.nan,
                "rho_0": np.nan,
                "r_squared": np.nan,
                "success": False,
            }

    def _analyze_grid_distance_decay(
        self,
        grid: str,
        csv_files: List[Path],
        distance_bin_size_mm: float,  # Keep parameter for compatibility but won't use
        max_distance_mm: float,
        use_fisher_z: bool,
        feature_type: str = "correlation_matrix",
        correlation_aggregation: str = "absolute",
    ) -> dict:
        """Analyze distance decay for a specific electrode grid using exact distance grouping."""
        print(f"    Analyzing {grid} grid...")

        # Discover periods from first file
        periods = self._discover_periods(csv_files[0])

        # Need to get correlation columns for the grid first
        grid_cor_columns = self._filter_correlation_columns_by_grid(
            pd.read_csv(csv_files[0]), grid, feature_type
        )
        distances = self._compute_grid_distances(grid, grid_cor_columns)

        # Get unique distances and sort them
        unique_distances = np.unique(distances)
        unique_distances = unique_distances[unique_distances <= max_distance_mm]
        print(
            f"      Found {len(unique_distances)} unique distances: {unique_distances[:8]}... mm"
        )

        # Process each repetition
        all_rep_data = {}
        for period_name in periods:
            all_rep_data[period_name] = {
                "individual_means": [],
            }

        for csv_file in csv_files:
            rep_data = self._process_repetition_for_grid_exact(
                csv_file,
                grid,
                distances,
                unique_distances,
                periods,
                use_fisher_z,
                grid_cor_columns,
                correlation_aggregation,
            )

            # Store individual repetition results
            for period_name, period_data in rep_data.items():
                all_rep_data[period_name]["individual_means"].append(
                    period_data["distance_means"]
                )

        return {
            "all_rep_data": all_rep_data,
            "distance_values": unique_distances,  # Use exact distances instead of bin_centers
            "periods": periods,
        }

    def _process_repetition_for_grid(
        self,
        csv_file: Path,
        grid: str,
        distances: np.ndarray,
        distance_bins: np.ndarray,
        periods: List[str],
        use_fisher_z: bool,
        grid_cor_columns: List[str],
    ) -> dict:
        """Process a single repetition for distance decay analysis for a specific grid."""
        # Load correlation matrix data
        df = pd.read_csv(csv_file)

        # Get correlation columns for the specific grid
        # grid_cor_columns = self._filter_correlation_columns_by_grid(df, grid) # This line is now redundant

        if not grid_cor_columns:
            raise ValueError(
                f"No correlation columns found for grid '{grid}' in {csv_file.name}"
            )

        rep_data = {}

        for period_name in periods:
            # Filter data for this period
            period_data = df[df["period"] == period_name]

            if len(period_data) == 0:
                print(
                    f"    Warning: No data found for period {period_name} in {csv_file.name}"
                )
                continue

            # Average correlations across time within this period
            period_correlations = period_data[grid_cor_columns].mean(axis=0).values

            # Apply Fisher Z-transform if requested
            if use_fisher_z:
                period_correlations = fisher_z_transform(period_correlations)

            # Bin correlations by distance
            bin_means = []

            for i in range(len(distance_bins) - 1):
                bin_mask = (distances >= distance_bins[i]) & (
                    distances < distance_bins[i + 1]
                )
                bin_corrs = period_correlations[bin_mask]

                if len(bin_corrs) > 0:
                    bin_mean_z = np.mean(bin_corrs)
                    # Convert back to correlation space for visualization if Fisher Z was used
                    bin_mean_corr = (
                        inverse_fisher_z_transform(bin_mean_z)
                        if use_fisher_z
                        else bin_mean_z
                    )
                    bin_means.append(bin_mean_corr)
                else:
                    bin_means.append(np.nan)

            rep_data[period_name] = {
                "bin_means": np.array(bin_means),
            }

        return rep_data

    def _process_repetition_for_grid_exact(
        self,
        csv_file: Path,
        grid: str,
        distances: np.ndarray,
        unique_distances: np.ndarray,
        periods: List[str],
        use_fisher_z: bool,
        grid_cor_columns: List[str],
        correlation_aggregation: str = "absolute",
    ) -> dict:
        """Process a single repetition for distance decay analysis for a specific grid using exact distance grouping."""
        # Load correlation matrix data
        df = pd.read_csv(csv_file)

        # Get correlation columns for the specific grid
        # grid_cor_columns = self._filter_correlation_columns_by_grid(df, grid) # This line is now redundant

        if not grid_cor_columns:
            raise ValueError(
                f"No correlation columns found for grid '{grid}' in {csv_file.name}"
            )

        rep_data = {}

        for period_name in periods:
            # Filter data for this period
            period_data = df[df["period"] == period_name]

            if len(period_data) == 0:
                print(
                    f"    Warning: No data found for period {period_name} in {csv_file.name}"
                )
                continue

            # Apply correlation aggregation method to raw data BEFORE averaging
            if correlation_aggregation == "absolute":
                # Take absolute value of raw correlations, then average
                period_correlations = period_data[grid_cor_columns].abs().mean(axis=0).values
            elif correlation_aggregation == "squared":
                # Square raw correlations, then average (power-like measure)
                period_correlations = (period_data[grid_cor_columns] ** 2).mean(axis=0).values
            elif correlation_aggregation == "raw":
                # Average raw correlations (original behavior)
                period_correlations = period_data[grid_cor_columns].mean(axis=0).values
            else:
                raise ValueError(f"Unknown correlation_aggregation: {correlation_aggregation}. Use 'absolute', 'squared', or 'raw'.")
            
            # Apply Fisher Z-transform if requested (after absolute value)
            if use_fisher_z:
                period_correlations = fisher_z_transform(period_correlations)

            # Group correlations by exact distance values
            distance_means = []
            
            for distance in unique_distances:
                bin_mask = distances == distance
                bin_corrs = period_correlations[bin_mask]

                if len(bin_corrs) > 0:
                    bin_mean_z = np.mean(bin_corrs)
                    # Convert back to correlation space for visualization if Fisher Z was used
                    bin_mean_corr = (
                        inverse_fisher_z_transform(bin_mean_z)
                        if use_fisher_z
                        else bin_mean_z
                    )
                    distance_means.append(bin_mean_corr)
                else:
                    distance_means.append(np.nan)

            rep_data[period_name] = {
                "distance_means": np.array(distance_means),
            }

        return rep_data

    def _calculate_global_correlation_range(self, dorsal_results: dict, ventral_results: dict) -> tuple:
        """Calculate global correlation range using percentiles from all grid and period data."""
        all_correlations = []
        
        # Collect all correlation values from both grids and all periods
        for grid_results in [dorsal_results, ventral_results]:
            for period_name, period_data in grid_results["all_rep_data"].items():
                # Add individual repetition means
                for rep_means in period_data["individual_means"]:
                    all_correlations.extend(rep_means)
        
        # Convert to numpy array for percentile calculation
        all_correlations = np.array(all_correlations)
        
        # Remove NaN values
        all_correlations = all_correlations[~np.isnan(all_correlations)]
        
        if len(all_correlations) == 0:
            print("Warning: No valid correlation values found for global range calculation")
            return (-0.3, 0.8)  # Fallback to original range
        
        # Calculate percentile-based range
        y_min = np.percentile(all_correlations, 2)
        y_max = np.percentile(all_correlations, 98)
        
        # Add small padding for visual clarity
        y_range = y_max - y_min
        padding = y_range * 0.05  # 5% padding
        adaptive_y_min = y_min - padding
        adaptive_y_max = y_max + padding
        
        print(f"  Global correlation range (2nd-98th percentile): [{y_min:.4f}, {y_max:.4f}] → [{adaptive_y_min:.4f}, {adaptive_y_max:.4f}] (with padding)")
        
        return (adaptive_y_min, adaptive_y_max)

    def _create_grid_comparison_figure(
        self,
        dorsal_results: dict,
        ventral_results: dict,
        session_filter: str,
        stimulus_filter: str,
        feature_type: str,
    ) -> go.Figure:
        """Create 2x3 grid comparison figure (dorsal top, ventral bottom)."""
        periods = dorsal_results["periods"]  # Should be same for both grids
        
        # Calculate global y-axis range using percentiles from all data
        global_y_range = self._calculate_global_correlation_range(dorsal_results, ventral_results)

        # Create 2x3 subplot layout with enhanced titles
        subplot_titles = []
        grid_names = ["Dorsal", "Ventral"]

        for grid_name in grid_names:
            for period in periods:
                # Format period names professionally
                if period == "pre_stimulus":
                    period_formatted = "Pre-Stimulus Period"
                elif period == "stimulus":
                    period_formatted = "Stimulus Period"
                elif period == "post_stimulus":
                    period_formatted = "Post-Stimulus Period"
                else:
                    period_formatted = period.replace("_", " ").title() + " Period"

                subplot_titles.append(f"<b>{grid_name} Grid</b><br>{period_formatted}")

        fig = make_subplots(
            rows=2,
            cols=len(periods),
            subplot_titles=subplot_titles,
            horizontal_spacing=0.10,  # Slightly more spacing for clarity
            vertical_spacing=0.15,  # More vertical spacing for annotations
            shared_yaxes=False,  # Independent y-axes for better control
        )

        # Color scheme for periods
        period_colors = {
            "pre_stimulus": "#1f77b4",  # Blue
            "stimulus": "#ff7f0e",  # Orange
            "post_stimulus": "#2ca02c",  # Green
        }

        # Plot dorsal grid (top row)
        dorsal_decay_constants = self._add_grid_traces(
            fig, dorsal_results, period_colors, periods, row=1
        )

        # Plot ventral grid (bottom row)
        ventral_decay_constants = self._add_grid_traces(
            fig, ventral_results, period_colors, periods, row=2
        )

        # Print decay constants for debugging
        print("    Dorsal decay constants:")
        for period, fits in dorsal_decay_constants.items():
            exp_fit = fits["exponential"]
            lin_fit = fits["linear"]
            if exp_fit["success"]:
                print(f"      {period}: λ = {exp_fit['lambda']:.1f}mm (R² = {exp_fit['r_squared']:.3f})")
            else:
                print(f"      {period}: exponential fitting failed")
            if lin_fit["success"]:
                print(f"      {period}: slope = {lin_fit['slope']:.6f}/mm (R² = {lin_fit['r_squared']:.3f})")
            else:
                print(f"      {period}: linear fitting failed")

        print("    Ventral decay constants:")
        for period, fits in ventral_decay_constants.items():
            exp_fit = fits["exponential"]
            lin_fit = fits["linear"]
            if exp_fit["success"]:
                print(f"      {period}: λ = {exp_fit['lambda']:.1f}mm (R² = {exp_fit['r_squared']:.3f})")
            else:
                print(f"      {period}: exponential fitting failed")
            if lin_fit["success"]:
                print(f"      {period}: slope = {lin_fit['slope']:.6f}/mm (R² = {lin_fit['r_squared']:.3f})")
            else:
                print(f"      {period}: linear fitting failed")

        # Annotations removed per user request - cleaner visual focus on patterns
        # self._add_decay_constant_annotations(
        #     fig, periods, dorsal_decay_constants, ventral_decay_constants
        # )

        # Add small repetition indicators to each subplot
        self._add_repetition_annotations(fig, periods, dorsal_results, ventral_results)

        # Update layout with enhanced professional styling and legend positioning
        # Create dynamic title based on feature type
        feature_display_name = {
            "correlation_matrix": "HG-C Correlation",
            "partial_correlation_matrix": "HG-PC Partial Correlation"
        }.get(feature_type, feature_type.replace("_", " ").title())
        
        title = f"Grid Comparison: {feature_display_name} vs. Distance Decay - {session_filter} - {stimulus_filter}"
        layout = ProfessionalTheme.get_figure_layout(
            title=title,
            width=1800,  # Wide for 3 columns
            height=1000,  # Tall for 2 rows
            showlegend=True,  # Enable legend to show mean lines
        )

        # Enhanced legend styling and positioning
        layout.update(
            legend=dict(
                x=0.02,  # Position in lower-left area
                y=0.25,  # Lower portion of figure
                bgcolor="rgba(255, 255, 255, 0.9)",
                bordercolor="gray",
                borderwidth=1,
                font=dict(size=10),
                title=dict(text="<b>Individual Repetitions</b>", font=dict(size=11)),
            )
        )

        fig.update_layout(**layout)

        # Clean styling: white background, no grid lines, uniform borders
        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,  # Remove legend entirely
        )

        # Update axes with consistent professional styling
        # Professional styling applied directly to layout below

        for row in [1, 2]:
            for col in range(1, len(periods) + 1):
                # Apply distance axis styling to all subplots
                fig.update_xaxes(
                    title=(
                        "Distance (mm)" if row == 2 else ""
                    ),  # Only show x-axis title on bottom row
                    range=[0, max(dorsal_results["distance_values"])],
                    showgrid=False,  # Remove grid lines
                    showline=True,  # Show axis line
                    linewidth=1,
                    linecolor="black",
                    row=row,
                    col=col,
                )

                # Apply correlation axis styling with adaptive range
                if col == 1:  # Only show y-axis labels on leftmost plots
                    fig.update_yaxes(
                        title="Correlation",
                        range=global_y_range,  # Use adaptive percentile-based range
                        showgrid=False,  # Remove grid lines
                        showline=True,  # Show axis line
                        linewidth=1,
                        linecolor="black",
                        row=row,
                        col=col,
                    )
                else:
                    fig.update_yaxes(
                        title="",
                        range=global_y_range,  # Use adaptive percentile-based range
                        showgrid=False,  # Remove grid lines
                        showline=True,  # Show axis line
                        linewidth=1,
                        linecolor="black",
                        row=row,
                        col=col,
                    )

        return fig

    def _add_grid_traces(
        self,
        fig: go.Figure,
        grid_results: dict,
        period_colors: dict,
        periods: List[str],
        row: int,
    ) -> dict:
        """Add traces for a specific grid to the figure and return decay constants."""
        all_rep_data = grid_results["all_rep_data"]
        distance_values = grid_results["distance_values"]
        decay_constants = {}  # Store decay constants for each period

        for col_idx, period_name in enumerate(periods, 1):
            period_color = period_colors.get(period_name, "#666666")
            rep_data = all_rep_data[period_name]

            # Add individual repetition lines with varying styles
            for rep_idx, rep_means in enumerate(rep_data["individual_means"]):
                # Create different transparency levels for each repetition
                opacity = 0.3 + (
                    0.4 * rep_idx / max(1, len(rep_data["individual_means"]) - 1)
                )  # Range 0.3-0.7
                line_style = (
                    "solid" if rep_idx % 2 == 0 else "dash"
                )  # Alternate solid/dash

                fig.add_trace(
                    go.Scatter(
                        x=distance_values,
                        y=rep_means,
                        mode="lines+markers",
                        line=dict(color=period_color, width=1.5, dash=line_style),
                        marker=dict(size=3, color=period_color),
                        opacity=opacity,
                        showlegend=False,  # Remove global legend
                        hovertemplate=f"Rep {rep_idx + 1}<br>Distance: %{{x:.1f}}mm<br>Correlation: %{{y:.3f}}<extra></extra>",
                    ),
                    row=row,
                    col=col_idx,
                )

            # Calculate and add mean line (solid black)
            if len(rep_data["individual_means"]) > 0:
                # Stack all repetition data and compute mean
                all_rep_matrix = np.array(
                    rep_data["individual_means"]
                )  # Shape: (n_reps, n_distances)
                mean_values = np.nanmean(
                    all_rep_matrix, axis=0
                )  # Mean across repetitions

                # Fit both exponential and linear models to mean line
                decay_fit = self._fit_spatial_decay_constant(
                    distance_values, mean_values
                )
                linear_fit = self._fit_linear_slope(
                    distance_values, mean_values
                )
                # Store both fits
                decay_constants[period_name] = {
                    "exponential": decay_fit,
                    "linear": linear_fit
                }

                fig.add_trace(
                    go.Scatter(
                        x=distance_values,
                        y=mean_values,
                        mode="lines",
                        line=dict(color="black", width=3),
                        name="Mean" if row == 1 and col_idx == 1 else None,
                        showlegend=(row == 1 and col_idx == 1),  # Show legend only once
                        hovertemplate="Mean<br>Distance: %{x:.1f}mm<br>Correlation: %{y:.3f}<extra></extra>",
                    ),
                    row=row,
                    col=col_idx,
                )

        return decay_constants

    def _save_distance_decay_figure(
        self, fig: go.Figure, session_filter: str, stimulus_filter: str, feature_type: str
    ) -> None:
        """Save distance decay figure."""
        # Create output filename with feature type
        feature_suffix = {
            "correlation_matrix": "hgc",
            "partial_correlation_matrix": "hgpc"
        }.get(feature_type, feature_type.replace("_matrix", ""))
        
        output_filename = (
            f"{session_filter}_{stimulus_filter}_{feature_suffix}_distance_decay_analysis.html"
        )
        output_path = self.output_dir / output_filename

        # Save figure
        self._save_html_with_compression(fig, output_path)
        print(f"  ✅ {feature_suffix.upper()} distance decay analysis saved")

    def _find_matching_matrix_csvs(
        self,
        feature_type: str,
        session_filter: Optional[str],
        stimulus_filter: Optional[str],
        rep_filter: Optional[int],
        task_filter: Optional[str],
    ) -> List[Path]:
        """Find matrix CSV files matching the specified filters and feature type."""
        csv_files = []

        # Find all matrix CSV files (search recursively in subdirectories)
        patterns = [f"*_{feature_type}_*.csv", f"*_{feature_type}_*.csv.gz"]
        for pattern in patterns:
            for csv_file in self.processed_dir.rglob(pattern):
                # Skip ventral-specific files (e.g., ventral_partial_correlation_matrix)
                if "ventral_" in csv_file.name:
                    continue
                    
                # Parse filename using centralized method
                metadata = self._parse_csv_filename(csv_file)
                if metadata is None:
                    continue

                # Apply filters
                if session_filter:
                    sessions = (
                        session_filter
                        if isinstance(session_filter, list)
                        else [session_filter]
                    )
                    if metadata["session_date"] not in sessions:
                        continue
                if stimulus_filter:
                    stimuli = (
                        stimulus_filter
                        if isinstance(stimulus_filter, list)
                        else [stimulus_filter]
                    )
                    if metadata["stimulus_name"] not in stimuli:
                        continue
                if rep_filter is not None:
                    reps = rep_filter if isinstance(rep_filter, list) else [rep_filter]
                    if metadata["repetition_idx"] not in reps:
                        continue
                if task_filter:
                    tasks = (
                        task_filter
                        if isinstance(task_filter, list)
                        else [task_filter]
                    )
                    if metadata["task"] not in tasks:
                        continue

                csv_files.append(csv_file)

        return sorted(csv_files)

    def _create_matrix_visualization(self, csv_file: Path) -> None:
        """Create 1x2 matrix visualization for a single repetition."""
        print(f"  Creating matrix visualization for {csv_file.name}")

        # Load matrix data
        df = pd.read_csv(csv_file)

        # Extract trial metadata
        trial_info = self._extract_trial_info(df)

        # Prepare matrix data
        matrix_data = self._prepare_matrix_data(df)

        # Prepare speech data (need to find corresponding envelope file for audio)
        speech_data = self._prepare_matrix_speech_data(trial_info)

        # Create figure
        fig = self._create_matrix_figure(matrix_data, speech_data, trial_info)

        # Save figure with different naming
        self._save_matrix_figure(fig, csv_file, trial_info)

    def _create_matrix_visualization_spatial(self, csv_file: Path, feature_type: str = "correlation_matrix") -> None:
        """Create 1x2 matrix visualization for a single repetition with spatial electrode ordering."""
        print(f"  Creating spatial matrix visualization for {csv_file.name}")

        # Load matrix data
        df = pd.read_csv(csv_file)

        # Extract trial metadata
        trial_info = self._extract_trial_info(df)

        # Prepare matrix data with spatial ordering
        matrix_data = self._prepare_matrix_data_spatial(df, feature_type)

        # Prepare speech data (reuse existing logic)
        speech_data = self._prepare_matrix_speech_data(trial_info)

        # Create figure with spatial ordering
        fig = self._create_matrix_figure_spatial(matrix_data, speech_data, trial_info)

        # Save figure with spatial naming
        self._save_matrix_figure_spatial(fig, csv_file, trial_info, feature_type)

    def _prepare_matrix_data_spatial(self, df: pd.DataFrame, feature_type: str = "correlation_matrix") -> dict:
        """Prepare matrix data for visualization with spatial electrode ordering."""
        spatial_pairs = create_spatially_ordered_pairs("logical")
        spatial_columns = []
        pair_distances = []

        # Determine column prefix based on feature type
        if feature_type == "partial_correlation_matrix":
            prefix = "pcor"
        else:
            prefix = "cor"

        for elec1, elec2, distance in spatial_pairs:
            # Try both possible column name orderings
            col_name_option1 = f"{prefix}_{elec1}_{elec2}"
            col_name_option2 = f"{prefix}_{elec2}_{elec1}"
            
            if col_name_option1 in df.columns:
                spatial_columns.append(col_name_option1)
                pair_distances.append(distance)
            elif col_name_option2 in df.columns:
                spatial_columns.append(col_name_option2)  
                pair_distances.append(distance)
            else:
                print(f"    Warning: Neither {col_name_option1} nor {col_name_option2} found")

        print(f"    Using {len(spatial_columns)} spatially ordered correlation pairs")

        if not spatial_columns:
            raise ValueError("No spatially ordered correlation columns found in data")

        # Extract matrix values in spatial order (rows=time windows, cols=spatial electrode pairs)
        matrix_values = df[
            spatial_columns
        ].values  # Shape: (n_windows, n_spatial_pairs)

        # Get time information and adjust to be relative to stimulus onset
        onset_time = df["onset_time"].iloc[0]
        window_times = df["window_start_time"].values - onset_time
        periods = df["period"].values

        # Create electrode pair information in spatial order
        electrode_pairs = [
            (elec1, elec2)
            for elec1, elec2, distance in spatial_pairs[: len(spatial_columns)]
        ]

        # Create electrode markers based on spatial grouping (mark distance boundaries)
        electrode_markers = {}
        distance_boundaries = {}

        current_distance = None
        for i, (elec1, elec2) in enumerate(electrode_pairs):
            distance = pair_distances[i] if i < len(pair_distances) else 0

            # Mark boundaries between distance groups
            if current_distance is None or distance != current_distance:
                distance_boundaries[distance] = i
                current_distance = distance

        return {
            "matrix_values": matrix_values,
            "window_times": window_times,
            "periods": periods,
            "electrode_pairs": electrode_pairs,
            "electrode_markers": electrode_markers,
            "distance_boundaries": distance_boundaries,
            "pair_distances": pair_distances,
            "cor_columns": spatial_columns,
            "spatial_ordering": True,
        }

    def _prepare_matrix_data(self, df: pd.DataFrame, feature_type: str = "correlation_matrix") -> dict:
        """Prepare matrix data for visualization."""
        # Determine column prefix based on feature type
        if feature_type == "partial_correlation_matrix":
            prefix = "pcor_"
        else:
            prefix = "cor_"
            
        # Get all correlation columns (cor_X_Y or pcor_X_Y format)
        cor_columns = [col for col in df.columns if col.startswith(prefix)]

        if not cor_columns:
            raise ValueError(f"No {prefix[:-1]} columns found in data")

        # Extract matrix values (rows=time windows, cols=electrode pairs)
        matrix_values = df[cor_columns].values  # Shape: (n_windows, 8128)

        # Get time information and adjust to be relative to stimulus onset
        onset_time = df["onset_time"].iloc[0]
        window_times = df["window_start_time"].values - onset_time
        periods = df["period"].values

        # Parse electrode pair information from column names
        electrode_pairs = []
        electrode_markers = {}  # Track first occurrence of each electrode

        for col in cor_columns:
            # Extract electrode numbers from cor_X_Y or pcor_X_Y format
            parts = col.split("_")
            if len(parts) == 3 and parts[0] in ["cor", "pcor"]:
                elec1, elec2 = int(parts[1]), int(parts[2])
                electrode_pairs.append((elec1, elec2))

                # Track first occurrence for markers
                if elec1 not in electrode_markers:
                    electrode_markers[elec1] = len(electrode_pairs) - 1
                if elec2 not in electrode_markers:
                    electrode_markers[elec2] = len(electrode_pairs) - 1

        return {
            "matrix_values": matrix_values,
            "window_times": window_times,
            "periods": periods,
            "electrode_pairs": electrode_pairs,
            "electrode_markers": electrode_markers,
            "cor_columns": cor_columns,
        }

    def _prepare_matrix_speech_data(self, trial_info: dict) -> dict:
        """Prepare speech data for matrix visualization (reuses existing logic)."""
        envelope_filename = TrialData.generate_filename(
            session_date=trial_info["session_date"],
            stimulus_name=trial_info["stimulus_name"],
            repetition_idx=trial_info["repetition_idx"],
            trial_id=trial_info["trial_id"],
            feature_type="envelope",
            preprocessing_method=trial_info["preprocessing_method"],
            block_id=trial_info["block_id"],
            task=trial_info["task"],
            extension="csv",
        )

        envelope_path = self.processed_dir / envelope_filename
        envelope_gz_path = self.processed_dir / (envelope_filename + ".gz")

        # Check for both .csv and .csv.gz files
        if envelope_path.exists():
            envelope_df = pd.read_csv(envelope_path)
            # Reuse existing speech data preparation logic (DRY principle)
            return self._prepare_speech_data(envelope_df)
        elif envelope_gz_path.exists():
            envelope_df = pd.read_csv(envelope_gz_path)  # pandas handles .gz automatically
            # Reuse existing speech data preparation logic (DRY principle)
            return self._prepare_speech_data(envelope_df)
        else:
            print(f"    Warning: Envelope file not found: {envelope_filename} or {envelope_filename}.gz")
            return {
                "times": None,
                "mic_envelope": None,
                "mic_raw_value": None,
                "vad_labels": None,
                "periods": None,
                "onset_time": trial_info.get("onset_time"),
                "offset_time": trial_info.get("offset_time"),
            }

    def _create_matrix_figure(
        self, matrix_data: dict, speech_data: dict, trial_info: dict
    ) -> go.Figure:
        """Create 1x2 figure with correlation matrix (left) and audio (right)."""
        # Create subplots: 1 row, 2 columns
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=[
                f"Correlation Matrix ({len(matrix_data['cor_columns'])} pairs)",
                "Audio + Stimulus",
            ],
            column_widths=[0.85, 0.15],  # Matrix gets most space
            horizontal_spacing=0.05,
            # No shared_yaxes to allow different data densities while maintaining zoom sync
        )

        # Add correlation matrix heatmap (left panel)
        self._add_matrix_heatmap(fig, matrix_data, row=1, col=1)

        # Add stimulus markers to both plots (they now have separate y-axes)
        self._add_stimulus_markers_to_matrix(fig, trial_info, row=1, col=1)  # Left plot
        self._add_stimulus_markers_to_matrix(
            fig, trial_info, row=1, col=2
        )  # Right plot

        # Add audio data (right panel)
        self._add_matrix_audio(fig, speech_data, trial_info, row=1, col=2)

        # Apply professional styling
        title = f"Correlation Matrix - {trial_info['session_date']} - {trial_info['stimulus_name']} Rep {trial_info['repetition_idx']}"
        self._update_matrix_layout(fig, trial_info, title, matrix_data)

        return fig

    def _create_matrix_figure_spatial(
        self, matrix_data: dict, speech_data: dict, trial_info: dict
    ) -> go.Figure:
        """Create 1x2 figure with correlation matrix (left) and audio (right) with spatial ordering."""
        # Create subplots: 1 row, 2 columns
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=[
                f"Spatial Correlation Matrix ({len(matrix_data['cor_columns'])} pairs)",
                "Audio + Stimulus",
            ],
            column_widths=[0.85, 0.15],  # Matrix gets most space
            horizontal_spacing=0.05,
            # No shared_yaxes to allow different data densities while maintaining zoom sync
        )

        # Add correlation matrix heatmap with spatial ordering (left panel)
        self._add_matrix_heatmap_spatial(fig, matrix_data, row=1, col=1)

        # Add stimulus markers to both plots (they now have separate y-axes)
        self._add_stimulus_markers_to_matrix(fig, trial_info, row=1, col=1)  # Left plot
        self._add_stimulus_markers_to_matrix(
            fig, trial_info, row=1, col=2
        )  # Right plot

        # Add audio data (right panel)
        self._add_matrix_audio(fig, speech_data, trial_info, row=1, col=2)

        # Apply professional styling with spatial indication
        title = f"Spatial Correlation Matrix - {trial_info['session_date']} - {trial_info['stimulus_name']} Rep {trial_info['repetition_idx']}"
        self._update_matrix_layout_spatial(fig, trial_info, title, matrix_data)

        return fig

    def _add_matrix_heatmap(
        self, fig: go.Figure, matrix_data: dict, row: int, col: int
    ) -> None:
        """Add correlation matrix heatmap to figure."""
        matrix_values = matrix_data["matrix_values"]
        window_times = matrix_data["window_times"]
        electrode_pairs = matrix_data["electrode_pairs"]
        # Note: electrode_markers not needed for this visualization type

        # Create custom hover text with electrode pairs
        hover_text = []
        n_windows, n_pairs = matrix_values.shape
        for i, window_time in enumerate(window_times):
            row_hover = []
            for j, (elec1, elec2) in enumerate(electrode_pairs):
                if i < n_windows and j < n_pairs:
                    corr_val = matrix_values[i, j]
                    row_hover.append(
                        f"Electrodes: {elec1}-{elec2}<br>Time: {window_time:.3f}s<br>Correlation: {corr_val:.3f}"
                    )
                else:
                    row_hover.append(
                        f"Electrodes: {elec1}-{elec2}<br>Time: {window_time:.3f}s<br>Correlation: N/A"
                    )
            hover_text.append(row_hover)

        # Get professional heatmap styling with custom color bar position
        heatmap_style = ProfessionalTheme.get_heatmap_style(
            show_colorbar=True,
            colorbar_title="Correlation",
            colorbar_position={
                "x": 0.40,  # Center under matrix plot
                "y": -0.15,  # Below plot
                "len": 0.5,  # Shorter length
                "thickness": 15,  # Thinner
                "orientation": "h",  # Horizontal
                "xanchor": "center",
            },
        )

        # Remove default hovertemplate to use our custom one
        heatmap_style.pop("hovertemplate", None)

        # Calculate adaptive color scale based on percentiles to remove outliers
        z_min = np.nanmin(matrix_values)
        z_max = np.nanmax(matrix_values)
        z_p02 = np.nanpercentile(matrix_values, 2)
        z_p98 = np.nanpercentile(matrix_values, 98)
        
        # Use percentile-based range for better contrast (removes outliers)
        adaptive_zmin = z_p02
        adaptive_zmax = z_p98
        
        # Create heatmap with adaptive color scale
        fig.add_trace(
            go.Heatmap(
                z=matrix_values,
                x=list(range(len(electrode_pairs))),  # Pair indices on x-axis
                y=window_times,  # Time on y-axis
                zmid=0,  # Center at zero for correlation
                zmin=adaptive_zmin,
                zmax=adaptive_zmax,
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                name="Correlation Matrix",
                **heatmap_style,
            ),
            row=row,
            col=col,
        )

        # Electrode markers removed per user request

    def _add_matrix_heatmap_spatial(
        self, fig: go.Figure, matrix_data: dict, row: int, col: int
    ) -> None:
        """Add correlation matrix heatmap to figure with spatial electrode ordering and distance markers."""
        matrix_values = matrix_data["matrix_values"]
        window_times = matrix_data["window_times"]
        electrode_pairs = matrix_data["electrode_pairs"]
        # distance_boundaries available for future enhancements
        pair_distances = matrix_data["pair_distances"]

        # Create custom hover text with electrode pairs and distances
        hover_text = []
        n_windows, n_pairs = matrix_values.shape
        for i, window_time in enumerate(window_times):
            row_hover = []
            for j, (elec1, elec2) in enumerate(electrode_pairs):
                if i < n_windows and j < n_pairs:
                    corr_val = matrix_values[i, j]
                    distance = pair_distances[j] if j < len(pair_distances) else 0
                    row_hover.append(
                        f"Electrodes: {elec1}-{elec2}<br>Distance: {distance}<br>Time: {window_time:.3f}s<br>Correlation: {corr_val:.3f}"
                    )
                else:
                    row_hover.append(
                        f"Electrodes: {elec1}-{elec2}<br>Time: {window_time:.3f}s<br>Correlation: N/A"
                    )
            hover_text.append(row_hover)

        # Get professional heatmap styling with custom color bar position
        heatmap_style = ProfessionalTheme.get_heatmap_style(
            show_colorbar=True,
            colorbar_title="Correlation",
            colorbar_position={
                "x": 0.40,  # Center under matrix plot
                "y": -0.15,  # Below plot
                "len": 0.5,  # Shorter length
                "thickness": 15,  # Thinner
                "orientation": "h",  # Horizontal
                "xanchor": "center",
            },
        )

        # Remove default hovertemplate to use our custom one
        heatmap_style.pop("hovertemplate", None)

        # Calculate adaptive color scale based on percentiles to remove outliers
        z_min = np.nanmin(matrix_values)
        z_max = np.nanmax(matrix_values)
        z_p02 = np.nanpercentile(matrix_values, 2)
        z_p98 = np.nanpercentile(matrix_values, 98)
        
        # Use percentile-based range for better contrast (removes outliers)
        adaptive_zmin = z_p02
        adaptive_zmax = z_p98
        
        # Create heatmap with adaptive color scale
        fig.add_trace(
            go.Heatmap(
                z=matrix_values,
                x=list(range(len(electrode_pairs))),  # Spatial pair indices on x-axis
                y=window_times,  # Time on y-axis
                zmid=0,  # Center at zero for correlation
                zmin=adaptive_zmin,
                zmax=adaptive_zmax,
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                name="Spatial Correlation Matrix",
                **heatmap_style,
            ),
            row=row,
            col=col,
        )

        # Distance boundary markers now handled via custom x-axis labels

    def _add_stimulus_markers_to_matrix(
        self, fig: go.Figure, trial_info: dict, row: int, col: int
    ) -> None:
        """Add stimulus onset/offset markers to matrix heatmap."""
        onset_time = trial_info.get("onset_time")
        offset_time = trial_info.get("offset_time")

        if onset_time is not None:
            fig.add_hline(
                y=onset_time,
                line=ProfessionalTheme.get_line_style(
                    "accent_green", width=2, dash="dash"
                ),
                annotation_text="Onset",
                annotation_position="right",
                annotation_font=ProfessionalTheme.FONTS["axis_labels"],
                row=row,
                col=col,
            )

        if offset_time is not None:
            fig.add_hline(
                y=offset_time,
                line=ProfessionalTheme.get_line_style(
                    "accent_red", width=2, dash="dash"
                ),
                annotation_text="Offset",
                annotation_position="right",
                annotation_font=ProfessionalTheme.FONTS["axis_labels"],
                row=row,
                col=col,
            )

    def _add_matrix_audio(
        self, fig: go.Figure, speech_data: dict, trial_info: dict, row: int, col: int
    ) -> None:
        """Add audio waveform to figure (right panel)."""
        if speech_data["times"] is None or speech_data["mic_raw_value"] is None:
            # Add placeholder if no audio data
            fig.add_trace(
                go.Scatter(
                    x=[0],
                    y=[0],
                    mode="markers",
                    marker=dict(color="gray", size=1),
                    name="No Audio Data",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            return

        # Add microphone waveform
        fig.add_trace(
            go.Scatter(
                x=speech_data["mic_raw_value"],
                y=speech_data["times"],
                mode="lines",
                line=dict(color="black", width=1),
                name="Microphone",
                showlegend=False,
                hovertemplate="Time: %{y:.3f}s<br>Amplitude: %{x:.0f}<extra></extra>",
            ),
            row=row,
            col=col,
        )

        # Stimulus markers now added separately to both plots

    def _update_matrix_layout(
        self, fig: go.Figure, trial_info: dict, title: str, matrix_data: dict
    ) -> None:
        """Update figure layout for matrix visualization with professional styling."""
        # Get professional layout (wider for 16" MacBook Pro)
        layout = ProfessionalTheme.get_figure_layout(
            title=title,
            width=1800,  # Increased from 1400 for better detail
            height=900,  # Slightly taller too
            showlegend=False,
        )

        # Apply the layout
        fig.update_layout(**layout)

        # Update x-axis (electrode pairs) with professional styling
        matrix_axis_style = ProfessionalTheme.get_axis_style(
            "Electrode Pairs", show_grid=True
        )
        fig.update_xaxes(**matrix_axis_style, row=1, col=1)

        # Update x-axis (audio amplitude) with professional styling
        audio_axis_style = ProfessionalTheme.get_axis_style(
            "Amplitude", show_grid=False
        )
        fig.update_xaxes(**audio_axis_style, row=1, col=2)

        # Update y-axes (time) with professional styling
        # Both axes need identical ranges for zoom synchronization
        time_axis_style = ProfessionalTheme.get_axis_style("Time (s)", show_grid=True)

        # Get the actual time range from correlation matrix data for synchronization
        matrix_time_range = [
            matrix_data["window_times"].min(),
            matrix_data["window_times"].max(),
        ]

        # Left plot (correlation matrix): Use matrix time range
        fig.update_yaxes(
            **time_axis_style,
            range=matrix_time_range,  # Explicit range instead of autorange
            row=1,
            col=1,
        )

        # Right plot (audio): Use same time range for perfect alignment
        audio_axis_style = ProfessionalTheme.get_axis_style("Time (s)", show_grid=True)
        fig.update_yaxes(
            **audio_axis_style,
            range=matrix_time_range,  # Same explicit range as left plot
            showticklabels=False,  # Hide duplicate time labels
            row=1,
            col=2,
        )

    def _update_matrix_layout_spatial(
        self, fig: go.Figure, trial_info: dict, title: str, matrix_data: dict
    ) -> None:
        """Update figure layout for matrix visualization with spatial ordering and professional styling."""
        # Get professional layout (wider for 16" MacBook Pro)
        layout = ProfessionalTheme.get_figure_layout(
            title=title,
            width=1800,  # Increased from 1400 for better detail
            height=900,  # Slightly taller too
            showlegend=False,
        )

        # Apply the layout
        fig.update_layout(**layout)

        # Create custom x-axis ticks and labels for spatial regions
        pair_distances = matrix_data["pair_distances"]
        total_pairs = len(matrix_data["electrode_pairs"])

        # Define major distance groups for labeling
        distance_groups = [
            (1, 2, "Local"),  # Distance 1-2: immediate neighbors
            (3, 7, "Regional"),  # Distance 3-7: regional correlations
            (8, 99, "Cross-grid"),  # Distance 8+: cross-grid correlations
        ]

        tick_positions = []
        tick_labels = []

        # Find region boundaries and centers
        current_pos = 0
        for min_dist, max_dist, label in distance_groups:
            # Find start of this distance group
            start_pos = current_pos
            while (
                start_pos < len(pair_distances) and pair_distances[start_pos] < min_dist
            ):
                start_pos += 1

            # Find end of this distance group
            end_pos = start_pos
            while end_pos < len(pair_distances) and pair_distances[end_pos] <= max_dist:
                end_pos += 1

            # Only add label if this group exists
            if start_pos < end_pos:
                center_pos = (start_pos + end_pos - 1) / 2
                tick_positions.append(center_pos)

                # Count pairs in this group
                group_size = end_pos - start_pos
                tick_labels.append(f"{label}\n({group_size} pairs)")

                current_pos = end_pos

        # Add boundary markers at start and end
        boundary_positions = [0, total_pairs - 1]
        boundary_labels = ["", ""]

        all_tick_positions = boundary_positions + tick_positions
        all_tick_labels = boundary_labels + tick_labels

        # Update x-axis (electrode pairs) with custom spatial region labels
        matrix_axis_style = ProfessionalTheme.get_axis_style(
            "Spatial Regions", show_grid=True
        )
        fig.update_xaxes(
            **matrix_axis_style,
            tickvals=all_tick_positions,
            ticktext=all_tick_labels,
            tickangle=0,  # Keep labels horizontal
            row=1,
            col=1,
        )

        # Update x-axis (audio amplitude) with professional styling
        audio_axis_style = ProfessionalTheme.get_axis_style(
            "Amplitude", show_grid=False
        )
        fig.update_xaxes(**audio_axis_style, row=1, col=2)

        # Update y-axes (time) with professional styling
        # Both axes need identical ranges for zoom synchronization
        time_axis_style = ProfessionalTheme.get_axis_style("Time (s)", show_grid=True)

        # Get the actual time range from correlation matrix data for synchronization
        matrix_time_range = [
            matrix_data["window_times"].min(),
            matrix_data["window_times"].max(),
        ]

        # Left plot (correlation matrix): Use matrix time range
        fig.update_yaxes(
            **time_axis_style,
            range=matrix_time_range,  # Explicit range instead of autorange
            row=1,
            col=1,
        )

        # Right plot (audio): Use same time range for perfect alignment
        audio_axis_style = ProfessionalTheme.get_axis_style("Time (s)", show_grid=True)
        fig.update_yaxes(
            **audio_axis_style,
            range=matrix_time_range,  # Same explicit range as left plot
            showticklabels=False,  # Hide duplicate time labels
            row=1,
            col=2,
        )

    def _save_matrix_figure(
        self, fig: go.Figure, csv_file: Path, trial_info: dict
    ) -> None:
        """Save matrix figure with specific naming."""
        # Create output filename for matrix visualization
        output_filename = TrialData.generate_filename(
            session_date=trial_info["session_date"],
            stimulus_name=trial_info["stimulus_name"],
            repetition_idx=trial_info["repetition_idx"],
            trial_id=trial_info["trial_id"],
            feature_type="correlation_matrix",
            preprocessing_method=trial_info["preprocessing_method"],
            block_id=trial_info["block_id"],
            task=trial_info["task"],
            extension="html",
        ).replace(".html", "_visualization.html")

        output_path = self.output_dir / output_filename

        # Save figure
        self._save_html_with_compression(fig, output_path)

    def _save_matrix_figure_spatial(
        self, fig: go.Figure, csv_file: Path, trial_info: dict, feature_type: str = "correlation_matrix"
    ) -> None:
        """Save matrix figure with specific naming for spatial ordering."""
        # Create output filename for matrix visualization
        output_filename = TrialData.generate_filename(
            session_date=trial_info["session_date"],
            stimulus_name=trial_info["stimulus_name"],
            repetition_idx=trial_info["repetition_idx"],
            trial_id=trial_info["trial_id"],
            feature_type=feature_type,
            preprocessing_method=trial_info["preprocessing_method"],
            block_id=trial_info["block_id"],
            task=trial_info["task"],
            extension="html",
        ).replace(".html", "_visualization_spatial.html")

        output_path = self.output_dir / output_filename

        # Save figure
        self._save_html_with_compression(fig, output_path)

    def _add_decay_constant_annotations(
        self, fig, periods, dorsal_decay_constants, ventral_decay_constants
    ):
        """Add exponential lambda and linear slope annotations to the bottom of each subplot."""

        # Add annotations for dorsal grid (top row)
        for col_idx, period_name in enumerate(periods, 1):
            if period_name in dorsal_decay_constants:
                fits = dorsal_decay_constants[period_name]
                exp_fit = fits["exponential"]
                lin_fit = fits["linear"]
                
                # Create annotation text with both metrics
                annotation_lines = []
                if exp_fit["success"]:
                    annotation_lines.append(f"λ = {exp_fit['lambda']:.1f}mm (R² = {exp_fit['r_squared']:.2f})")
                if lin_fit["success"]:
                    annotation_lines.append(f"slope = {lin_fit['slope']:.1e}/mm (R² = {lin_fit['r_squared']:.2f})")
                
                if annotation_lines:
                    # Use correct xref format: 'x domain' for subplot 1, 'x2 domain' etc for others
                    xref = "x domain" if col_idx == 1 else f"x{col_idx} domain"
                    yref = "y domain" if col_idx == 1 else f"y{col_idx} domain"

                    fig.add_annotation(
                        text="<br>".join(annotation_lines),
                        x=0.5,
                        y=0.85,  # Near top, just below subplot title
                        xref=xref,
                        yref=yref,
                        xanchor="center",
                        yanchor="top",
                        showarrow=False,
                        font=dict(size=11, color="black", family="Arial"),
                        bgcolor="rgba(255, 255, 255, 0.9)",
                        bordercolor="black",
                        borderwidth=1,
                        row=1,
                        col=col_idx,
                    )

        # Add annotations for ventral grid (bottom row)
        for col_idx, period_name in enumerate(periods, 1):
            if period_name in ventral_decay_constants:
                fits = ventral_decay_constants[period_name]
                exp_fit = fits["exponential"]
                lin_fit = fits["linear"]
                
                # Create annotation text with both metrics
                annotation_lines = []
                if exp_fit["success"]:
                    annotation_lines.append(f"λ = {exp_fit['lambda']:.1f}mm (R² = {exp_fit['r_squared']:.2f})")
                if lin_fit["success"]:
                    annotation_lines.append(f"slope = {lin_fit['slope']:.1e}/mm (R² = {lin_fit['r_squared']:.2f})")
                
                if annotation_lines:
                    # Bottom row subplot indices: 4, 5, 6 for a 2x3 layout
                    subplot_idx = len(periods) + col_idx
                    xref = "x domain" if subplot_idx == 1 else f"x{subplot_idx} domain"
                    yref = "y domain" if subplot_idx == 1 else f"y{subplot_idx} domain"

                    fig.add_annotation(
                        text="<br>".join(annotation_lines),
                        x=0.5,
                        y=0.85,  # Near top, just below subplot title
                        xref=xref,
                        yref=yref,
                        xanchor="center",
                        yanchor="top",
                        showarrow=False,
                        font=dict(size=11, color="black", family="Arial"),
                        bgcolor="rgba(255, 255, 255, 0.9)",
                        bordercolor="black",
                        borderwidth=1,
                        row=2,
                        col=col_idx,
                    )

    def _add_repetition_annotations(
        self, fig, periods, dorsal_results, ventral_results
    ):
        """Add small repetition indicators to each subplot."""

        # Add for dorsal grid (top row)
        for col_idx, period_name in enumerate(periods, 1):
            if period_name in dorsal_results["all_rep_data"]:
                n_reps = len(
                    dorsal_results["all_rep_data"][period_name]["individual_means"]
                )
                rep_text = (
                    f"Repetitions 1-{n_reps}\nSolid line = Average"
                    if n_reps > 1
                    else "Repetition 1"
                )

                fig.add_annotation(
                    text=rep_text,
                    x=2,
                    y=-0.25,  # Lower-left corner
                    xref=f"x{col_idx}",
                    yref=f"y{col_idx}",
                    xanchor="left",
                    yanchor="bottom",
                    showarrow=False,
                    font=dict(size=8, color="gray"),
                    row=1,
                    col=col_idx,
                )

        # Add for ventral grid (bottom row)
        for col_idx, period_name in enumerate(periods, 1):
            if period_name in ventral_results["all_rep_data"]:
                n_reps = len(
                    ventral_results["all_rep_data"][period_name]["individual_means"]
                )
                rep_text = (
                    f"Repetitions 1-{n_reps}\nSolid line = Average"
                    if n_reps > 1
                    else "Repetition 1"
                )

                fig.add_annotation(
                    text=rep_text,
                    x=2,
                    y=-0.25,  # Lower-left corner
                    xref=f"x{len(periods) + col_idx}",
                    yref=f"y{len(periods) + col_idx}",
                    xanchor="left",
                    yanchor="bottom",
                    showarrow=False,
                    font=dict(size=8, color="gray"),
                    row=2,
                    col=col_idx,
                )

    def _calculate_decay_constants_for_export(self, results: dict) -> dict:
        """Calculate decay constants for CSV export by fitting to mean correlation data."""
        decay_constants = {}
        distance_values = results["distance_values"]

        for period in results["periods"]:
            if period not in results["all_rep_data"]:
                continue

            # Calculate mean values across repetitions
            individual_means = results["all_rep_data"][period]["individual_means"]
            if len(individual_means) > 0:
                all_rep_matrix = np.array(individual_means)
                mean_values = np.nanmean(all_rep_matrix, axis=0)

                # Fit both exponential and linear models to mean line
                decay_fit = self._fit_spatial_decay_constant(
                    distance_values, mean_values
                )
                linear_fit = self._fit_linear_slope(
                    distance_values, mean_values
                )
                decay_constants[period] = {
                    "exponential": decay_fit,
                    "linear": linear_fit
                }
            else:
                decay_constants[period] = {
                    "exponential": {
                        "lambda": np.nan,
                        "rho_0": np.nan,
                        "r_squared": np.nan,
                        "success": False,
                    },
                    "linear": {
                        "slope": np.nan,
                        "intercept": np.nan,
                        "r_squared": np.nan,
                        "success": False,
                    }
                }

        return decay_constants

    def _save_distance_decay_data(
        self,
        session_date: str,
        stimulus_name: str,
        dorsal_results: dict,
        ventral_results: dict,
        dorsal_decay_constants: dict,
        ventral_decay_constants: dict,
    ) -> None:
        """Save processed correlation vs distance data as CSV for future analysis."""
        output_data = []

        # Process both grids
        for grid_name, (results, decay_constants) in [
            ("dorsal", (dorsal_results, dorsal_decay_constants)),
            ("ventral", (ventral_results, ventral_decay_constants)),
        ]:
            for period in results["periods"]:
                if period not in results["all_rep_data"]:
                    continue

                # Get individual repetition data
                individual_means = results["all_rep_data"][period]["individual_means"]
                unique_distances = results["distance_values"]

                # Get decay constant for this period/grid if available
                lambda_fit = None
                r_squared = None
                if period in decay_constants:
                    decay_fit = decay_constants[period]
                    if decay_fit["success"]:
                        lambda_fit = decay_fit["lambda"]
                        r_squared = decay_fit["r_squared"]

                # Add data for each repetition
                for rep_idx, rep_data in enumerate(individual_means):
                    for dist_idx, distance in enumerate(unique_distances):
                        if dist_idx < len(
                            rep_data
                        ):  # Ensure we have data for this distance
                            output_data.append(
                                {
                                    "session_date": session_date,
                                    "stimulus_name": stimulus_name,
                                    "grid": grid_name,
                                    "period": period,
                                    "repetition": rep_idx + 1,
                                    "distance_mm": distance,
                                    "correlation": rep_data[dist_idx],
                                    "lambda_mm": lambda_fit,
                                    "r_squared": r_squared,
                                }
                            )

        if not output_data:
            print(f"    Warning: No data to save for {session_date}_{stimulus_name}")
            return

        # Create feature data directory path
        feature_data_dir = self.processed_dir
        feature_data_dir.mkdir(parents=True, exist_ok=True)

        # Save as CSV in feature data directory
        csv_filename = f"{session_date}_{stimulus_name}_correlation_distance_data.csv"
        csv_path = feature_data_dir / csv_filename

        df = pd.DataFrame(output_data)
        df.to_csv(csv_path, index=False)

        print(f"  📊 Saved correlation data: {csv_filename} ({len(output_data)} rows)")
