"""
Training utilities for VAD models in ECoG Stability Project

Contains utility functions for data processing and visualization:
- normalize_ecog_data(): ECoG data normalization methods
- create_dataloaders(): DataLoader creation with session-based splits
- get_dataloader_summary(): DataLoader statistics and analysis
- generate_trial_visualization(): Trial-level visualization generation

For experiment orchestration functions (run_exp, training, generation),
see src.models.exp1.run_exp module.
"""

import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from plotly.subplots import make_subplots
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.models.exp1.training_diagnostics import VADTrainingDiagnostics
from src.models.exp1.vad_evaluator import create_vad_evaluator
from src.utils.correlation_utils import fisher_z_transform
from src.visualization.professional_theme import ProfessionalTheme


def _generate_correlation_ventral_visualization(
    trial_ecog,  # (seq_len, 2016) - Correlation data
    trial_labels,  # (seq_len,) - Ground truth labels  
    predictions,  # (seq_len,) - Model predictions
    probabilities,  # (seq_len,) - Speech probabilities
    trial_metadata,  # Trial metadata dict
    session_metadata,  # Session metadata dict
    epoch,  # Current epoch number
    trial_index,  # Trial index in dataloader
    output_dir,  # Base output directory
    dataloader_type,  # "train", "test", "validation", "online_1", etc.
    time_axis,  # Time axis array
):
    """
    Generate visualization for ventral correlation features.
    
    Creates 3-panel layout (50% + 25% + 25%):
    - Top panel (50%): Ventral correlation features heatmap
    - Middle panel (25%): VAD predictions vs ground truth
    - Bottom panel (25%): Speech probability output
    """
    
    # Create output subdirectory
    viz_dir = Path(output_dir) / f"{dataloader_type}_trial_visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename with epoch info
    session_date = session_metadata.get("session_date", "unknown_date")
    stimulus_name = trial_metadata.get("stimulus_name", "unknown_stimulus")
    trial_id = trial_metadata.get("trial_id", trial_index)

    # Clean up metadata values
    if isinstance(session_date, (list, tuple)) and len(session_date) > 0:
        session_date = str(session_date[0])
    else:
        session_date = str(session_date)

    if isinstance(stimulus_name, (list, tuple)) and len(stimulus_name) > 0:
        stimulus_name = str(stimulus_name[0])
    else:
        stimulus_name = str(stimulus_name)

    if hasattr(trial_id, "item"):
        trial_id = trial_id.item()
    elif isinstance(trial_id, (list, tuple)) and len(trial_id) > 0:
        trial_id = trial_id[0]
        if hasattr(trial_id, "item"):
            trial_id = trial_id.item()
    trial_id = str(trial_id)

    # Create descriptive filename
    filename = (
        f"{session_date}_{stimulus_name}_trial_{trial_id}_"
        f"vad_prediction_epoch_{epoch:03d}_{dataloader_type}.html"
    )
    output_path = viz_dir / filename

    # Calculate trial-level performance metrics
    trial_accuracy = np.mean(predictions == trial_labels)
    trial_f1 = (
        2
        * np.sum((predictions == 1) & (trial_labels == 1))
        / (np.sum(predictions == 1) + np.sum(trial_labels == 1) + 1e-8)
    )

    # Professional subplot titles for correlation
    subplot_titles = [
        "Ventral Correlation Features (2016 features)",
        "Voice Activity Detection: Ground Truth vs Predictions", 
        "Speech Probability Output",
    ]

    # Create figure with 3 panels: 50% + 25% + 25%
    fig = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=subplot_titles,
        vertical_spacing=ProfessionalTheme.LAYOUT["subplot_spacing"]["vertical"],
        row_heights=[0.5, 0.25, 0.25],  # 50% + 25% + 25%
        shared_xaxes=True,
    )

    # Apply professional subplot title styling
    for i, title in enumerate(subplot_titles):
        fig.layout.annotations[i].update(font=ProfessionalTheme.FONTS["subplot_title"])

    # Top panel (50%): Correlation features heatmap
    # For visualization, display all features as requested
    # No sampling needed - show full 2016 feature heatmap
    sampled_features = trial_ecog

    corr_style = ProfessionalTheme.get_heatmap_style(
        show_colorbar=True,
        colorbar_title="Correlation (normalized)",
        colorbar_position={"y": 0.75, "len": 0.5},  # Center on top panel
    )

    fig.add_trace(
        go.Heatmap(
            z=sampled_features.T,
            x=time_axis,
            **corr_style,
            name="Correlation Features",
            showlegend=False,  # Don't show in legend to avoid confusion
        ),
        row=1, col=1
    )

    # Middle panel (25%): VAD predictions with color-coded accuracy
    prediction_errors = predictions != trial_labels
    
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=trial_labels,
            mode="lines",
            name="Ground Truth",
            line=dict(color=ProfessionalTheme.COLORS["accent_green"], width=3),
            legendgroup="vad",
            showlegend=True,
        ),
        row=2, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=predictions,
            mode="markers",
            name="Predictions",
            marker=dict(
                color=["red" if error else "blue" for error in prediction_errors],
                size=4,
                opacity=0.7,
            ),
            legendgroup="vad",
            showlegend=True,
        ),
        row=2, col=1
    )

    # Add prediction error indicators
    error_times = time_axis[prediction_errors]
    if len(error_times) > 0:
        fig.add_trace(
            go.Scatter(
                x=error_times,
                y=np.ones(len(error_times)) * 1.1,
                mode="markers",
                name="Prediction Error",
                marker=dict(
                    symbol="x",
                    color="red",
                    size=10,
                    line=dict(width=2, color="darkred"),
                ),
                legendgroup="vad",
                showlegend=True,
            ),
            row=2, col=1
        )

    # Bottom panel (25%): Speech probability with gradient fill
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=probabilities,
            mode="lines",
            name="Speech Probability",
            line=dict(color="blue", width=3),
            fill="tozeroy",
            fillcolor="rgba(0, 100, 200, 0.4)",  # More distinct blue
            legendgroup="probability",  # Different group from VAD
            showlegend=True,
        ),
        row=3, col=1
    )

    # Professional layout styling
    title_text = f"Voice Activity Detection Analysis | {session_date} | {stimulus_name} | Trial {trial_id} | {dataloader_type.title()} Session"
    
    # Professional layout styling
    layout_config = ProfessionalTheme.get_figure_layout(
        title=title_text,
        height=800,  # Adjust height for 3-panel layout
        showlegend=True,
    )
    layout_config.update({
        "legend": {
            "orientation": "h",  # Horizontal layout for better spacing
            "yanchor": "bottom",
            "y": -0.25,  # Move even lower to clear x-axis label completely
            "xanchor": "center", 
            "x": 0.5,  # Center horizontally
            "font": {"size": 11, "family": "Arial"},
            "bgcolor": "rgba(255,255,255,0.95)",
            "bordercolor": "rgba(0,0,0,0.4)",
            "borderwidth": 1,
            "itemwidth": 50,  # Wider items for horizontal layout
            "itemsizing": "constant",
            "tracegroupgap": 30,  # Large gap between groups
            "itemclick": "toggleothers",
            "itemdoubleclick": "toggle",
        }
    })
    fig.update_layout(**layout_config)

    # Update axes with professional styling
    # X-axis styling (only on bottom panel)
    x_axis_style = ProfessionalTheme.get_axis_style("Frame Index", show_grid=True)
    fig.update_xaxes(
        **x_axis_style,
        row=3, col=1  # Only show x-axis title on bottom panel
    )

    # Y-axes styling for each panel
    feature_axis_style = ProfessionalTheme.get_axis_style("Correlation Pairs", show_grid=True)
    fig.update_yaxes(**feature_axis_style, row=1, col=1)
    
    activity_axis_style = ProfessionalTheme.get_axis_style("Activity", show_grid=True)
    fig.update_yaxes(**activity_axis_style, row=2, col=1)
    
    probability_axis_style = ProfessionalTheme.get_axis_style("Probability", show_grid=True)
    fig.update_yaxes(**probability_axis_style, row=3, col=1)

    # Add professional epoch badge
    ProfessionalTheme.add_epoch_badge(fig, epoch)

    # Add performance metrics inset
    metrics = {"Accuracy": trial_accuracy, "F1": trial_f1}
    ProfessionalTheme.add_performance_inset(fig, metrics)

    # Save HTML file with high quality settings
    config = {
        "displayModeBar": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["pan2d", "lasso2d"],
        "responsive": True,
    }

    # Save with compression using the same pattern as partial correlation visualization
    from src.models.exp2.training_utils import _save_compressed_html
    compressed_path, compressed_size = _save_compressed_html(fig, output_path)
    
    print(f"✅ Correlation visualization saved: {Path(compressed_path).name} ({compressed_size:.1f} MB)")
    
    return compressed_path


def normalize_ecog_data(
    ecog_data, method="per_electrode_per_trial", trim_percentage=10, epsilon=1e-8
):
    """
    Normalize ECoG/correlation data for stable LSTM training.

    Args:
        ecog_data: Tensor of shape (batch, time, channels/features)
        method: Normalization method
            - "per_electrode_per_trial": Standard mean/std per electrode per trial
            - "per_electrode_per_trial_trimmed": Robust normalization excluding top percentile values
            - "fisher_z_transform": Apply Fisher Z-transform to full matrix (for correlation features)
        trim_percentage: Percentile of highest amplitude values to exclude from baseline calculation (used with trimmed methods)
        epsilon: Small value to avoid division by zero

    Returns:
        Normalized tensor of same shape
    """
    if method == "per_electrode_per_trial":
        # Standard normalization - includes all data (including speech periods)
        mean = ecog_data.mean(
            dim=1, keepdim=True
        )  # (batch, 1, channels) the mean across time
        std = ecog_data.std(
            dim=1, keepdim=True
        )  # (batch, 1, channels) the std across time
        return (ecog_data - mean) / (std + epsilon)  # Returns (batch, time, channels)

    elif method == "per_electrode_per_trial_trimmed":
        # Robust normalization using percentile-based value trimming
        # Excludes highest amplitude values (likely speech periods) from baseline calculation
        # This prevents speech activity from contaminating the "rest" baseline statistics
        batch_size, time_steps, channels = ecog_data.shape
        normalized_data = ecog_data.clone()

        for batch_idx in range(batch_size):
            for channel_idx in range(channels):
                channel_data = ecog_data[batch_idx, :, channel_idx]

                # Calculate percentile threshold to exclude highest amplitude values
                # trim_percentage=10 means exclude top 10% of values (highest amplitudes)
                percentile_threshold = (
                    100 - trim_percentage
                )  # e.g., 90th percentile for 10% trim
                threshold_value = torch.quantile(
                    channel_data, percentile_threshold / 100.0
                )

                # Create mask for values below threshold (exclude high amplitude periods)
                below_threshold_mask = channel_data <= threshold_value

                # Only use values below threshold for computing robust statistics
                if below_threshold_mask.sum() > 1:  # Need at least 2 samples for std
                    robust_values = channel_data[below_threshold_mask]
                    robust_mean = robust_values.mean()
                    robust_std = robust_values.std()
                else:
                    # Fallback to all data if too few samples after trimming
                    robust_mean = channel_data.mean()
                    robust_std = channel_data.std()

                # Apply normalization to ALL data (including trimmed values) using robust statistics
                normalized_data[batch_idx, :, channel_idx] = (
                    channel_data - robust_mean
                ) / (robust_std + epsilon)

        return normalized_data

    elif method == "global":
        # Single mean/std across all data
        mean = ecog_data.mean()
        std = ecog_data.std()
        return (ecog_data - mean) / (std + epsilon)

    elif method == "fisher_z_transform":
        # Apply Fisher Z-transform to correlation matrix data
        # This is specifically for correlation matrices where values are in [-1, 1] range
        return fisher_z_transform(ecog_data)

    elif method == "none":
        # No normalization
        return ecog_data

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def apply_normalization_with_config(ecog_data, normalization_config):
    """
    Apply normalization using a configuration dictionary for hyperparameter search compatibility.

    Args:
        ecog_data: Tensor of shape (batch, time, channels)
        normalization_config: Dict with 'method' and optional 'trim_percentage'

    Returns:
        Normalized tensor of same shape
    """
    method = normalization_config.get("method", "per_electrode_per_trial")
    trim_percentage = normalization_config.get("trim_percentage", 10)

    return normalize_ecog_data(
        ecog_data, method=method, trim_percentage=trim_percentage
    )


def create_dataloaders(study_dataset, batch_size=1, shuffle=True, num_workers=0, generator_seed=42):
    """
    Create data loaders split by session type with reproducible shuffling.

    Args:
        study_dataset: SyllableRepetitionTaskDataSet instance
        batch_size: Batch size for data loaders
        shuffle: Whether to shuffle data (except for online sessions)
        num_workers: Number of worker processes for data loading
        generator_seed: Seed for torch.Generator to ensure reproducible shuffling

    Returns:
        Dictionary of DataLoaders with keys:
        - "train": Training session data (session_type=0)
        - "test": Test session data (session_type=1)
        - "validation": Validation session data (session_type=2)
        - "online_1", "online_2", "online_3": Online sessions (session_type=3,4,5)
    """

    # 🎲 Create reproducible generator for DataLoader shuffling
    # This ensures consistent results across multiple script runs
    generator = torch.Generator()
    generator.manual_seed(generator_seed)

    # Group trial indices by integer session type
    session_groups = defaultdict(list)

    for trial_idx in range(len(study_dataset)):
        sample = study_dataset[trial_idx]
        session_meta = sample["session_metadata"]
        session_type = session_meta["session_type"]  # Now an integer 0-5

        session_groups[session_type].append(trial_idx)

    # Create data loaders
    dataloaders = {}

    # Session type mapping
    session_type_names = {
        0: "train",
        1: "test",
        2: "validation",
        3: "online_1",
        4: "online_2",
        5: "online_3",
    }

    # Create DataLoaders for each session type
    for session_type_int, session_name in session_type_names.items():
        if (
            session_type_int in session_groups
            and len(session_groups[session_type_int]) > 0
        ):
            subset = Subset(study_dataset, session_groups[session_type_int])

            # Don't shuffle online sessions (preserve temporal order)
            use_shuffle = shuffle if session_type_int < 3 else False

            dataloaders[session_name] = DataLoader(
                subset,
                batch_size=batch_size,
                shuffle=use_shuffle,
                num_workers=num_workers,
                generator=generator if use_shuffle else None,  # 🎲 Reproducible shuffling
            )
            print(
                f"Created {session_name} DataLoader: {len(session_groups[session_type_int])} trials"
            )
        else:
            print(
                f"Warning: No trials found for session type '{session_name}' (session_type={session_type_int})"
            )

    print(f"\nTotal DataLoaders created: {len(dataloaders)}")
    return dataloaders


def get_dataloader_summary(dataloaders, sample_size=50):
    """
    Print summary statistics for all data loaders including sequence length distributions.

    Args:
        dataloaders: Dictionary of DataLoaders from create_dataloaders()
        sample_size: Number of samples to analyze for length distribution (default: 50)
    """
    print("\nDataLoader Summary:")
    print("=" * 70)

    total_trials = 0
    all_sequence_info = {}

    for name, dataloader in dataloaders.items():
        num_trials = len(dataloader.dataset)
        num_batches = len(dataloader)
        total_trials += num_trials

        # Sample trials to analyze sequence lengths
        sample_indices = random.sample(range(num_trials), min(sample_size, num_trials))
        sequence_lengths = []
        label_lengths = []

        for idx in sample_indices:
            sample = dataloader.dataset[idx]
            seq_len = sample["samples"].shape[0]  # First dimension is time
            label_len = sample["labels"].shape[0]
            sequence_lengths.append(seq_len)
            label_lengths.append(label_len)

        # Calculate statistics
        seq_stats = {
            "min": min(sequence_lengths),
            "max": max(sequence_lengths),
            "mean": np.mean(sequence_lengths),
            "std": np.std(sequence_lengths),
            "unique_lengths": len(set(sequence_lengths)),
        }

        all_sequence_info[name] = seq_stats

        # Display summary
        print(f"{name:12}: {num_trials:4} trials, {num_batches:3} batches")
        print(
            f"{'':12}  Seq Len: {seq_stats['min']:3}-{seq_stats['max']:3} "
            f"(μ={seq_stats['mean']:.1f}±{seq_stats['std']:.1f}, "
            f"{seq_stats['unique_lengths']} unique)"
        )

    print("-" * 70)
    print(f"{'Total':12}: {total_trials:4} trials")

    # Overall sequence length analysis
    print(f"\nSequence Length Analysis (sampled {sample_size} trials per dataloader):")
    print("-" * 70)
    for name, stats in all_sequence_info.items():
        if stats["unique_lengths"] == 1:
            print(f"{name:12}: FIXED LENGTH ({stats['min']} frames) ✓")
        else:
            print(
                f"{name:12}: VARIABLE LENGTH ({stats['unique_lengths']} different lengths)"
            )

    print("=" * 70)


def generate_trial_visualization(
    trial_ecog,  # (seq_len, 2016) - Correlation data
    trial_labels,  # (seq_len,) - Ground truth labels
    predictions,  # (seq_len,) - Model predictions
    probabilities,  # (seq_len,) - Speech probabilities
    trial_metadata,  # Trial metadata dict
    session_metadata,  # Session metadata dict
    epoch,  # Current epoch number
    trial_index,  # Trial index in dataloader
    output_dir,  # Base output directory
    dataloader_type,  # "train", "test", "validation", "online_1", etc.
):
    """
    Generate professional VAD prediction visualization HTML file for correlation features.

    Uses the new correlation visualization approach that properly handles
    the 2016 correlation features instead of incorrectly splitting them
    into dorsal/ventral grids.
    """
    
    # Create time axis
    time_axis = np.arange(len(trial_labels))
    
    # Use the new correlation visualization function
    return _generate_correlation_ventral_visualization(
        trial_ecog=trial_ecog,
        trial_labels=trial_labels,
        predictions=predictions,
        probabilities=probabilities,
        trial_metadata=trial_metadata,
        session_metadata=session_metadata,
        epoch=epoch,
        trial_index=trial_index,
        output_dir=output_dir,
        dataloader_type=dataloader_type,
        time_axis=time_axis,
    )


def generate_trial_visualization_old(
    trial_ecog,  # (seq_len, 128) - ECoG data
    trial_labels,  # (seq_len,) - Ground truth labels
    predictions,  # (seq_len,) - Model predictions
    probabilities,  # (seq_len,) - Speech probabilities
    trial_metadata,  # Trial metadata dict
    session_metadata,  # Session metadata dict
    epoch,  # Current epoch number
    trial_index,  # Trial index in dataloader
    output_dir,  # Base output directory
    dataloader_type,  # "train", "test", "validation", "online_1", etc.
):
    """
    OLD VERSION - Generate professional VAD prediction visualization HTML file.

    Creates publication-quality plot with:
    - Professional styling and typography
    - Ground truth vs predicted labels with color-coded accuracy
    - Speech probability overlay with gradient fill
    - Epoch badge and performance metrics
    - Synchronized x-axes for coordinated analysis
    """

    # Create output subdirectory
    viz_dir = Path(output_dir) / f"{dataloader_type}_trial_visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename with epoch info - extract clean values from lists/tensors
    session_date = session_metadata.get("session_date", "unknown_date")
    stimulus_name = trial_metadata.get("stimulus_name", "unknown_stimulus")
    trial_id = trial_metadata.get("trial_id", trial_index)

    # Clean up metadata values (remove list brackets, tensor notation)
    if isinstance(session_date, (list, tuple)) and len(session_date) > 0:
        session_date = str(session_date[0])
    else:
        session_date = str(session_date)

    if isinstance(stimulus_name, (list, tuple)) and len(stimulus_name) > 0:
        stimulus_name = str(stimulus_name[0])
    else:
        stimulus_name = str(stimulus_name)

    if hasattr(trial_id, "item"):  # Handle tensor
        trial_id = trial_id.item()
    elif isinstance(trial_id, (list, tuple)) and len(trial_id) > 0:
        trial_id = trial_id[0]
        if hasattr(trial_id, "item"):
            trial_id = trial_id.item()
    trial_id = str(trial_id)

    # Create descriptive filename
    filename = (
        f"{session_date}_{stimulus_name}_trial_{trial_id}_"
        f"vad_prediction_epoch_{epoch:03d}_{dataloader_type}.html"
    )
    output_path = viz_dir / filename

    # Create time axis (convert to seconds for better readability)
    time_axis = np.arange(len(trial_labels))

    # Split ECoG data into dorsal and ventral
    ventral_data = trial_ecog[:, 0:64]  # Columns 0-63 = electrode_id 1-64
    dorsal_data = trial_ecog[:, 64:128]  # Columns 64-127 = electrode_id 65-128

    # Calculate trial-level performance metrics
    trial_accuracy = np.mean(predictions == trial_labels)
    trial_f1 = (
        2
        * np.sum((predictions == 1) & (trial_labels == 1))
        / (np.sum(predictions == 1) + np.sum(trial_labels == 1) + 1e-8)
    )

    # Professional subplot titles
    subplot_titles = [
        "Dorsal ECoG Grid (Channels 65-128)",
        "Ventral ECoG Grid (Channels 1-64)",
        "Voice Activity Detection: Ground Truth vs Predictions",
        "Speech Probability Output",
    ]

    # Create figure with professional styling
    fig = make_subplots(
        rows=4,
        cols=1,
        subplot_titles=subplot_titles,
        vertical_spacing=ProfessionalTheme.LAYOUT["subplot_spacing"]["vertical"],
        row_heights=[0.3, 0.3, 0.2, 0.2],
        shared_xaxes=True,  # Enable synchronized x-axis zooming
    )

    # Apply professional subplot title styling
    for i, title in enumerate(subplot_titles):
        fig.layout.annotations[i].update(font=ProfessionalTheme.FONTS["subplot_title"])

    # Top row: Dorsal heatmap with professional styling
    dorsal_channels = [f"Ch{i}" for i in range(65, 129)]
    dorsal_style = ProfessionalTheme.get_heatmap_style(
        show_colorbar=True,
        colorbar_title="ECoG Power<br>(normalized)",
        colorbar_position={"y": 0.85, "len": 0.3},  # Center colorbar with top two rows
    )

    fig.add_trace(
        go.Heatmap(
            z=dorsal_data.T,
            x=time_axis,
            y=dorsal_channels,
            **dorsal_style,
            name="Dorsal ECoG",
        ),
        row=1,
        col=1,
    )

    # Second row: Ventral heatmap with professional styling
    ventral_channels = [f"Ch{i}" for i in range(1, 65)]
    ventral_style = ProfessionalTheme.get_heatmap_style(
        show_colorbar=False, colorbar_title=""  # Don't duplicate colorbar
    )

    fig.add_trace(
        go.Heatmap(
            z=ventral_data.T,
            x=time_axis,
            y=ventral_channels,
            **ventral_style,
            name="Ventral ECoG",
        ),
        row=2,
        col=1,
    )

    # Third row: VAD comparison with professional colors and error highlighting
    ground_truth_style = ProfessionalTheme.get_line_style("speech_active", width=3)
    prediction_style = ProfessionalTheme.get_line_style(
        "accent_blue", width=2, dash="dash"
    )

    # Add background highlighting for prediction errors
    error_regions = predictions != trial_labels
    if np.any(error_regions):
        error_x = time_axis[error_regions]
        error_y = np.ones_like(error_x) * 0.5  # Middle position

        fig.add_trace(
            go.Scatter(
                x=error_x,
                y=error_y,
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=8,
                    color=ProfessionalTheme.COLORS["accent_red"],
                    opacity=0.3,
                ),
                name="Prediction Error",
                hovertemplate="Frame: %{x}<br>Prediction Error<extra></extra>",
                showlegend=True,
            ),
            row=3,
            col=1,
        )

    # Ground truth line
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=trial_labels,
            mode="lines+markers",
            name="Ground Truth",
            line=ground_truth_style,
            marker=dict(size=4, color=ground_truth_style["color"]),
            hovertemplate="Frame: %{x}<br>Ground Truth: %{y}<extra></extra>",
            showlegend=True,
        ),
        row=3,
        col=1,
    )

    # Prediction line
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=predictions,
            mode="lines+markers",
            name="Prediction",
            line=prediction_style,
            marker=dict(size=3, color=prediction_style["color"]),
            hovertemplate="Frame: %{x}<br>Prediction: %{y}<extra></extra>",
            showlegend=True,
        ),
        row=3,
        col=1,
    )

    # Fourth row: Speech probability with professional gradient fill
    prob_style = ProfessionalTheme.get_line_style("accent_purple", width=2)

    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=probabilities,
            mode="lines",
            name="Speech Probability",
            line=prob_style,
            fill="tozeroy",
            fillcolor=ProfessionalTheme.COLORS["overlay_light"],
            hovertemplate="Frame: %{x}<br>Speech Prob: %{y:.3f}<extra></extra>",
            showlegend=True,
        ),
        row=4,
        col=1,
    )

    # Clean up metadata for title display
    valid_status = trial_metadata.get("valid_trial", "unknown")
    session_type_raw = session_metadata.get("session_type", "unknown")

    if isinstance(valid_status, (list, tuple)) and len(valid_status) > 0:
        valid_status = str(valid_status[0])
    else:
        valid_status = str(valid_status)

    # Map session type integer to human-readable name
    session_type_names = {
        0: "train",
        1: "test",
        2: "validation",
        3: "online 1",
        4: "online 2",
        5: "online 3",
    }

    if isinstance(session_type_raw, (list, tuple)) and len(session_type_raw) > 0:
        session_type_int = session_type_raw[0]
    else:
        session_type_int = session_type_raw

    # Convert integer session type to readable name
    try:
        session_type_int = int(session_type_int)
        session_type = session_type_names.get(
            session_type_int, f"session_{session_type_int}"
        )
    except (ValueError, TypeError):
        session_type = str(session_type_raw)

    # Professional title
    title_text = (
        f"Voice Activity Detection Analysis | {session_date} | "
        f"{stimulus_name} | Trial {trial_id} | {session_type.title()} Session"
    )

    # Apply professional layout with custom legend positioning
    layout_config = ProfessionalTheme.get_figure_layout(
        title=title_text,
        showlegend=True,
        legend={
            "x": 1.02,
            "y": 0.2,
            "xanchor": "left",
            "yanchor": "middle",
        },  # Center legend with bottom two rows
    )
    fig.update_layout(layout_config)

    # Add professional epoch badge
    ProfessionalTheme.add_epoch_badge(fig, epoch)

    # Add performance metrics inset
    metrics = {"Accuracy": trial_accuracy, "F1": trial_f1}
    ProfessionalTheme.add_performance_inset(fig, metrics)

    # Apply professional axis styling
    # X-axes (only show on bottom due to shared_xaxes)
    x_axis_style = ProfessionalTheme.get_axis_style("Frame Index", show_grid=True)
    for row in range(1, 5):
        fig.update_xaxes(
            **x_axis_style,
            showticklabels=(row == 4),  # Only show labels on bottom
            row=row,
            col=1,
        )

    # Y-axes with appropriate titles
    y_axis_titles = ["Channel", "Channel", "Activity", "Probability"]
    for row, title in enumerate(y_axis_titles, 1):
        y_axis_style = ProfessionalTheme.get_axis_style(title, show_grid=True)
        fig.update_yaxes(**y_axis_style, row=row, col=1)

    # Save HTML file with high quality settings
    config = {
        "displayModeBar": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["pan2d", "lasso2d"],
        "responsive": True,
    }

    fig.write_html(
        str(output_path),
        config=config,
        include_plotlyjs=True,
        div_id="trial_visualization",
    )

    return output_path


def extract_trial_and_session_metadata(batch, trial_idx_in_batch, batch_idx=None):
    """
    Extract trial and session metadata from batch data for a specific trial.

    Args:
        batch: Batch data containing trial_metadata and session_metadata
        trial_idx_in_batch: Index of the trial within the batch
        batch_idx: Batch index for debug messages (optional)

    Returns:
        Tuple of (trial_metadata, session_metadata) as clean dictionaries
    """
    trial_metadata = {}
    session_metadata = {}

    # Handle trial metadata - supports both batched (dict of lists/tensors) and single trial formats
    if "trial_metadata" in batch:
        trial_meta_batch = batch["trial_metadata"]
        if isinstance(trial_meta_batch, dict):
            # Batched format: dict of lists/tensors - extract values at trial_idx_in_batch
            for key, values in trial_meta_batch.items():
                if (
                    isinstance(values, (list, tuple))
                    and len(values) > trial_idx_in_batch
                ):
                    trial_metadata[key] = values[trial_idx_in_batch]
                elif (
                    hasattr(values, "__getitem__") and len(values) > trial_idx_in_batch
                ):
                    # Handle tensors and other indexable types
                    trial_metadata[key] = values[trial_idx_in_batch]
                elif trial_idx_in_batch == 0:
                    # Single trial case - use the value directly
                    trial_metadata[key] = values
        elif (
            isinstance(trial_meta_batch, (list, tuple))
            and len(trial_meta_batch) > trial_idx_in_batch
        ):
            # Legacy format: list of dicts
            trial_metadata = trial_meta_batch[trial_idx_in_batch]

    # Handle session metadata - supports both batched (dict of lists/tensors) and single trial formats
    if "session_metadata" in batch:
        session_meta_batch = batch["session_metadata"]
        if isinstance(session_meta_batch, dict):
            # Batched format: dict of lists/tensors - extract values at trial_idx_in_batch
            for key, values in session_meta_batch.items():
                if (
                    isinstance(values, (list, tuple))
                    and len(values) > trial_idx_in_batch
                ):
                    session_metadata[key] = values[trial_idx_in_batch]
                elif (
                    hasattr(values, "__getitem__") and len(values) > trial_idx_in_batch
                ):
                    # Handle tensors and other indexable types
                    session_metadata[key] = values[trial_idx_in_batch]
                elif trial_idx_in_batch == 0:
                    # Single trial case - use the value directly
                    session_metadata[key] = values
        elif (
            isinstance(session_meta_batch, (list, tuple))
            and len(session_meta_batch) > trial_idx_in_batch
        ):
            # Legacy format: list of dicts
            session_metadata = session_meta_batch[trial_idx_in_batch]

    # Convert any tensors in metadata back to Python primitives
    def convert_tensors_to_primitives(data):
        """Recursively convert tensors to Python primitives."""
        if isinstance(data, dict):
            return {k: convert_tensors_to_primitives(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [convert_tensors_to_primitives(item) for item in data]
        elif hasattr(data, "item"):  # Tensor
            if data.numel() == 1:  # Single element tensor
                return data.item()
            else:  # Multi-element tensor - convert to list
                return data.tolist()
        else:
            return data

    trial_metadata = convert_tensors_to_primitives(trial_metadata)
    session_metadata = convert_tensors_to_primitives(session_metadata)

    # Debug: Check if we successfully extracted key metadata fields
    if not trial_metadata.get("stimulus_name") or not session_metadata.get(
        "session_date"
    ):
        batch_info = f" in batch {batch_idx}" if batch_idx is not None else ""
        print(
            f"⚠️  Metadata extraction warning for trial {trial_idx_in_batch}{batch_info}:"
        )
        print(f"     stimulus_name: {trial_metadata.get('stimulus_name', 'MISSING')}")
        print(f"     session_date: {session_metadata.get('session_date', 'MISSING')}")
        print(f"     trial_metadata keys: {list(trial_metadata.keys())}")
        print(f"     session_metadata keys: {list(session_metadata.keys())}")
        if "trial_metadata" in batch:
            print(f"     batch trial_metadata type: {type(batch['trial_metadata'])}")
            if isinstance(batch["trial_metadata"], dict):
                print(
                    f"     batch trial_metadata keys: {list(batch['trial_metadata'].keys())}"
                )
        if "session_metadata" in batch:
            print(
                f"     batch session_metadata type: {type(batch['session_metadata'])}"
            )
            if isinstance(batch["session_metadata"], dict):
                print(
                    f"     batch session_metadata keys: {list(batch['session_metadata'].keys())}"
                )

    return trial_metadata, session_metadata
