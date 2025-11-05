"""
Training utilities for classification models in ECoG Stability Project - EXP0

Contains utility functions for data processing and visualization:
- normalize_ecog_data(): ECoG data normalization methods (reused from VAD)
- create_dataloaders(): DataLoader creation with session-based splits
- get_dataloader_summary(): DataLoader statistics and analysis
- generate_trial_visualization(): Trial-level visualization generation

For experiment orchestration functions (run_exp, training, generation),
see src.models.exp0.classification_run_exp module.

Author: kag
Created: 2025-01-15
Based on: src/models/exp0/training_utils.py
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

from src.models.exp0.classification_dataset import VentralClassificationDataset
from src.models.exp0.classification_evaluator import create_classification_evaluator
from src.models.exp0.classification_models_utils import KRT_CLASS_NAMES
from src.models.exp0.training_diagnostics import VADTrainingDiagnostics  # Reuse existing diagnostics
from src.visualization.professional_theme import ProfessionalTheme

# Import normalization function from existing training_utils (no need to duplicate)
from src.models.exp0.training_utils import (
    normalize_ecog_data,
    apply_normalization_with_config,
    extract_trial_and_session_metadata,
)


# Import existing dataloader creation function
from src.models.exp0.training_utils import create_dataloaders


# Use existing dataloader summary function
from src.models.exp0.training_utils import get_dataloader_summary as get_classification_dataloader_summary


def generate_classification_trial_visualization(
    trial_ecog,  # (seq_len, 64) - Ventral ECoG data
    trial_labels,  # (seq_len,) - Ground truth class labels (0-6)
    predicted_logits,  # (seq_len, 7) - Model logits for 7 classes
    trial_metadata,  # Trial metadata dict
    session_metadata,  # Session metadata dict
    epoch,  # Current epoch number
    trial_index,  # Trial index in dataloader
    output_dir,  # Base output directory
    dataloader_type,  # "train", "test", "validation", "online_1", etc.
):
    """
    Generate professional classification prediction visualization HTML file.
    
    Copied and adapted from VAD generate_trial_visualization function.
    Creates publication-quality plot with 7-class probability curves.
    """
    
    # Import required libraries
    import torch
    import torch.nn.functional as F
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    from src.models.exp0.classification_models_utils import KRT_CLASS_NAMES
    from src.visualization.professional_theme import ProfessionalTheme
    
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

    # Create descriptive filename with compression
    filename = (
        f"{session_date}_{stimulus_name}_trial_{trial_id}_"
        f"classification_prediction_epoch_{epoch:03d}_{dataloader_type}.html.gz"
    )
    output_path = viz_dir / filename

    # Create time axis
    time_axis = np.arange(len(trial_labels))
    
    # Convert logits to probabilities
    if isinstance(predicted_logits, torch.Tensor):
        probabilities = F.softmax(torch.from_numpy(predicted_logits), dim=-1).numpy()  # (seq_len, 7)
    else:
        # Assume numpy array of logits, convert to torch tensor, apply softmax, back to numpy
        if predicted_logits.max() > 2 or predicted_logits.min() < -2:  # Likely logits
            probabilities = F.softmax(torch.from_numpy(predicted_logits), dim=-1).numpy()
        else:
            probabilities = predicted_logits  # Already probabilities
    

    # Get predicted classes
    predicted_classes = np.argmax(probabilities, axis=-1)  # (seq_len,)

    # Expand trial_ecog to 128 channels (pad with zeros for dorsal)
    trial_ecog_full = np.zeros((len(trial_labels), 128))
    trial_ecog_full[:, 0:64] = trial_ecog  # Ventral data in first 64 channels
    
    # Split ECoG data into dorsal and ventral
    ventral_data = trial_ecog_full[:, 0:64]  # Columns 0-63 = electrode_id 1-64
    dorsal_data = trial_ecog_full[:, 64:128]  # Columns 64-127 = electrode_id 65-128 (all zeros)

    # Calculate trial-level performance metrics
    trial_accuracy = np.mean(predicted_classes == trial_labels)
    
    # Calculate multi-class F1 score (macro average)
    from sklearn.metrics import f1_score
    trial_f1 = f1_score(trial_labels, predicted_classes, average='macro', zero_division=0)

    # Professional subplot titles
    subplot_titles = [
        "Dorsal ECoG Grid (Channels 65-128)",
        "Ventral ECoG Grid (Channels 1-64)",
        "Classification: Ground Truth vs Predictions (7 Classes)",
        "Class Probability Output (All Classes)",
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

    # Top row: Dorsal heatmap with professional styling (all zeros for ventral-only)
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

    # Third row: Classification comparison with professional colors and error highlighting
    ground_truth_style = ProfessionalTheme.get_line_style("speech_active", width=3)
    prediction_style = ProfessionalTheme.get_line_style(
        "accent_blue", width=2, dash="dash"
    )

    # Add background highlighting for prediction errors
    error_regions = predicted_classes != trial_labels
    if np.any(error_regions):
        error_x = time_axis[error_regions]
        error_y = np.ones_like(error_x) * 3.5  # Middle position for 0-6 range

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
            hovertemplate="Frame: %{x}<br>Ground Truth: Class %{y} (%{text})<extra></extra>",
            text=[KRT_CLASS_NAMES.get(int(label), f"Class_{int(label)}") for label in trial_labels],
            showlegend=True,
        ),
        row=3,
        col=1,
    )

    # Prediction line
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=predicted_classes,
            mode="lines+markers",
            name="Prediction",
            line=prediction_style,
            marker=dict(size=3, color=prediction_style["color"]),
            hovertemplate="Frame: %{x}<br>Prediction: Class %{y} (%{text})<extra></extra>",
            text=[KRT_CLASS_NAMES.get(int(pred), f"Class_{int(pred)}") for pred in predicted_classes],
            showlegend=True,
        ),
        row=3,
        col=1,
    )

    # Fourth row: All class probabilities with professional colors
    class_colors = [
        "#1f77b4",  # SILENCE - blue
        "#ff7f0e",  # Back - orange  
        "#2ca02c",  # Down - green
        "#d62728",  # Enter - red
        "#9467bd",  # Left - purple
        "#8c564b",  # Right - brown
        "#e377c2",  # Up - pink
    ]
    
    for class_idx in range(7):
        class_name = KRT_CLASS_NAMES.get(class_idx, f"Class_{class_idx}")
        class_prob = probabilities[:, class_idx]
        
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=class_prob,
                mode="lines",
                name=f"{class_name}",
                line=dict(color=class_colors[class_idx], width=2),
                hovertemplate=f"Frame: %{{x}}<br>Class: {class_name}<br>Probability: %{{y:.3f}}<extra></extra>",
                showlegend=True,
            ),
            row=4,
            col=1,
        )

    # Clean up metadata for title display (same as VAD)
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
        f"Classification Analysis | {session_date} | "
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
    y_axis_titles = ["Channel", "Channel", "Class (0-6)", "Probability"]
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

    # Save compressed HTML file with high quality settings
    import gzip
    
    # Generate HTML content
    html_content = fig.to_html(
        config=config,
        include_plotlyjs=True,
        div_id="classification_trial_visualization",
    )
    
    # Write compressed HTML
    with gzip.open(str(output_path), 'wt', encoding='utf-8') as f:
        f.write(html_content)

    return output_path


# Simple accuracy computation
def compute_classification_accuracy(predicted_logits, true_labels):
    """Simple accuracy computation for classification."""
    predicted_classes = torch.argmax(predicted_logits, dim=-1)
    correct_predictions = (predicted_classes == true_labels).float()
    return correct_predictions.mean().item()


# Placeholder for classification visualization framework
def generate_classification_confusion_matrix(*args, **kwargs):
    """Placeholder for confusion matrix visualization."""
    print("📊 Placeholder: Would generate confusion matrix visualization here")
    return {}


def generate_per_class_performance_plots(*args, **kwargs):
    """Placeholder for per-class performance visualization."""
    print("📊 Placeholder: Would generate per-class performance plots here") 
    return {}


def generate_classification_learning_curves(*args, **kwargs):
    """Placeholder for learning curves visualization."""
    print("📊 Placeholder: Would generate classification learning curves here")
    return {}
