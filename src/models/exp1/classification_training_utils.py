#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classification Training Utilities for ECoG Stability Project - EXP1

Training utilities for KRT multi-class classification using High Gamma Correlation (HG-C) features.
Includes correlation-based trial visualization adapted for 7-class classification.

Classes: Enter, Right, Left, Up, Back, Down, SILENCE
Features: 2016 ventral-ventral correlation pairs

Author: kag
Created: 2025-01-16
Based on: src/models/exp1/training_utils.py and src/models/exp0/classification_training_utils.py
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from plotly.subplots import make_subplots

from src.models.exp1.classification_models_utils import KRT_CLASS_NAMES
from src.visualization.professional_theme import ProfessionalTheme


def generate_classification_trial_visualization(
    trial_ecog,  # (seq_len, 2016) - Correlation data
    trial_labels,  # (seq_len,) - Ground truth classification labels (0-6)
    predicted_logits,  # (seq_len, 7) - Model logits for 7 classes
    trial_metadata,  # Trial metadata dict
    session_metadata,  # Session metadata dict
    epoch,  # Current epoch number
    trial_index,  # Trial index in dataloader
    output_dir,  # Base output directory
    dataloader_type,  # "train", "test", "validation", "online_1", etc.
):
    """
    Generate professional KRT classification visualization with correlation features.

    Creates publication-quality plot with:
    - Correlation features heatmap (2016 features over time)
    - 7-class classification comparison (ground truth vs predicted)
    - Class probability curves for all 7 classes
    - Professional styling and performance metrics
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

    # Create descriptive filename with compression
    filename = (
        f"{session_date}_{stimulus_name}_trial_{trial_id}_"
        f"classification_prediction_epoch_{epoch:03d}_{dataloader_type}.html.gz"
    )
    output_path = viz_dir / filename

    # Create time axis
    time_axis = np.arange(len(trial_labels))

    # Convert logits to probabilities for visualization
    if isinstance(predicted_logits, torch.Tensor):
        probabilities = F.softmax(predicted_logits, dim=-1).numpy()  # (seq_len, 7)
    else:
        # Assume numpy array of logits, convert to torch tensor, apply softmax, back to numpy
        if predicted_logits.max() > 2 or predicted_logits.min() < -2:  # Likely logits
            probabilities = F.softmax(torch.from_numpy(predicted_logits), dim=-1).numpy()
        else:
            probabilities = predicted_logits  # Already probabilities

    # Get predicted classes using argmax
    predicted_classes = np.argmax(probabilities, axis=-1)

    # Calculate trial-level performance metrics
    trial_accuracy = np.mean(predicted_classes == trial_labels)
    
    # For multi-class F1, use macro average
    from sklearn.metrics import f1_score
    trial_f1 = f1_score(trial_labels, predicted_classes, average='macro', zero_division=0)

    # Professional subplot titles (3 rows: correlation, classification, probabilities)
    subplot_titles = [
        f"Correlation Features (All {trial_ecog.shape[1]} Ventral-Ventral Pairs)",
        "Classification: Ground Truth vs Predictions (7 Classes)",
        "Class Probability Outputs (All 7 Classes)",
    ]

    # Create figure with professional styling - optimized row heights
    fig = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=subplot_titles,
        vertical_spacing=ProfessionalTheme.LAYOUT["subplot_spacing"]["vertical"],
        row_heights=[0.6, 0.2, 0.2],  # 60% correlation, 20% classification, 20% probabilities
        shared_xaxes=True,  # Enable synchronized x-axis zooming
    )

    # Apply professional subplot title styling
    for i, title in enumerate(subplot_titles):
        fig.layout.annotations[i].update(font=ProfessionalTheme.FONTS["subplot_title"])

    # Row 1: Correlation Features Heatmap - ALL features and ALL time points
    num_features = trial_ecog.shape[1]  # Get actual number of features (2016)
    num_timepoints = trial_ecog.shape[0]  # Get actual time points (224)
    
    correlation_channels = [f"Corr{i+1}" for i in range(num_features)]  # All correlation pairs
    correlation_display_data = trial_ecog.T  # All correlations: (2016, 224)
    
    correlation_style = ProfessionalTheme.get_heatmap_style(
        show_colorbar=True,
        colorbar_title="Correlation<br>Strength",
        colorbar_position={"y": 0.85, "len": 0.3},
    )
    
    # Override the default hovertemplate with our custom one
    correlation_style["hovertemplate"] = "Frame: %{x}<br>Feature: %{y}<br>Correlation: %{z:.3f}<extra></extra>"

    fig.add_trace(
        go.Heatmap(
            z=correlation_display_data,
            x=time_axis,
            y=correlation_channels,
            **correlation_style,
            name="Correlation Features",
        ),
        row=1,
        col=1,
    )

    # Row 2: Classification comparison with professional colors and error highlighting
    ground_truth_line_style = ProfessionalTheme.get_line_style("speech_active", width=3)
    prediction_line_style = ProfessionalTheme.get_line_style(
        "accent_blue", width=2, dash="dash"
    )

    # Add background highlighting for prediction errors
    error_regions = predicted_classes != trial_labels
    if np.any(error_regions):
        error_x = time_axis[error_regions]
        for x_err in error_x:
            fig.add_vrect(
                x0=x_err - 0.4, x1=x_err + 0.4,
                fillcolor="red", opacity=0.1,
                line_width=0,
                row=2, col=1
            )

    # Ground truth trace with enhanced hover info
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=trial_labels,
            mode="lines+markers",
            line=ground_truth_line_style,
            name="Ground Truth",
            hovertemplate="Frame: %{x}<br>Ground Truth: Class %{y} (%{text})<extra></extra>",
            text=[KRT_CLASS_NAMES.get(int(label), f"Class_{int(label)}") for label in trial_labels],
        ),
        row=2,
        col=1,
    )

    # Predictions trace with enhanced hover info
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=predicted_classes,
            mode="lines+markers",
            line=prediction_line_style,
            name="Predictions",
            hovertemplate="Frame: %{x}<br>Prediction: Class %{y} (%{text})<extra></extra>",
            text=[KRT_CLASS_NAMES.get(int(pred), f"Class_{int(pred)}") for pred in predicted_classes],
        ),
        row=2,
        col=1,
    )

    # Row 3: Class probability curves for all 7 classes
    class_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
    
    for class_idx in range(7):
        class_name = KRT_CLASS_NAMES.get(class_idx, f"Class_{class_idx}")
        class_probs = probabilities[:, class_idx]
        
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=class_probs,
                mode="lines",
                name=f"{class_name}",
                line=dict(color=class_colors[class_idx], width=2),
                hovertemplate=f"Frame: %{{x}}<br>Class: {class_name}<br>Probability: %{{y:.3f}}<extra></extra>",
            ),
            row=3,
            col=1,
        )

    # Layout configuration with professional styling
    layout_config = ProfessionalTheme.get_figure_layout(
        title=f"KRT Classification Trial Visualization - {stimulus_name}",
        height=1000,  # Taller to accommodate correlation features
        showlegend=True,
        legend={"x": 1.02, "y": 0.3}  # Position legend with bottom two rows
    )
    fig.update_layout(**layout_config)

    # Add professional epoch badge
    ProfessionalTheme.add_epoch_badge(fig, epoch)

    # Add performance metrics inset
    metrics = {"Accuracy": trial_accuracy, "F1-Macro": trial_f1}
    ProfessionalTheme.add_performance_inset(fig, metrics)

    # Apply professional axis styling
    # X-axes (only show on bottom due to shared_xaxes)
    x_axis_style = ProfessionalTheme.get_axis_style("Frame Index", show_grid=True)
    for row in range(1, 4):  # Now 3 rows instead of 4
        fig.update_xaxes(
            **x_axis_style,
            showticklabels=(row == 3),  # Only show labels on bottom row (row 3)
            row=row,
            col=1,
        )

    # Y-axes with appropriate titles for 3-row layout
    y_axis_titles = ["Feature Index", "Class (0-6)", "Probability"]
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


def extract_trial_and_session_metadata(batch, trial_idx_in_batch, batch_idx=None):
    """
    Extract trial and session metadata from a batch for visualization.
    
    Args:
        batch: Batch dictionary from dataloader
        trial_idx_in_batch: Index of trial within the batch
        batch_idx: Optional batch index for debugging
        
    Returns:
        tuple: (trial_metadata, session_metadata)
    """
    
    # Extract trial metadata
    trial_metadata = {}
    session_metadata = {}
    
    # Handle different batch formats
    if isinstance(batch, dict):
        # Handle samples as individual items
        for key, value in batch.items():
            if key.startswith('trial_'):
                # Trial metadata
                metadata_key = key.replace('trial_', '')
                if isinstance(value, (list, tuple)) and len(value) > trial_idx_in_batch:
                    trial_metadata[metadata_key] = value[trial_idx_in_batch]
                else:
                    trial_metadata[metadata_key] = value
                    
            elif key.startswith('session_'):
                # Session metadata  
                metadata_key = key.replace('session_', '')
                if isinstance(value, (list, tuple)) and len(value) > trial_idx_in_batch:
                    session_metadata[metadata_key] = value[trial_idx_in_batch]
                else:
                    session_metadata[metadata_key] = value
    
    # Fallback for missing metadata
    if not trial_metadata:
        trial_metadata = {"trial_id": trial_idx_in_batch, "stimulus_name": "unknown"}
    if not session_metadata:
        session_metadata = {"session_date": "unknown"}
        
    return trial_metadata, session_metadata


def compute_classification_accuracy(predicted_logits, true_labels):
    """Simple accuracy computation for classification."""
    predicted_classes = torch.argmax(predicted_logits, dim=-1)
    correct_predictions = (predicted_classes == true_labels).float()
    return correct_predictions.mean().item()
