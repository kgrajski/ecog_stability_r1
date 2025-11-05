"""
CSV export/import utilities for frame-level predictions.

Handles saving and loading trial-level frame predictions for post-processing analysis.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional


def export_frame_predictions_csv(
    trial_data_list: List[Dict[str, Any]], 
    output_path: Path,
    experiment_type: str = "unknown"
) -> None:
    """
    Export frame-level predictions to CSV file.
    
    Args:
        trial_data_list: List of trial dictionaries containing metadata and predictions
        output_path: Path where CSV should be saved
        experiment_type: Type of experiment (e.g., "HGLP_exp0", "HG-C_exp1")
    """
    if not trial_data_list:
        print(f"⚠️  No trial data to export to {output_path}")
        return
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert trial data to DataFrame rows
    rows = []
    for trial_data in trial_data_list:
        row = _convert_trial_to_csv_row(trial_data, experiment_type)
        rows.append(row)
    
    # Create DataFrame and save
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, float_format="%.6f")
    
    print(f"📊 Exported {len(df)} trials to: {output_path}")
    print(f"   🎯 Experiment type: {experiment_type}")
    print(f"   📋 Columns: {len(df.columns)}")
    print(f"   🗂️ Sessions: {df['session_name'].unique().tolist()}")


def _convert_trial_to_csv_row(trial_data: Dict[str, Any], experiment_type: str) -> Dict[str, Any]:
    """Convert a single trial's data to a CSV row dictionary."""
    metadata = trial_data["metadata"]
    logits = trial_data["logits"]  # Shape: (seq_len, num_classes)
    probabilities = trial_data["probabilities"]  # Shape: (seq_len, num_classes)
    predictions = trial_data["predictions"]  # Shape: (seq_len,)
    true_labels = trial_data["true_labels"]  # Shape: (seq_len,)
    
    # Extract metadata
    trial_metadata = metadata.get("trial_metadata", {})
    session_metadata = metadata.get("session_metadata", {})
    
    # Create base row with metadata (cleaned up - removed unused fields)
    row = {
        "experiment_id": metadata.get("experiment_id", "unknown"),
        "experiment_type": experiment_type,
        "session_name": metadata.get("session_name", "unknown"),
        "block_id": trial_metadata.get("block_id", 1),
        "trial_id": trial_metadata.get("trial_id", 0),
        "trial_global_id": f"{trial_metadata.get('block_id', 1)}_{trial_metadata.get('trial_id', 0)}",
        "stimulus_name": trial_metadata.get("stimulus_name", "unknown"),
        "classification_label": trial_metadata.get("classification_label", 0),
        "frame_accuracy": np.mean(predictions == true_labels),
    }
    
    # Add frame-level data (wide format)
    num_classes = logits.shape[1]
    seq_len = len(predictions)
    
    for frame_idx in range(seq_len):
        frame_prefix = f"frame_{frame_idx:03d}"
        
        # Logits for each class
        for class_idx in range(num_classes):
            row[f"{frame_prefix}_logit_{class_idx}"] = logits[frame_idx, class_idx]
        
        # Probabilities for each class
        for class_idx in range(num_classes):
            row[f"{frame_prefix}_prob_{class_idx}"] = probabilities[frame_idx, class_idx]
        
        # Predicted and true class
        row[f"{frame_prefix}_pred"] = predictions[frame_idx]
        row[f"{frame_prefix}_true"] = true_labels[frame_idx]
    
    return row


def load_frame_predictions_csv(csv_path: Path) -> pd.DataFrame:
    """
    Load frame-level predictions from CSV file.
    
    Args:
        csv_path: Path to CSV file
        
    Returns:
        DataFrame with trial-level frame predictions
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Frame predictions CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"📊 Loaded {len(df)} trials from: {csv_path}")
    print(f"   🎯 Experiment types: {df['experiment_type'].unique().tolist()}")
    print(f"   🗂️ Sessions: {df['session_name'].unique().tolist()}")
    
    return df


def filter_by_experiment_type(df: pd.DataFrame, exp_type: str) -> pd.DataFrame:
    """Filter DataFrame by experiment type."""
    filtered = df[df["experiment_type"] == exp_type].copy()
    print(f"🔍 Filtered to {len(filtered)} trials for experiment type: {exp_type}")
    return filtered


def filter_by_session(df: pd.DataFrame, session_name: str) -> pd.DataFrame:
    """Filter DataFrame by session name."""
    filtered = df[df["session_name"] == session_name].copy()
    print(f"🔍 Filtered to {len(filtered)} trials for session: {session_name}")
    return filtered


def get_trial_frame_data(df: pd.DataFrame, trial_index: int) -> Dict[str, np.ndarray]:
    """
    Extract frame-level data for a specific trial.
    
    Args:
        df: DataFrame with frame predictions
        trial_index: Index of trial to extract
        
    Returns:
        Dictionary with logits, probabilities, predictions, true_labels arrays
    """
    trial_row = df.iloc[trial_index]
    
    # Determine number of classes from logit columns
    logit_cols = [col for col in df.columns if col.startswith("frame_000_logit_")]
    num_classes = len(logit_cols)
    
    # Determine sequence length by counting frame columns
    frame_cols = [col for col in df.columns if col.startswith("frame_") and col.endswith("_pred")]
    seq_len = len(frame_cols)
    
    # Extract frame data
    logits = np.zeros((seq_len, num_classes))
    probabilities = np.zeros((seq_len, num_classes))
    predictions = np.zeros(seq_len, dtype=int)
    true_labels = np.zeros(seq_len, dtype=int)
    
    for frame_idx in range(seq_len):
        frame_prefix = f"frame_{frame_idx:03d}"
        
        # Extract logits and probabilities
        for class_idx in range(num_classes):
            logits[frame_idx, class_idx] = trial_row[f"{frame_prefix}_logit_{class_idx}"]
            probabilities[frame_idx, class_idx] = trial_row[f"{frame_prefix}_prob_{class_idx}"]
        
        # Extract predictions and true labels
        predictions[frame_idx] = trial_row[f"{frame_prefix}_pred"]
        true_labels[frame_idx] = trial_row[f"{frame_prefix}_true"]
    
    return {
        "logits": logits,
        "probabilities": probabilities,
        "predictions": predictions,
        "true_labels": true_labels,
        "metadata": {
            "stimulus_name": trial_row["stimulus_name"],
            "classification_label": trial_row["classification_label"],
            "session_name": trial_row["session_name"],
            "trial_global_id": trial_row["trial_global_id"],
        }
    }
