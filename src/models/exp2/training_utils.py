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
import gzip
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from plotly.subplots import make_subplots
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.models.exp2.training_diagnostics import VADTrainingDiagnostics
from src.models.exp2.vad_evaluator import create_vad_evaluator
from src.utils.correlation_utils import fisher_z_transform
from src.visualization.professional_theme import ProfessionalTheme


def normalize_ecog_data(
    ecog_data, 
    method="per_electrode_per_trial", 
    trim_percentage=10, 
    epsilon=1e-8,
    # New hyperparameters for advanced methods
    soft_threshold_tau=None,
    power_gamma=None,
    clip_range=None,
    winsorize_range=(0.01, 0.99)
):
    """
    Normalize ECoG/correlation data for stable LSTM training.
    
    DETAILED TECHNICAL DOCUMENTATION OF NORMALIZATION METHODS:
    
    This function implements 6 different normalization approaches, each with distinct
    mathematical formulations and theoretical justifications for neural signal processing.
    All methods are GPU-optimized with CPU fallback for compatibility.
    
    ========================================================================
    METHOD 1: "per_electrode_per_trial_trimmed" (CURRENT CHAMPION)
    ========================================================================
    
    Mathematical formulation:
        threshold = quantile(electrode_data, (100-trim_percentage)/100)
        low_amplitude_mask = electrode_data <= threshold
        robust_mean = mean(electrode_data[low_amplitude_mask])
        full_std = std(electrode_data)  # ALL data for proper variance
        normalized = (electrode_data - robust_mean) / full_std
    
    Theoretical justification:
        - ROBUST MEAN: Uses only low-amplitude values (bottom 80% by default) to compute mean,
          avoiding contamination from high-amplitude periods (likely speech activity)
        - FULL STD: Preserves true variance including all signal variations for proper scaling
        - PURELY DATA-DRIVEN: No stimulus timing knowledge - only statistical value thresholding
        - RESULT: Zero-centered data with high-amplitude periods clearly distinguishable
    
    Key insight: Uses trimmed mean (from low-amplitude samples) but FULL standard deviation 
    to avoid underestimating variance while maintaining robust central tendency estimation.
    
    ========================================================================
    METHOD 2: "robust_baseline" 
    ========================================================================
    
    Mathematical formulation:
        threshold = quantile(electrode_data, (100-trim_percentage)/100)
        low_amplitude_data = electrode_data[electrode_data <= threshold]
        robust_mean = mean(low_amplitude_data)
        robust_std = std(low_amplitude_data)  # Only low-amplitude data
        normalized = (electrode_data - robust_mean) / robust_std
    
    Key difference from Method 1:
        - BOTH MEAN AND STD computed from low-amplitude samples only (no stimulus knowledge)
        - SMALLER DENOMINATOR: robust_std < full_std → amplifies ALL signal variations
        - RISK: May over-amplify noise during quieter periods
        - BENEFIT: May enhance subtle neural patterns that precede or follow speech
    
    Important: "Baseline" here means LOW-AMPLITUDE STATISTICAL SAMPLES, not stimulus-defined
    baseline periods. This is purely data-driven statistical trimming.
    
    ========================================================================
    METHOD 3: "soft_threshold"
    ========================================================================
    
    Two-stage transformation:
        Stage 1: z_data = per_electrode_per_trial_trimmed_normalization(data)
        Stage 2: Signed soft thresholding for contrast enhancement
    
    Mathematical formulation:
        if tau is None:
            tau = quantile(abs(z_data), 0.8)  # Auto-detect threshold
        q99 = quantile(abs(z_data), 0.99)
        
        abs_z = abs(z_data)
        sign_z = sign(z_data)
        numerator = softplus(abs_z - tau)  # softplus(x) = log(1 + exp(x))
        denominator = softplus(q99 - tau)
        result = sign_z * (numerator / denominator)
    
    Effect:
        - VALUES BELOW TAU: Compressed toward zero (background suppression)
        - VALUES ABOVE TAU: Enhanced contrast (speech emphasis)
        - SMOOTH TRANSITION: No hard clipping artifacts
        - PRESERVES SIGN: Maintains positive/negative information
    
    ========================================================================
    METHOD 4: "winsorized"
    ========================================================================
    
    Two-stage transformation:
        Stage 1: z_data = robust_normalization_using_low_amplitude_samples(data)
        Stage 2: Cap extreme values at percentile limits
    
    Mathematical formulation:
        low_limit = quantile(z_data, winsorize_range[0])   # Default: 1st percentile
        high_limit = quantile(z_data, winsorize_range[1])  # Default: 99th percentile
        winsorized = clamp(z_data, low_limit, high_limit)
    
    Purpose:
        - OUTLIER CONTROL: Prevents extreme values from dominating gradients
        - GRADIENT STABILITY: Reduces exploding gradient risk in LSTM training
        - DATA PRESERVATION: Uses data-driven limits (vs. arbitrary clipping)
    
    ========================================================================
    METHOD 5: "power_transform"
    ========================================================================
    
    Two-stage transformation:
        Stage 1: z_data = robust_normalization_using_low_amplitude_samples(data)
        Stage 2: Sign-preserving power transformation
    
    Mathematical formulation:
        result = sign(z_data) * |z_data|^gamma  # Default gamma = 2.0
        
        if clip_range:
            max_abs = max(abs(result))
            result = result / max_abs  # Scale to [-1, 1]
    
    Effect of gamma values:
        - gamma < 1: COMPRESSIVE (reduces large differences)
        - gamma = 1: IDENTITY (no change)
        - gamma > 1: EXPANSIVE (amplifies large differences)
        - gamma = 2: QUADRATIC emphasis of strong signals
    
    Neural network implications:
        - HIGHER GAMMA: More aggressive separation of strong vs. weak signals
        - RISK: May suppress weak but important patterns
        - BENEFIT: May improve signal-to-noise ratio for strong speech patterns
    
    ========================================================================
    METHOD 6: "quantile_mapping"
    ========================================================================
    
    Two-stage transformation:
        Stage 1: z_data = robust_normalization_using_low_amplitude_samples(data)
        Stage 2: Piecewise quantile-based contrast mapping
    
    Mathematical formulation:
        q80 = quantile(abs(z_data), 0.8)
        q99 = quantile(abs(z_data), 0.99)
        abs_z = abs(z_data)
        sign_z = sign(z_data)
        
        # Piecewise linear mapping:
        if abs_z <= q80:
            mapped_abs = 0.1 * (abs_z / q80)                    # [0, q80] → [0, 0.1]
        elif q80 < abs_z <= q99:
            mapped_abs = 0.1 + 0.9 * ((abs_z - q80) / (q99 - q80))  # (q80, q99] → [0.1, 1.0]
        else:
            mapped_abs = 1.0                                    # > q99 → 1.0
        
        result = sign_z * mapped_abs
    
    Quantile mapping strategy:
        - BOTTOM 80%: Compressed to [0, 0.1] (low-amplitude signal suppression)
        - 80-99TH PERCENTILE: Linear mapping to [0.1, 1.0] (moderate-amplitude activity)
        - TOP 1%: Saturated at 1.0 (peak high-amplitude activity)
    
    Neural network benefit:
        - CLEAR SEPARATION: Low-amplitude vs. high-amplitude neural activity
        - PRESERVED DYNAMICS: Within-activation variations maintained
        - BOUNDED OUTPUT: Always in [-1, 1] range
    
    ========================================================================
    COMPUTATIONAL CONSIDERATIONS:
    ========================================================================
    
    Performance (GPU operations):
        1. per_electrode_per_trial_trimmed: FAST (single pass)
        2. robust_baseline: FAST (single pass)
        3. soft_threshold: MEDIUM (two-stage, softplus operations)
        4. winsorized: MEDIUM (two-stage, quantile computation)
        5. power_transform: MEDIUM (two-stage, power operations)
        6. quantile_mapping: SLOW (two-stage, complex piecewise mapping)
    
    Theoretical risks:
        - OVER-NORMALIZATION: May remove biologically meaningful signal variations
        - GRADIENT ISSUES: Complex transformations may affect backpropagation
        - GENERALIZATION: Aggressive transformations may not generalize across subjects
    
    Hyperparameter sensitivity:
        - trim_percentage: Higher values = more aggressive baseline estimation
        - power_gamma: Higher values = more emphasis on strong signals  
        - clip_range: Constrains output range but may lose information
    
    ========================================================================

    Args:
        ecog_data: Tensor of shape (batch, time, channels/features)
        method: Normalization method (see detailed descriptions above)
        trim_percentage: Percentile of highest amplitude values to exclude from baseline calculation
        epsilon: Small value to avoid division by zero
        soft_threshold_tau: Threshold for soft thresholding (auto-detected if None)
        power_gamma: Exponent for power transform (default 2.0)
        clip_range: Tuple (min, max) for final clipping (None for no clipping)
        winsorize_range: Tuple (low_percentile, high_percentile) for winsorization

    Returns:
        Normalized tensor of same shape
        
    Author: kag
    Created: 2025-01-31 (Comprehensive normalization framework for ECoG analysis)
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
        
        # 🚀 GPU-OPTIMIZED: Check if GPU vectorized operations are available
        device = ecog_data.device
        is_cuda = device.type == 'cuda'
        
        try:
            if is_cuda:
                # 🔥 GPU VECTORIZED APPROACH: Process all batch×channel combinations at once
                percentile_threshold = (100 - trim_percentage) / 100.0
                
                # Reshape to (batch_size * channels, time_steps) for efficient quantile computation
                reshaped_data = ecog_data.reshape(-1, time_steps)  # (batch*channels, time)
                
                # Get quantiles for all batch×channel combinations in one operation
                threshold_values = torch.quantile(reshaped_data, percentile_threshold, dim=1, keepdim=True)  # (batch*channels, 1)
                
                # Reshape back to original dimensions
                threshold_values = threshold_values.reshape(batch_size, 1, channels)  # (batch, 1, channels)
                
                # Create masks for all data at once
                below_threshold_mask = ecog_data <= threshold_values  # (batch, time, channels)
                
                # Count valid samples per batch×channel
                valid_sample_counts = below_threshold_mask.sum(dim=1, keepdim=True)  # (batch, 1, channels)
                min_samples_mask = valid_sample_counts > 1  # Need at least 2 samples for std
                
                # Compute robust statistics using masked operations
                # Set values above threshold to NaN for statistical calculation
                masked_data = torch.where(below_threshold_mask, ecog_data, torch.nan)
                
                # Compute robust mean and std (ignoring NaN values)
                robust_mean = torch.nanmean(masked_data, dim=1, keepdim=True)  # (batch, 1, channels)
                
                # 🔥 THEORETICALLY CORRECT: Use trimmed mean but FULL std for proper variance estimation
                # Robust mean from trimmed data, but full std for proper normalization
                
                # Fallback statistics for channels with insufficient samples
                fallback_mean = ecog_data.mean(dim=1, keepdim=True)
                fallback_std = ecog_data.std(dim=1, keepdim=True)
                
                # Use robust mean where available, fallback otherwise
                final_mean = torch.where(min_samples_mask, robust_mean, fallback_mean)
                
                # 💡 KEY INSIGHT: Always use FULL standard deviation for proper variance estimation
                # This preserves the true scale of variation including speech activity
                final_std = ecog_data.std(dim=1, keepdim=True)  # Always use full std
                
                # Apply normalization to all data at once
                return (ecog_data - final_mean) / (final_std + epsilon)
                
            else:
                # CPU fallback - use optimized but still sequential approach
                raise RuntimeError("Falling back to CPU implementation")
                
        except (RuntimeError, torch.OutOfMemoryError) as e:
            # 💻 CPU FALLBACK: If GPU approach fails or not available, use sequential approach
            # print(f"⚠️  Falling back to CPU normalization due to: {e}")
            
            normalized_data = ecog_data.clone()
            percentile_threshold = 100 - trim_percentage  # e.g., 90th percentile for 10% trim

            for batch_idx in range(batch_size):
                for channel_idx in range(channels):
                    channel_data = ecog_data[batch_idx, :, channel_idx]

                    # Calculate percentile threshold to exclude highest amplitude values
                    threshold_value = torch.quantile(
                        channel_data, percentile_threshold / 100.0
                    )

                    # Create mask for values below threshold (exclude high amplitude periods)
                    below_threshold_mask = channel_data <= threshold_value

                    # Only use values below threshold for computing robust MEAN
                    if below_threshold_mask.sum() > 1:  # Need at least 2 samples for mean
                        robust_values = channel_data[below_threshold_mask]
                        robust_mean = robust_values.mean()
                    else:
                        # Fallback to all data if too few samples after trimming
                        robust_mean = channel_data.mean()

                    # 💡 KEY INSIGHT: Always use FULL standard deviation for proper variance estimation
                    full_std = channel_data.std()

                    # Apply normalization using robust mean but full std
                    normalized_data[batch_idx, :, channel_idx] = (
                        channel_data - robust_mean
                    ) / (full_std + epsilon)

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

    elif method == "robust_baseline":
        # Recommended approach: trimmed mean + trimmed std (both from baseline)
        # This is the "pure" version of robust baseline estimation
        batch_size, time_steps, channels = ecog_data.shape
        device = ecog_data.device
        
        try:
            if device.type == 'cuda':
                # 🚀 GPU VECTORIZED APPROACH
                percentile_threshold = (100 - trim_percentage) / 100.0
                
                # Reshape for efficient computation
                reshaped_data = ecog_data.reshape(-1, time_steps)
                threshold_values = torch.quantile(reshaped_data, percentile_threshold, dim=1, keepdim=True)
                threshold_values = threshold_values.reshape(batch_size, 1, channels)
                
                # Create baseline mask (trimmed data)
                baseline_mask = ecog_data <= threshold_values
                valid_counts = baseline_mask.sum(dim=1, keepdim=True)
                min_samples_mask = valid_counts > 1
                
                # Compute robust statistics from baseline only
                masked_data = torch.where(baseline_mask, ecog_data, torch.nan)
                robust_mean = torch.nanmean(masked_data, dim=1, keepdim=True)
                
                # Compute robust std from baseline (as per analysis recommendations)
                masked_centered = masked_data - robust_mean
                robust_variance = torch.nanmean(masked_centered ** 2, dim=1, keepdim=True)
                robust_std = torch.sqrt(robust_variance)
                
                # Fallback for insufficient samples
                fallback_mean = ecog_data.mean(dim=1, keepdim=True)
                fallback_std = ecog_data.std(dim=1, keepdim=True)
                
                final_mean = torch.where(min_samples_mask, robust_mean, fallback_mean)
                final_std = torch.where(min_samples_mask, robust_std, fallback_std)
                
                return (ecog_data - final_mean) / (final_std + epsilon)
            else:
                raise RuntimeError("CPU fallback")
        except Exception:
            # CPU fallback implementation
            normalized_data = torch.zeros_like(ecog_data)
            percentile_threshold = (100 - trim_percentage) / 100.0
            
            for batch_idx in range(batch_size):
                for channel_idx in range(channels):
                    channel_data = ecog_data[batch_idx, :, channel_idx]
                    threshold_value = torch.quantile(channel_data, percentile_threshold)
                    baseline_mask = channel_data <= threshold_value
                    
                    if baseline_mask.sum() > 1:
                        baseline_data = channel_data[baseline_mask]
                        robust_mean = baseline_data.mean()
                        robust_std = baseline_data.std()
                    else:
                        robust_mean = channel_data.mean()
                        robust_std = channel_data.std()
                    
                    normalized_data[batch_idx, :, channel_idx] = (channel_data - robust_mean) / (robust_std + epsilon)
            
            return normalized_data

    elif method == "soft_threshold":
        # Robust z-score + signed soft thresholding for contrast enhancement
        # First get robust z-score
        z_data = normalize_ecog_data(ecog_data, method="per_electrode_per_trial_trimmed", trim_percentage=trim_percentage, epsilon=epsilon)
        
        # Auto-detect tau as q80 of absolute z-scores if not provided
        if soft_threshold_tau is None:
            tau = torch.quantile(torch.abs(z_data), 0.8, dim=1, keepdim=True)
        else:
            tau = soft_threshold_tau
        
        # Compute q99 for scaling
        q99 = torch.quantile(torch.abs(z_data), 0.99, dim=1, keepdim=True)
        
        # Signed soft threshold: y = sign(z) * softplus(|z| - tau) / softplus(q99 - tau)
        abs_z = torch.abs(z_data)
        sign_z = torch.sign(z_data)
        
        numerator = torch.nn.functional.softplus(abs_z - tau)
        denominator = torch.nn.functional.softplus(q99 - tau) + epsilon
        
        result = sign_z * (numerator / denominator)
        
        # Optional clipping to specified range
        if clip_range is not None:
            result = torch.clamp(result, clip_range[0], clip_range[1])
        
        return result

    elif method == "winsorized":
        # Robust stats + winsorization before z-score
        # First get robust baseline normalization
        z_data = normalize_ecog_data(ecog_data, method="per_electrode_per_trial_trimmed", trim_percentage=trim_percentage, epsilon=epsilon)
        
        # Winsorize at specified percentiles
        winsorize_low, winsorize_high = winsorize_range
        
        low_thresh = torch.quantile(z_data, winsorize_low, dim=1, keepdim=True)
        high_thresh = torch.quantile(z_data, winsorize_high, dim=1, keepdim=True)
        
        winsorized_data = torch.clamp(z_data, low_thresh, high_thresh)
        
        # Apply final clipping if requested
        if clip_range is not None:
            winsorized_data = torch.clamp(winsorized_data, clip_range[0], clip_range[1])
        
        return winsorized_data

    elif method == "power_transform":
        # Sign-preserving power law: y = sign(z) * |z|^gamma
        z_data = normalize_ecog_data(ecog_data, method="per_electrode_per_trial_trimmed", trim_percentage=trim_percentage, epsilon=epsilon)
        
        if power_gamma is None:
            power_gamma = 2.0  # Default exponent
        
        result = torch.sign(z_data) * torch.pow(torch.abs(z_data) + epsilon, power_gamma)
        
        # Scale to bounded range if clipping requested
        if clip_range is not None:
            # Normalize to fit within clip range
            abs_max = torch.max(torch.abs(result), dim=1, keepdim=True)[0]
            abs_max = torch.clamp(abs_max, min=epsilon)  # Avoid division by zero
            result = result / abs_max
            result = torch.clamp(result, clip_range[0], clip_range[1])
        
        return result

    elif method == "quantile_mapping":
        # Map quantiles to enhance speech burst contrast
        # Map [-q80, q80] -> [-0.1, 0.1] and q99 -> 1 via smooth mapping
        
        # Start with robust baseline normalization
        z_data = normalize_ecog_data(ecog_data, method="per_electrode_per_trial_trimmed", trim_percentage=trim_percentage, epsilon=epsilon)
        
        # Compute key quantiles
        q80 = torch.quantile(torch.abs(z_data), 0.8, dim=1, keepdim=True)
        q99 = torch.quantile(torch.abs(z_data), 0.99, dim=1, keepdim=True)
        
        # Piecewise mapping: 
        # |z| <= q80: linear map to [0, 0.1]
        # q80 < |z| <= q99: linear map to [0.1, 1.0]
        # |z| > q99: saturate at 1.0
        
        abs_z = torch.abs(z_data)
        sign_z = torch.sign(z_data)
        
        # Low range: [0, q80] -> [0, 0.1]
        low_range = (abs_z <= q80).float()
        low_mapped = 0.1 * (abs_z / (q80 + epsilon))
        
        # High range: (q80, q99] -> [0.1, 1.0]  
        high_range = ((abs_z > q80) & (abs_z <= q99)).float()
        high_mapped = 0.1 + 0.9 * ((abs_z - q80) / ((q99 - q80) + epsilon))
        
        # Saturation range: > q99 -> 1.0
        sat_range = (abs_z > q99).float()
        
        mapped_abs = low_range * low_mapped + high_range * high_mapped + sat_range * 1.0
        result = sign_z * mapped_abs
        
        # Apply final clipping if requested
        if clip_range is not None:
            result = torch.clamp(result, clip_range[0], clip_range[1])
        
        return result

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
        normalization_config: Dict with 'method' and optional hyperparameters

    Returns:
        Normalized tensor of same shape
    """
    method = normalization_config.get("method", "per_electrode_per_trial")
    trim_percentage = normalization_config.get("trim_percentage", 10)
    
    # Extract additional hyperparameters for advanced methods
    soft_threshold_tau = normalization_config.get("soft_threshold_tau", None)
    power_gamma = normalization_config.get("power_gamma", None)
    clip_range = normalization_config.get("clip_range", None)
    winsorize_range = normalization_config.get("winsorize_range", (0.01, 0.99))

    return normalize_ecog_data(
        ecog_data, 
        method=method, 
        trim_percentage=trim_percentage,
        soft_threshold_tau=soft_threshold_tau,
        power_gamma=power_gamma,
        clip_range=clip_range,
        winsorize_range=winsorize_range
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


def _save_compressed_html(fig, output_path):
    """Save HTML plot with gzip compression following established codebase pattern."""
    # Save regular HTML first
    fig.write_html(str(output_path))
    
    # Compress the HTML file
    compressed_path = str(output_path) + '.gz'
    with open(output_path, 'rb') as f_in:
        with gzip.open(compressed_path, 'wb') as f_out:
            f_in.seek(0)
            f_out.write(f_in.read())
    
    # Remove uncompressed version to save space
    os.remove(output_path)
    
    # Get file sizes for reporting
    compressed_size = os.path.getsize(compressed_path) / (1024 * 1024)  # MB
    
    return compressed_path, compressed_size


def _generate_partial_correlation_ventral_visualization(
    trial_ecog,  # (seq_len, 2016) - Partial correlation data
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
    Generate visualization for ventral partial correlation features.
    
    Creates 3-panel layout (50% + 25% + 25%):
    - Top panel (50%): Ventral partial correlation features heatmap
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

    # Professional subplot titles for partial correlation
    subplot_titles = [
        "Ventral Partial Correlation Features (2016 features)",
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

    # Top panel (50%): Partial correlation features heatmap
    # For visualization, we'll sample a subset of features to avoid overwhelming the display
    n_features = trial_ecog.shape[1]
    # For partial correlation visualization, display all features as requested
    # No sampling needed - show full 2016 feature heatmap
    sampled_features = trial_ecog

    pcorr_style = ProfessionalTheme.get_heatmap_style(
        show_colorbar=True,
        colorbar_title="Partial Correlation (normalized)",
        colorbar_position={"y": 0.75, "len": 0.5},  # Center on top panel
    )

    fig.add_trace(
        go.Heatmap(
            z=sampled_features.T,
            x=time_axis,
            **pcorr_style,
            name="Partial Correlation Features",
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
    feature_axis_style = ProfessionalTheme.get_axis_style("Partial Correlation Pairs", show_grid=True)
    fig.update_yaxes(**feature_axis_style, row=1, col=1)
    
    activity_axis_style = ProfessionalTheme.get_axis_style("Activity", show_grid=True)
    fig.update_yaxes(**activity_axis_style, row=2, col=1)
    
    prob_axis_style = ProfessionalTheme.get_axis_style("Probability", show_grid=True)
    fig.update_yaxes(**prob_axis_style, row=3, col=1)

    # Add performance badge
    badge_text = f"Epoch {epoch} | Accuracy: {trial_accuracy:.3f} | F1: {trial_f1:.3f}"
    fig.add_annotation(
        text=badge_text,
        xref="paper", yref="paper",
        x=0.99, y=0.01,
        xanchor="right", yanchor="bottom",
        bgcolor=ProfessionalTheme.COLORS["paper_bg"],
        bordercolor=ProfessionalTheme.COLORS["accent_blue"],
        borderwidth=1,
        font=ProfessionalTheme.FONTS["annotation"],
        showarrow=False,
    )

    # Save the figure with compression
    try:
        compressed_path, file_size = _save_compressed_html(fig, output_path)
        print(f"✅ Partial correlation visualization saved: {Path(compressed_path).name} ({file_size:.1f} MB)")
        return compressed_path
    except Exception as e:
        print(f"❌ Error saving partial correlation visualization: {e}")
        return None


def generate_trial_visualization(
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
    Generate professional VAD prediction visualization HTML file.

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

    # Detect feature type based on data dimensions
    feature_count = trial_ecog.shape[1]
    if feature_count == 128:
        visualization_mode = "envelope_dorsal_ventral"
    elif feature_count == 8128:
        visualization_mode = "correlation_full"
    elif feature_count == 2016:
        visualization_mode = "partial_correlation_ventral"
    else:
        visualization_mode = "unknown"
        print(f"⚠️  Unknown feature count: {feature_count}. Defaulting to envelope visualization.")
        visualization_mode = "envelope_dorsal_ventral"

    # Branch to appropriate visualization based on feature type
    if visualization_mode == "partial_correlation_ventral":
        return _generate_partial_correlation_ventral_visualization(
            trial_ecog, trial_labels, predictions, probabilities,
            trial_metadata, session_metadata, epoch, trial_index,
            output_dir, dataloader_type, time_axis
        )
    else:
        # For envelope and full correlation features, use original dorsal/ventral split logic
        if feature_count >= 128:
            ventral_data = trial_ecog[:, 0:64]   # Columns 0-63 = electrode_id 1-64  
            dorsal_data = trial_ecog[:, 64:128]  # Columns 64-127 = electrode_id 65-128
        else:
            # Fallback for unexpected dimensions
            ventral_data = trial_ecog
            dorsal_data = np.zeros_like(trial_ecog)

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

    # Save with compression using the same pattern as partial correlation visualization
    try:
        # First save with config
        fig.write_html(
            str(output_path),
            config=config,
            include_plotlyjs=True,
            div_id="trial_visualization",
        )
        
        # Then compress
        compressed_path = str(output_path) + '.gz'
        with open(output_path, 'rb') as f_in:
            with gzip.open(compressed_path, 'wb') as f_out:
                f_in.seek(0)
                f_out.write(f_in.read())
        
        # Remove uncompressed version
        os.remove(output_path)
        
        return compressed_path
    except Exception as e:
        print(f"❌ Error saving visualization: {e}")
        return str(output_path)  # Return original path as fallback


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
