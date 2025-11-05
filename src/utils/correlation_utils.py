"""
Correlation and statistical utility functions.

This module provides shared mathematical functions for correlation analysis
and statistical transformations used across the ECoG stability project.

Author: kag
Created: 2025-01-27
"""

import numpy as np
import torch


def fisher_z_transform(correlations):
    """
    Apply Fisher Z-transform to correlation values.

    The Fisher Z-transform converts correlation coefficients to a more normally
    distributed variable, which is useful for statistical operations like averaging.

    Formula: z = 0.5 * ln((1 + r) / (1 - r))

    Args:
        correlations: Correlation values (numpy array or torch tensor)

    Returns:
        Fisher Z-transformed values (same type as input)
    """
    is_torch = isinstance(correlations, torch.Tensor)

    if is_torch:
        # PyTorch implementation
        # Clip correlations to avoid log(0) or log(inf)
        clipped_corr = torch.clamp(correlations, -0.999999, 0.999999)
        return 0.5 * torch.log((1 + clipped_corr) / (1 - clipped_corr))
    else:
        # NumPy implementation
        # Clip correlations to avoid log(0) or log(inf)
        clipped_corr = np.clip(correlations, -0.999999, 0.999999)
        return 0.5 * np.log((1 + clipped_corr) / (1 - clipped_corr))


def inverse_fisher_z_transform(z_values):
    """
    Convert Fisher Z-values back to correlation coefficients.

    Formula: r = tanh(z)

    Args:
        z_values: Fisher Z-transformed values (numpy array or torch tensor)

    Returns:
        Correlation coefficients (same type as input)
    """
    is_torch = isinstance(z_values, torch.Tensor)

    if is_torch:
        return torch.tanh(z_values)
    else:
        return np.tanh(z_values)


def correlation_confidence_interval(r, n, confidence=0.95):
    """
    Calculate confidence interval for correlation coefficient using Fisher Z-transform.

    Args:
        r: Correlation coefficient
        n: Sample size
        confidence: Confidence level (default: 0.95 for 95% CI)

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    # Fisher Z-transform
    z = fisher_z_transform(r)

    # Standard error of Z
    se_z = 1 / np.sqrt(n - 3)

    # Critical value for confidence interval
    from scipy import stats

    alpha = 1 - confidence
    z_critical = stats.norm.ppf(1 - alpha / 2)

    # Confidence interval in Z space
    z_lower = z - z_critical * se_z
    z_upper = z + z_critical * se_z

    # Transform back to correlation space
    r_lower = inverse_fisher_z_transform(z_lower)
    r_upper = inverse_fisher_z_transform(z_upper)

    return r_lower, r_upper


def _compute_partial_correlation_gpu(window_signal: np.ndarray, 
                                   apply_fisher_z: bool = True) -> np.ndarray:
    """
    GPU-accelerated partial correlation computation with true tensor batching.
    
    Handles both single windows and batched windows for aggressive GPU utilization.
    Expected speedup: 10-100x over CPU + 16-21x from window batching.
    
    Args:
        window_signal: Either:
            - Single window: Shape (n_channels, window_length) - e.g., (128, 48)
            - Batched windows: Shape (batch_size, n_channels, window_length) - e.g., (21, 128, 48)
        apply_fisher_z: Whether to apply Fisher Z-transform to results
        
    Returns:
        np.ndarray: Either:
            - Single window: Shape (n_pairs,) - flattened lower triangular partial correlations
            - Batched windows: Shape (batch_size, n_pairs) - all windows processed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Handle both single window and batched input
    if window_signal.ndim == 2:
        # Single window processing (original behavior)
        n_channels, window_length = window_signal.shape
        batch_size = 1
        # Add batch dimension: (n_channels, window_length) → (1, n_channels, window_length)
        signal_gpu = torch.tensor(window_signal[None, :, :], dtype=torch.float32, device=device)
        single_window = True
    elif window_signal.ndim == 3:
        # Batched window processing (new aggressive mode)
        batch_size, n_channels, window_length = window_signal.shape
        signal_gpu = torch.tensor(window_signal, dtype=torch.float32, device=device)
        single_window = False
        print(f"🚀 Processing {batch_size} windows simultaneously on GPU (True Tensor Batching)")
    else:
        raise ValueError(f"Invalid window_signal shape: {window_signal.shape}")
    
    # Now signal_gpu is always shape (batch_size, n_channels, window_length)
    
    # Pre-compute all pair indices for lower triangular matrix
    pair_indices = []
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            pair_indices.append((i, j))
    
    n_pairs = len(pair_indices)  # Should be n_channels * (n_channels - 1) // 2
    
    # Initialize output tensor for batched processing
    # Shape: (batch_size, n_pairs) for multiple windows
    partial_correlations = torch.zeros(batch_size, n_pairs, device=device)
    
    # Process all pairs in parallel batches (GPU memory permitting)
    pair_batch_size = min(n_pairs, 8128)  # Process all pairs at once if possible
    
    for pair_batch_start in range(0, n_pairs, pair_batch_size):
        pair_batch_end = min(pair_batch_start + pair_batch_size, n_pairs)
        batch_pairs = pair_indices[pair_batch_start:pair_batch_end]
        pair_batch_size_actual = len(batch_pairs)
        
        # Prepare batched data structures
        # Shape: (batch_size, pair_batch_size_actual, window_length, n_channels - 2 + 1)
        X_batch = torch.zeros(batch_size, pair_batch_size_actual, window_length, n_channels - 2 + 1, device=device)
        y_i_batch = torch.zeros(batch_size, pair_batch_size_actual, window_length, device=device)
        y_j_batch = torch.zeros(batch_size, pair_batch_size_actual, window_length, device=device)
        
        # Fill batch tensors for all windows simultaneously
        for pair_idx, (i, j) in enumerate(batch_pairs):
            # Create predictor indices (all except i and j)
            predictor_mask = torch.ones(n_channels, dtype=torch.bool, device=device)
            predictor_mask[i] = False
            predictor_mask[j] = False
            
            # For all windows in batch: extract predictors and targets
            # signal_gpu shape: (batch_size, n_channels, window_length)
            predictors = signal_gpu[:, predictor_mask, :].transpose(1, 2)  # Shape: (batch_size, window_length, n_predictors)
            intercept = torch.ones(batch_size, window_length, 1, device=device)
            X_batch[:, pair_idx, :, :] = torch.cat([intercept, predictors], dim=2)
            
            # Response variables for all windows
            y_i_batch[:, pair_idx, :] = signal_gpu[:, i, :]  # Shape: (batch_size, window_length)
            y_j_batch[:, pair_idx, :] = signal_gpu[:, j, :]  # Shape: (batch_size, window_length)
        
        # Batched linear regression for all windows and pairs simultaneously
        # Reshape for batch processing: (batch_size * pair_batch_size_actual, window_length, n_predictors)
        X_reshaped = X_batch.view(-1, window_length, n_channels - 2 + 1)
        y_i_reshaped = y_i_batch.view(-1, window_length, 1)
        y_j_reshaped = y_j_batch.view(-1, window_length, 1)
        
        # Solve linear regression for all batches
        beta_i_batch = torch.linalg.lstsq(X_reshaped, y_i_reshaped).solution.squeeze(-1)
        beta_j_batch = torch.linalg.lstsq(X_reshaped, y_j_reshaped).solution.squeeze(-1)
        
        # Compute residuals
        residuals_i_batch = y_i_reshaped.squeeze(-1) - torch.bmm(X_reshaped, beta_i_batch.unsqueeze(-1)).squeeze(-1)
        residuals_j_batch = y_j_reshaped.squeeze(-1) - torch.bmm(X_reshaped, beta_j_batch.unsqueeze(-1)).squeeze(-1)
        
        # Reshape back to (batch_size, pair_batch_size_actual, window_length)
        residuals_i_batch = residuals_i_batch.view(batch_size, pair_batch_size_actual, window_length)
        residuals_j_batch = residuals_j_batch.view(batch_size, pair_batch_size_actual, window_length)
        
        # Vectorized correlation computation for all windows and pairs simultaneously
        # Shape: residuals_i_batch, residuals_j_batch = (batch_size, pair_batch_size_actual, window_length)
        
        # Center the residuals: subtract mean along the window_length dimension
        r_i_centered = residuals_i_batch - residuals_i_batch.mean(dim=2, keepdim=True)
        r_j_centered = residuals_j_batch - residuals_j_batch.mean(dim=2, keepdim=True)
        
        # Vectorized correlation computation across all windows and pairs
        numerator = torch.sum(r_i_centered * r_j_centered, dim=2)  # Shape: (batch_size, pair_batch_size_actual)
        
        # Compute denominators
        r_i_var = torch.sum(r_i_centered**2, dim=2)  # Shape: (batch_size, pair_batch_size_actual)
        r_j_var = torch.sum(r_j_centered**2, dim=2)  # Shape: (batch_size, pair_batch_size_actual)
        denominator = torch.sqrt(r_i_var * r_j_var)
        
        # Compute correlations with numerical stability
        correlations = numerator / (denominator + 1e-8)  # Shape: (batch_size, pair_batch_size_actual)
        
        # Store results efficiently
        partial_correlations[:, pair_batch_start:pair_batch_start + pair_batch_size_actual] = correlations
    
    # Apply Fisher Z-transform if requested (using GPU operations for efficiency)
    # Note: apply_fisher_z is typically True for all calls in a given analysis,
    # so this check happens once per window rather than being buried in nested loops
    if apply_fisher_z:
        # Clip to avoid numerical issues with arctanh (GPU operation)
        partial_correlations = torch.clamp(partial_correlations, min=-0.9999, max=0.9999)
        # Apply Fisher Z-transform (GPU operation)
        partial_correlations = torch.arctanh(partial_correlations)
    
    # Convert to CPU numpy array only at the very end
    partial_corr_values = partial_correlations.cpu().numpy()
    
    # Return appropriate shape based on input
    if single_window:
        # Return single window result: (n_pairs,)
        return partial_corr_values[0]  # Remove batch dimension
    else:
        # Return batched result: (batch_size, n_pairs)
        return partial_corr_values


def _compute_partial_correlation_cpu(window_signal: np.ndarray, 
                                   apply_fisher_z: bool = True) -> np.ndarray:
    """
    CPU fallback implementation (original slow version).
    Only used when GPU is not available.
    """
    n_channels, window_length = window_signal.shape
    
    # Initialize partial correlation matrix (symmetric)
    partial_corr_matrix = np.zeros((n_channels, n_channels))
    
    # Compute partial correlations for all pairs (i,j)
    for i in range(n_channels):
        for j in range(i + 1, n_channels):  # Only upper triangle, will symmetrize later
            
            # Create predictor matrix: all channels except i and j
            predictor_indices = [k for k in range(n_channels) if k != i and k != j]
            
            if len(predictor_indices) == 0:
                # Edge case: only 2 channels total, partial correlation = regular correlation
                partial_corr_matrix[i, j] = np.corrcoef(window_signal[i], window_signal[j])[0, 1]
                continue
            
            # Predictor matrix: shape (window_length, n_predictors)
            X = window_signal[predictor_indices].T  # Transpose for sklearn-style (samples, features)
            
            # Add intercept column for regression
            X_with_intercept = np.column_stack([np.ones(window_length), X])
            
            # Response variables
            y_i = window_signal[i]  # Shape: (window_length,)
            y_j = window_signal[j]  # Shape: (window_length,)
            
            # Linear regression: y = X*beta + residuals
            # Solve for beta_i: X_with_intercept @ beta_i = y_i
            solution_i = np.linalg.lstsq(X_with_intercept, y_i, rcond=None)
            beta_i = solution_i[0]  # Only take the coefficients
            residuals_i = y_i - X_with_intercept @ beta_i
            
            # Solve for beta_j: X_with_intercept @ beta_j = y_j  
            solution_j = np.linalg.lstsq(X_with_intercept, y_j, rcond=None)
            beta_j = solution_j[0]  # Only take the coefficients
            residuals_j = y_j - X_with_intercept @ beta_j
            
            # Partial correlation = correlation between residuals
            partial_corr = np.corrcoef(residuals_i, residuals_j)[0, 1]
            
            # Handle NaN case (if residuals are constant)
            if np.isnan(partial_corr):
                partial_corr = 0.0
                
            partial_corr_matrix[i, j] = partial_corr
    
    # Make matrix symmetric
    partial_corr_matrix = partial_corr_matrix + partial_corr_matrix.T
    
    # Set diagonal to 1.0 (partial correlation of signal with itself)
    np.fill_diagonal(partial_corr_matrix, 1.0)
    
    # Extract lower triangular elements (excluding diagonal) - same as base_etl.py
    tril_indices = np.tril_indices(n_channels, k=-1)
    partial_corr_values = partial_corr_matrix[tril_indices]
    
    # Apply Fisher Z-transform if requested
    if apply_fisher_z:
        # Clip to avoid numerical issues with arctanh (same range as base_etl.py)
        partial_corr_values = np.clip(partial_corr_values, -0.9999, 0.9999)
        
        # Apply Fisher Z-transform: z = arctanh(r)
        partial_corr_values = np.arctanh(partial_corr_values)
    
    return partial_corr_values


def compute_partial_correlation_matrix(window_signal: np.ndarray, 
                                     apply_fisher_z: bool = True,
                                     use_gpu: bool = True) -> np.ndarray:
    """
    Compute partial correlation matrix with automatic batching optimization.
    
    Supports both single window and full trial processing with aggressive GPU batching.
    GPU version provides 10-100x speedup with additional 16-21x from window batching.
    
    For each electrode pair (i,j), compute partial correlation by:
    1. Regress electrode i on all others (except j) → residuals r_i  
    2. Regress electrode j on all others (except i) → residuals r_j
    3. Partial correlation = pearson_corr(r_i, r_j)
    
    Args:
        window_signal: Either:
            - Single window: Shape (n_channels, window_length) - e.g., (128, 48)
            - Full trial: Shape (n_windows, n_channels, window_length) - e.g., (224, 128, 48)
        apply_fisher_z: Whether to apply Fisher Z-transform to results (default: True)
        use_gpu: Whether to attempt GPU acceleration (default: True)
        
    Returns:
        np.ndarray: Either:
            - Single window: Shape (n_pairs,) where n_pairs = n_channels*(n_channels-1)/2
            - Full trial: Shape (n_windows, n_pairs) - all windows processed
                   Flattened lower triangular partial correlations
                   Fisher Z-transformed if apply_fisher_z=True
    
    Example:
        Single window (128 channels): returns array of shape (8128,)
        Full trial (224 windows, 128 channels): returns array of shape (224, 8128)
    """
    
    # Auto-detect input type and dispatch to appropriate processing
    if window_signal.ndim == 2:
        # Single window processing (existing behavior)
        return _compute_single_window_partial_correlation(window_signal, apply_fisher_z, use_gpu)
    elif window_signal.ndim == 3:
        # Full trial processing with aggressive window batching
        return _compute_trial_partial_correlations_batched(window_signal, apply_fisher_z, use_gpu)
    else:
        raise ValueError(f"Invalid window_signal shape: {window_signal.shape}. Expected 2D (single window) or 3D (full trial).")


def _compute_single_window_partial_correlation(window_signal: np.ndarray, apply_fisher_z: bool, use_gpu: bool) -> np.ndarray:
    """Process single window (original behavior)."""
    # GPU acceleration: prioritize GPU if available and requested
    if use_gpu and torch.cuda.is_available():
        try:
            #print("🚀 Using GPU acceleration for partial correlation computation...")
            return _compute_partial_correlation_gpu(window_signal, apply_fisher_z)
        except Exception as e:
            print(f"⚠️  GPU computation failed ({e}), falling back to CPU...")
            # Fall through to CPU implementation
    
    # CPU fallback
    if use_gpu:  # Only print this if GPU was requested but not available
        if not torch.cuda.is_available():
            print("💻 CUDA not available, using CPU implementation...")
        else:
            print("💻 Using CPU implementation...")
    
    return _compute_partial_correlation_cpu(window_signal, apply_fisher_z)


def _compute_trial_partial_correlations_batched(trial_windows: np.ndarray, apply_fisher_z: bool, use_gpu: bool) -> np.ndarray:
    """
    Process full trial with aggressive window batching for maximum GPU utilization.
    
    Args:
        trial_windows: Shape (n_windows, n_channels, window_length) - e.g., (224, 128, 48)
        apply_fisher_z: Whether to apply Fisher Z-transform
        use_gpu: Whether to use GPU acceleration
        
    Returns:
        np.ndarray: Shape (n_windows, n_pairs) - partial correlations for all windows
    """
    if not use_gpu or not torch.cuda.is_available():
        print("💻 Processing trial with CPU (fallback)...")
        return _compute_trial_cpu_fallback(trial_windows, apply_fisher_z)
    
    # Phase 2: Aggressive batching using 98% of 24GB GPU memory
    return _compute_trial_gpu_batched(trial_windows, apply_fisher_z)


def _compute_trial_gpu_batched(trial_windows: np.ndarray, apply_fisher_z: bool) -> np.ndarray:
    """Aggressive GPU batching with timing profiling for dataset estimation."""
    import time
    
    n_windows, n_channels, window_length = trial_windows.shape
    n_pairs = n_channels * (n_channels - 1) // 2
    
    # Start timing
    trial_start_time = time.time()
    
    # Smart batching based on electrode grid size
    if n_channels <= 64:
        # Ventral-only grid (64 channels → 2016 pairs): Use aggressive single-batch processing
        window_batch_size = min(224, n_windows)  # Process all windows at once if possible
        estimated_memory_gb = (window_batch_size * 280) / 1024  # ~280MB per window for ventral
        print(f"🧠 Ventral-only processing: {window_batch_size} windows per batch (aggressive)")
    else:
        # Full grid (128 channels → 8128 pairs): Optimized batching for T4 16GB GPUs
        window_batch_size = min(16, n_windows)  # Optimized batch size based on 80% memory utilization (~14 batches for 224 windows)
        estimated_memory_gb = (window_batch_size * 1127) / 1024  # ~1127MB per window for full grid
        print(f"🧠 Full-grid processing: {window_batch_size} windows per batch (T4 16GB optimized)")
    
    print(f"🚀 GPU batching: {n_windows} windows in batches of {window_batch_size} (estimated {estimated_memory_gb:.1f} GB)")
    
    # Initialize output array
    partial_corr_results = np.zeros((n_windows, n_pairs))
    
    # Process windows in aggressive batches with timing
    total_batches = (n_windows + window_batch_size - 1) // window_batch_size
    batch_times = []
    
    for batch_idx, batch_start in enumerate(range(0, n_windows, window_batch_size)):
        batch_end = min(batch_start + window_batch_size, n_windows)
        batch_size_actual = batch_end - batch_start
        
        batch_start_time = time.time()
        print(f"   Batch {batch_idx+1}/{total_batches}: Processing windows {batch_start}-{batch_end-1} ({batch_size_actual} windows)...")
        
        # Process entire batch simultaneously using true tensor batching
        batch_windows = trial_windows[batch_start:batch_end]  # Shape: (batch_size_actual, n_channels, window_length)
        batch_results = _compute_partial_correlation_gpu(batch_windows, apply_fisher_z)  # True tensor batching!
        
        # Store results
        partial_corr_results[batch_start:batch_end] = batch_results
        
        # Record batch timing
        batch_time = time.time() - batch_start_time
        batch_times.append(batch_time)
        
        print(f"      ⏱️  Batch completed in {batch_time:.2f}s ({batch_size_actual/batch_time:.1f} windows/sec)")
        
        # Estimate remaining time
        if len(batch_times) > 1:  # After first batch
            avg_batch_time = sum(batch_times) / len(batch_times)
            remaining_batches = total_batches - (batch_idx + 1)
            estimated_remaining = remaining_batches * avg_batch_time
            print(f"      📊 Estimated remaining time: {estimated_remaining:.1f}s ({estimated_remaining/60:.1f} min)")
    
    # Final timing and dataset projections
    total_time = time.time() - trial_start_time
    avg_batch_time = sum(batch_times) / len(batch_times) if batch_times else 0
    
    print(f"✅ Trial completed: {total_time:.2f}s total ({n_windows/total_time:.1f} windows/sec)")
    
    # Dataset projections for SRT trials
    print(f"📈 DATASET PROJECTIONS:")
    print(f"   Single trial time: {total_time:.2f}s")
    print(f"   780 SRT trials: {(780 * total_time)/3600:.1f} hours")
    print(f"   1920 KRT trials: {(1920 * total_time)/3600:.1f} hours") 
    print(f"   Full 2700 trials: {(2700 * total_time)/3600:.1f} hours")
    
    return partial_corr_results


def _compute_trial_cpu_fallback(trial_windows: np.ndarray, apply_fisher_z: bool) -> np.ndarray:
    """CPU fallback for full trial processing."""
    n_windows, n_channels, window_length = trial_windows.shape
    n_pairs = n_channels * (n_channels - 1) // 2
    
    partial_corr_results = np.zeros((n_windows, n_pairs))
    
    for window_idx in range(n_windows):
        window_signal = trial_windows[window_idx]
        partial_corr_values = _compute_partial_correlation_cpu(window_signal, apply_fisher_z)
        partial_corr_results[window_idx] = partial_corr_values
    
    return partial_corr_results
