#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Synthetic SILENCE trial generation for KRT classification.

This module provides functionality to generate synthetic SILENCE trials by sampling
pre-stimulus frames from real trials within the same block. The approach ensures:

1. Block-level isolation: synthetic trials use only frames from the same block
2. Frame diversity: sampling without replacement to avoid duplicates  
3. Temporal randomization: full shuffle of frames across trials
4. Class balance: generates same number of SILENCE trials as per-keyword trials

The synthetic trials are created by:
- Extracting frames 0-39 (pre-stimulus baseline) from all real trials in a block
- Sampling 2,240 frames without replacement (10 trials × 224 frames)
- Shuffling frames completely to remove temporal structure
- Creating proper trial metadata for integration with existing workflows

Author: kag
Created: 2025-01-20
"""

import numpy as np
import torch
from typing import List, Dict, Any, Tuple
from collections import defaultdict


def generate_synthetic_silence_trials(
    block_trials: List[Dict[str, Any]],
    trials_per_block: int = 10,
    pre_stim_frames: int = 40,
    trial_length: int = 224,
    random_seed: int = 42,
    shuffle_frames: bool = True,
) -> List[Dict[str, Any]]:
    """
    Generate synthetic SILENCE trials for a single block.
    
    Args:
        block_trials: List of real trial data dictionaries from the same block
        trials_per_block: Number of synthetic trials to generate (default: 10)
        pre_stim_frames: Number of pre-stimulus frames to sample from each trial (default: 40)
        trial_length: Length of each synthetic trial in frames (default: 224)
        random_seed: Random seed for reproducible generation
        shuffle_frames: Whether to shuffle frames across trials (default: True)
        
    Returns:
        List of synthetic trial dictionaries ready for integration with dataset
    """
    if len(block_trials) == 0:
        return []
        
    # Set random seed for reproducible generation
    np.random.seed(random_seed)
    
    # Validate we have enough trials (should be 60 for KRT: 6 keywords × 10 repetitions)
    if len(block_trials) < 60:
        print(f"⚠️  Block has only {len(block_trials)} trials, expected 60. Skipping synthetic generation.")
        return []
    
    # Extract block metadata from first trial
    first_trial = block_trials[0]
    session_date = first_trial["session_metadata"]["session_date"] 
    session_type = first_trial["session_metadata"]["session_type"]
    block_id = first_trial["trial_metadata"].get("block_id", "01")
    
    print(f"🔧 Generating {trials_per_block} synthetic SILENCE trials for block {session_date}_{block_id}")
    
    # Extract pre-stimulus frames from all trials in the block
    prestim_frame_pool = _extract_prestimulus_frames(
        block_trials, 
        pre_stim_frames
    )
    
    # Calculate required frames
    total_frames_needed = trials_per_block * trial_length
    available_frames = len(prestim_frame_pool)
    
    print(f"   📊 Frame pool: {available_frames} available, {total_frames_needed} needed")
    
    if available_frames < total_frames_needed:
        print(f"⚠️  Insufficient frames: need {total_frames_needed}, have {available_frames}")
        return []
    
    # Sample frames without replacement
    sampled_frames = _sample_frames_without_replacement(
        prestim_frame_pool,
        total_frames_needed,
        shuffle_frames
    )
    
    # Create synthetic trials
    synthetic_trials = []
    for trial_idx in range(trials_per_block):
        start_idx = trial_idx * trial_length
        end_idx = start_idx + trial_length
        trial_frames = sampled_frames[start_idx:end_idx]
        
        # Create synthetic trial
        synthetic_trial = _create_synthetic_trial_from_frames(
            trial_frames,
            trial_idx,
            session_date,
            session_type,
            block_id,
            trial_length
        )
        
        synthetic_trials.append(synthetic_trial)
    
    print(f"   ✅ Generated {len(synthetic_trials)} synthetic SILENCE trials")
    return synthetic_trials


def _extract_prestimulus_frames(
    block_trials: List[Dict[str, Any]], 
    pre_stim_frames: int
) -> List[Dict[str, Any]]:
    """
    Extract pre-stimulus frames from all trials in a block.
    
    Args:
        block_trials: List of trial data dictionaries
        pre_stim_frames: Number of pre-stimulus frames to extract per trial
        
    Returns:
        List of frame dictionaries with samples and metadata
    """
    frame_pool = []
    
    for trial_data in block_trials:
        samples = trial_data["samples"]  # Shape: (seq_len, n_channels)
        trial_metadata = trial_data["trial_metadata"]
        session_metadata = trial_data["session_metadata"]
        
        # Extract pre-stimulus frames (frames 0 to pre_stim_frames-1)
        if samples.shape[0] >= pre_stim_frames:
            prestim_samples = samples[:pre_stim_frames]  # Shape: (pre_stim_frames, n_channels)
            
            # Add each frame to the pool with metadata
            for frame_idx in range(pre_stim_frames):
                frame_data = {
                    "frame_samples": prestim_samples[frame_idx],  # Shape: (n_channels,)
                    "source_trial_metadata": trial_metadata,
                    "source_session_metadata": session_metadata,
                    "source_frame_idx": frame_idx,
                }
                frame_pool.append(frame_data)
    
    return frame_pool


def _sample_frames_without_replacement(
    frame_pool: List[Dict[str, Any]],
    total_frames_needed: int,
    shuffle_frames: bool = True
) -> List[Dict[str, Any]]:
    """
    Sample frames without replacement from the frame pool.
    
    Args:
        frame_pool: List of available frame dictionaries
        total_frames_needed: Total number of frames to sample
        shuffle_frames: Whether to shuffle the sampled frames
        
    Returns:
        List of sampled frame dictionaries
    """
    if len(frame_pool) < total_frames_needed:
        raise ValueError(f"Not enough frames: need {total_frames_needed}, have {len(frame_pool)}")
    
    # Sample indices without replacement
    sampled_indices = np.random.choice(
        len(frame_pool), 
        size=total_frames_needed, 
        replace=False
    )
    
    # Extract sampled frames
    sampled_frames = [frame_pool[idx] for idx in sampled_indices]
    
    # Shuffle frames if requested (destroys temporal structure)
    if shuffle_frames:
        np.random.shuffle(sampled_frames)
    
    return sampled_frames


def _create_synthetic_trial_from_frames(
    trial_frames: List[Dict[str, Any]],
    trial_idx: int,
    session_date: str,
    session_type: int,
    block_id: str,
    trial_length: int
) -> Dict[str, Any]:
    """
    Create a synthetic trial dictionary from sampled frames.
    
    Args:
        trial_frames: List of frame dictionaries for this trial
        trial_idx: Index of synthetic trial within block
        session_date: Session date string
        session_type: Session type integer
        block_id: Block identifier  
        trial_length: Expected trial length in frames
        
    Returns:
        Synthetic trial dictionary compatible with dataset format
    """
    if len(trial_frames) != trial_length:
        raise ValueError(f"Expected {trial_length} frames, got {len(trial_frames)}")
    
    # Stack frame samples into trial array (keep as numpy to match dataset storage format)
    # Note: Frame samples are stored as numpy arrays in dataset, maintain same format
    frame_samples_list = [frame["frame_samples"] for frame in trial_frames]
    samples = np.stack(frame_samples_list)  # Shape: (trial_length, n_channels) - numpy array
    
    # Create SILENCE labels for all frames (VAD=0, classification=0) - numpy array
    labels = np.zeros(trial_length, dtype=np.int64)  # All frames are SILENCE - numpy array
    
    # Create synthetic trial metadata (match exact structure of real trials)
    trial_metadata = {
        "trial_id": 999900 + trial_idx,  # Unique synthetic trial ID (high integer range)
        "stimulus_code": 0,  # SILENCE stimulus code
        "stimulus_name": "SILENCE",  # SILENCE stimulus name
        "valid_trial": "valid",  # Mark as valid (match real trial format)
        "block_id": block_id,  # Same block as source trials
        "repetition_index": trial_idx,  # Use trial index as repetition
        # NOTE: Removed is_synthetic and source_frame_count - these extra fields cause DataLoader collation errors
    }
    
    # Use session metadata from first source frame
    session_metadata = {
        "session_date": session_date,
        "session_type": session_type,
    }
    
    # Create synthetic trial dictionary
    synthetic_trial = {
        "samples": samples,
        "labels": labels,
        "trial_metadata": trial_metadata,
        "session_metadata": session_metadata,
    }
    
    return synthetic_trial


def inject_synthetic_trials_into_dataset(
    dataset_samples: torch.Tensor,
    dataset_labels: torch.Tensor, 
    dataset_trial_metadata: List[Dict],
    dataset_session_metadata: List[Dict],
    synthetic_trials: List[Dict[str, Any]]
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict], List[Dict]]:
    """
    Inject synthetic trials into existing dataset arrays.
    
    Args:
        dataset_samples: Existing samples tensor (n_trials, seq_len, n_channels)
        dataset_labels: Existing labels tensor (n_trials, seq_len)
        dataset_trial_metadata: Existing trial metadata list
        dataset_session_metadata: Existing session metadata list
        synthetic_trials: List of synthetic trial dictionaries
        
    Returns:
        Tuple of (updated_samples, updated_labels, updated_trial_metadata, updated_session_metadata)
    """
    if len(synthetic_trials) == 0:
        return dataset_samples, dataset_labels, dataset_trial_metadata, dataset_session_metadata
    
    # Extract synthetic data (synthetic trials now contain numpy arrays)
    synthetic_samples = [trial["samples"] for trial in synthetic_trials]  # List of numpy arrays
    synthetic_labels = [trial["labels"] for trial in synthetic_trials]   # List of numpy arrays
    synthetic_trial_meta = [trial["trial_metadata"] for trial in synthetic_trials]
    synthetic_session_meta = [trial["session_metadata"] for trial in synthetic_trials]
    
    # Concatenate lists directly (all data remains as numpy arrays)
    updated_samples = dataset_samples + synthetic_samples  # List of numpy arrays
    updated_labels = dataset_labels + synthetic_labels     # List of numpy arrays
    updated_trial_metadata = dataset_trial_metadata + synthetic_trial_meta
    updated_session_metadata = dataset_session_metadata + synthetic_session_meta
    
    print(f"   📈 Dataset size: {len(dataset_trial_metadata)} → {len(updated_trial_metadata)} trials")
    print(f"      Added {len(synthetic_trials)} synthetic SILENCE trials")
    
    return updated_samples, updated_labels, updated_trial_metadata, updated_session_metadata


def group_trials_by_block(
    samples: torch.Tensor,
    labels: torch.Tensor,
    trial_metadata: List[Dict],
    session_metadata: List[Dict]
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """
    Group trials by (session_date, block_id) for block-level processing.
    
    Args:
        samples: Dataset samples tensor
        labels: Dataset labels tensor  
        trial_metadata: List of trial metadata dictionaries
        session_metadata: List of session metadata dictionaries
        
    Returns:
        Dictionary mapping (session_date, block_id) to list of trial data
    """
    trials_by_block = defaultdict(list)
    
    for i, (trial_meta, session_meta) in enumerate(zip(trial_metadata, session_metadata)):
        # Skip synthetic trials to avoid recursive generation
        if trial_meta.get("is_synthetic", False):
            continue
            
        session_date = session_meta["session_date"]
        block_id = trial_meta.get("block_id", "01")
        
        trial_data = {
            "samples": samples[i],
            "labels": labels[i],
            "trial_metadata": trial_meta,
            "session_metadata": session_meta,
            "dataset_index": i,
        }
        
        trials_by_block[(session_date, block_id)].append(trial_data)
    
    return trials_by_block


def validate_synthetic_generation(
    trials_by_block: Dict[Tuple[str, str], List[Dict[str, Any]]],
    synthetic_config: Dict[str, Any]
) -> bool:
    """
    Validate that synthetic trial generation is feasible for all blocks.
    
    Args:
        trials_by_block: Grouped trials by block
        synthetic_config: Synthetic trial configuration
        
    Returns:
        True if generation is feasible for all blocks
    """
    trials_per_block = synthetic_config.get("trials_per_block", 10)
    pre_stim_frames = synthetic_config.get("pre_stim_frames", 40)
    trial_length = synthetic_config.get("trial_length", 224)
    
    print(f"🔍 Validating synthetic generation feasibility...")
    print(f"   Config: {trials_per_block} trials × {trial_length} frames = {trials_per_block * trial_length} frames needed per block")
    
    valid_blocks = 0
    invalid_blocks = 0
    
    for (session_date, block_id), block_trials in trials_by_block.items():
        available_frames = len(block_trials) * pre_stim_frames
        needed_frames = trials_per_block * trial_length
        
        if available_frames >= needed_frames:
            valid_blocks += 1
            print(f"   ✅ {session_date}_{block_id}: {len(block_trials)} trials → {available_frames} frames available")
        else:
            invalid_blocks += 1
            print(f"   ❌ {session_date}_{block_id}: {len(block_trials)} trials → {available_frames} frames (need {needed_frames})")
    
    print(f"   📊 Validation result: {valid_blocks} valid blocks, {invalid_blocks} invalid blocks")
    
    return invalid_blocks == 0
