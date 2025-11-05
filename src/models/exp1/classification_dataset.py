#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classification dataset wrapper for EXP1 - Keyword Reading Task.

This module provides a wrapper class that adapts the existing VentralOnlyDataset
for multi-class classification of KRT stimuli using High Gamma Correlation (HG-C) features.

Classes: Enter, Right, Left, Up, Back, Down, SILENCE
Features: 2016 ventral-ventral correlation pairs

Author: kag
Created: 2025-01-16
Based on: src/models/exp1/ventral_dataset.py and src/models/exp0/classification_dataset.py
"""

import torch
from src.models.exp1.ventral_dataset import VentralOnlyDataset
from src.models.exp1.classification_models_utils import KRT_CLASS_MAPPING


class VentralClassificationDataset(VentralOnlyDataset):
    """
    Extended ventral dataset class for KRT multi-class classification using correlation features.
    
    This class inherits from VentralOnlyDataset (which filters to 2016 ventral-ventral correlations)
    and adds KRT stimulus-to-class label mapping for classification training.
    
    Key features:
    - Uses correlation matrix features (2016D) instead of envelope features (64D)
    - Temporal label assignment: SILENCE for non-speech frames, stimulus class for speech frames
    - Supports all parent class parameters including task_filter="KRT", use_cache=True, etc.
    """
    
    def __init__(self, *args, use_synthetic_silence=False, synthetic_config=None, **kwargs):
        # Store synthetic silence configuration before parent initialization
        self.use_synthetic_silence = use_synthetic_silence
        self.synthetic_config = synthetic_config or {}
        
        # Initialize parent class with all correlation functionality
        super().__init__(*args, **kwargs)
        
        # Create stimulus name to class index mapping (same as EXP0)
        self.class_mapping = KRT_CLASS_MAPPING.copy()
        
        # Cache class mapping for debugging
        print(f"🎯 KRT Classification mapping (EXP1 HG-C):")
        for stimulus, class_idx in self.class_mapping.items():
            print(f"   {stimulus} → class {class_idx}")
            
        # INJECTION POINT: Generate synthetic SILENCE trials after parent dataset is loaded
        if self.use_synthetic_silence:
            print(f"🔧 Synthetic SILENCE generation enabled for EXP1")
            self._inject_synthetic_silence_trials()
            
    def _get_classification_label(self, stimulus_name):
        """
        Convert stimulus name to classification label.
        
        Args:
            stimulus_name: String stimulus name from trial metadata
            
        Returns:
            int: Class index (0-6) for the stimulus
        """
        # Handle both string and list formats
        if isinstance(stimulus_name, (list, tuple)):
            stimulus_name = stimulus_name[0] if len(stimulus_name) > 0 else "SILENCE"
        
        # Convert to string and clean
        stimulus_name = str(stimulus_name).strip()
        
        # Map to class index
        if stimulus_name in self.class_mapping:
            return self.class_mapping[stimulus_name]
        else:
            # Unknown stimulus → SILENCE (defensive programming)
            print(f"⚠️  Unknown stimulus '{stimulus_name}' mapped to SILENCE")
            return self.class_mapping["SILENCE"]
    
    def __getitem__(self, idx):
        """
        Override to provide classification labels based on temporal VAD information.
        
        Returns:
            dict: {
                "samples": torch.Tensor of shape (seq_len, 2016) - correlation features
                "labels": torch.Tensor of shape (seq_len,) - classification labels per frame
                "trial_metadata": dict - trial information
                "session_metadata": dict - session information  
                "classification_label": int - stimulus class for this trial
                "stimulus_name": str - stimulus name for this trial
            }
        """
        # Get original data from parent class (VentralOnlyDataset)
        data_dict = super().__getitem__(idx)
        
        # Extract stimulus information
        stimulus_name = data_dict["trial_metadata"]["stimulus_name"]
        stimulus_class = self._get_classification_label(stimulus_name)
        
        # Get original VAD labels (0=silence, 1=speech)
        original_vad_labels = data_dict["labels"]
        
        # Create temporal classification labels:
        # - Frames with VAD=0 (silence) → class 0 (SILENCE)
        # - Frames with VAD=1 (speech) → stimulus class (1-6)
        classification_labels = torch.where(
            original_vad_labels == 0,
            torch.tensor(0, dtype=torch.long),  # SILENCE for non-speech frames
            torch.tensor(stimulus_class, dtype=torch.long)  # Stimulus class for speech frames
        )
        
        # Update the data dictionary
        data_dict["labels"] = classification_labels
        data_dict["classification_label"] = stimulus_class
        data_dict["stimulus_name"] = stimulus_name
        
        return data_dict
        
    def _inject_synthetic_silence_trials(self):
        """
        Inject synthetic SILENCE trials after dataset generation for EXP1.
        
        This method generates synthetic SILENCE trials by sampling pre-stimulus frames
        from real trials within the same block, maintaining block-level isolation.
        Works with HG-C correlation features (2016D).
        """
        from src.models.shared.synthetic_silence import (
            group_trials_by_block,
            generate_synthetic_silence_trials,
            inject_synthetic_trials_into_dataset,
            validate_synthetic_generation
        )
        
        print(f"🔧 Starting synthetic SILENCE trial injection for EXP1 (HG-C)...")
        
        # Filter trials to ONLY include training sessions (session_type=0)
        training_indices = []
        training_samples = []
        training_labels = []
        training_trial_metadata = []
        training_session_metadata = []
        
        for i, session_meta in enumerate(self.session_metadata):
            if session_meta.get("session_type") == 0:  # Only training sessions
                training_indices.append(i)
                training_samples.append(self.samples[i])
                training_labels.append(self.labels[i])
                training_trial_metadata.append(self.trial_metadata[i])
                training_session_metadata.append(session_meta)
        
        if not training_trial_metadata:
            print(f"⚠️  No training sessions found (session_type=0). Skipping synthetic generation.")
            return
            
        print(f"   📈 Found {len(training_trial_metadata)} training trials across sessions")
        
        # Group ONLY training trials by (session_date, block_id)
        trials_by_block = group_trials_by_block(
            training_samples,
            training_labels, 
            training_trial_metadata,
            training_session_metadata
        )
        
        print(f"   📦 Found {len(trials_by_block)} unique training blocks")
        
        # Validate generation feasibility
        if not validate_synthetic_generation(trials_by_block, self.synthetic_config):
            print(f"⚠️  Synthetic generation validation failed - skipping injection")
            return
        
        # Generate synthetic trials for each block
        all_synthetic_trials = []
        
        for (session_date, block_id), block_trials in trials_by_block.items():
            # Skip blocks that don't have enough trials (should be 60 for KRT)
            if len(block_trials) < 60:
                print(f"⚠️  Block {session_date}_{block_id} has only {len(block_trials)} trials - skipping")
                continue
                
            # Generate synthetic trials for this block
            block_synthetic = generate_synthetic_silence_trials(
                block_trials=block_trials,
                **self.synthetic_config
            )
            
            all_synthetic_trials.extend(block_synthetic)
            print(f"   ✅ Training Block {session_date}_{block_id}: {len(block_synthetic)} synthetic trials")
        
        if not all_synthetic_trials:
            print(f"⚠️  No synthetic trials generated")
            return
        
        # Inject synthetic trials into dataset (will be mixed with evaluation trials)
        print(f"📈 Injecting {len(all_synthetic_trials)} synthetic trials into EXP1 dataset...")
        
        self.samples, self.labels, self.trial_metadata, self.session_metadata = \
            inject_synthetic_trials_into_dataset(
                self.samples,
                self.labels,
                self.trial_metadata, 
                self.session_metadata,
                all_synthetic_trials
            )
        
        print(f"🎯 Successfully injected {len(all_synthetic_trials)} synthetic SILENCE trials (TRAINING ONLY)")
        
        # Log final class distribution
        self._log_class_distribution_after_injection()
        
    def _log_class_distribution_after_injection(self):
        """Log class distribution statistics after synthetic trial injection for EXP1."""
        print(f"📊 EXP1 Class distribution after synthetic injection:")
        
        # Count trials by stimulus type
        stimulus_counts = {}
        synthetic_count = 0
        
        for trial_meta in self.trial_metadata:
            stimulus_name = trial_meta["stimulus_name"]
            if trial_meta.get("is_synthetic", False):
                synthetic_count += 1
                stimulus_name = f"{stimulus_name} (synthetic)"
                
            stimulus_counts[stimulus_name] = stimulus_counts.get(stimulus_name, 0) + 1
        
        total_trials = len(self.trial_metadata)
        for stimulus, count in sorted(stimulus_counts.items()):
            percentage = (count / total_trials) * 100
            print(f"   {stimulus}: {count} trials ({percentage:.1f}%)")
            
        print(f"   📈 Total: {total_trials} trials ({synthetic_count} synthetic)")


class ClassificationDatasetWrapper:
    """
    Wrapper to handle different dataset creation patterns while maintaining compatibility.
    
    This provides a unified interface for creating classification datasets that can be used
    with existing dataloader utilities without modification.
    """
    
    def __init__(self, base_dataset):
        """
        Initialize wrapper with a base dataset.
        
        Args:
            base_dataset: Instance of VentralClassificationDataset
        """
        self.base_dataset = base_dataset
        
    def __len__(self):
        return len(self.base_dataset)
        
    def __getitem__(self, idx):
        return self.base_dataset[idx]
        
    def __getattr__(self, name):
        """Delegate attribute access to base dataset."""
        return getattr(self.base_dataset, name)


def create_ventral_classification_dataset(etl_directory, task_filter="KRT", use_cache=True, 
                                        vad_override_loader=None, use_synthetic_silence=False,
                                        synthetic_config=None, **kwargs):
    """
    Factory function to create ventral classification dataset for EXP1.
    
    Args:
        etl_directory: Path to ETL data directory
        task_filter: Task filter ("KRT" for classification)
        use_cache: Whether to use cached dataset
        vad_override_loader: VAD override loader instance
        use_synthetic_silence: Whether to generate synthetic SILENCE trials
        synthetic_config: Configuration for synthetic trial generation
        **kwargs: Additional arguments passed to dataset
        
    Returns:
        VentralClassificationDataset instance
    """
    
    print(f"🏭 Creating EXP1 ventral classification dataset...")
    print(f"   📁 ETL directory: {etl_directory}")
    print(f"   🎯 Task filter: {task_filter}")
    print(f"   💾 Use cache: {use_cache}")
    print(f"   🔧 Synthetic SILENCE: {use_synthetic_silence}")
    
    # Create the dataset with correlation features
    dataset = VentralClassificationDataset(
        etl_dir=etl_directory,
        out_dir=".",  # Not used for classification
        feature_type="correlation_matrix",  # EXP1 uses correlation features
        plot_trials=False,
        use_cache=use_cache,
        task_filter=task_filter,
        use_vad_overrides=True,
        vad_override_loader=vad_override_loader,
        use_synthetic_silence=use_synthetic_silence,
        synthetic_config=synthetic_config,
        **kwargs
    )
    
    print(f"✅ Created EXP1 classification dataset: {len(dataset)} trials")
    print(f"   🧠 Feature type: correlation_matrix (2016 ventral-ventral correlations)")
    
    return dataset
