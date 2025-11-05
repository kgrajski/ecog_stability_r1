#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classification dataset wrapper for EXP0 - Keyword Reading Task.

This module provides a wrapper class that adapts the existing VentralOnlyDataset
for multi-class classification of KRT stimuli (Enter, Right, Left, Up, Back, Down, SILENCE).

Author: kag
Created: 2025-01-15
Based on: src/models/exp0/ventral_dataset.py
"""

import torch
from src.models.exp0.ventral_dataset import VentralOnlyDataset
from src.models.exp0.classification_models_utils import KRT_CLASS_MAPPING


class VentralClassificationDataset(VentralOnlyDataset):
    """
    Extended ventral dataset class for KRT multi-class classification.
    
    This class inherits from VentralOnlyDataset (which handles ventral electrode filtering)
    and adds KRT stimulus-to-class label mapping for classification training.
    
    Supports all parent class parameters including:
    - task_filter="KRT" for KRT-only experiments
    - use_cache=True for using cached features
    - permute_labels for null hypothesis testing
    """
    
    def __init__(self, *args, use_synthetic_silence=False, synthetic_config=None, **kwargs):
        # Store synthetic silence configuration before parent initialization
        self.use_synthetic_silence = use_synthetic_silence
        self.synthetic_config = synthetic_config or {}
        
        # Initialize parent class with all VAD functionality
        super().__init__(*args, **kwargs)
        
        # Create stimulus name to class index mapping
        self.class_mapping = KRT_CLASS_MAPPING.copy()
        
        # Cache class mapping for debugging
        print(f"🎯 KRT Classification mapping:")
        for stimulus, class_idx in self.class_mapping.items():
            print(f"   {stimulus} → class {class_idx}")
            
        # INJECTION POINT: Generate synthetic SILENCE trials after parent dataset is loaded
        if self.use_synthetic_silence:
            print(f"🔧 Synthetic SILENCE generation enabled")
            self._inject_synthetic_silence_trials()
            
    def _get_classification_label(self, stimulus_name):
        """
        Convert stimulus name to classification label.
        
        Args:
            stimulus_name: String stimulus name from trial metadata
            
        Returns:
            int: Class index (0-6) for multi-class classification
        """
        # Handle case variations and clean stimulus names
        stimulus_clean = stimulus_name.strip().upper()
        
        # Direct mapping for standard KRT stimuli
        if stimulus_clean in self.class_mapping:
            return self.class_mapping[stimulus_clean]
        
        # Handle variations in stimulus naming
        stimulus_mapping_variants = {
            "ENTER": "Enter",
            "RIGHT": "Right", 
            "LEFT": "Left",
            "UP": "Up",
            "BACK": "Back", 
            "DOWN": "Down",
            "SILENCE": "SILENCE"
        }
        
        if stimulus_clean in stimulus_mapping_variants:
            canonical_name = stimulus_mapping_variants[stimulus_clean]
            return self.class_mapping[canonical_name]
        
        # Handle KRT_WORD_X format if present
        if stimulus_clean.startswith("KRT_WORD_"):
            # Extract word number and map to class
            try:
                word_num = int(stimulus_clean.split("_")[-1])
                # Assuming standard KRT order: 1=Enter, 2=Right, 3=Left, 4=Up, 5=Back, 6=Down, 7=SILENCE
                krt_word_mapping = {
                    1: "Enter", 2: "Right", 3: "Left", 4: "Up", 
                    5: "Back", 6: "Down", 7: "SILENCE"
                }
                if word_num in krt_word_mapping:
                    canonical_name = krt_word_mapping[word_num]
                    return self.class_mapping[canonical_name]
            except (ValueError, IndexError):
                pass
        
        # Default fallback - treat unknown stimuli as SILENCE
        print(f"⚠️  Unknown stimulus '{stimulus_name}' mapped to SILENCE (class 0)")
        return self.class_mapping["SILENCE"]
        
    def __getitem__(self, idx):
        """Override to add classification labels."""
        # Get original data from parent class (includes ventral filtering)
        data_dict = super().__getitem__(idx)
        
        # Extract stimulus name from trial metadata
        stimulus_name = data_dict["trial_metadata"]["stimulus_name"]
        
        # Convert stimulus to classification label
        stimulus_class = self._get_classification_label(stimulus_name)
        
        # Get original VAD labels (0=silence, 1=speech)
        original_vad_labels = data_dict["labels"]
        
        # Create classification labels:
        # - Frames with VAD=0 → SILENCE (class 0)
        # - Frames with VAD=1 → stimulus class (e.g., "Enter"=3, "Back"=1, etc.)
        classification_labels = torch.where(
            original_vad_labels == 0,
            torch.tensor(0, dtype=torch.long),  # SILENCE for non-speech frames
            torch.tensor(stimulus_class, dtype=torch.long)  # Stimulus class for speech frames
        )
        
        # Replace VAD labels with classification labels
        data_dict["labels"] = classification_labels
        
        # Add classification-specific metadata
        data_dict["classification_label"] = stimulus_class  # The stimulus class (not SILENCE)
        data_dict["stimulus_name"] = stimulus_name
        
        return data_dict
        
    def _inject_synthetic_silence_trials(self):
        """
        Inject synthetic SILENCE trials after dataset generation.
        
        This method generates synthetic SILENCE trials by sampling pre-stimulus frames
        from real trials within the same block, maintaining block-level isolation.
        """
        from src.models.shared.synthetic_silence import (
            group_trials_by_block,
            generate_synthetic_silence_trials,
            inject_synthetic_trials_into_dataset,
            validate_synthetic_generation
        )
        
        print(f"🔧 Starting synthetic SILENCE trial injection...")
        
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
        print(f"📈 Injecting {len(all_synthetic_trials)} synthetic trials into dataset...")
        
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
        """Log class distribution statistics after synthetic trial injection."""
        print(f"📊 Class distribution after synthetic injection:")
        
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
        
    def get_class_distribution(self):
        """
        Analyze class distribution in the dataset.
        
        Returns:
            dict: Class distribution statistics
        """
        class_counts = {class_name: 0 for class_name in self.class_mapping.keys()}
        
        print("🔍 Analyzing classification dataset class distribution...")
        
        for idx in range(len(self)):
            data_dict = self[idx]
            stimulus_name = data_dict["stimulus_name"]
            class_label = data_dict["classification_label"]
            
            # Find class name from label
            for class_name, label in self.class_mapping.items():
                if label == class_label:
                    class_counts[class_name] += 1
                    break
                    
        print("📊 Class distribution:")
        total_samples = sum(class_counts.values())
        for class_name, count in class_counts.items():
            percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            print(f"   {class_name}: {count} samples ({percentage:.1f}%)")
            
        return {
            "class_counts": class_counts,
            "total_samples": total_samples,
            "num_classes": len(self.class_mapping)
        }


class ClassificationDatasetWrapper:
    """
    Simple wrapper for existing ventral dataset instances to add classification labels.
    
    This is useful for analysis scripts that need to wrap pre-loaded VAD datasets
    for classification evaluation.
    """
    
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.class_mapping = KRT_CLASS_MAPPING.copy()
        
    def _get_classification_label(self, stimulus_name):
        """Convert stimulus name to classification label (same as main class)."""
        stimulus_clean = stimulus_name.strip().upper()
        
        if stimulus_clean in self.class_mapping:
            return self.class_mapping[stimulus_clean]
            
        # Handle variations
        stimulus_mapping_variants = {
            "ENTER": "Enter", "RIGHT": "Right", "LEFT": "Left",
            "UP": "Up", "BACK": "Back", "DOWN": "Down", "SILENCE": "SILENCE"
        }
        
        if stimulus_clean in stimulus_mapping_variants:
            canonical_name = stimulus_mapping_variants[stimulus_clean]
            return self.class_mapping[canonical_name]
            
        return self.class_mapping["SILENCE"]  # Default fallback
        
    def __getitem__(self, idx):
        """Apply classification labeling to base dataset items."""
        data_dict = self.base_dataset[idx]
        
        # Extract and convert stimulus to classification label
        stimulus_name = data_dict["trial_metadata"]["stimulus_name"]
        stimulus_class = self._get_classification_label(stimulus_name)
        
        # Get original VAD labels (0=silence, 1=speech)
        original_vad_labels = data_dict["labels"]
        
        # Create classification labels:
        # - Frames with VAD=0 → SILENCE (class 0)
        # - Frames with VAD=1 → stimulus class
        classification_labels = torch.where(
            original_vad_labels == 0,
            torch.tensor(0, dtype=torch.long),  # SILENCE for non-speech frames
            torch.tensor(stimulus_class, dtype=torch.long)  # Stimulus class for speech frames
        )
        
        # Update data dictionary
        data_dict["labels"] = classification_labels
        data_dict["classification_label"] = stimulus_class
        data_dict["stimulus_name"] = stimulus_name
        
        return data_dict
        
    def __len__(self):
        return len(self.base_dataset)
        
    @property 
    def session_metadata(self):
        return self.base_dataset.session_metadata
        
    @property
    def trial_metadata(self):
        return self.base_dataset.trial_metadata
