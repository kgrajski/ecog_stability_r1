#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ventral-only dataset wrapper for EXP0.

This module provides a wrapper class that filters full 128-electrode datasets
to only include ventral electrodes (1-64), enabling ventral-only training and analysis.

Author: kag
Created: 2025-01-31
"""

from src.models.exp0.SyllableRepetitionTaskDataSet import SyllableRepetitionTaskDataSet


class VentralOnlyDataset(SyllableRepetitionTaskDataSet):
    """
    Extended dataset class that filters to ventral electrodes only (1-64).
    
    This class overrides the data loading to extract only ventral electrodes
    from the full 128-electrode dataset. Supports all parent class parameters
    including task_filter for KRT/SRT-only experiments.
    """
    
    def __init__(self, *args, **kwargs):
        # Define ventral electrode indices (0-based for array indexing)
        self.ventral_indices = list(range(0, 64))  # Electrodes 1-64 → indices 0-63
        super().__init__(*args, **kwargs)
        
    def _filter_to_ventral_electrodes(self, ecog_data):
        """
        Filter ECoG data to ventral electrodes only.
        
        Args:
            ecog_data: Tensor of shape (time_steps, n_electrodes) with 128 electrodes
            
        Returns:
            Filtered tensor of shape (time_steps, 64) with ventral electrodes only
        """
        if ecog_data.shape[1] != 128:
            raise ValueError(f"Expected 128 electrodes, got {ecog_data.shape[1]}")
            
        # Extract ventral electrodes (indices 0-63)
        return ecog_data[:, self.ventral_indices]
    
    def __getitem__(self, idx):
        """Override to apply ventral filtering."""
        # Get original data from parent class (returns a dictionary)
        data_dict = super().__getitem__(idx)
        
        # Filter samples to ventral electrodes
        data_dict["samples"] = self._filter_to_ventral_electrodes(data_dict["samples"])
        
        return data_dict


class VentralOnlyDatasetWrapper:
    """
    Simple wrapper for existing dataset instances to apply ventral filtering.
    
    This is useful for analysis scripts that need to wrap pre-loaded datasets.
    """
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.ventral_indices = list(range(0, 64))  # Electrodes 1-64 → indices 0-63
        
    def _filter_to_ventral_electrodes(self, ecog_data):
        """Filter ECoG data to ventral electrodes only."""
        if ecog_data.shape[1] != 128:
            raise ValueError(f"Expected 128 electrodes, got {ecog_data.shape[1]}")
        return ecog_data[:, self.ventral_indices]
        
    def __getitem__(self, idx):
        """Apply ventral filtering to base dataset items."""
        data_dict = self.base_dataset[idx]
        data_dict["samples"] = self._filter_to_ventral_electrodes(data_dict["samples"])
        return data_dict
        
    def __len__(self):
        return len(self.base_dataset)
        
    @property 
    def session_metadata(self):
        return self.base_dataset.session_metadata
        
    @property
    def trial_metadata(self):
        return self.base_dataset.trial_metadata