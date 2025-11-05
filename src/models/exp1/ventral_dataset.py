#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ventral-only dataset wrapper for EXP1.

This module provides a wrapper class that filters full 128-electrode correlation matrix datasets
to only include ventral-ventral correlations (electrodes 1-64), enabling ventral-only training and analysis.

Author: kag
Created: 2025-01-31
"""

from src.models.exp1.SyllableRepetitionTaskDataSet import SyllableRepetitionTaskDataSet


class VentralOnlyDataset(SyllableRepetitionTaskDataSet):
    """
    Extended dataset class that filters to ventral-ventral correlations only (1-64).
    
    This class overrides the data loading to extract only correlations between
    ventral electrodes from the full 128-electrode correlation matrix. Supports 
    all parent class parameters including task_filter for KRT/SRT-only experiments.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Create mapping for ventral-ventral correlation indices
        self._create_ventral_correlation_indices()
        
    def _create_ventral_correlation_indices(self):
        """
        Create mapping from full correlation matrix indices to ventral-only indices.
        
        For 128 electrodes: 8128 correlations (lower triangular)
        For 64 ventral electrodes (1-64): 2016 correlations (lower triangular)
        """
        ventral_electrodes = list(range(1, 65))  # Electrodes 1-64
        
        # Create list of ventral-ventral correlation indices in the full 8128 vector
        self.ventral_correlation_indices = []
        
        # Full correlation matrix uses lower triangular indexing (from ETL)
        # Format: cor_j_i where j < i (ETL uses 0-based loop, 1-based names)
        idx = 0
        for i in range(128):  # 0-based electrode index (0-127)
            for j in range(i):  # j < i (lower triangular)
                electrode_i = i + 1  # Convert to 1-based electrode ID
                electrode_j = j + 1  # Convert to 1-based electrode ID
                # If both electrodes are ventral, keep this correlation
                if electrode_i in ventral_electrodes and electrode_j in ventral_electrodes:
                    self.ventral_correlation_indices.append(idx)
                idx += 1
                
        print(f"🧠 Ventral correlation filtering: {len(self.ventral_correlation_indices)} out of 8128 correlations")
        assert len(self.ventral_correlation_indices) == 2016, f"Expected 2016 ventral correlations, got {len(self.ventral_correlation_indices)}"
        
    def _filter_to_ventral_correlations(self, correlation_data):
        """
        Filter correlation matrix data to ventral-ventral correlations only.
        
        Args:
            correlation_data: Tensor of shape (time_steps, 8128) with full correlations
            
        Returns:
            Filtered tensor of shape (time_steps, 2016) with ventral correlations only
        """
        if correlation_data.shape[1] != 8128:
            raise ValueError(f"Expected 8128 correlations, got {correlation_data.shape[1]}")
            
        # Extract ventral-ventral correlations using pre-computed indices
        return correlation_data[:, self.ventral_correlation_indices]
    
    def __getitem__(self, idx):
        """Override to apply ventral correlation filtering."""
        # Get original data from parent class (returns a dictionary)
        data_dict = super().__getitem__(idx)
        
        # Filter to ventral-ventral correlations
        data_dict["samples"] = self._filter_to_ventral_correlations(data_dict["samples"])
        
        return data_dict


class VentralOnlyDatasetWrapper:
    """
    Simple wrapper for existing dataset instances to apply ventral correlation filtering.
    
    This is useful for analysis scripts that need to wrap pre-loaded datasets.
    """
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self._create_ventral_correlation_indices()
        
    def _create_ventral_correlation_indices(self):
        """Create mapping for ventral-ventral correlation indices."""
        ventral_electrodes = list(range(1, 65))  # Electrodes 1-64
        self.ventral_correlation_indices = []
        
        idx = 0
        for i in range(128):  # 0-based electrode index
            for j in range(i):  # j < i (lower triangular)
                electrode_i = i + 1  # Convert to 1-based electrode ID
                electrode_j = j + 1  # Convert to 1-based electrode ID
                if electrode_i in ventral_electrodes and electrode_j in ventral_electrodes:
                    self.ventral_correlation_indices.append(idx)
                idx += 1
        
    def _filter_to_ventral_correlations(self, correlation_data):
        """Filter correlation matrix data to ventral-ventral correlations only."""
        if correlation_data.shape[1] != 8128:
            raise ValueError(f"Expected 8128 correlations, got {correlation_data.shape[1]}")
        return correlation_data[:, self.ventral_correlation_indices]
        
    def __getitem__(self, idx):
        """Apply ventral correlation filtering to base dataset items."""
        data_dict = self.base_dataset[idx]
        data_dict["samples"] = self._filter_to_ventral_correlations(data_dict["samples"])
        return data_dict
        
    def __len__(self):
        return len(self.base_dataset)
        
    @property 
    def session_metadata(self):
        return self.base_dataset.session_metadata
        
    @property
    def trial_metadata(self):
        return self.base_dataset.trial_metadata