#!/usr/bin/env python3
"""
electrode_utils.py

CRITICAL FIX: Corrects electrode mapping bug in _get_electrode_correlation_features()
SMART UPDATE: Auto-detects full (8128) vs ventral-only (2016) correlation matrices
"""

from typing import List, Tuple, Optional
import numpy as np


class CorrelationElectrodeMapper:
    """
    Maps electrode IDs to correlation matrix feature indices.
    
    SMART: Auto-detects whether working with:
    - Full correlation matrix: 128 electrodes → 8128 features
    - Ventral-only correlation matrix: 64 electrodes → 2016 features
    
    Works with electrode-ordered correlation matrices from fixed ETL.
    Matrix position (i,j) corresponds to correlation between electrode (i+1) and electrode (j+1).
    """
    
    def __init__(self, num_features: Optional[int] = None):
        """
        Initialize mapper with optional feature count for smart mode detection.
        
        Args:
            num_features: Number of correlation features. If provided:
                - 8128 → Full mode (128 electrodes)
                - 2016 → Ventral mode (64 electrodes) 
                - None → Auto-detect on first use
        """
        self.num_features = num_features
        self.mode = None  # Will be set to 'full' or 'ventral'
        self.num_electrodes = None
        
        if num_features is not None:
            self._set_mode_from_features(num_features)
    
    def _set_mode_from_features(self, num_features: int):
        """Set mode based on feature count."""
        if num_features == 8128:
            self.mode = 'full'
            self.num_electrodes = 128
        elif num_features == 2016:
            self.mode = 'ventral'
            self.num_electrodes = 64
        else:
            raise ValueError(f"Unsupported feature count: {num_features}. Expected 8128 (full) or 2016 (ventral)")
    
    def _auto_detect_mode(self, electrode_id: int) -> str:
        """Auto-detect mode based on electrode ID if not already set."""
        if self.mode is None:
            # If electrode_id > 64, we must be in full mode
            if electrode_id > 64:
                self.mode = 'full'
                self.num_electrodes = 128
                self.num_features = 8128
            else:
                # For electrode_id <= 64, we need additional info to determine mode
                # Default to full mode unless explicitly told otherwise
                print(f"⚠️  Auto-detecting mode for electrode {electrode_id}: assuming FULL mode (use set_ventral_mode() if needed)")
                self.mode = 'full'
                self.num_electrodes = 128
                self.num_features = 8128
        
        return self.mode
    
    def set_ventral_mode(self):
        """Explicitly set to ventral-only mode (64 electrodes, 2016 features)."""
        self.mode = 'ventral'
        self.num_electrodes = 64
        self.num_features = 2016
    
    def set_full_mode(self):
        """Explicitly set to full mode (128 electrodes, 8128 features)."""
        self.mode = 'full'
        self.num_electrodes = 128
        self.num_features = 8128
    
    def get_electrode_correlation_indices(self, electrode_id: int) -> List[int]:
        """
        Get ALL correlation feature indices involving the specified electrode.
        
        SMART: Auto-detects full vs ventral mode based on context.
        """
        # Auto-detect mode if not set
        mode = self._auto_detect_mode(electrode_id)
        
        # Validate electrode ID based on mode
        if mode == 'full':
            if not (1 <= electrode_id <= 128):
                raise ValueError(f"Electrode ID {electrode_id} must be between 1 and 128 in full mode")
        elif mode == 'ventral':
            if not (1 <= electrode_id <= 64):
                raise ValueError(f"Electrode ID {electrode_id} must be between 1 and 64 in ventral mode")
        
        # Direct mapping: electrode_id → matrix_position (thanks to ETL fix)
        electrode_matrix_idx = electrode_id - 1
        
        feature_indices = []
        feature_count = 0
        
        # Iterate through triangular matrix storage (matching ETL exactly)
        for i in range(self.num_electrodes):  # Matrix row index (64 or 128)
            for j in range(i):  # Matrix col index (j < i, lower triangular)
                # Include if electrode appears in EITHER matrix position
                if i == electrode_matrix_idx or j == electrode_matrix_idx:
                    feature_indices.append(feature_count)
                feature_count += 1
        
        return feature_indices
    
    def get_electrode_pair_from_index(self, feature_idx: int) -> Tuple[int, int]:
        """Reverse mapping: feature index -> electrode pair."""
        if self.mode is None:
            self._auto_detect_mode(1)  # Force mode detection
            
        current_idx = 0
        for i in range(self.num_electrodes):
            for j in range(i):
                if current_idx == feature_idx:
                    electrode_i = i + 1  # Convert to 1-based electrode ID
                    electrode_j = j + 1  # Convert to 1-based electrode ID
                    return (electrode_i, electrode_j)
                current_idx += 1
        
        raise ValueError(f"Could not map feature index {feature_idx} in {self.mode} mode")

    def __repr__(self):
        """String representation showing current mode."""
        if self.mode is None:
            return "CorrelationElectrodeMapper(mode=auto-detect)"
        return f"CorrelationElectrodeMapper(mode={self.mode}, electrodes={self.num_electrodes}, features={self.num_features})"


def validate_electrode_mapping(mode: str = 'full') -> bool:
    """Quick validation of electrode mapping."""
    if mode == 'full':
        mapper = CorrelationElectrodeMapper(num_features=8128)
        test_electrodes = [1, 64, 65, 128]
        expected_correlations = 127
    elif mode == 'ventral':
        mapper = CorrelationElectrodeMapper(num_features=2016)
        test_electrodes = [1, 32, 64]
        expected_correlations = 63
    else:
        raise ValueError(f"Invalid mode: {mode}")
    
    print(f"🧪 Testing {mode} mode ({mapper.num_electrodes} electrodes, {mapper.num_features} features)")
    
    # Test critical electrodes
    for electrode_id in test_electrodes:
        indices = mapper.get_electrode_correlation_indices(electrode_id)
        if len(indices) != expected_correlations:
            print(f"❌ Electrode {electrode_id}: Expected {expected_correlations} correlations, got {len(indices)}")
            return False
        print(f"✅ Electrode {electrode_id}: {len(indices)} correlations")
    
    return True


if __name__ == "__main__":
    print("Testing smart electrode mapping...")
    
    # Test both modes
    if validate_electrode_mapping('full') and validate_electrode_mapping('ventral'):
        print("✅ All electrode mapping validations passed!")
    else:
        print("❌ Validation failed!") 