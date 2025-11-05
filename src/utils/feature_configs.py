#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Feature type configuration for ECoG analysis.

This module provides the single source of truth for feature type definitions
across all experiments and analysis types. It defines the number of features,
electrode ranges, and descriptions for each supported feature type.

Author: kag
Created: 2025-01-31
"""

# Feature type configuration - single source of truth
FEATURE_CONFIGS = {
    # Envelope features (EXP0)
    "envelope": {
        "n_features": 128,
        "electrode_range": range(1, 129),
        "description": "Full 128-electrode envelope features",
        "experiment_type": "exp0"
    },
    "envelope_ventral": {
        "n_features": 64,
        "electrode_range": range(1, 65),
        "description": "Ventral-only 64-electrode envelope features",
        "experiment_type": "exp0"
    },
    "envelope_dorsal": {
        "n_features": 64,
        "electrode_range": range(65, 129),
        "description": "Dorsal-only 64-electrode envelope features",
        "experiment_type": "exp0"
    },
    
    # Correlation matrix features (EXP1)
    "correlation_matrix": {
        "n_features": 8128,  # 128*127/2 triangular matrix
        "electrode_range": range(1, 129),
        "description": "Full 128-electrode correlation matrix features",
        "experiment_type": "exp1"
    },
    "correlation_matrix_ventral": {
        "n_features": 2016,  # 64*63/2 triangular matrix
        "electrode_range": range(1, 65),
        "description": "Ventral-only 64-electrode correlation matrix features",
        "experiment_type": "exp1"
    },
    "correlation_matrix_dorsal": {
        "n_features": 2016,  # 64*63/2 triangular matrix
        "electrode_range": range(65, 129),
        "description": "Dorsal-only 64-electrode correlation matrix features",
        "experiment_type": "exp1"
    }
}


def get_feature_config(feature_type: str) -> dict:
    """
    Get configuration for a specific feature type.
    
    Args:
        feature_type: Feature type name
        
    Returns:
        Configuration dictionary
        
    Raises:
        ValueError: If feature_type is not recognized
    """
    if feature_type not in FEATURE_CONFIGS:
        available_types = list(FEATURE_CONFIGS.keys())
        raise ValueError(f"Unknown feature_type '{feature_type}'. Available: {available_types}")
    
    return FEATURE_CONFIGS[feature_type]


def get_n_features(feature_type: str) -> int:
    """Get number of features for a feature type."""
    return get_feature_config(feature_type)["n_features"]


def get_electrode_range(feature_type: str) -> range:
    """Get electrode range for a feature type."""
    return get_feature_config(feature_type)["electrode_range"]


def get_experiment_type(feature_type: str) -> str:
    """Get experiment type (exp0/exp1) for a feature type."""
    return get_feature_config(feature_type)["experiment_type"]


def list_feature_types(experiment_type: str = None) -> list:
    """
    List available feature types, optionally filtered by experiment type.
    
    Args:
        experiment_type: Optional filter ("exp0" or "exp1")
        
    Returns:
        List of feature type names
    """
    if experiment_type is None:
        return list(FEATURE_CONFIGS.keys())
    
    return [
        ft for ft, config in FEATURE_CONFIGS.items() 
        if config["experiment_type"] == experiment_type
    ]