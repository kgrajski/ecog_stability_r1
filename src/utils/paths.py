#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cross-platform path utilities for ecog_stability project.

Provides portable path resolution that works on Mac, AWS Ubuntu, and other platforms.
Maintains backwards compatibility while enabling flexible deployment.

Author: kag
Created: 2025-01-31
"""

import os
from pathlib import Path


def get_project_root():
    """
    Auto-detect project root directory for cross-platform compatibility.
    
    Returns project root whether running on:
    - Mac: /Users/kag/Development/Projects/ecog_stability  
    - AWS: /home/ubuntu/ecog_stability (or wherever uploaded)
    - Any other platform: intelligently detected
    
    Returns:
        str: Absolute path to project root directory
    """
    # Method 1: Use the script's location to find project root
    # Walk up from this file until we find the project root
    # (identified by presence of src/ directory and specific structure)
    script_path = Path(__file__).resolve()
    current_path = script_path.parent
    
    while current_path != current_path.parent:  # Stop at filesystem root
        # Check for project root indicators
        if (current_path / "src").exists() and (current_path / "data").exists():
            return str(current_path)
        current_path = current_path.parent
    
    # Method 2: Fallback - environment variable override
    if "ECOG_PROJECT_ROOT" in os.environ:
        project_root = os.environ["ECOG_PROJECT_ROOT"]
        if os.path.exists(project_root):
            return project_root
    
    # Method 3: Platform-specific defaults (backwards compatibility)
    candidate_paths = [
        "/Users/kag/Development/Projects/ecog_stability",  # Mac
        "/home/ubuntu/ecog_stability",  # AWS default
        "/home/ubuntu/Development/Projects/ecog_stability",  # AWS alternative
        os.path.expanduser("~/ecog_stability"),  # User home fallback
    ]
    
    for path in candidate_paths:
        if os.path.exists(path) and os.path.exists(os.path.join(path, "src")):
            return path
    
    # Method 4: Last resort - assume current working directory is project root
    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd, "src")):
        return cwd
    
    # If all else fails, raise an error with helpful message
    raise RuntimeError(
        f"Could not auto-detect project root directory. "
        f"Please set ECOG_PROJECT_ROOT environment variable or "
        f"ensure you're running from within the ecog_stability project."
    )


def get_data_paths(project_root=None):
    """
    Get standard data directory paths for the project.
    
    Args:
        project_root (str, optional): Project root directory. 
                                    If None, auto-detected.
    
    Returns:
        dict: Dictionary with standard data paths:
            - raw_data: Raw .mat files from Angrick dataset
            - interim_data: Processed .csv files and metadata DB
            - processed_data: Feature data for model training
            - models: Trained model artifacts and results
            - figures: Generated visualizations and plots
    """
    if project_root is None:
        project_root = get_project_root()
    
    return {
        'raw_data': os.path.join(project_root, "data", "raw", "angrick"),
        'interim_data': os.path.join(project_root, "data", "interim", "angrick_hglp"),
        'processed_data': os.path.join(project_root, "data", "processed", "angrick_hglp"),
        'models': os.path.join(project_root, "models"),
        'figures': os.path.join(project_root, "figures"),
        'models_exp0': os.path.join(project_root, "models", "exp0"),
        'models_exp1': os.path.join(project_root, "models", "exp1"),
        'models_exp0_ventral': os.path.join(project_root, "models", "exp0_ventral"),
        'models_exp1_ventral': os.path.join(project_root, "models", "exp1_ventral"),
    }


def get_model_paths(experiment_type, project_root=None):
    """
    Get model-specific directory paths.
    
    Args:
        experiment_type (str): Type of experiment ('exp0', 'exp1', 'exp0_ventral', 'exp1_ventral')
        project_root (str, optional): Project root directory. If None, auto-detected.
    
    Returns:
        dict: Dictionary with model-specific paths
    """
    if project_root is None:
        project_root = get_project_root()
    
    base_model_dir = os.path.join(project_root, "models", experiment_type)
    
    return {
        'base': base_model_dir,
        'ray_results': os.path.join(base_model_dir, "ray_results"),
        'experiments_db': os.path.join(base_model_dir, "experiments.db"),
        'lab_bench': os.path.join(base_model_dir, "lab_bench"),
    }


# Convenience function for backwards compatibility
def get_project_dir():
    """Alias for get_project_root() for backwards compatibility."""
    return get_project_root()


if __name__ == "__main__":
    # Test the path detection
    print("Testing cross-platform path detection...")
    try:
        root = get_project_root()
        print(f"✅ Project root detected: {root}")
        
        data_paths = get_data_paths(root)
        print("✅ Data paths:")
        for key, path in data_paths.items():
            exists = "✅" if os.path.exists(path) else "❌"
            print(f"   {key}: {path} {exists}")
            
        print("✅ Path utilities working correctly!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
