#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cross-platform path utilities for ecog_stability_r1 project.

Provides portable path resolution that works on Mac, AWS Ubuntu, and other platforms.
Handles both ecog_stability_r1 (code repo) and ecog_stability (data repo) paths.

Author: kag
Created: 2025-01-31
"""

import os
from pathlib import Path


def get_project_root():
    """
    Auto-detect ecog_stability_r1 project root directory for cross-platform compatibility.
    
    Returns project root whether running on:
    - Mac: /Users/kag/Development/Projects/ecog_stability_r1  
    - Mac (OneDrive): /Users/kag/Library/CloudStorage/OneDrive-nurosci.com/Development/Projects/ecog_stability_r1
    - AWS: /home/ubuntu/ecog_stability_r1 (or wherever uploaded)
    - Any other platform: intelligently detected
    
    Returns:
        str: Absolute path to ecog_stability_r1 root directory
    """
    # Method 1: Use the script's location to find project root
    # Walk up from this file until we find the project root
    # (identified by presence of src/ directory and specific structure)
    script_path = Path(__file__).resolve()
    current_path = script_path.parent
    
    while current_path != current_path.parent:  # Stop at filesystem root
        # Check for project root indicators
        if (current_path / "src").exists() and (current_path / "setup.py").exists():
            return str(current_path)
        current_path = current_path.parent
    
    # Method 2: Fallback - environment variable override
    if "ECOG_PROJECT_ROOT" in os.environ:
        project_root = os.environ["ECOG_PROJECT_ROOT"]
        if os.path.exists(project_root):
            return project_root
    
    # Method 3: Platform-specific defaults (backwards compatibility)
    candidate_paths = [
        "/Users/kag/Development/Projects/ecog_stability_r1",  # Mac
        "/Users/kag/Library/CloudStorage/OneDrive-nurosci.com/Development/Projects/ecog_stability_r1",  # Mac OneDrive
        "/home/ubuntu/ecog_stability_r1",  # AWS default
        os.path.expanduser("~/ecog_stability_r1"),  # User home fallback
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
        f"ensure you're running from within the ecog_stability_r1 project."
    )


def get_data_root():
    """
    Auto-detect the ecog_stability data directory (sibling to ecog_stability_r1).
    
    The data lives in the original ecog_stability repository, which is a sibling
    directory to ecog_stability_r1:
    
    Mac:
        /Users/kag/Development/Projects/ecog_stability/data/
    
    AWS:
        /home/ubuntu/ecog_stability/data/
    
    Returns:
        str: Absolute path to ecog_stability/data directory
    
    Raises:
        RuntimeError: If data directory cannot be found
    """
    # Method 1: Environment variable override (highest priority)
    if "ECOG_DATA_ROOT" in os.environ:
        data_root = os.environ["ECOG_DATA_ROOT"]
        if os.path.exists(data_root):
            return data_root
    
    # Method 2: Platform-specific defaults (check trial_data exists for validation)
    candidate_paths = [
        "/Users/kag/Development/Projects/ecog_stability/data",  # Mac (non-OneDrive)
        "/home/ubuntu/ecog_stability/data",  # AWS
        os.path.expanduser("~/Development/Projects/ecog_stability/data"),  # User home
    ]
    
    for path in candidate_paths:
        # Verify this is the right data directory by checking for trial_data
        trial_data_path = os.path.join(path, "processed/angrick_hglp/trial_data")
        if os.path.exists(trial_data_path):
            return path
    
    # Method 3: Find sibling ecog_stability directory (fallback)
    project_root = Path(get_project_root())
    parent_dir = project_root.parent
    
    # Look for ecog_stability sibling with actual data
    ecog_stability_dir = parent_dir / "ecog_stability"
    if ecog_stability_dir.exists():
        data_dir = ecog_stability_dir / "data"
        trial_data_path = data_dir / "processed" / "angrick_hglp" / "trial_data"
        if trial_data_path.exists():
            return str(data_dir)
    
    # If all else fails, raise an error with helpful message
    raise RuntimeError(
        f"Could not find ecog_stability data directory with trial_data. "
        f"Checked locations:\n"
        f"  - {candidate_paths}\n"
        f"  - Sibling at {parent_dir / 'ecog_stability'}\n"
        f"Please set ECOG_DATA_ROOT environment variable or ensure "
        f"ecog_stability data is available at one of these locations."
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
        
        # High-gamma paths (HGLP from ecog_stability, read-only)
        'interim_data': os.path.join(project_root, "data", "interim", "angrick_hglp"),
        'processed_data': os.path.join(project_root, "data", "processed", "angrick_hglp"),
        
        # Low-gamma paths (LGLP local to r1)
        'interim_lglp': os.path.join(project_root, "data", "interim", "angrick_lglp"),
        'processed_lglp': os.path.join(project_root, "data", "processed", "angrick_lglp"),
        
        # Model and visualization paths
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
