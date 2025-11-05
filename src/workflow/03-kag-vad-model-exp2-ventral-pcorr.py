#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03-kag-vad-model-exp2-ventral-pcorr.py

Train and evaluate VAD (Voice Activity Detection) models on VENTRAL-ONLY ECoG data
using the Angrick Syllable Repetition Task dataset with ventral partial correlation matrix features.

EXPERIMENT 2: This script trains models using native ventral partial correlation matrices (2016 features)
computed directly from GPU-optimized ETL processing. Tests the hypothesis that ventral motor cortex
partial correlation patterns provide superior speech detection compared to Pearson correlations.

Key differences from exp1:
- Uses ventral_partial_correlation_matrix files (2016 native features) 
- No runtime filtering needed (data already ventral-only)
- Partial correlation captures conditional independence relationships

Author: kag
Created: 2025-01-28
Based on: 03-kag-vad-model-exp1-ventral.py
"""

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.exp2.models_utils import create_vad_model  # noqa: E402
from src.models.exp2.models_utils import get_vad_loss_function  # noqa: E402
from src.models.exp2.results_database import ExperimentTracker  # noqa: E402
from src.models.exp2.run_exp import run_exp  # noqa: E402
from src.models.exp2.SyllableRepetitionTaskDataSet import (  # noqa: E402
    SyllableRepetitionTaskDataSet,
)
from src.models.exp2.training_utils import create_dataloaders  # noqa: E402
from src.models.exp2.training_utils import get_dataloader_summary  # noqa: E402


def main():
    """
    Main function to set up and run the VAD experiment.
    """
    script_name = "03-kag-vad-model-exp2-ventral-pcorr"
    start_time = time.perf_counter()

    print(f"\n*** {script_name} - START ***")
    print(f"PyTorch version: {torch.__version__}")

    #
    # Set device and random seeds for reproducibility
    #
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    numpy_seed = 412938
    torch_seed = 293487
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)

    if device == "cuda":
        torch.cuda.manual_seed(torch_seed)
        torch.cuda.manual_seed_all(torch_seed)

    #
    # Directory setup
    #
    # Add import for cross-platform paths
    from src.utils.paths import get_project_root  # noqa: E402
    
    # HARD-CODED PATHS: Data from original ecog_stability, outputs to ecog_stability_r1
    base_dir = get_project_root()  # ecog_stability_r1 location
    data_dir = "/Users/kag/OneDrive - nurosci.com/Development/Projects/ecog_stability/data"  # Original data
    etl_dir = os.path.join(
        data_dir, "processed/angrick_hglp/trial_data"
    )
    out_dir = os.path.join(base_dir, "models", "exp2_ventral_pcorr")  # New repo outputs

    os.makedirs(out_dir, exist_ok=True)
    print(f"ETL Directory: {etl_dir}")
    print(f"Output Directory: {out_dir}")

    #
    # Set up hyperparameters.
    #

    # 🎯 TASK FILTERING CONFIGURATION
    task_filter = "SRT"  # Options: "KRT", "SRT", or None for all tasks
    # task_filter = "KRT"  # Uncomment for KRT-only experiments (1920 trials)
    # task_filter = "SRT"  # Uncomment for SRT-only experiments (780 trials)

    # 🎲 LABEL PERMUTATION CONTROL (for null hypothesis testing)
    # Run both correct labels (False) and permuted labels (True) experiments
    permutation_seed = 42  # Consistent seed for reproducibility

    # 🏆 NEW CHAMPION HYPERPARAMETERS from 512-Trial Comprehensive Ray Tune Search!
    # F1-Score: 0.9167, Test Accuracy: 95.46%, BREAKTHROUGH PERFORMANCE! 🚀
    batch_size = 16  # Champion: Confirmed optimal batch size
    num_epochs = 72  # Champion: Extended training for peak performance  
    learning_rate = 4.95e-5  # Champion: Rounded optimal LR from 512-trial search
    truncated_sequence_length = 224  # Full trial context for maximum VAD accuracy
    
    # 🧪 ENHANCED NORMALIZATION CONFIGURATION
    # Choose your normalization method and configure its hyperparameters
    normalization_config = {
        "method": "quantile_mapping",  # 🏆 NEW CHAMPION: Winner from 512-trial comprehensive search!
        
        # Standard parameters (512-trial optimized values)
        "trim_percentage": 35,           # Champion: More aggressive trimming for quantile mapping
        
        # Advanced method parameters (512-trial Ray Tune optimized)
        "soft_threshold_tau": 0.5,       # Champion: Used by quantile_mapping preprocessing
        "power_gamma": 2.0,              # Champion: Power transform parameter
        "clip_range": None,              # Champion: No clipping needed
        "winsorize_range": (0.01, 0.99), # Champion: Wide winsorization range
    }
    
    # 🎯 METHOD TESTING: Uncomment to test other approaches
    # (Current setup uses NEW 512-trial champion: quantile_mapping)
    
    # normalization_config["method"] = "per_electrode_per_trial_trimmed"  # Baseline method

    # normalization_config["method"] = "soft_threshold"           # Enhanced contrast
    # normalization_config["soft_threshold_tau"] = 0.8           # Ray Tune optimal

    # normalization_config["method"] = "winsorized"               # Outlier-resistant

    # normalization_config["method"] = "power_transform"          # Non-linear emphasis
    # normalization_config["power_gamma"] = 1.5                   # Ray Tune optimal

    # normalization_config["method"] = "quantile_mapping"         # Speech burst enhancement
    
    # Legacy compatibility (will be phased out)
    base_normalization_method = normalization_config["method"]
    trim_percentage = normalization_config["trim_percentage"]
    visualization_interval = 10  # Generate visualizations every 5 epochs for final run

    # Learning rate scheduler configuration (validated settings)
    lr_scheduler_config = {
        "enabled": True,
        "type": "ReduceLROnPlateau",
        "params": {
            "mode": "min",  # Reduce when metric stops decreasing
            "factor": 0.5,  # New LR = LR * factor
            "patience": 15,  # 🚀 UPDATED: More patient for extended training (was 10)
            "threshold": 0.0001,  # 🚀 UPDATED: Less sensitive threshold (was 0.0005)
            "min_lr": 1e-7,  # Stop reducing below this
        },
    }

    # 🚨 RESEARCH NOTE: Training Loss Approaching Zero
    # Concern: Final train loss ~3e-06 suggests potential memorization
    # Future directions: synthetic data augmentation, stronger regularization
    # Current status: Acceptable for research baseline

    # Diagnostics configuration (disabled for clean final run)
    diagnostics_config = {
        "enabled": False,
    }

    # Model architecture parameters (validated optimal configuration)
    # Feature configuration
    feature_type = "ventral_partial_correlation_matrix"  # EXP2 uses native ventral partial correlation features (2016 features)

    # Model architecture configuration
    model_type = "Linear_Plus_LSTM"  # "LSTM" or "Linear_Plus_LSTM"
    model_nb_layer = 2  # LSTM layers
    model_nb_hidden_units = (
        128  # 🏆 NEW CHAMPION: 512-trial optimal LSTM hidden size (smaller is better!)
    )
    model_nb_electrodes = (
        64  # LSTM input dimension (consistent across all experiments)
    )
    model_nb_input_features = (
        2016  # Input feature dimension (2016 for ventral correlation matrix: 64*63/2)
    )
    model_reducer_layers = (
        2  # Number of linear reducer layers (1 = simple linear mapping)
    )
    model_reducer_dims = [
        2016,
        256,  # 🏆 NEW CHAMPION: (2016, 512, 64) architecture from 512-trial search
        64
    ]  # NEW CHAMPION ARCHITECTURE: Proven optimal from comprehensive search
    model_dropout = 0.5  # 🏆 CHAMPION: Ray Tune optimal dropout rate

    # 🔄 RUN BOTH LABEL CONDITIONS (correct then permuted)
    for permute_labels in [False, True]:
        condition_name = "PERMUTED_LABELS" if permute_labels else "CORRECT_LABELS"
        print(f"\n{'='*100}")
        print(f"🧪 STARTING EXPERIMENT: {condition_name}")
        print(f"{'='*100}")

        #
        # The experiment name - Champion Run
        #
        permute_suffix = "_PERMUTED_LABELS" if permute_labels else ""
        exp_name = f"VAD_{model_type}_exp1_VENTRAL_ONLY{permute_suffix}"  # Ventral-only correlation analysis

        print(f"🎯 Experiment: {exp_name}")
        if task_filter:
            print(f"📋 Task filter: {task_filter} only")
        else:
            print(f"📋 Task filter: All tasks (KRT + SRT)")

        #
        # Create the study dataset and dataloaders.
        #  NOTE: plot_trials to check that dataset is correct
        #  NOTE: use_cache to speed up loading of dataset
        #  NOTE: permute_labels=True scrambles labels per-session for null hypothesis testing
        #
        study_dataset = SyllableRepetitionTaskDataSet(  # Use base dataset - no filtering needed (data already ventral-only)
            etl_dir=etl_dir,
            out_dir=out_dir,
            feature_type=feature_type,
            plot_trials=False,
            use_cache=True,
            permute_labels=permute_labels,
            permutation_seed=permutation_seed,
            task_filter=task_filter,  # 🆕 Task filtering (KRT/SRT/None)
            use_vad_overrides=False,  # 🔧 Enable VAD override integration
        )
        dataloaders = create_dataloaders(
            study_dataset=study_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=0,
            generator_seed=torch_seed  # 🎲 Use same seed as torch.manual_seed for consistency
        )
        get_dataloader_summary(dataloaders)

        #
        # Create VAD model using factory pattern.
        #
        model_config = {
            "nb_layer": model_nb_layer,
            "nb_hidden_units": model_nb_hidden_units,
            "nb_electrodes": model_nb_electrodes,  # Always 128 - LSTM input dimension
            "dropout": model_dropout,
        }

        # Add extra parameters only for Linear_Plus_LSTM
        if model_type == "Linear_Plus_LSTM":
            model_config.update(
                {
                    "nb_input_features": model_nb_input_features,
                    "reducer_layers": model_reducer_layers,
                    "reducer_dims": model_reducer_dims,
                }
            )
        vad_model = create_vad_model(model_type, **model_config)
        loss_function = get_vad_loss_function("crossentropy")
        print(f"VAD Model: {vad_model}")
        print(f"Loss Function: {loss_function}")

        #
        # Initialize experiment tracking.
        #
        experiment_tracker = ExperimentTracker(out_dir)
        experiment_id = experiment_tracker.create_experiment_id()

        # Create combined normalization method string for database logging
        # Include key hyperparameters in the logged method name
        method = normalization_config["method"]
        trim_pct = normalization_config["trim_percentage"]
        
        normalization_method_logged = f"{method}_{trim_pct}"
        
        # Add additional parameters if they're non-default
        if normalization_config.get("clip_range") is not None:
            normalization_method_logged += "_clipped"
        if normalization_config.get("power_gamma") is not None:
            normalization_method_logged += f"_gamma{normalization_config['power_gamma']}"

        # Collect all hyperparameters for tracking
        hyperparameters = {
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "truncated_sequence_length": truncated_sequence_length,
            "normalization_method": normalization_method_logged,  # Combined method + key params
            "normalization_config": normalization_config,  # Full configuration for detailed analysis
            "visualization_interval": visualization_interval,
            "feature_type": feature_type,
            "model_nb_layer": model_nb_layer,
            "model_nb_hidden_units": model_nb_hidden_units,
            "model_nb_electrodes": model_nb_electrodes,
            "model_nb_input_features": model_nb_input_features,
            "model_reducer_layers": model_reducer_layers,
            "model_reducer_dims": model_reducer_dims,
            "electrode_constraint": "ventral_only",  # Track electrode subset
            "electrode_count": 64,  # Number of electrodes used
            "electrode_range": "1-64",  # Electrode ID range
            "model_dropout": model_dropout,
            "lr_scheduler_config": lr_scheduler_config,
            "diagnostics_config": diagnostics_config,
            "model_type": model_type,
            "exp_name": exp_name,
            "permute_labels": permute_labels,  # Label permutation control for null hypothesis testing
            "permutation_seed": permutation_seed,  # Reproducibility seed for label scrambling
        }

        # Start experiment tracking
        exp_dir = experiment_tracker.start_experiment(experiment_id, hyperparameters)
        print(f"\nExperiment ID: {experiment_id}")
        print(f"Experiment directory: {exp_dir}")

        #
        # Run the VAD experiment.
        #
        try:
            start_training_time = time.perf_counter()
            (
                trained_model,
                training_history,
                best_model_path,
                final_model_path,
                session_results,
            ) = run_exp(
                exp_name=exp_name,
                vad_model=vad_model,
                device=device,
                dataloaders=dataloaders,
                num_epochs=num_epochs,
                learning_rate=learning_rate,
                lr_scheduler_config=lr_scheduler_config,
                diagnostics_config=diagnostics_config,
                normalization_config=normalization_config,  # Use complete normalization configuration
                model_dir=out_dir,
                truncated_sequence_length=truncated_sequence_length,
                visualization_interval=visualization_interval,
                experiment_tracker=experiment_tracker,
                experiment_id=experiment_id,
            )
            training_duration = time.perf_counter() - start_training_time

            # Complete experiment tracking with comprehensive session results
            experiment_tracker.complete_experiment(
                experiment_id=experiment_id,
                training_history=training_history,
                vad_evaluation=session_results,  # Use comprehensive session results
                training_duration=training_duration,
                best_model_path=best_model_path or "",
                final_model_path=final_model_path or "",
            )

            print(f"\n✅ {condition_name} VAD Experiment completed successfully!")
            print(f"Training history: {len(training_history['epochs'])} epochs")
            print(f"Final train loss: {training_history['train_loss'][-1]:.4f}")
            print(f"Experiment results saved to database: {experiment_tracker.db_path}")

        except Exception as e:
            print(f"\n❌ ERROR during {condition_name} VAD experiment: {str(e)}")
            raise

        # 🧹 AGGRESSIVE MEMORY CLEANUP AFTER EACH EXPERIMENT
        print(f"\n🧹 Performing aggressive memory cleanup after {condition_name} experiment...")
        
        # Monitor memory before cleanup
        try:
            import psutil
            memory_before = psutil.virtual_memory()
            print(f"💾 Memory before cleanup: {memory_before.percent:.1f}% used ({memory_before.available / 1024**3:.1f} GB available)")
        except ImportError:
            print("💾 psutil not available for memory monitoring")
            memory_before = None
        
        # Clear large objects in specific order
        if 'trained_model' in locals():
            del trained_model
            print("  ✅ Cleared trained_model")
        
        if 'vad_model' in locals():
            del vad_model
            print("  ✅ Cleared vad_model")
            
        if 'dataloaders' in locals():
            del dataloaders
            print("  ✅ Cleared dataloaders")
            
        if 'study_dataset' in locals():
            del study_dataset
            print("  ✅ Cleared study_dataset (large cache data)")
        
        # Clear PyTorch cache if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("  ✅ Cleared PyTorch CUDA cache")
        
        # Force aggressive garbage collection
        collected = gc.collect()
        print(f"  ✅ Garbage collection: {collected} objects collected")
        
        # Monitor memory after cleanup
        if memory_before is not None:
            try:
                memory_after = psutil.virtual_memory()
                memory_freed = memory_before.percent - memory_after.percent
                print(f"💾 Memory after cleanup: {memory_after.percent:.1f}% used ({memory_after.available / 1024**3:.1f} GB available)")
                print(f"🎯 Memory freed: {memory_freed:.1f}% ({(memory_after.available - memory_before.available) / 1024**3:.1f} GB)")
            except ImportError:
                pass
        
        print(f"🧹 Memory cleanup complete!")
        
        # Add a small pause between experiments for system stabilization
        if not permute_labels:  # Only pause between experiments, not at the very end
            print("⏳ Pausing 5 seconds for system stabilization...")
            time.sleep(5)

    print(f"\nTotal elapsed time: {time.perf_counter() - start_time:.4f} seconds")
    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()
