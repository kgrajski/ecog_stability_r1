#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03-kag-vad-model-exp1-ventral.py

Train and evaluate VAD (Voice Activity Detection) models on VENTRAL-ONLY ECoG data
using the Angrick Syllable Repetition Task dataset with correlation matrix features.

VENTRAL-ONLY EXPERIMENT: This script trains models using only ventral electrodes (1-64)
to test the hypothesis that ventral motor cortex correlation patterns alone are sufficient for speech detection.

This follows the validated experiment design with correlation matrix features and proven
hyperparameters, but filters data to ventral-ventral correlations only.

Author: kag
Created: 2025-01-31
Based on: 03-kag-vad-model-exp1.py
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

from src.models.exp1.models_utils import create_vad_model  # noqa: E402
from src.models.exp1.models_utils import get_vad_loss_function  # noqa: E402
from src.models.exp1.results_database import ExperimentTracker  # noqa: E402
from src.models.exp1.run_exp import run_exp  # noqa: E402
from src.models.exp1.SyllableRepetitionTaskDataSet import (  # noqa: E402
    SyllableRepetitionTaskDataSet,
)
from src.models.exp1.training_utils import create_dataloaders  # noqa: E402
from src.models.exp1.training_utils import get_dataloader_summary  # noqa: E402
from src.models.exp1.ventral_dataset import VentralOnlyDataset  # noqa: E402


def main():
    """
    Main function to set up and run the VAD experiment.
    """
    script_name = "03-kag-vad-model-exp1-ventral"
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
    out_dir = os.path.join(base_dir, "models", "exp1_ventral")  # New repo outputs

    os.makedirs(out_dir, exist_ok=True)
    print(f"ETL Directory: {etl_dir}")
    print(f"Output Directory: {out_dir}")

    #
    # Set up hyperparameters.
    #

    # 🎯 TASK FILTERING CONFIGURATION
    task_filter = "KRT"  # Options: "KRT", "SRT", or None for all tasks
    # task_filter = "KRT"  # Uncomment for KRT-only experiments (1920 trials)
    # task_filter = "SRT"  # Uncomment for SRT-only experiments (780 trials)

    # 🎲 LABEL PERMUTATION CONTROL (for null hypothesis testing)
    # Run both correct labels (False) and permuted labels (True) experiments
    permutation_seed = 42  # Consistent seed for reproducibility

    # 🏆 CHAMPION HYPERPARAMETERS from Ray Tune Overnight Run (EXP1-VENTRAL)
    # F1-Score: 0.8851, Test Accuracy: 93.98%, Best performing configuration
    batch_size = 12  # Champion: Optimal batch size from 256-trial search
    num_epochs = 60 # Champion: Optimal training length
    learning_rate = 1.2e-4  # Champion: Very low LR for correlation matrices
    truncated_sequence_length = 224  # Full trial context for maximum VAD accuracy
    base_normalization_method = (
        "none"  # Data already Fisher Z-transformed at ETL stage (01-kag-etl-ecog-data.py)
    )
    trim_percentage = 20  # Not used with standard normalization, kept for compatibility
    visualization_interval = 5  # Generate visualizations every 5 epochs for final run

    # Learning rate scheduler configuration (validated settings)
    lr_scheduler_config = {
        "enabled": True,
        "type": "ReduceLROnPlateau",
        "params": {
            "mode": "min",  # Reduce when metric stops decreasing
            "factor": 0.5,  # New LR = LR * factor
            "patience": 10,  # Wait N epochs before reducing
            "threshold": 0.0005,  # Min change considered significant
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
    feature_type = "correlation_matrix"  # EXP1 uses correlation matrix features (ventral filtering applied in dataset)

    # Model architecture configuration
    model_type = "Linear_Plus_LSTM"  # "LSTM" or "Linear_Plus_LSTM"
    model_nb_layer = 2  # LSTM layers
    model_nb_hidden_units = (
        256  # LSTM hidden size (Champion: larger capacity for complex correlations)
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
        256,  # Champion: 512 intermediate dimension (reduced from 1008)
        64
    ]  # Ventral dimensions: input → intermediate → output (CHAMPION ARCHITECTURE)
    model_dropout = 0.5  # Dropout rate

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
        study_dataset = VentralOnlyDataset(  # Use ventral filtering class
            etl_dir=etl_dir,
            out_dir=out_dir,
            feature_type=feature_type,
            plot_trials=False,
            use_cache=True,
            permute_labels=permute_labels,
            permutation_seed=permutation_seed,
            task_filter=task_filter,  # 🆕 Task filtering (KRT/SRT/None)
            use_vad_overrides=True,  # 🔧 Enable VAD override integration
        )
        dataloaders = create_dataloaders(
            study_dataset=study_dataset, batch_size=batch_size, shuffle=True, num_workers=0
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
        if base_normalization_method == "per_electrode_per_trial_trimmed":
            normalization_method_logged = f"{base_normalization_method}_{trim_percentage}"
        else:
            normalization_method_logged = base_normalization_method

        # Collect all hyperparameters for tracking
        hyperparameters = {
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "truncated_sequence_length": truncated_sequence_length,
            "normalization_method": normalization_method_logged,  # Combined method + trim percentage
            "trim_percentage": trim_percentage,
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
                normalization_method=base_normalization_method,  # Use original method name for training
                trim_percentage=trim_percentage,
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
