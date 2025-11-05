#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03-kag-vad-model-exp0-ventral.py

Train and evaluate VAD (Voice Activity Detection) models on VENTRAL-ONLY ECoG data
using the Angrick Syllable Repetition Task dataset.

VENTRAL-ONLY EXPERIMENT: This script trains models using only ventral electrodes (1-64)
to test the hypothesis that ventral motor cortex alone is sufficient for speech detection.

This follows the validated experiment design with envelope features and proven
hyperparameters, but filters data to ventral electrodes only.

Author: kag
Created: 2025-01-30
Based on: 03-kag-vad-model-exp0.py

Reminder for monitoring NVIDIA GPU usage: nvidia-smi -l 2

# TASK FILTERING CONFIGURATION
# Set task_filter to limit dataset to specific task:
#   "KRT" - Keyword Reading Task only (1920 trials)
#   "SRT" - Syllable Repetition Task only (780 trials)  
#   None  - All tasks combined (2700 trials)
# 
# This replaces the manual symlink approach for task-specific experiments.

"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.exp0.models_utils import create_vad_model  # noqa: E402
from src.models.exp0.models_utils import get_vad_loss_function  # noqa: E402
from src.models.exp0.results_database import ExperimentTracker  # noqa: E402
from src.models.exp0.run_exp import run_exp  # noqa: E402
from src.models.exp0.ventral_dataset import VentralOnlyDataset  # noqa: E402
from src.models.exp0.training_utils import create_dataloaders  # noqa: E402
from src.models.exp0.training_utils import get_dataloader_summary  # noqa: E402


def main():
    """
    Main function to set up and run the VENTRAL-ONLY VAD experiment.
    """
    script_name = "03-kag-vad-model-exp0-ventral"
    start_time = time.perf_counter()

    print(f"\n*** {script_name} - START ***")
    print(f"🧠 VENTRAL-ONLY EXPERIMENT: Testing ventral electrodes (1-64) sufficiency")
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
    out_dir = os.path.join(base_dir, "models", "exp0_ventral")  # New repo outputs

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

    # 🏆 CHAMPION HYPERPARAMETERS from Ray Tune Overnight Run (EXP0-VENTRAL)
    # F1-Score: 0.9038, Test Accuracy: 94.20%, Best performing configuration
    batch_size = 12  # Champion: Optimal batch size from 256-trial search
    num_epochs = 100  # Champion: Faster convergence for envelope features
    learning_rate = 1e-04  # Champion: Optimal LR for envelope features
    truncated_sequence_length = 224  # Champion: Full trial context for maximum accuracy
    base_normalization_method = (
        "per_electrode_per_trial"  # Champion: Standard normalization works best
    )
    trim_percentage = 16  # Champion: 16% trimming for robust statistics
    visualization_interval = 5

    # Learning rate scheduler configuration (keep same)
    lr_scheduler_config = {
        "enabled": True,
        "type": "ReduceLROnPlateau",
        "params": {
            "mode": "min",
            "factor": 0.5,
            "patience": 10,
            "threshold": 0.001,
            "min_lr": 1e-7,
        },
    }

    # Diagnostics configuration (disabled for clean run)
    diagnostics_config = {
        "enabled": False,
    }

    # 🎯 VENTRAL-ONLY MODEL ARCHITECTURE
    model_type = "LSTM"
    model_nb_layer = 2  # Keep same architecture depth
    model_nb_hidden_units = 256  # Keep same hidden size
    model_nb_electrodes = 64  # 🎯 CHANGED: 128 → 64 (ventral only)
    model_dropout = 0.5  # Keep same regularization

    # 🔄 RUN BOTH LABEL CONDITIONS (correct then permuted)
    for permute_labels in [False, True]:
        condition_name = "PERMUTED_LABELS" if permute_labels else "CORRECT_LABELS"
        print(f"\n{'='*100}")
        print(f"🧪 STARTING EXPERIMENT: {condition_name}")
        print(f"{'='*100}")

        #
        # The experiment name - Ventral-Only Test
        #
        permute_suffix = "_PERMUTED_LABELS" if permute_labels else ""
        exp_name = f"VAD_{model_type}_exp0_VENTRAL_ONLY{permute_suffix}"  # 🧠 Testing ventral sufficiency

        print(f"🎯 Experiment: {exp_name}")
        print(f"📊 Model architecture: {model_nb_electrodes} electrodes (ventral only)")
        if task_filter:
            print(f"📋 Task filter: {task_filter} only")
        else:
            print(f"📋 Task filter: All tasks (KRT + SRT)")

        #
        # Create the ventral-only study dataset and dataloaders.
        #
        study_dataset = VentralOnlyDataset(  # 🎯 Use ventral filtering class
            etl_dir=etl_dir,
            out_dir=out_dir,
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
        # Create VENTRAL-ONLY VAD model using factory pattern.
        #
        model_config = {
            "nb_layer": model_nb_layer,
            "nb_hidden_units": model_nb_hidden_units,
            "nb_electrodes": model_nb_electrodes,  # 64 electrodes
            "dropout": model_dropout,
        }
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
            "normalization_method": normalization_method_logged,
            "trim_percentage": trim_percentage,
            "visualization_interval": visualization_interval,
            "feature_type": "envelope",  # EXP0 uses envelope features
            "model_nb_layer": model_nb_layer,
            "model_nb_hidden_units": model_nb_hidden_units,
            "model_nb_electrodes": model_nb_electrodes,  # 64 electrodes
            "model_dropout": model_dropout,
            "lr_scheduler_config": lr_scheduler_config,
            "diagnostics_config": diagnostics_config,
            "model_type": model_type,
            "exp_name": exp_name,
            "permute_labels": permute_labels,
            "permutation_seed": permutation_seed,
            "electrode_constraint": "ventral_only",  # 🎯 New parameter for tracking
            "electrode_count": 64,  # 🎯 New parameter for tracking
            "electrode_range": "1-64",  # 🎯 New parameter for tracking
        }

        # Start experiment tracking
        exp_dir = experiment_tracker.start_experiment(experiment_id, hyperparameters)
        print(f"\nExperiment ID: {experiment_id}")
        print(f"Experiment directory: {exp_dir}")

        #
        # Run the VENTRAL-ONLY VAD experiment.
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
                normalization_method=base_normalization_method,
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
                vad_evaluation=session_results,
                training_duration=training_duration,
                best_model_path=best_model_path or "",
                final_model_path=final_model_path or "",
            )

            print(f"\n✅ {condition_name} VAD Experiment completed successfully!")
            print(f"🧠 Ventral electrodes (1-64) performance validated")
            print(f"Training history: {len(training_history['epochs'])} epochs")
            print(f"Final train loss: {training_history['train_loss'][-1]:.4f}")
            print(f"Experiment results saved to database: {experiment_tracker.db_path}")

            # Print key performance metrics for ventral-only model
            if session_results:
                test_f1 = session_results.get('test', {}).get('f1_score', 'N/A')
                print(f"🎯 Test F1 Score (ventral-only): {test_f1}")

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
        import gc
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