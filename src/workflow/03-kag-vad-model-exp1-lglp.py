#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03-kag-vad-model-exp1-lglp.py

Train and evaluate VAD (Voice Activity Detection) models on ECoG data
using Low-Gamma (LGLP) correlation matrix features with ALL 128 electrodes (dorsal + ventral).

This script is adapted from the archival exp1 script for LGLP experiments.
Uses the same validated hyperparameters but with LGLP correlation data instead of HGLP.

Author: kag
Created: 2025-02-06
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

from src.models.exp1.models_utils import create_vad_model  # noqa: E402
from src.models.exp1.models_utils import get_vad_loss_function  # noqa: E402
from src.models.exp1.results_database import ExperimentTracker  # noqa: E402
from src.models.exp1.run_exp import run_exp  # noqa: E402
from src.models.exp1.SyllableRepetitionTaskDataSet import (  # noqa: E402
    SyllableRepetitionTaskDataSet,
)
from src.models.exp1.training_utils import create_dataloaders  # noqa: E402
from src.models.exp1.training_utils import get_dataloader_summary  # noqa: E402
from src.utils.paths import get_project_root  # noqa: E402


def main():
    """
    Main function to set up and run the VAD experiment with LGLP correlation matrices.
    """
    script_name = "03-kag-vad-model-exp1-lglp"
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
    # Directory setup - LGLP data (r1 local)
    #
    base_dir = get_project_root()  # ecog_stability_r1
    etl_dir = os.path.join(base_dir, "data", "processed", "angrick_lglp", "trial_data")
    out_dir = os.path.join(base_dir, "models", "exp1_lglp")

    os.makedirs(out_dir, exist_ok=True)
    print(f"ETL Directory: {etl_dir}")
    print(f"Output Directory: {out_dir}")

    #
    # Set up hyperparameters.
    #

    # 🎯 TASK FILTERING CONFIGURATION
    task_filter = "SRT"  # Options: "KRT", "SRT", or None for all tasks
    # task_filter = "KRT"  # Uncomment for KRT-only experiments (1920 trials)
    # task_filter = None  # Uncomment for all tasks (SRT + KRT)

    # 🎲 LABEL PERMUTATION CONTROL (for null hypothesis testing)
    # Run both correct labels (False) and permuted labels (True) experiments
    permutation_seed = 42  # Consistent seed for reproducibility

    # 🏆 CHAMPION HYPERPARAMETERS from exp1-ventral (aligned with ventral script)
    # F1-Score: 0.8851, Test Accuracy: 93.98% (ventral champion)
    # Using ventral-validated hyperparameters for consistent comparison
    batch_size = 12  # Champion: Optimal batch size from 256-trial search
    num_epochs = 60  # Champion: Optimal training length
    learning_rate = 1.2e-4  # Champion: Very low LR for correlation matrices
    truncated_sequence_length = 224  # Full trial context (aligned with data)
    base_normalization_method = (
        "none"  # Data already Fisher Z-transformed at ETL stage
    )
    trim_percentage = 20  # Not used with none normalization, kept for compatibility
    visualization_interval = 10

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

    # Diagnostics configuration (disabled for clean final run)
    diagnostics_config = {
        "enabled": False,
    }

    # Model architecture parameters (aligned with ventral champion for consistency)
    # Feature configuration
    feature_type = "correlation_matrix"  # Low-gamma correlation matrices (LG-C)

    # Model architecture configuration
    model_type = "Linear_Plus_LSTM"  # Reducer + LSTM for high-dimensional correlation input
    model_nb_layer = 2  # LSTM layers
    model_nb_hidden_units = 256  # Champion: Larger capacity for complex correlations
    model_nb_electrodes = 128  # LSTM input dimension (post-reducer) - ALL electrodes
    model_nb_input_features = 8128  # Input: 128×127/2 correlation pairs
    model_reducer_layers = 2  # Number of linear reducer layers
    model_reducer_dims = [
        8128,
        2048,  # Champion: 2048 intermediate dimension (scaled from ventral 256)
        128,
    ]  # Full-grid dimensions: 8128 → 2048 → 128
    model_dropout = 0.5  # Dropout rate

    # 🔄 RUN BOTH LABEL CONDITIONS (correct then permuted)
    for permute_labels in [False, True]:
        condition_name = "PERMUTED_LABELS" if permute_labels else "CORRECT_LABELS"
        print(f"\n{'='*100}")
        print(f"🧪 STARTING EXPERIMENT: {condition_name}")
        print(f"{'='*100}")

        #
        # The experiment name - LGLP correlation experiment
        #
        permute_suffix = "_PERMUTED_LABELS" if permute_labels else ""
        exp_name = f"VAD_{model_type}_exp1_LGLP_128ch{permute_suffix}"

        print(f"🎯 Experiment: {exp_name}")
        print(f"📊 Model architecture: {model_nb_electrodes} electrodes (dorsal + ventral)")
        print(f"📊 Input features: {model_nb_input_features} correlation pairs")
        print(f"📊 Reducer: {model_reducer_dims}")
        if task_filter:
            print(f"📋 Task filter: {task_filter} only")
        else:
            print(f"📋 Task filter: All tasks (KRT + SRT)")

        #
        # Create the study dataset and dataloaders.
        #  NOTE: plot_trials to check that dataset is correct
        #  NOTE: use_cache to speed up loading of dataset
        #  NOTE: permute_labels=True scrambles labels per-session for null hypothesis testing
        #  NOTE: task_filter can be "SRT", "KRT", or None for all tasks
        #
        study_dataset = SyllableRepetitionTaskDataSet(
            etl_dir=etl_dir,
            out_dir=out_dir,
            feature_type=feature_type,
            plot_trials=False,
            use_cache=True,
            permute_labels=permute_labels,
            permutation_seed=permutation_seed,
            task_filter=task_filter,  # 🆕 Task filtering (KRT/SRT/None)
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

        # Add extra parameters for Linear_Plus_LSTM (reducer configuration)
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
            "normalization_method": normalization_method_logged,
            "trim_percentage": trim_percentage,
            "visualization_interval": visualization_interval,
            "feature_type": feature_type,  # Low-gamma correlation matrices
            "model_nb_layer": model_nb_layer,
            "model_nb_hidden_units": model_nb_hidden_units,
            "model_nb_electrodes": model_nb_electrodes,
            "model_nb_input_features": model_nb_input_features,
            "model_reducer_layers": model_reducer_layers,
            "model_reducer_dims": model_reducer_dims,
            "model_dropout": model_dropout,
            "lr_scheduler_config": lr_scheduler_config,
            "diagnostics_config": diagnostics_config,
            "model_type": model_type,
            "exp_name": exp_name,
            "permute_labels": permute_labels,  # Label permutation control
            "permutation_seed": permutation_seed,  # Reproducibility seed
            "task_filter": task_filter,  # 🆕 Task filtering for dataset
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
                vad_evaluation=session_results,  # Use comprehensive session results
                training_duration=training_duration,
                best_model_path=best_model_path or "",
                final_model_path=final_model_path or "",
            )

            print("\n✅ VAD Experiment completed successfully!")
            print(f"Training history: {len(training_history['epochs'])} epochs")
            print(f"Final train loss: {training_history['train_loss'][-1]:.4f}")
            print(f"Experiment results saved to database: {experiment_tracker.db_path}")

        except Exception as e:
            print(f"\n❌ ERROR during VAD experiment: {str(e)}")
            raise

    print(f"\nTotal elapsed time: {time.perf_counter() - start_time:.4f} seconds")
    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()

