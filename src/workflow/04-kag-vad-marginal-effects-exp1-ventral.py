#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04-kag-vad-marginal-effects-exp1-ventral.py

Marginal effects analysis on EXP1 VENTRAL-ONLY VAD experiments (correlation matrix features).
Analyzes importance of individual ventral-ventral correlations (2016D).

Author: kag
Created: 2025-01-31
Based on: 04-kag-vad-marginal-effects-exp1.py
"""

import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.utils.data

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.exp1.marginal_effects_runner import MarginalEffectsRunner  # noqa: E402
from src.models.exp1.ventral_dataset import VentralOnlyDatasetWrapper  # noqa: E402


def main():
    """Main function for marginal effects analysis."""
    script_name = "04-kag-vad-marginal-effects-exp1-ventral"
    start_time = time.perf_counter()

    print(f"\n*** {script_name} - START ***")
    print(f"PyTorch version: {torch.__version__}")
    print(
        "🧬 Target: EXP1 VENTRAL-ONLY (correlation matrix features, 2016D) - Ventral correlation importance analysis"
    )

    # EXP1 VENTRAL-ONLY Configuration
    exp_type = "exp1"

    # Cross-platform path configuration
    from src.utils.paths import get_project_root, get_model_paths  # noqa: E402
    
    base_dir = get_project_root()  # ecog_stability_r1 location (auto-detected)
    
    # HARD-CODED: Change this line when moving to AWS
    data_dir = "/Users/kag/OneDrive - nurosci.com/Development/Projects/ecog_stability/data"  # Mac
    # data_dir = "/home/ubuntu/ecog_stability/data"  # AWS (uncomment when needed)
    
    model_paths = get_model_paths(f"{exp_type}_ventral", base_dir)

    # EXPERIMENT PAIRS CONFIGURATION (correct vs permuted labels)
    experiment_pairs = [
        {
            "name": "correct_labels",
            "experiment_id": "exp_20250818_094148_668110_pid7765_9792",  # Ventral-only correct labels experiment
            "dataset_cache_path": os.path.join(data_dir, "processed/angrick_hglp/trial_data", "study_dataset_cache_correlation_matrix_SRT.pkl")
        },
        {
            "name": "permuted_labels", 
            "experiment_id": "exp_20250818_095045_120044_pid7765_2302",  # Ventral-only permuted labels experiment
            "dataset_cache_path": os.path.join(data_dir, "processed/angrick_hglp/trial_data", "study_dataset_cache_correlation_matrix_SRT_permuted.pkl")
        }
    ]

    # Log experiment pairs configuration
    print(f"📁 Experiment pairs configured: {[exp['name'] for exp in experiment_pairs]}")

    # Analysis parameters (EXP1 VENTRAL-ONLY = 2016 correlation features)
    analysis_mode = "feature"  # "feature" for correlation-level analysis
    n_bootstrap = 10  # Number of bootstrap samples per feature (quick testing)
    top_percentile = (
        1.0  # Percentile of top features for clustering analysis (1.0 = all features)
    )
    models_dir = model_paths['base']  # Directory containing ventral-only experiment results

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"📊 Expected computation: 2016 features × {n_bootstrap} bootstrap = {2016 * n_bootstrap} evaluations"
    )
    print("⏱️  Estimated time: ~10-15 minutes (ventral correlation analysis)")

    # Initialize runner with surgical ventral-only dataset override
    class VentralMarginalEffectsRunner(MarginalEffectsRunner):
        def _create_test_dataloader(self, experiment, dataset_cache_path=None):
            """Override to apply ventral filtering to all dataloaders."""
            # Get original dataloaders from parent
            dataloaders, feature_type, config = super()._create_test_dataloader(experiment, dataset_cache_path)
            
            # Wrap all dataloaders with ventral filtering (same pattern as 05-kag/06-kag)
            ventral_dataloaders = {}
            for name, dataloader in dataloaders.items():
                original_dataset = dataloader.dataset
                ventral_dataset = VentralOnlyDatasetWrapper(original_dataset)
                
                ventral_dataloaders[name] = torch.utils.data.DataLoader(
                    ventral_dataset,
                    batch_size=dataloader.batch_size,
                    shuffle=False,  # Keep deterministic for analysis
                    num_workers=0
                )
            
            # Keep original feature_type - let analyzer auto-detect feature count
            return ventral_dataloaders, feature_type, config
        
        def _run_analysis_pipeline(self, experiment_id, raw_results_df, summary_df, top_percentile):
            """Delegate to the correct comprehensive analysis method."""
            # Load experiment metadata for the comprehensive analysis
            experiment = self._load_experiment_metadata(experiment_id)  # Changed from _load_experiment_from_db
            if not experiment:
                raise ValueError(f"Experiment '{experiment_id}' not found or incomplete")
            
            # Call the actual comprehensive analysis method that exists
            return self._run_comprehensive_analysis(experiment, summary_df, top_percentile)
    
        def _load_experiment_from_db(self, experiment_id):
            """Delegate to parent class method."""
            return super()._load_experiment_from_db(experiment_id)
    
        def _get_default_device(self):
            """Get default computing device."""
            return super()._get_default_device()
    
        def _load_experiment_metadata(self, experiment_id):
            """Delegate to parent class method."""
            return super()._load_experiment_metadata(experiment_id)
    
        def _has_valid_cache(self, experiment_id, n_bootstrap):
            """Delegate to parent class method."""
            return super()._has_valid_cache(experiment_id, n_bootstrap)
    
        def _load_cached_results(self, experiment_id):
            """Delegate to parent class method."""
            return super()._load_cached_results(experiment_id)
    
        def _generate_marginal_effects_data(self, experiment, n_bootstrap, device, dataset_cache_path, analysis_mode, debug_electrode_ids):
            """Delegate to parent class method."""
            return super()._generate_marginal_effects_data(experiment, n_bootstrap, device, dataset_cache_path, analysis_mode, debug_electrode_ids)
    
        def _cache_results(self, experiment_id, raw_results_df, summary_df, n_bootstrap):
            """Delegate to parent class method."""
            return super()._cache_results(experiment_id, raw_results_df, summary_df, n_bootstrap)
    
        def _run_comprehensive_analysis(self, experiment, summary_df, top_percentile):
            """Delegate to parent class method."""
            return super()._run_comprehensive_analysis(experiment, summary_df, top_percentile)
    
    runner = VentralMarginalEffectsRunner(models_dir=models_dir)

    # Process each experiment pair
    for exp_idx, exp_config in enumerate(experiment_pairs):
        print(f"\n{'='*100}")
        print(f"🧪 EXPERIMENT {exp_idx + 1}/{len(experiment_pairs)}: {exp_config['name'].upper()}")
        print(f"{'='*100}")
        
        # Extract experiment-specific parameters
        experiment_id = exp_config["experiment_id"] 
        dataset_cache_path = exp_config["dataset_cache_path"]
        
        print(f"🧪 Processing EXP1 VENTRAL experiment: {experiment_id}")
        print(f"🎯 Goal: Validate ventral correlation importance for speech detection ({exp_config['name']})")

        try:
            runner.run_marginal_effects_analysis(
                experiment_id=experiment_id,
                dataset_cache_path=dataset_cache_path,
                n_bootstrap=n_bootstrap,
                top_percentile=top_percentile,
                device=device,
                analysis_mode=analysis_mode,
            )
            print(f"✅ Completed analysis for {experiment_id} ({exp_config['name']})")

        except Exception as e:
            print(f"❌ Error analyzing {experiment_id} ({exp_config['name']}): {str(e)}")
            continue

    print(f"\n{'='*80}")
    print(f"🎯 Processed {len(experiment_pairs)} EXP1 VENTRAL experiments")
    print(f"📊 Completed experiments: {[exp['name'] for exp in experiment_pairs]}")
    print("📋 Key outputs per experiment:")
    print("   - marginal_effects_ranked.csv (all 2016 ventral correlations ranked)")
    print("   - Distribution plots (concentration vs uniform)")
    print("   - Correlation importance plots (which ventral pairs matter most)")
    print(f"Total elapsed time: {time.perf_counter() - start_time:.4f} seconds")
    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()
