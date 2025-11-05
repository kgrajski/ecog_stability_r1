#!/usr/bin/env python3
"""
04-kag-vad-marginal-effects-exp0-ventral.py

MARGINAL EFFECTS ANALYSIS FOR VAD MODELS (EXP0-VENTRAL - Ventral-Only Envelope Features)

This script runs marginal effects analysis on VAD models trained exclusively on 
ventral envelope features to identify:

- Most important ventral electrode features for VAD performance
- Sensitivity patterns across different evaluation datasets
- Feature concentration vs uniform distribution (diagnostic for overfitting)
- Electrode participation patterns (which ventral electrodes matter most)

The analysis helps validate our VAD approach against Angrick's published 
saliency analysis and provides insights into ventral electrode sufficiency.

VENTRAL-ONLY ANALYSIS:
- Only 64 envelope features (1 per ventral electrode)
- Much faster than full 128-electrode analysis
- Tests hypothesis that ventral electrodes alone are sufficient

OUTPUT:
- Feature importance rankings for all 64 ventral envelope features
- Statistical concentration analysis
- Visualization of top-performing features
- Electrode participation plots

Author: Claude/Kamil  
Date: 2025-01-31
"""

import os
import sys
import time
import traceback
from pathlib import Path

import torch

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.exp0.marginal_effects_runner import MarginalEffectsRunner  # noqa: E402
from src.models.exp0.ventral_dataset import VentralOnlyDatasetWrapper  # noqa: E402


def main():
    """Main function for marginal effects analysis."""
    script_name = "04-kag-vad-marginal-effects-exp0-ventral"
    start_time = time.perf_counter()

    print(f"\n*** {script_name} - START ***")
    print(f"PyTorch version: {torch.__version__}")

    #
    # RESEARCHER CONFIGURATION - Edit these parameters
    #

    # EXP0 Configuration
    exp_type = "exp0"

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
            "experiment_id": "exp_20250818_093913_945904_pid7065_8375",  # VENTRAL-ONLY correct labels experiment
            "dataset_cache_path": os.path.join(data_dir, "processed/angrick_hglp/trial_data", "study_dataset_cache_SRT.pkl")
        },
        {
            "name": "permuted_labels", 
            "experiment_id": "exp_20250818_094556_358169_pid7065_9149",  # VENTRAL-ONLY permuted labels experiment
            "dataset_cache_path": os.path.join(data_dir, "processed/angrick_hglp/trial_data", "study_dataset_cache_SRT_permuted.pkl")
        }
    ]


    print(f"📁 Experiment pairs configured: {[exp['name'] for exp in experiment_pairs]}")

    # Analysis parameters (EXP0 VENTRAL-ONLY = 64 features, much faster than full 128)
    n_bootstrap = 10  # Number of bootstrap samples per feature
    top_percentile = (
        1.0  # Percentile of top features for clustering analysis (1.0 = all features)
    )
    models_dir = model_paths['base']  # Directory containing ventral-only experiment results

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"📊 Expected computation: 64 features × {n_bootstrap} bootstrap = {64 * n_bootstrap} evaluations"
    )
    print("⏱️  Estimated time: ~5-10 minutes (ventral-only analysis)")

    # Initialize runner with surgical ventral-only dataset override
    class VentralMarginalEffectsRunner(MarginalEffectsRunner):
        def _create_test_dataloader(self, experiment, dataset_cache_path=None):
            """Override to use VentralOnlyDatasetWrapper - surgical approach"""
            # Get original dataloaders from parent
            dataloaders, feature_type, config = super()._create_test_dataloader(experiment, dataset_cache_path)
            
            # Wrap only the test dataloader with ventral filtering (marginal effects only uses test)
            original_dataset = dataloaders["test"].dataset
            ventral_dataset = VentralOnlyDatasetWrapper(original_dataset)
            
            # Create new test dataloader with ventral dataset
            dataloaders["test"] = torch.utils.data.DataLoader(
                ventral_dataset,
                batch_size=dataloaders["test"].batch_size,
                shuffle=False,  # Keep deterministic for analysis
                num_workers=0
            )
            
            # Override feature_type to ventral for proper analyzer initialization
            config["feature_type"] = "envelope_ventral"  # Also update config
            return dataloaders, "envelope_ventral", config
    
    runner = VentralMarginalEffectsRunner(models_dir=models_dir)

    # Process each experiment pair
    for exp_idx, exp_config in enumerate(experiment_pairs):
        print(f"\n{'='*80}")
        print(f"🧪 EXPERIMENT {exp_idx + 1}/{len(experiment_pairs)}: {exp_config['name'].upper()}")
        print("🎯 Goal: Validate marginal effects method against Angrick saliency ground truth")
        print(f"{'='*80}")
        
        experiment_id = exp_config["experiment_id"]
        dataset_cache_path = exp_config["dataset_cache_path"]
        
        print(f"📁 Dataset cache: {dataset_cache_path}")
        print(f"🔬 Processing experiment: {experiment_id}")

        try:
            runner.run_marginal_effects_analysis(
                experiment_id=experiment_id,
                dataset_cache_path=dataset_cache_path,
                n_bootstrap=n_bootstrap,
                top_percentile=top_percentile,
                device=device,
            )
            print(f"✅ Completed analysis for {experiment_id} ({exp_config['name']})")

        except Exception as e:
            print(f"❌ Error analyzing {experiment_id} ({exp_config['name']}): {str(e)}")
            traceback.print_exc()
            continue

    print(f"\n{'='*80}")
    print(f"🎯 Processed {len(experiment_pairs)} EXP0 VENTRAL experiments")
    print(f"📊 Completed experiments: {[exp['name'] for exp in experiment_pairs]}")
    print("📋 Key outputs per experiment:")
    print("   - marginal_effects_ranked.csv (all 64 features ranked)")
    print("   - Distribution plots (concentration vs uniform)")
    print("   - Electrode participation plots (which electrodes matter most)")
    print(f"Total elapsed time: {time.perf_counter() - start_time:.4f} seconds")
    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()