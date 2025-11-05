#!/usr/bin/env python3
"""
04-kag-vad-marginal-effects-exp2-ventral-pcorr.py

MARGINAL EFFECTS ANALYSIS FOR VAD MODELS (EXP2-VENTRAL-PCORR - Ventral Partial Correlation Matrix Features)

This script runs marginal effects analysis on VAD models trained exclusively on 
ventral partial correlation matrix features to identify:

- Most important ventral partial correlation features for VAD performance
- Sensitivity patterns across different evaluation datasets
- Feature concentration vs uniform distribution (diagnostic for overfitting)
- Partial correlation pair participation patterns (which electrode pairs matter most)

The analysis helps validate our VAD approach and provides insights into the importance
of specific partial correlation relationships within the ventral motor cortex.

EXP2 VENTRAL PARTIAL CORRELATION ANALYSIS:
- 2016 native partial correlation features (64x63/2 ventral electrode pairs)
- No runtime filtering needed - data is already ventral-only from ETL
- Tests hypothesis that conditional independence relationships are superior to Pearson correlations
- Significantly more features than envelope analysis (2016 vs 64)

OUTPUT:
- Feature importance rankings for all 2016 partial correlation features
- Statistical concentration analysis
- Visualization of top-performing correlation pairs
- Electrode pair participation plots (which ventral electrode relationships matter most)

Author: Claude/Kamil  
Date: 2025-01-29
Based on: 04-kag-vad-marginal-effects-exp0-ventral.py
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

from src.models.exp2.marginal_effects_runner import MarginalEffectsRunner  # noqa: E402


def main():
    """Main function for marginal effects analysis."""
    script_name = "04-kag-vad-marginal-effects-exp2-ventral-pcorr"
    start_time = time.perf_counter()

    print(f"\n*** {script_name} - START ***")
    print(f"PyTorch version: {torch.__version__}")

    #
    # RESEARCHER CONFIGURATION - Edit these parameters
    #

    # EXP2 Configuration
    exp_type = "exp2"

    # Cross-platform path configuration
    from src.utils.paths import get_project_root, get_model_paths  # noqa: E402
    
    base_dir = get_project_root()  # ecog_stability_r1 location (auto-detected)
    
    # HARD-CODED: Change this line when moving to AWS
    data_dir = "/Users/kag/OneDrive - nurosci.com/Development/Projects/ecog_stability/data"  # Mac
    # data_dir = "/home/ubuntu/ecog_stability/data"  # AWS (uncomment when needed)
    
    model_paths = get_model_paths(f"{exp_type}_ventral_pcorr", base_dir)

    # EXPERIMENT PAIRS CONFIGURATION (correct vs permuted labels)
    experiment_pairs = [
        {
            "name": "correct_labels",
            "experiment_id": "exp_20250831_143158_340353_pid2507343_2969",  # EXP2 correct labels experiment
            "dataset_cache_path": os.path.join(data_dir, "processed/angrick_hglp/trial_data", "study_dataset_cache_ventral_partial_correlation_matrix_SRT.pkl")
        },
        {
            "name": "permuted_labels", 
            "experiment_id": "exp_20250831_143522_011685_pid2507343_9874",  # EXP2 permuted labels experiment
            "dataset_cache_path": os.path.join(data_dir, "processed/angrick_hglp/trial_data", "study_dataset_cache_ventral_partial_correlation_matrix_SRT_permuted.pkl")
        }
    ]

    print(f"📁 Experiment pairs configured: {[exp['name'] for exp in experiment_pairs]}")

    # Analysis parameters (EXP2 VENTRAL PARTIAL CORRELATION = 2016 features, much slower than envelope)
    n_bootstrap = 5  # Reduced from 10 due to 2016 features (vs 64 envelope features)
    top_percentile = (
        1.0  # Percentile of top features for clustering analysis (1.0 = all features)
    )
    models_dir = model_paths['base']  # Directory containing exp2 ventral partial correlation experiment results

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"📊 Expected computation: 2016 features × {n_bootstrap} bootstrap = {2016 * n_bootstrap} evaluations"
    )
    print("⏱️  Estimated time: ~45-90 minutes (2016 partial correlation features)")
    print("🔍 Note: Much longer than envelope analysis due to 2016 vs 64 features")

    # Direct runner initialization - no ventral wrapper needed for EXP2
    # EXP2 data is already native ventral partial correlation (2016 features)
    runner = MarginalEffectsRunner(models_dir=models_dir)

    # Process each experiment pair
    for exp_idx, exp_config in enumerate(experiment_pairs):
        print(f"\n{'='*80}")
        print(f"🧪 EXPERIMENT {exp_idx + 1}/{len(experiment_pairs)}: {exp_config['name'].upper()}")
        print("🎯 Goal: Identify critical partial correlation relationships for VAD performance")
        print("📊 EXP2: Ventral partial correlation matrix (2016 native features)")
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
    print(f"🎯 Processed {len(experiment_pairs)} EXP2 VENTRAL PARTIAL CORRELATION experiments")
    print(f"📊 Completed experiments: {[exp['name'] for exp in experiment_pairs]}")
    print("📋 Key outputs per experiment:")
    print("   - marginal_effects_ranked.csv (all 2016 partial correlation features ranked)")
    print("   - Distribution plots (concentration vs uniform)")
    print("   - Electrode pair participation plots (which correlation pairs matter most)")
    print("   - Comparison between correct and permuted label importance patterns")
    print(f"⏱️  Total elapsed time: {time.perf_counter() - start_time:.4f} seconds")
    print("*** " + script_name + " - END ***")


if __name__ == "__main__":
    main()
