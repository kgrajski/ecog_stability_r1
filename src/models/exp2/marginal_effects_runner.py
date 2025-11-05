"""
Marginal Effects Runner for VAD Models

Simplified runner for marginal effects analysis on specified experiments.
No discovery or interactive elements - researcher specifies experiment IDs directly.

Author: kag
Created: 2025-01-27
"""

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.models.exp2.marginal_effects_analysis import MarginalEffectsAnalyzer
from src.models.exp2.marginal_effects_visualizer import MarginalEffectsVisualizer
from src.models.exp2.models_utils import create_vad_model
from src.models.exp2.results_database import ExperimentTracker
from src.models.exp2.SyllableRepetitionTaskDataSet import SyllableRepetitionTaskDataSet
from src.models.exp2.training_utils import create_dataloaders
from src.utils.adaptive_sampling import create_adaptive_sampler_for_constraint


class MarginalEffectsRunner:
    """Simplified runner for marginal effects analysis on specified experiments."""
    
    def __init__(self, models_dir: str = "models/exp2_ventral_pcorr"):
        """Initialize runner with models directory."""
        self.models_dir = Path(models_dir)
        self.experiment_tracker = ExperimentTracker(str(self.models_dir))
        
    def _load_experiment_metadata(self, experiment_id: str) -> Dict:
        """Load complete experiment details including baseline metrics in single query."""
        # NOTE: We use the best model path here, same as EXP0.
        with sqlite3.connect(self.experiment_tracker.db_path) as conn:
            cursor = conn.execute(
                """
                SELECT e.experiment_id, e.timestamp, e.best_test_accuracy,
                       e.normalization_method, e.model_nb_layer, e.model_nb_hidden_units,
                       e.num_epochs, e.learning_rate, e.final_model_path, e.experiment_dir,
                       e.hyperparameters_json,
                       sm.optimal_threshold, sm.f1_score, sm.accuracy, sm.precision, sm.recall
                FROM experiments e
                LEFT JOIN session_metrics sm ON e.experiment_id = sm.experiment_id
                                             AND sm.session_name = 'test'
                WHERE e.experiment_id = ? AND e.status = 'completed' AND e.final_model_path IS NOT NULL
            """,
                (experiment_id,),
            )

            row = cursor.fetchone()
            if not row:
                return None

            # Unpack all data from single query
            (
                exp_id,
                timestamp,
                accuracy,
                norm_method,
                layers,
                hidden,
                epochs,
                lr,
                model_path,
                exp_dir,
                hyperparams_json,
                threshold,
                f1,
                acc,
                prec,
                rec,
            ) = row

            # Convert Linux path to local path if needed
            if model_path and model_path.startswith('/home/ubuntu/ecog_stability/'):
                # Convert Linux path to local macOS path
                local_model_path = model_path.replace('/home/ubuntu/ecog_stability/', '/Users/kag/Development/Projects/ecog_stability/')
                if Path(local_model_path).exists():
                    model_path = local_model_path
                else:
                    return None
            elif not model_path or not Path(model_path).exists():
                return None
            
            # Parse hyperparameters
            hyperparameters = {}
            if hyperparams_json:
                try:
                    hyperparameters = json.loads(hyperparams_json)
                except json.JSONDecodeError:
                    print(
                        f"⚠️  Warning: Could not parse hyperparameters for {experiment_id}"
                    )

            return {
                "experiment_id": exp_id,
                "timestamp": timestamp,
                "best_test_accuracy": accuracy,
                "normalization_method": norm_method,
                "model_nb_layer": layers,
                "model_nb_hidden_units": hidden,
                "num_epochs": epochs,
                "learning_rate": lr,
                "final_model_path": model_path,
                "experiment_dir": exp_dir,
                "hyperparameters": hyperparameters,
                "baseline_metrics": {
                    "threshold": threshold,
                    "f1_score": f1,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                },
            }

    def _load_model(self, experiment: Dict, device: torch.device) -> torch.nn.Module:
        """Load trained VAD model from experiment."""
        print(f"🤖 Loading model: {experiment['experiment_id']}")
        
        # Get hyperparameters from consolidated experiment data
        config = experiment["hyperparameters"]
        
        # Create model with same architecture (map database parameter names to model constructor names)
        vad_model = create_vad_model(
            model_type=config["model_type"],
            nb_layer=config["model_nb_layer"],
            nb_hidden_units=config["model_nb_hidden_units"],
            nb_electrodes=config["model_nb_electrodes"],
            nb_input_features=config["model_nb_input_features"],
            reducer_layers=config["model_reducer_layers"],
            reducer_dims=config["model_reducer_dims"],
            dropout=config["model_dropout"],
        )
        
        # Load trained weights
        model_path = Path(experiment["final_model_path"])
        state_dict = torch.load(model_path, map_location=device)
        vad_model.load_state_dict(state_dict)
        vad_model.to(device)
        vad_model.eval()
        
        print(f"✅ Model loaded successfully from: {model_path}")
        return vad_model
    
    def _create_test_dataloader(self, experiment: Dict, dataset_cache_path: str):
        """Create test dataloader from pickle file.

        Args:
            experiment: Experiment configuration dictionary
            dataset_cache_path: Path to pickle dataset file
        """
        print("📊 Loading test data...")
        
        # Get configuration from consolidated experiment data
        config = experiment["hyperparameters"]

        # Get feature type
        feature_type = config["feature_type"]
        print(f"🧬 Feature type: {feature_type}")

        # Always load dataset from pickle file
        print(f"📁 Loading dataset from pickle: {dataset_cache_path}")
        import pickle

        with open(dataset_cache_path, "rb") as f:
            dataset_dict = pickle.load(f)

        # Create minimal dataset object without triggering data loading
        dataset = SyllableRepetitionTaskDataSet.__new__(
            SyllableRepetitionTaskDataSet
        )
        dataset.feature_type = feature_type
        dataset.transform = None
        dataset.target_transform = None
        dataset.permute_labels = False
        dataset.permutation_seed = 42

        # Set the actual data
        dataset.session_metadata = dataset_dict["session_metadata"]
        dataset.trial_metadata = dataset_dict["trial_metadata"]
        dataset.samples = dataset_dict["samples"]
        dataset.labels = dataset_dict["labels"]
        
        # Create dataloaders with same configuration as training
        dataloaders = create_dataloaders(
            study_dataset=dataset,
            batch_size=config["batch_size"],
            shuffle=False,  # Don't shuffle for analysis
            num_workers=0,  # Single-threaded for analysis
        )
        
        return dataloaders, feature_type, config
    
    def _get_cache_dir(self, experiment_id: str) -> Path:
        """Get cache directory for experiment."""
        experiment = self._load_experiment_metadata(experiment_id)
        exp_dir = Path(experiment["experiment_dir"])
        cache_dir = exp_dir / "marginal_effects" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _has_valid_cache(self, experiment_id: str, n_bootstrap: int) -> bool:
        """Check if valid cached results exist for this configuration."""
        try:
            cache_dir = self._get_cache_dir(experiment_id)
            metadata_file = cache_dir / "cache_metadata.json"

            if not metadata_file.exists():
                return False

            with open(metadata_file, "r") as f:
                metadata = json.load(f)

            # Validate cache parameters match current request
            return (
                metadata.get("experiment_id") == experiment_id
                and metadata.get("n_bootstrap") == n_bootstrap
                and (cache_dir / "raw_results.csv").exists()
                and (cache_dir / "summary_stats.csv").exists()
            )
        except Exception:
            return False

    def _load_cached_results(self, experiment_id: str) -> tuple:
        """Load cached marginal effects results."""
        cache_dir = self._get_cache_dir(experiment_id)

        raw_results_df = pd.read_csv(cache_dir / "raw_results.csv")
        summary_df = pd.read_csv(cache_dir / "summary_stats.csv")

        return raw_results_df, summary_df

    def _cache_results(
        self,
        experiment_id: str,
        raw_results_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        n_bootstrap: int,
    ):
        """Save expensive computation results to cache."""
        cache_dir = self._get_cache_dir(experiment_id)

        # Save DataFrames
        raw_results_df.to_csv(cache_dir / "raw_results.csv", index=False)
        summary_df.to_csv(cache_dir / "summary_stats.csv", index=False)

        # Save metadata
        experiment = self._load_experiment_metadata(experiment_id)
        metadata = {
            "experiment_id": experiment_id,
            "n_bootstrap": n_bootstrap,
            "feature_type": experiment["hyperparameters"]["feature_type"],
            "baseline_threshold": experiment["baseline_metrics"]["threshold"],
            "baseline_f1": experiment["baseline_metrics"]["f1_score"],
            "cache_timestamp": pd.Timestamp.now().isoformat(),
            "analysis_version": "1.0",
        }

        with open(cache_dir / "cache_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"💾 Cached results saved to: {cache_dir}")

    def _generate_marginal_effects_data(
        self,
        experiment: Dict,
        n_bootstrap: int,
        device: torch.device,
        dataset_cache_path: str = None,
        analysis_mode: str = "feature",
        debug_electrode_ids: List[int] = None,
    ) -> tuple:
        """Generate bootstrap marginal effects (expensive - cache this!)."""
        print("🔬 Running bootstrap permutation analysis on test set...")
        print(
            "   Methodology: Feature ranking on test set only (like threshold finding)"
        )

        # Load model and data
        model = self._load_model(experiment, device)
        dataloaders, feature_type, config = self._create_test_dataloader(
            experiment, dataset_cache_path
        )

        # Initialize analyzer
        analyzer = MarginalEffectsAnalyzer(
            output_dir=Path(experiment["experiment_dir"]) / "marginal_effects",
            feature_type=feature_type,
        )

        # Run bootstrap analysis
        raw_results_df, summary_df = analyzer.run_bootstrap_analysis(
            model=model,
            test_dataloader=dataloaders["test"],
            baseline_metrics=experiment["baseline_metrics"],
            n_bootstrap=n_bootstrap,
            device=device,
            normalization_method=config["normalization_method"],
            analysis_mode=analysis_mode,
            debug_electrode_ids=debug_electrode_ids,
        )

        return raw_results_df, summary_df

    def _run_comprehensive_analysis(
        self, experiment: Dict, summary_df: pd.DataFrame, top_percentile: float
    ):
        """Run visualization and analysis (fast - run every time)."""
        print("\n📊 Creating comprehensive analysis and visualizations...")

        # Create output directory
        exp_dir = Path(experiment["experiment_dir"])
        output_dir = exp_dir / "marginal_effects"

        # Get feature type
        feature_type = experiment["hyperparameters"]["feature_type"]

        # 🎯 KEY OUTPUT: Create ranked feature list for hyperparameter use
        print("🎯 Creating ranked feature list...")

        # Detect analysis mode based on columns present
        if "electrode_pair" in summary_df.columns:
            label_col = "electrode_pair"
        elif "electrode_label" in summary_df.columns:
            label_col = "electrode_label"
        else:
            raise ValueError("Summary dataframe missing expected label column")

        ranked_df = summary_df[[label_col, "f1_marginal_effect_mean"]].copy()
        ranked_df = ranked_df.rename(
            columns={
                label_col: "feature_name",
                "f1_marginal_effect_mean": "mean_marginal_effect",
            }
        )

        ranked_df = ranked_df.sort_values("mean_marginal_effect", ascending=False)
        ranked_path = output_dir / "marginal_effects_ranked.csv"
        ranked_df.to_csv(ranked_path, index=False)
        print(f"🎯 Saved ranked feature list: {ranked_path}")
        print(
            f"   Top feature: {ranked_df.iloc[0]['feature_name']} (effect: {ranked_df.iloc[0]['mean_marginal_effect']:.4f})"
        )

        # 📊 Create beautiful matplotlib distribution plots (the ones you love!)
        print("📊 Creating matplotlib distribution plots...")
        analyzer = MarginalEffectsAnalyzer(output_dir, feature_type)
        analyzer._create_distribution_plots(ranked_df)

        # Initialize visualizer for additional analysis
        visualizer = MarginalEffectsVisualizer(feature_type=feature_type)

        # Create visualizations and analysis
        analysis_results = visualizer.create_comprehensive_analysis(
            summary_df=summary_df, output_dir=output_dir, top_percentile=top_percentile
        )

        print("\n✅ Phase 1 Marginal Effects Analysis Completed!")
        print(f"📁 Results saved to: {output_dir}")
        print(
            "🎯 Key output: marginal_effects_ranked.csv (source for marginal_effects_topN hyperparameter)"
        )
        print(f"📊 Total features ranked: {len(summary_df)} features")
        print(
            f"🔬 Analysis features: {len(analysis_results.get('top_features', []))} features"
        )
    
    def run_marginal_effects_analysis(
        self, 
        experiment_id: str,
        dataset_cache_path: str = None,
        n_bootstrap: int = 5,
        top_percentile: float = 1.0,
        device: torch.device = None,
        analysis_mode: str = "feature",
        debug_electrode_ids: List[int] = None,
    ) -> None:
        """Main entry point - orchestrates cached computation + analysis.

        Args:
            experiment_id: ID of trained experiment to analyze
            dataset_cache_path: Path to specific cached dataset (e.g., for permuted labels)
            n_bootstrap: Number of bootstrap samples for analysis
            top_percentile: Percentile of electrodes to analyze
            device: Computing device
            analysis_mode: "feature" for correlation-level analysis, "electrode" for electrode disconnection
            debug_electrode_ids: List of specific electrodes to test (for debugging), default [1-8]
        """

        device = device or self._get_default_device()
        print(f"🚀 Starting marginal effects analysis for: {experiment_id}")
        print(f"⚙️  Bootstrap samples: {n_bootstrap}")
        print(f"📈 Top percentile: {top_percentile * 100}%")
        print(f"💻 Device: {device}")

        # 1. Load experiment from database
        experiment = self._load_experiment_metadata(experiment_id)

        # 2. Check if we have cached results for this configuration
        if self._has_valid_cache(experiment_id, n_bootstrap):
            print("📦 Loading cached marginal effects results...")
            raw_results_df, summary_df = self._load_cached_results(
                experiment_id,
            )
        else:
            print("🔬 Generating marginal effects data (this may take time)...")
            raw_results_df, summary_df = self._generate_marginal_effects_data(
                experiment,
                n_bootstrap,
                device,
                dataset_cache_path,
                analysis_mode,
                debug_electrode_ids,
            )
            self._cache_results(experiment_id, raw_results_df, summary_df, n_bootstrap)

        # 3. Analysis and visualization
        self._run_analysis_pipeline(
            experiment_id, raw_results_df, summary_df, top_percentile
        )

    def _run_analysis_pipeline(self, experiment_id, raw_results_df, summary_df, top_percentile):
        """Delegate to the comprehensive analysis method."""
        # Load experiment metadata for the comprehensive analysis
        experiment = self._load_experiment_metadata(experiment_id)
        
        if not experiment:
            raise ValueError(f"Experiment '{experiment_id}' not found or incomplete")
        
        # Call the actual comprehensive analysis method that exists
        return self._run_comprehensive_analysis(experiment, summary_df, top_percentile)

    def run_cross_dataset_electrode_degradation(
        self,
        experiment_id: str,
        dataset_cache_path: str = None,
        n_samples_per_level: int = 5,
        device: torch.device = None,
        start_electrodes: int = 1,
        end_electrodes: int = 10,
        step_size: int = 2,
        eval_datasets: List[str] = None,
        random_seed: int = 42,
        electrode_grid_constraint: str = "all",
        use_adaptive_sampling: bool = True,
        disconnection_method: str = "zero",
        noise_std: float = 1.0,
    ) -> None:
        """
        Run systematic electrode degradation analysis with ELECTRODE-COUNT-OUTER structure.
        
        This implementation uses the electrode-count-outer approach where:
        - Outer loop: iterate through electrode counts (max → 1)
        - Inner loop: evaluate across all datasets for each electrode count
        
        Supports spatial constraints for testing functional hypotheses:
        - "all": Random sampling from all 128 electrodes  
        - "dorsal": Random sampling from dorsal grid only (electrodes 65-128)
        - "ventral": Random sampling from ventral grid only (electrodes 1-64)
        
        This provides better comparison of robustness patterns across datasets
        and ensures identical electrode sets are tested on all datasets.

        Args:
            experiment_id: ID of trained experiment to analyze
            dataset_cache_path: Path to specific cached dataset (optional)
            n_samples_per_level: Number of Monte Carlo samples per electrode count level
            device: Computing device
            start_electrodes: Starting number of electrodes to zero (default: 128)
            end_electrodes: Ending number of electrodes to zero (default: 1)
            step_size: Step size for electrode count progression (default: 5)
            eval_datasets: List of dataset names to evaluate (default: test + validation + online)
            random_seed: Random seed for reproducible Monte Carlo electrode sampling (default: 42)
            electrode_grid_constraint: Spatial constraint ("all", "dorsal", "ventral")
        """
        # Set random seed for reproducible Monte Carlo electrode sampling
        np.random.seed(random_seed)
        
        device = device or self._get_default_device()
        eval_datasets = eval_datasets or ["test", "validation", "online_1", "online_2", "online_3"]
        
        # Get electrode pool based on spatial constraint
        electrode_pools = self._get_electrode_pools()
        electrode_pool = electrode_pools[electrode_grid_constraint]
        
        print(f"🌊 ELECTRODE-COUNT-OUTER Degradation Analysis for: {experiment_id}")
        print(f"🔌 Grid constraint: {electrode_grid_constraint} (pool: {len(electrode_pool)} electrodes)")
        print(f"🔌 Range: {start_electrodes} → {end_electrodes} electrodes zeroed (step: {step_size})")
        print(f"🎲 Monte Carlo samples per level: {n_samples_per_level} (seed: {random_seed})")
        print(f"📊 Datasets: {eval_datasets}")
        print(f"💻 Device: {device}")

        # 1. Load experiment metadata and model
        experiment = self._load_experiment_metadata(experiment_id)
        model, all_dataloaders = self._load_model_and_dataloaders(experiment, device, dataset_cache_path)
        
        # 2. Initialize analyzer
        if disconnection_method == "gaussian_noise":
            output_dir = self.models_dir / experiment_id / f"random_electrode_disconnection_noise_std{noise_std}"
        else:
            output_dir = self.models_dir / experiment_id / "random_electrode_disconnection" 
        analyzer = MarginalEffectsAnalyzer(
            output_dir=output_dir,
            feature_type=experiment['hyperparameters']['feature_type']
        )
        
        # Initialize baseline metrics for electrode degradation analysis (following DRY principle)
        analyzer.baseline_threshold = experiment['baseline_metrics']['threshold']
        analyzer.baseline_metrics = experiment['baseline_metrics']
        
        # 3. ELECTRODE-COUNT-OUTER LOOP STRUCTURE
        electrode_counts = list(range(start_electrodes, end_electrodes + 1, step_size))
        
        # Calculate sampling plan
        if use_adaptive_sampling:
            # Use adaptive sampling based on combinatorial complexity
            sampler = create_adaptive_sampler_for_constraint(electrode_grid_constraint, electrode_pool)
            sampling_plan = sampler.get_sampling_plan(electrode_counts)
            
            # Display sampling plan
            print(sampler.generate_sampling_summary(electrode_counts))
            
            # Calculate total expected evaluations with adaptive sampling
            total_adaptive_samples = sum(sampling_plan.values())
            total_tests = total_adaptive_samples * len(eval_datasets)
            print(f"🧮 Expected evaluations (adaptive): {total_adaptive_samples} total samples × {len(eval_datasets)} datasets = {total_tests}")
        else:
            # Use fixed sampling (legacy behavior)
            sampling_plan = {k: n_samples_per_level for k in electrode_counts}
            total_tests = len(electrode_counts) * n_samples_per_level * len(eval_datasets)
            print(f"🧮 Expected evaluations (fixed): {len(electrode_counts)} levels × {n_samples_per_level} MC samples × {len(eval_datasets)} datasets = {total_tests}")
        
        all_results = []
        
        # Outer loop: electrode count (the key difference from datasets-outer)
        for electrode_count in electrode_counts:
            # Get number of samples for this electrode count
            n_samples_this_level = sampling_plan[electrode_count]
            
            print(f"\n🔌 TESTING: {electrode_count} electrodes zeroed ({electrode_grid_constraint} grid) - {n_samples_this_level} samples")
            
            # Generate random electrode combinations for this level (Monte Carlo sampling)
            for sample_idx in range(n_samples_this_level):
                if electrode_count >= len(electrode_pool):
                    electrodes_to_zero = electrode_pool.copy()  # All electrodes in pool
                else:
                    electrodes_to_zero = np.random.choice(
                        electrode_pool, size=electrode_count, replace=False
                    ).tolist()
                
                print(f"   Monte Carlo sample {sample_idx + 1}/{n_samples_this_level}: zeroing electrodes {electrodes_to_zero[:5]}{'...' if len(electrodes_to_zero) > 5 else ''}")
                
                # Inner loop: evaluate this electrode set across ALL datasets
                for dataset_name in eval_datasets:
                    print(f"     📊 Evaluating on {dataset_name}...", end=" ")
                    
                    # Convert dataloader to dataset format for analyzer (reuse existing method)
                    test_dataset = analyzer._extract_dataloader_trials(all_dataloaders[dataset_name])
                    
                    # Use new encapsulated method that handles disconnection and evaluation
                    result = analyzer._evaluate_electrode_disconnection(
                        model, test_dataset, electrodes_to_zero, device,
                        experiment['hyperparameters']['normalization_method'],
                        disconnection_method=disconnection_method,
                        noise_std=noise_std,
                    )
                    
                    # Store result with analyzer-provided metrics
                    result.update({
                        'dataset_name': dataset_name,
                        'n_electrodes_zeroed': electrode_count,
                        'sample_idx': sample_idx,
                        'electrode_grid_constraint': electrode_grid_constraint,
                        'electrode_pool_size': len(electrode_pool),
                    })
                    all_results.append(result)
                    print(f"F1: {result['degraded_f1']:.4f} (retention: {result['f1_retention']:.1%})")
        
        # 4. Process and save results with grid-specific naming
        combined_df = pd.DataFrame(all_results)
        
        # Save raw results with grid identifier
        results_filename = f"random_electrode_disconnection_{electrode_grid_constraint}_grid_results.csv"
        results_path = output_dir / results_filename
        output_dir.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(results_path, index=False)
        print(f"\n💾 Saved {electrode_grid_constraint} grid results: {results_path}")
        
        # 5. Create comprehensive summary analysis
        self._create_electrode_degradation_summary(combined_df, output_dir, eval_datasets, electrode_grid_constraint)
        
        print(f"\n✅ {electrode_grid_constraint.upper()} grid electrode degradation analysis complete!")
        print(f"📁 Results saved to: {output_dir}")

    def _load_model_and_dataloaders(self, experiment: Dict, device: torch.device, dataset_cache_path: str):
        """Load trained model and dataset from pickle file."""
        print("🤖 Loading model and dataloaders...")
        
        # Load model using same pattern as marginal effects
        config = experiment["hyperparameters"]
        
        # Create model with same architecture
        model = create_vad_model(
            model_type=config["model_type"],
            nb_layer=config["model_nb_layer"],
            nb_hidden_units=config["model_nb_hidden_units"],
            nb_electrodes=config["model_nb_electrodes"],
            nb_input_features=config["model_nb_input_features"],
            reducer_layers=config["model_reducer_layers"],
            reducer_dims=config["model_reducer_dims"],
            dropout=config["model_dropout"],
        )
        
        # Load trained weights with torch
        model_path = Path(experiment["final_model_path"])
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        
        print(f"✅ Model loaded from: {model_path}")
        
        # Always load dataset from pickle file
        print(f"📦 Loading dataset from pickle: {dataset_cache_path}")
        import pickle
        with open(dataset_cache_path, 'rb') as f:
            study_dataset_cache = pickle.load(f)
        
        # Create minimal dataset object without triggering gen_dataset()
        dataset = object.__new__(SyllableRepetitionTaskDataSet)
        dataset.feature_type = config["feature_type"]
        dataset.transform = None
        dataset.target_transform = None
        dataset.permute_labels = False
        dataset.permutation_seed = 42
        dataset.study_dataset_cache = study_dataset_cache
        dataset.session_metadata = study_dataset_cache["session_metadata"]
        dataset.samples = study_dataset_cache["samples"]
        dataset.labels = study_dataset_cache["labels"]
        dataset.trial_metadata = study_dataset_cache["trial_metadata"]
        
        # Create all dataloaders
        dataloaders = create_dataloaders(
            study_dataset=dataset,
            batch_size=config["batch_size"],
            shuffle=False,  # Deterministic for analysis
        )
        
        print(f"✅ Loaded dataloaders: {list(dataloaders.keys())}")
        return model, dataloaders

    def run_systematic_electrode_degradation(
        self,
        experiment_id: str,
        dataset_cache_path: str = None,
        removal_strategy: str = "distance_based",
        reference_point: str = "ventral_center",
        device: torch.device = None,
        start_electrodes: int = 128,
        end_electrodes: int = 1,
        step_size: int = 8,
        eval_datasets: List[str] = None,
        electrode_grid_constraint: str = "all",
        random_seed: int = 42,
    ) -> None:
        """
        Run systematic electrode degradation analysis with distance-based removal ordering.
        
        Unlike run_cross_dataset_electrode_degradation which uses Monte Carlo sampling,
        this method uses deterministic electrode sequences based on spatial distance
        from a reference point.
        
        Args:
            experiment_id: Experiment to analyze
            dataset_cache_path: Optional path to dataset cache
            removal_strategy: Strategy for electrode removal ("distance_based")
            reference_point: Reference point for distance calculation ("ventral_center")
            device: Computing device
            start_electrodes: Number of electrodes to start with
            end_electrodes: Number of electrodes to end with  
            step_size: Step size for electrode count reduction
            eval_datasets: List of datasets to evaluate on
            electrode_grid_constraint: Grid constraint ("all", "ventral", "dorsal")
            random_seed: Random seed for reproducibility
        """
        # Set random seed for reproducibility
        np.random.seed(random_seed)
        
        # Default to all evaluation datasets if not specified
        if eval_datasets is None:
            eval_datasets = ["test", "validation", "online_1", "online_2", "online_3"]
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"🌊 SYSTEMATIC Degradation Analysis for: {experiment_id}")
        print(f"🔌 Grid constraint: {electrode_grid_constraint}")
        print(f"🔌 Range: {start_electrodes} → {end_electrodes} electrodes zeroed (step: {step_size})")
        print(f"📐 Removal strategy: {removal_strategy} (reference: {reference_point})")
        print(f"📊 Datasets: {eval_datasets}")
        print(f"💻 Device: {device}")
        
        # Load experiment metadata, model, and dataloaders
        print("🤖 Loading model and dataloaders...")
        experiment = self._load_experiment_metadata(experiment_id)
        model, all_dataloaders = self._load_model_and_dataloaders(
            experiment, device, dataset_cache_path
        )
        
        # Initialize analyzer with baseline metrics (output in reference point subfolder)
        output_dir = self.models_dir / experiment_id / "random_electrode_disconnect" / reference_point
        analyzer = MarginalEffectsAnalyzer(
            output_dir=output_dir,
            feature_type=experiment['hyperparameters']['feature_type']
        )
        analyzer.baseline_threshold = experiment['baseline_metrics']['threshold']
        analyzer.baseline_metrics = experiment['baseline_metrics']
        
        # Generate systematic electrode removal sequences
        electrode_sequences = analyzer._generate_systematic_electrode_sequences(
            removal_strategy=removal_strategy,
            reference_point=reference_point,
            start_electrodes=start_electrodes,
            end_electrodes=end_electrodes,
            step_size=step_size,
            electrode_grid_constraint=electrode_grid_constraint,
        )
        
        # Calculate expected evaluations
        expected_evals = len(electrode_sequences) * len(eval_datasets)
        print(f"🧮 Expected evaluations: {len(electrode_sequences)} levels × 1 systematic sample × {len(eval_datasets)} datasets = {expected_evals}")
        
        all_results = []
        
        # Systematic evaluation loop
        for sequence_idx, (electrode_count, electrodes_to_remove) in enumerate(electrode_sequences):
            print(f"\n🔌 TESTING: {electrode_count} electrodes zeroed ({electrode_grid_constraint} grid)")
            print(f"   Systematic sequence: removing electrodes {electrodes_to_remove[:5]}..." + 
                  (f" + {len(electrodes_to_remove)-5} more" if len(electrodes_to_remove) > 5 else ""))
            
            for dataset_name in eval_datasets:
                test_dataset = analyzer._extract_dataloader_trials(all_dataloaders[dataset_name])
                
                # Use encapsulated evaluation method
                result = analyzer._evaluate_electrode_disconnection(
                    model, test_dataset, electrodes_to_remove, device,
                    experiment['hyperparameters']['normalization_method'],
                    disconnection_method=disconnection_method,
                    noise_std=noise_std,
                )
                
                # Add systematic-specific metadata
                result.update({
                    'dataset_name': dataset_name,
                    'n_electrodes_zeroed': electrode_count,
                    'removal_strategy': removal_strategy,
                    'reference_point': reference_point,
                    'sequence_id': f"{removal_strategy}_{electrode_count}",
                    'electrode_grid_constraint': electrode_grid_constraint,
                    'electrode_pool_size': len(analyzer._get_electrode_pools()[electrode_grid_constraint]),
                })
                all_results.append(result)
                
                # Progress reporting
                retention_pct = result['f1_retention'] * 100
                print(f"     📊 Evaluating on {dataset_name}... F1: {result['degraded_f1']:.4f} (retention: {retention_pct:.1f}%)")
        
        # Save results with systematic-specific filename in reference point subfolder
        results_df = pd.DataFrame(all_results)
        output_dir = Path(experiment['experiment_dir']) / "electrode_degradation" / reference_point
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results
        results_file = output_dir / f"systematic_electrode_degradation_{removal_strategy}_{electrode_grid_constraint}_grid_results.csv"
        results_df.to_csv(results_file, index=False)
        print(f"💾 Saved systematic {electrode_grid_constraint} grid results: {results_file}")
        
        # Create summary analysis
        self._create_systematic_degradation_summary(
            results_df, output_dir, eval_datasets, electrode_grid_constraint, removal_strategy
        )
        
        print(f"✅ Systematic {electrode_grid_constraint} grid electrode degradation analysis complete!")
        print(f"📁 Results saved to: {output_dir}")

    def _create_systematic_degradation_summary(self, results_df: pd.DataFrame, output_dir: Path, 
                                               eval_datasets: List[str], electrode_grid_constraint: str, 
                                               removal_strategy: str):
        """Create summary analysis for systematic electrode degradation results."""
        print("📊 Creating systematic electrode degradation summary analysis...")
        
        # Create summary table by dataset and electrode count (no Monte Carlo aggregation needed)
        summary_data = []
        for dataset_name in eval_datasets:
            dataset_results = results_df[results_df['dataset_name'] == dataset_name]
            if len(dataset_results) == 0:
                continue
                
            for _, row in dataset_results.iterrows():
                summary_data.append({
                    'dataset_name': dataset_name,
                    'n_electrodes_zeroed': row['n_electrodes_zeroed'],
                    'f1_retention': row['f1_retention'],
                    'degraded_f1': row['degraded_f1'],
                    'f1_drop': row['f1_drop'],
                    'baseline_f1': row['baseline_f1'],
                    'features_affected_count': row['features_affected_count'],
                    'removal_strategy': removal_strategy,
                    'electrode_grid_constraint': electrode_grid_constraint,
                })
        
        summary_df = pd.DataFrame(summary_data)
        if len(summary_df) == 0:
            print("⚠️ No data for summary analysis")
            return
        
        # Set multi-index for analysis
        summary_df = summary_df.set_index(['dataset_name', 'n_electrodes_zeroed']).sort_index()
        
        # Save summary
        summary_file = output_dir / f"systematic_electrode_degradation_{removal_strategy}_{electrode_grid_constraint}_summary.csv"
        summary_df.to_csv(summary_file)
        print(f"📊 Saved summary: {summary_file}")
        
        # Key findings analysis  
        print(f"\n🔍 {electrode_grid_constraint.upper()} GRID SYSTEMATIC KEY FINDINGS:")
        
        for dataset_name in eval_datasets:
            if dataset_name not in summary_df.index.get_level_values(0):
                continue
            
            dataset_summary = summary_df.loc[dataset_name]
            
            # Spatial gradient analysis
            electrode_counts = sorted(dataset_summary.index)
            retentions = [dataset_summary.loc[count]['f1_retention'] for count in electrode_counts]
            
            # Check for smooth vs abrupt changes
            retention_changes = np.diff(retentions)
            max_change = np.max(np.abs(retention_changes)) if len(retention_changes) > 0 else 0
            
            print(f"\n   📊 DATASET: {dataset_name}")
            if max_change > 0.2:  # 20% jump indicates abrupt change
                print(f"      🏔️ ABRUPT SPATIAL TRANSITION detected!")
                print(f"         Maximum retention change: {max_change:.1%}")
            else:
                print(f"      📈 SMOOTH SPATIAL GRADIENT detected")
                print(f"         Maximum retention change: {max_change:.1%}")
            
            print(f"      📈 Best retention: {max(retentions):.1%}")
            print(f"      📉 Worst retention: {min(retentions):.1%}")
            print(f"      📊 Total range: {max(retentions) - min(retentions):.1%}")

    def _create_electrode_degradation_summary(self, results_df: pd.DataFrame, output_dir: Path, eval_datasets: List[str], electrode_grid_constraint: str):
        """Create comprehensive summary analysis of electrode degradation results."""
        print("📊 Creating electrode degradation summary analysis...")
        
        # Create summary table BY DATASET
        summary_df = (
            results_df.groupby(["dataset_name", "n_electrodes_zeroed"])
            .agg({
                "f1_retention": ["mean", "std", "min", "max"],
                "f1_drop": ["mean", "std"],
                "degraded_f1": ["mean", "std"],
            })
            .round(4)
        )
        
        # Flatten column names
        summary_df.columns = [
            "f1_retention_mean",
            "f1_retention_std", 
            "f1_retention_min",
            "f1_retention_max",
            "f1_drop_mean",
            "f1_drop_std",
            "degraded_f1_mean",
            "degraded_f1_std",
        ]
        
        # Save cross-dataset summary
        summary_path = output_dir / f"random_electrode_disconnection_{electrode_grid_constraint}_summary.csv"
        summary_df.to_csv(summary_path)
        print(f"📊 Saved summary: {summary_path}")
        
        # Print key findings PER DATASET
        print(f"\n🔍 {electrode_grid_constraint.upper()} GRID ELECTRODE-COUNT-OUTER KEY FINDINGS:")
        
        for dataset_name in eval_datasets:
            if dataset_name not in summary_df.index.get_level_values(0):
                continue
                
            print(f"\n   📊 DATASET: {dataset_name}")
            dataset_summary = summary_df.loc[dataset_name]
            
            cliff_threshold = 0.9
            robust_points = dataset_summary[dataset_summary["f1_retention_mean"] >= cliff_threshold]
            degraded_points = dataset_summary[dataset_summary["f1_retention_mean"] < cliff_threshold]
            
            if len(robust_points) > 0 and len(degraded_points) > 0:
                max_robust = robust_points.index.min()
                min_degraded = degraded_points.index.max()
                print(f"      🏔️  ROBUSTNESS CLIFF detected!")
                print(f"         Robust up to: {max_robust} electrodes zeroed ({dataset_summary.loc[max_robust, 'f1_retention_mean']:.1%} retention)")
                print(f"         Degraded from: {min_degraded} electrodes zeroed ({dataset_summary.loc[min_degraded, 'f1_retention_mean']:.1%} retention)")
            else:
                print(f"      🤔 No clear robustness cliff detected in {dataset_name}")
            
            print(f"      📈 Best retention: {dataset_summary['f1_retention_mean'].max():.1%}")
            print(f"      📉 Worst retention: {dataset_summary['f1_retention_mean'].min():.1%}")
            print(f"      📊 Drop range: {(dataset_summary['f1_retention_mean'].max() - dataset_summary['f1_retention_mean'].min()):.1%}")
        
        # Overall cross-dataset comparison
        print(f"\n🌐 CROSS-DATASET COMPARISON ({electrode_grid_constraint.upper()} Grid Electrode-Count-Outer):")
        dataset_performance = results_df.groupby("dataset_name")["f1_retention"].mean()
        print("   Average F1 retention by dataset:")
        for dataset_name in eval_datasets:
            if dataset_name in dataset_performance.index:
                avg_retention = dataset_performance[dataset_name]
                print(f"      {dataset_name}: {avg_retention:.1%}")
        
        # Check robustness cliff consistency across datasets
        cliff_consistency = []
        for dataset_name in eval_datasets:
            if dataset_name not in summary_df.index.get_level_values(0):
                continue
            dataset_summary = summary_df.loc[dataset_name]
            cliff_electrodes = dataset_summary[dataset_summary["f1_retention_mean"] < 0.9]
            if len(cliff_electrodes) > 0:
                cliff_start = cliff_electrodes.index.max()
                cliff_consistency.append(cliff_start)
        
        if len(cliff_consistency) > 0:
            print("   🎯 Cliff consistency across datasets:")
            print(f"      Cliff starts: {cliff_consistency}")
            print(f"      Mean cliff start: {np.mean(cliff_consistency):.1f} ± {np.std(cliff_consistency):.1f} electrodes")
            if np.std(cliff_consistency) < 10:
                print("      ✅ ROBUST PATTERN: Cliff location highly consistent across datasets!")
            else:
                print("      ⚠️  Variable pattern: Cliff location varies across datasets")

    def run_systematic_electrode_disconnection(
        self,
        experiment_id: str,
        dataset_cache_path: str = None,
        device: torch.device = None,
        start_electrode: int = 1,
        end_electrode: int = 128,
        step_size: int = 1,
        eval_datasets: List[str] = None,
        grid_size: int = 3,
        grid_stride: int = 3,
        disconnection_method: str = "zero",
        noise_std: float = 1.0,
        enable_visualization: bool = False,
        visualization_output_dir: str = None,
        log_disconnection_details: bool = False,
    ) -> None:
        """
        Run systematic sequential electrode disconnection analysis for correlation matrix features.
        
        Tests VAD model robustness by sequentially disconnecting individual electrodes
        and measuring performance impact. For correlation matrix features, disconnecting
        electrode N means zeroing ALL correlation pairs involving electrode N.
        
        RESEARCH APPROACH:
        - Sequential disconnection: Test each electrode individually (1, 9, 17, ...)
        - Single electrode focus: Disconnect ONE electrode while keeping all others ON
        - Correlation disconnection: Zero all pairs (N,1), (N,2), ..., (N,128) and (1,N), (2,N), ..., (128,N)
        - Performance impact measurement: F1 score retention per electrode
        
        Args:
            experiment_id: ID of trained experiment to analyze
            dataset_cache_path: Path to specific cached dataset (optional)
            device: Computing device
            start_electrode: First electrode to test (default: 1)
            end_electrode: Last electrode to test (default: 128)
            step_size: Step size for electrode progression (default: 1)
            eval_datasets: List of dataset names to evaluate (default: test + validation + online)
        """
        device = device or self._get_default_device()
        eval_datasets = eval_datasets or ["test", "validation", "online_1", "online_2", "online_3"]
        
        print(f"🔌 SYSTEMATIC SEQUENTIAL ELECTRODE DISCONNECTION for: {experiment_id}")
        print(f"🎯 Electrode range: {start_electrode} → {end_electrode} (step: {step_size})")
        print(f"📊 Datasets: {eval_datasets}")
        print(f"💻 Device: {device}")
        print(f"🔗 Feature type: Correlation matrix (disconnection affects all correlation pairs)")

        # 1. Load experiment metadata and model
        experiment = self._load_experiment_metadata(experiment_id)
        model, all_dataloaders = self._load_model_and_dataloaders(experiment, device, dataset_cache_path)
        
        # 2. Initialize analyzer with noise-specific output directory
        if disconnection_method == "gaussian_noise":
            output_dir = self.models_dir / experiment_id / f"systematic_electrode_disconnection_noise_std{noise_std}"
        else:
            output_dir = self.models_dir / experiment_id / "systematic_electrode_disconnection"
        
        analyzer = MarginalEffectsAnalyzer(
            output_dir=output_dir,
            feature_type="correlation_matrix"
        )
        
        # Initialize baseline metrics 
        analyzer.baseline_threshold = experiment['baseline_metrics']['threshold']
        analyzer.baseline_metrics = experiment['baseline_metrics']
        
        # 3. Calculate expected evaluations
        electrode_range = list(range(start_electrode, end_electrode + 1, step_size))
        total_tests = len(electrode_range) * len(eval_datasets)
        print(f"🧮 Expected evaluations: {len(electrode_range)} electrodes × {len(eval_datasets)} datasets = {total_tests}")
        print(f"🔌 Electrodes to test: {electrode_range[:5]}...{electrode_range[-5:]} ({len(electrode_range)} total)")
        
        all_results = []
        test_count = 0
        
        # 4. SEQUENTIAL ELECTRODE DISCONNECTION LOOP
        for electrode_id in electrode_range:
            print(f"\n🔌 TESTING: Electrode {electrode_id} disconnected")
            print(f"   🔗 Will zero ALL correlation pairs involving electrode {electrode_id}")
            
            # Disconnect this single electrode (set correlation pairs to zero)
            electrodes_to_zero = [electrode_id]
            
            # Test across all datasets with this electrode disconnected
            for dataset_name in eval_datasets:
                test_count += 1
                print(f"   📊 Dataset {dataset_name} ({test_count}/{total_tests})...", end=" ")
                
                # Convert dataloader to dataset format for analyzer (reuse existing method)
                test_dataset = analyzer._extract_dataloader_trials(all_dataloaders[dataset_name])
                
                # Use existing encapsulated method that handles correlation disconnection and evaluation
                result = analyzer._evaluate_electrode_disconnection(
                    model, test_dataset, electrodes_to_zero, device,
                    experiment['hyperparameters']['normalization_method'],
                    grid_size=grid_size,
                    grid_stride=grid_stride,
                    disconnection_method=disconnection_method,
                    noise_std=noise_std,
                    enable_visualization=enable_visualization,
                    visualization_output_dir=visualization_output_dir,
                    log_disconnection_details=log_disconnection_details,
                )
                
                # Store result with electrode-specific metadata
                result.update({
                    'electrode_disconnected': electrode_id,
                    'dataset_name': dataset_name,
                    'analysis_type': 'systematic_sequential',
                })
                all_results.append(result)
                print(f"F1: {result['degraded_f1']:.4f} (retention: {result['f1_retention']:.1%})")
        
        # 5. Process and save results
        results_df = pd.DataFrame(all_results)
        
        # Add metadata columns for comprehensive analysis
        results_df['experiment_id'] = experiment_id
        results_df['label_condition'] = 'permuted' if 'permuted' in dataset_cache_path.lower() else 'correct'
        
        # Save detailed results
        import os
        os.makedirs(output_dir, exist_ok=True)
        detailed_filename = f"systematic_electrode_disconnection_{grid_size}_detailed.csv"
        detailed_path = output_dir / detailed_filename
        results_df.to_csv(detailed_path, index=False)
        print(f"\n💾 Saved detailed results: {detailed_path}")
        
        # 6. Generate summary statistics per electrode
        electrode_summary = []
        for electrode_id in electrode_range:
            electrode_results = results_df[results_df['electrode_disconnected'] == electrode_id]
            if len(electrode_results) > 0:
                stats = {
                    'electrode_id': electrode_id,
                    'mean_f1_retention': electrode_results['f1_retention'].mean(),
                    'std_f1_retention': electrode_results['f1_retention'].std(),
                    'min_f1_retention': electrode_results['f1_retention'].min(),
                    'max_f1_retention': electrode_results['f1_retention'].max(),
                    'most_impacted_dataset': electrode_results.loc[electrode_results['f1_retention'].idxmin(), 'dataset_name'],
                    'least_impacted_dataset': electrode_results.loc[electrode_results['f1_retention'].idxmax(), 'dataset_name'],
                }
                electrode_summary.append(stats)
        
        summary_df = pd.DataFrame(electrode_summary)
        summary_df = summary_df.sort_values('mean_f1_retention')  # Sort by criticality (lowest retention first)
        
        summary_filename = f"systematic_electrode_disconnection_{grid_size}_summary.csv"
        summary_path = output_dir / summary_filename
        summary_df.to_csv(summary_path, index=False)
        print(f"💾 Saved electrode summary: {summary_path}")
        
        # 7. Print key findings - most critical electrodes
        print("\n🔍 MOST CRITICAL ELECTRODES for correlation features (lowest F1 retention when disconnected):")
        top_critical = summary_df.head(10)
        for _, row in top_critical.iterrows():
            print(f"   Electrode {row['electrode_id']}: F1 retention = {row['mean_f1_retention']:.1%} ± {row['std_f1_retention']:.1%}")
            
        print("\n🔍 LEAST CRITICAL ELECTRODES for correlation features (highest F1 retention when disconnected):")
        least_critical = summary_df.tail(5)
        for _, row in least_critical.iterrows():
            print(f"   Electrode {row['electrode_id']}: F1 retention = {row['mean_f1_retention']:.1%} ± {row['std_f1_retention']:.1%}")

        return summary_df

    def _get_electrode_pools(self) -> Dict[str, List[int]]:
        """
        Get electrode pools for spatial constraint experiments.
        
        Returns:
            Dictionary mapping grid names to electrode ID lists
        """
        return {
            "all": list(range(1, 129)),      # All electrodes 1-128
            "dorsal": list(range(65, 129)),  # Dorsal grid 65-128 
            "ventral": list(range(1, 65)),   # Ventral grid 1-64
        }
