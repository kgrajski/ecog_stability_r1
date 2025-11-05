"""
Marginal Effects Analysis for VAD Models

Implements bootstrap permutation testing to quantify the marginal effect of each
input feature on VAD performance (F1-score). Uses a feature-agnostic approach
that works with both envelope features (128D) and correlation matrix features (8128D).

This approach directly measures performance impact rather than gradient sensitivity,
providing a more robust assessment of feature importance for the VAD task.

Author: kag
Created: 2025-01-27
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.models.exp2.training_utils import normalize_ecog_data
from src.models.exp2.vad_evaluator import create_vad_evaluator
from src.models.exp2.electrode_utils import CorrelationElectrodeMapper


class MarginalEffectsAnalyzer:
    """
    Bootstrap permutation analysis for quantifying marginal effects of input features
    on VAD model performance.
    """

    def __init__(self, output_dir: Path, feature_type: str = "correlation_matrix"):
        """
        Initialize marginal effects analyzer.

        Args:
            output_dir: Directory to save analysis results
            feature_type: "correlation_matrix" (8128D) or "envelope" (128D)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.feature_type = feature_type
        # Updated for exp2: ventral partial correlation has 2016 features
        if feature_type == "correlation_matrix":
            self.n_features = 8128  # Full Pearson correlation
        elif feature_type == "ventral_partial_correlation_matrix":
            self.n_features = 2016  # Ventral partial correlation
        else:
            self.n_features = 128  # Envelope features

        # Add electrode mapper for correlation features
        if feature_type in ["correlation_matrix", "ventral_partial_correlation_matrix"]:
            self.electrode_mapper = CorrelationElectrodeMapper()

        # Baseline metrics loaded from database (set during analysis)
        self.baseline_threshold = None
        self.baseline_metrics = None

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def run_bootstrap_analysis(
        self,
        model: torch.nn.Module,
        test_dataloader: torch.utils.data.DataLoader,
        baseline_metrics: Dict[str, float],
        n_bootstrap: int = 10,
        device: str = "cpu",
        normalization_method: str = "none",  # Data already Fisher Z-transformed at ETL stage
        analysis_mode: str = "feature",
        debug_electrode_ids: List[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run complete bootstrap marginal effects analysis on TEST SET ONLY.

        This follows the same methodology as threshold finding: use test set to
        determine feature importance, then apply selection to validation/online.

        Args:
            model: Trained VAD model
            test_dataloader: Test set dataloader (feature selection done on test only)
            baseline_metrics: Baseline threshold and metrics from original experiment
            n_bootstrap: Number of bootstrap repetitions per feature/electrode
            device: Device for model evaluation
            normalization_method: Data normalization method
            analysis_mode: "feature" for feature-level analysis, "electrode" for electrode disconnection
            debug_electrode_ids: List of specific electrodes to test (for debugging), default tests [1-8]

        Returns:
            Tuple of (raw_results_df, summary_statistics_df)
        """
        # Store baseline metrics from consolidated data
        self.baseline_metrics = baseline_metrics
        self.baseline_threshold = baseline_metrics["threshold"]

        self.logger.info("🔬 Starting Marginal Effects Analysis")
        if analysis_mode == "feature":
            self.logger.info(
                f"   Analysis mode: Feature-level ({self.n_features} correlation features)"
            )
        elif analysis_mode == "electrode":
            electrode_list = (
                debug_electrode_ids if debug_electrode_ids else list(range(1, 9))
            )
            self.logger.info(
                f"   Analysis mode: Electrode disconnection ({len(electrode_list)} electrodes)"
            )
            self.logger.info(f"   Target electrodes: {electrode_list}")
        else:
            raise ValueError(f"Unknown analysis_mode: {analysis_mode}")

        self.logger.info(f"   Feature type: {self.feature_type}")
        self.logger.info(f"   Bootstrap repetitions: {n_bootstrap}")
        self.logger.info(f"   Baseline threshold: {self.baseline_threshold:.3f}")
        self.logger.info(f"   Baseline F1: {self.baseline_metrics['f1_score']:.4f}")

        # 1. Extract test set trials only (Phase 1: Feature Selection)
        test_dataset = self._extract_dataloader_trials(test_dataloader)
        self.logger.info(
            f"   Test dataset: {len(test_dataset)} trials (test set only for feature ranking)"
        )

        # 🎯 SMART FEATURE DETECTION: Auto-detect feature count from actual data
        # This handles cases where VentralOnlyDatasetWrapper filters 8128 → 2016 features
        if len(test_dataset) > 0:
            trial_ecog, _ = test_dataset[0]
            actual_features = trial_ecog.shape[1]
            if actual_features != self.n_features:
                print(f"🎯 Smart detection: Updating feature count from {self.n_features} to {actual_features}")
                self.n_features = actual_features
                
                # Also update electrode mapper mode for consistency
                if hasattr(self, 'electrode_mapper') and self.electrode_mapper:
                    if actual_features == 2016:
                        self.electrode_mapper.set_ventral_mode()
                        print(f"🎯 Smart detection: VENTRAL mode ({actual_features} features, 64 electrodes)")
                    elif actual_features == 8128:
                        self.electrode_mapper.set_full_mode()
                        print(f"🎯 Smart detection: FULL mode ({actual_features} features, 128 electrodes)")

        # 2. Bootstrap permutation analysis
        # Set random seed once for reproducible but varied permutations
        np.random.seed(42)  # Global seed for reproducibility
        results = []

        if analysis_mode == "feature":
            # Feature-level analysis (original approach)
            for feature_idx in tqdm(range(self.n_features), desc="Analyzing features"):
                for bootstrap_rep in range(n_bootstrap):
                    # Permute this feature across test trials only
                    permuted_dataset = self._permute_feature_bootstrap(
                        test_dataset, feature_idx
                    )

                                        # Evaluate model on permuted data
                    permuted_metrics = self._evaluate_dataset_performance(
                        model, permuted_dataset, device, normalization_method
                    )

                    # Store result
                    result = self._create_result_record(
                        feature_idx,
                        bootstrap_rep,
                        permuted_metrics,
                        len(test_dataset),
                        analysis_mode,
                    )
                    results.append(result)

                # Simple progress dump every 100 features
                if (feature_idx + 1) % 100 == 0:
                    progress_df = pd.DataFrame(results)
                    progress_file = self.output_dir / f"progress_dump_feature_{feature_idx + 1:04d}.csv"
                    progress_df.to_csv(progress_file, index=False)
                    print(f"📊 Progress dump saved: {progress_file.name} ({len(results)} records)")
                    
                    # Also save a quick summary for immediate inspection
                    if len(progress_df) > 0:
                        summary_progress = self._compute_summary_statistics(progress_df)
                        summary_file = self.output_dir / f"progress_summary_feature_{feature_idx + 1:04d}.csv"
                        summary_progress.to_csv(summary_file, index=False)
                        print(f"📈 Summary dump saved: {summary_file.name} ({len(summary_progress)} features)")

        elif analysis_mode == "electrode":
            # Electrode disconnection analysis
            electrode_list = (
                debug_electrode_ids if debug_electrode_ids else list(range(1, 9))
            )

            for electrode_id in tqdm(electrode_list, desc="Disconnecting electrodes"):
                print(f"\n🧪 TESTING ELECTRODE {electrode_id} DISCONNECTION:")

                # Test baseline (no disconnection) - only once per electrode for comparison
                if n_bootstrap > 0:  # Only if we're doing any bootstrapping
                    print(f"📊 Baseline evaluation (no disconnection):")
                    baseline_eval_metrics = self._evaluate_dataset_performance(
                        model, test_dataset, device, normalization_method
                    )
                    print(f"   🎯 Baseline F1: {baseline_eval_metrics['f1']:.4f}")

                for bootstrap_rep in range(n_bootstrap):
                    print(
                        f"\n   🔄 Bootstrap repetition {bootstrap_rep + 1}/{n_bootstrap}"
                    )

                    # Disconnect this electrode across test trials
                    disconnected_dataset = self._disconnect_electrode_list(
                        test_dataset, [electrode_id]
                    )

                                                            # Evaluate model on disconnected data
                    disconnected_metrics = self._evaluate_dataset_performance(
                        model, disconnected_dataset, device, normalization_method
                    )

                    print(f"   📉 Disconnected F1: {disconnected_metrics['f1']:.4f}")
                    print(
                        f"   🎯 F1 Delta: {self.baseline_metrics['f1_score'] - disconnected_metrics['f1']:.4f}"
                    )

                    # Store result
                    result = self._create_result_record(
                        electrode_id,
                        bootstrap_rep,
                        disconnected_metrics,
                        len(test_dataset),
                        analysis_mode,
                    )
                results.append(result)

        else:
            raise ValueError(f"Unknown analysis_mode: {analysis_mode}")

        # 3. Convert to DataFrame and return for caching
        results_df = pd.DataFrame(results)
        summary_df = self._compute_summary_statistics(results_df)

        self.logger.info("✅ Bootstrap analysis complete")
        self.logger.info(f"   Computed statistics for {len(summary_df)} features")

        return results_df, summary_df

    def _extract_dataloader_trials(
        self, dataloader: torch.utils.data.DataLoader
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Extract all trials from a single dataloader (test set only for Phase 1)."""
        trials = []

        self.logger.info(f"   Extracting test trials: {len(dataloader.dataset)} trials")

        for batch in dataloader:
            # Extract tensor data from batch dictionary
            batch_ecog = batch["samples"]  # Shape: (batch_size, seq_len, n_features)
            batch_labels = batch["labels"]  # Shape: (batch_size, seq_len)

            # Extract individual trials from batch
            for trial_idx in range(batch_ecog.size(0)):
                trial_ecog = batch_ecog[
                    trial_idx
                ].float()  # Shape: (seq_len, n_features), convert to float32
                trial_labels = batch_labels[
                    trial_idx
                ].float()  # Shape: (seq_len,), convert to float32
                trials.append((trial_ecog.clone(), trial_labels.clone()))

        return trials

    def _permute_feature_bootstrap(
        self, dataset: List[Tuple[torch.Tensor, torch.Tensor]], feature_idx: int
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Permute specified feature across all trials with bootstrap sampling.

        Args:
            dataset: List of (ecog_data, labels) tuples
            feature_idx: Index of feature to permute (0 to n_features-1)

        Returns:
            Dataset with feature_idx permuted across trials
        """
        # Use global random state (seeded once at analysis start)

        # Extract feature values across all trials and timepoints
        all_feature_values = []
        for trial_ecog, _ in dataset:
            # trial_ecog shape: (seq_len, n_features)
            feature_values = trial_ecog[:, feature_idx].numpy()  # Shape: (seq_len,)
            all_feature_values.extend(feature_values.tolist())

        # Shuffle the feature values
        np.random.shuffle(all_feature_values)

        # Redistribute shuffled values back to trials
        permuted_dataset = []
        value_idx = 0

        for trial_ecog, trial_labels in dataset:
            seq_len = trial_ecog.size(0)

            # Copy original trial
            permuted_ecog = trial_ecog.clone()

            # Replace feature_idx with shuffled values
            permuted_ecog[:, feature_idx] = torch.tensor(
                all_feature_values[value_idx : value_idx + seq_len],
                dtype=permuted_ecog.dtype,
            )

            permuted_dataset.append((permuted_ecog, trial_labels))
            value_idx += seq_len

        return permuted_dataset

    def _get_electrode_correlation_features(self, electrode_id: int) -> List[int]:
        """
        Get ALL correlation feature indices involving the specified electrode.

        FIXED: Uses correct ETL electrode ordering [65-128, 1-64]
        """
        # Use the corrected electrode mapper
        if hasattr(self, 'electrode_mapper'):
            return self.electrode_mapper.get_electrode_correlation_indices(electrode_id)
        
        # Fallback for old instances (shouldn't happen, but safe)
        mapper = CorrelationElectrodeMapper()
        return mapper.get_electrode_correlation_indices(electrode_id)

    def _disconnect_electrode_list(
        self, dataset: List[Tuple[torch.Tensor, torch.Tensor]], electrode_ids: List[int], grid_size: int = 1, 
        disconnection_method: str = "zero", noise_std: float = 1.0
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Disconnect multiple electrodes simultaneously.
        Zero out ALL correlations involving ANY electrode in the list.
        """
        
        # 🎯 SMART MODE DETECTION: Check dataset size and set mapper mode
        if len(dataset) > 0:
            trial_ecog, _ = dataset[0]
            num_features = trial_ecog.shape[1]
            
            if hasattr(self, 'electrode_mapper') and self.electrode_mapper:
                if num_features == 2016:
                    self.electrode_mapper.set_ventral_mode()
                    print(f"🎯 Smart detection: VENTRAL mode ({num_features} features, 64 electrodes)")
                elif num_features == 8128:
                    self.electrode_mapper.set_full_mode()
                    print(f"🎯 Smart detection: FULL mode ({num_features} features, 128 electrodes)")
        
        # Expand electrodes to include grid neighbors
        if (grid_size is not None) and (grid_size > 1):
            original_count = len(electrode_ids)
            electrode_ids = self._get_electrode_grid(electrode_ids, grid_size)
            expanded_count = len(electrode_ids)
            print(f"   🔲 Grid expansion ({grid_size}x{grid_size}): {original_count} → {expanded_count} electrodes")
        
        # Collect ALL feature indices from all electrodes (use set to avoid duplicates)
        all_feature_indices = set()

        for electrode_id in electrode_ids:
            electrode_features = self._get_electrode_correlation_features(electrode_id)
            all_feature_indices.update(electrode_features)

        all_feature_indices = list(all_feature_indices)

        # Start with original dataset (deep copy)
        disconnected_dataset = [
            (trial_ecog.clone(), trial_labels.clone())
            for trial_ecog, trial_labels in dataset
        ]

        # Implement the disconnection
        for trial_idx, (trial_ecog, trial_labels) in enumerate(disconnected_dataset):
            for feature_idx in all_feature_indices:
                if disconnection_method == "zero":
                    # Set all values for this correlation feature to zero using proper torch tensor operations
                    disconnected_dataset[trial_idx][0][:, feature_idx] = torch.zeros_like(disconnected_dataset[trial_idx][0][:, feature_idx])
                elif disconnection_method == "gaussian_noise":
                    # Replace with Gaussian noise N(0, noise_std)
                    noise = torch.randn_like(disconnected_dataset[trial_idx][0][:, feature_idx]) * noise_std
                    disconnected_dataset[trial_idx][0][:, feature_idx] = noise
                else:
                    raise ValueError(f"Unknown disconnection_method: {disconnection_method}. Must be 'zero' or 'gaussian_noise'.")

        # Generate a zero dataset with the same shape as the original dataset
        if 0:
            zero_dataset = [
                (torch.zeros_like(trial_ecog), trial_labels.clone())
                for trial_ecog, trial_labels in dataset
            ]
        
        return disconnected_dataset



    def _get_electrode_list_correlation_features(
        self, electrode_ids: List[int]
    ) -> List[int]:
        """
        Get ALL correlation feature indices involving ANY electrode in the list.
        Avoids duplicates using set operations.

        Args:
            electrode_ids: List of electrode IDs (1-128)

        Returns:
            List of unique feature indices for correlations involving any electrode in the list
        """
        all_feature_indices = set()

        for electrode_id in electrode_ids:
            electrode_features = self._get_electrode_correlation_features(electrode_id)
            all_feature_indices.update(electrode_features)

        return list(all_feature_indices)

    def _evaluate_dataset_performance(
        self,
        model: torch.nn.Module,
        dataset: List[Tuple[torch.Tensor, torch.Tensor]],
        device: str,
        normalization_method: str,
    ) -> Dict[str, float]:
    
        """Evaluate model performance on dataset using the same pattern as training scripts."""
        model.eval()
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch, 'use_deterministic_algorithms'):
            torch.use_deterministic_algorithms(True)

        all_predicted_probabilities = []
        all_true_labels = []

        with torch.no_grad():
            for trial_ecog, trial_labels in dataset:
                # Normalize data (same as training) - parse combined method names
                base_method, trim_percentage, power_gamma = self._parse_normalization_method(
                    normalization_method
                )

                # Build keyword arguments for normalize_ecog_data
                norm_kwargs = {"method": base_method, "trim_percentage": trim_percentage}
                if power_gamma is not None:
                    norm_kwargs["power_gamma"] = power_gamma
                
                normalized_ecog = normalize_ecog_data(
                    trial_ecog.unsqueeze(0).to(device), **norm_kwargs
                )
                normalized_ecog = (
                    normalized_ecog.squeeze(0).float()
                )  # Convert to float32

                # FIXED: Explicitly create LSTM state (same as training/generation)
                init_state = model.create_new_initial_state(
                    batch_size=1, device=device
                )

                # Forward pass with explicit state (consistent with training scripts)
                # Use normalized data instead of raw data
                trial_ecog_device = normalized_ecog
                logits, _ = model(
                    trial_ecog_device.unsqueeze(0), init_state
                )  # Add batch dimension, pass explicit state

                # Convert to probabilities (same as training scripts)
                probs = F.softmax(logits, dim=2)  # Shape: (1, seq_len, 2)
                speech_probs = probs[
                    0, :, 1
                ]  # Extract speech class (index 1), remove batch dim

                # Collect probabilities and labels (same as training scripts)
                # ✅ FIX: Force consistent precision to eliminate tiny F1 variations
                speech_probs_rounded = torch.round(speech_probs * 1e6) / 1e6  # 6 decimal precision
                all_predicted_probabilities.extend(speech_probs_rounded.cpu().numpy().tolist())
                all_true_labels.extend(trial_labels.cpu().numpy().tolist())

        # Use FIXED threshold for true marginal effects (no re-optimization)
        evaluator = create_vad_evaluator(
            config={"verbose": False}
        )  # Disable output for permutation testing
        results = evaluator._compute_core_metrics(
            true_labels=np.array(all_true_labels),
            predicted_probabilities=np.array(all_predicted_probabilities),
            threshold=self.baseline_threshold,  # Fixed threshold from original experiment
        )

        # Extract metrics from core metrics (keys should always exist)
        return {
            "f1": results["f1_score"],
            "precision": results["precision"],
            "recall": results["recall"],
            "accuracy": results["accuracy"],
        }

    def _create_result_record(
        self,
        item_id: int,
        bootstrap_rep: int,
        permuted_metrics: Dict[str, float],
        n_trials: int,
        analysis_mode: str = "feature",
    ) -> Dict[str, Any]:
        """Create a single result record using real baseline metrics from database."""
        # Use real baseline metrics from database
        baseline_f1 = self.baseline_metrics["f1_score"]
        baseline_precision = self.baseline_metrics["precision"]
        baseline_recall = self.baseline_metrics["recall"]

        # Compute marginal effects (absolute difference)
        f1_marginal_effect = baseline_f1 - permuted_metrics["f1"]
        precision_marginal_effect = baseline_precision - permuted_metrics["precision"]
        recall_marginal_effect = baseline_recall - permuted_metrics["recall"]

        # Create common record structure
        record = {
            "bootstrap_rep": bootstrap_rep,
            "feature_type": self.feature_type,
            # Baseline metrics (real from database)
            "baseline_f1": baseline_f1,
            "baseline_precision": baseline_precision,
            "baseline_recall": baseline_recall,
            # Permuted metrics
            "permuted_f1": permuted_metrics["f1"],
            "permuted_precision": permuted_metrics["precision"],
            "permuted_recall": permuted_metrics["recall"],
            # Marginal effects (absolute difference)
            "f1_marginal_effect": f1_marginal_effect,
            "precision_marginal_effect": precision_marginal_effect,
            "recall_marginal_effect": recall_marginal_effect,
            # Metadata
            "n_trials_analyzed": n_trials,
            "timestamp": datetime.now().isoformat(),
        }

        # Add mode-specific identifiers
        if analysis_mode == "feature":
            record.update(
                {
                    "feature_idx": item_id,
                    "electrode_pair": self._get_electrode_pair_label(item_id),
                }
            )
        elif analysis_mode == "electrode":
            record.update(
                {
                    "electrode_id": item_id,
                    "electrode_label": f"Electrode_{item_id}",
                }
            )

        return record

    def _get_electrode_pair_label(self, feature_idx: int) -> str:
        """Get human-readable label for feature."""
        if self.feature_type in ["correlation_matrix", "ventral_partial_correlation_matrix"]:
            # Convert correlation index back to electrode pair
            electrode_pair = self._correlation_index_to_electrode_pair(feature_idx)
            return f"({electrode_pair[0]},{electrode_pair[1]})"
        else:  # envelope
            return f"electrode_{feature_idx}"

    def _correlation_index_to_electrode_pair(
        self, correlation_idx: int
    ) -> Tuple[int, int]:
        """
        Convert correlation matrix index back to electrode pair.

        For ventral_partial_correlation_matrix: 64 electrodes, 64*63/2 = 2016 correlations
        For correlation_matrix: 128 electrodes, 128*127/2 = 8128 correlations
        Returns 1-based electrode IDs.
        """
        if self.feature_type == "ventral_partial_correlation_matrix":
            # Ventral-only: 64 electrodes (1-64), 2016 features
            count = 0
            for i in range(64):
                for j in range(i):
                    if count == correlation_idx:
                        # Convert from 0-based matrix indices to 1-based electrode IDs
                        electrode_i = i + 1
                        electrode_j = j + 1
                        return (electrode_i, electrode_j)
                    count += 1
            raise ValueError(f"Invalid ventral correlation index: {correlation_idx} (max: 2015)")
        
        else:
            # Original full correlation matrix: 128 electrodes, 8128 features
            count = 0
            for i in range(128):
                for j in range(i):
                    if count == correlation_idx:
                        # Convert from 0-based matrix indices to 1-based electrode IDs
                        electrode_i = i + 1
                        electrode_j = j + 1
                        return (electrode_i, electrode_j)
                    count += 1
            raise ValueError(f"Invalid correlation index: {correlation_idx}")

    def _compute_summary_statistics(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Compute bootstrap summary statistics for each item (feature or electrode)."""
        # Detect analysis mode based on columns present
        if "feature_idx" in results_df.columns:
            # Feature-level analysis
            group_col = "feature_idx"
            label_col = "electrode_pair"
        elif "electrode_id" in results_df.columns:
            # Electrode-level analysis
            group_col = "electrode_id"
            label_col = "electrode_label"
        else:
            raise ValueError("Results dataframe missing expected identifier columns")

        summary = (
            results_df.groupby(group_col)
            .agg(
                {
                    "f1_marginal_effect": ["mean", "std", "count"],
                    "precision_marginal_effect": ["mean", "std"],
                    "recall_marginal_effect": ["mean", "std"],
                    label_col: "first",  # Same for all bootstrap reps
                }
            )
            .round(6)
        )

        # Flatten column names
        summary.columns = [
            "f1_marginal_effect_mean",
            "f1_marginal_effect_std",
            "n_bootstrap",
            "precision_marginal_effect_mean",
            "precision_marginal_effect_std",
            "recall_marginal_effect_mean",
            "recall_marginal_effect_std",
            label_col,  # "electrode_pair" or "electrode_label" based on mode
        ]

        # Confidence intervals (assuming normal distribution)
        summary["f1_marginal_effect_ci_lower"] = summary[
            "f1_marginal_effect_mean"
        ] - 1.96 * summary["f1_marginal_effect_std"] / np.sqrt(summary["n_bootstrap"])
        summary["f1_marginal_effect_ci_upper"] = summary[
            "f1_marginal_effect_mean"
        ] + 1.96 * summary["f1_marginal_effect_std"] / np.sqrt(summary["n_bootstrap"])

        # Rank by mean F1 marginal effect (largest impact first)
        summary = summary.sort_values(
            "f1_marginal_effect_mean", ascending=False
        ).reset_index()
        summary["importance_rank"] = range(1, len(summary) + 1)

        return summary

    def _evaluate_electrode_disconnection(
        self,
        model: torch.nn.Module,
        dataset: List[Tuple[torch.Tensor, torch.Tensor]],
        electrodes_to_zero: List[int],
        device: str,
        normalization_method: str,
        grid_size: int = None,
        grid_stride: int = None,
        disconnection_method: str = "zero",
        noise_std: float = 1.0,
        enable_visualization: bool = False,
        visualization_output_dir: str = None,
        log_disconnection_details: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate model performance with specified electrodes disconnected.
        
        This method encapsulates the complete electrode disconnection workflow:
        1. Disconnect specified electrodes from dataset
        2. Evaluate model performance on degraded dataset  
        3. Calculate retention metrics using baseline from database
        4. Return properly structured results
        
        Args:
            model: Trained VAD model
            dataset: List of (ecog_data, labels) tuples
            electrodes_to_zero: List of electrode IDs to disconnect (1-128)
            device: Computing device
            normalization_method: Data normalization method
            
        Returns:
            Dictionary with retention metrics and feature impact statistics
        """

        # Use the new _compared_datasets method to compare the degraded dataset with the original dataset
        #degraded_metrics = self._compare_datasets(dataset, dataset, "degraded_dataset")

        # 1. Disconnect electrodes
        degraded_dataset = self._disconnect_electrode_list(dataset, electrodes_to_zero, grid_size, disconnection_method, noise_std)
        
        # 1.5. Create correlation visualization if enabled (for every electrode)
        if enable_visualization and len(electrodes_to_zero) > 0:
            try:
                from src.utils.disconnection_visualization import log_disconnection_details, create_correlation_disconnection_visualization
                
                # Create visualization for each electrode being disconnected
                for i, electrode_id in enumerate(electrodes_to_zero):
                    print(f"📊 Creating correlation visualization for electrode {electrode_id} ({i+1}/{len(electrodes_to_zero)})")
                    
                    # Log detailed disconnection information
                    if log_disconnection_details:
                        affected_electrodes = self._get_electrode_grid([electrode_id], grid_size)
                        feature_indices = []
                        for eid in affected_electrodes:
                            feature_indices.extend(self._get_electrode_correlation_features(eid))
                        
                        log_disconnection_details(
                            electrode_id, grid_size, disconnection_method, noise_std,
                            affected_electrodes, feature_indices
                        )
                    
                    # Create correlation visualization for this electrode
                    create_correlation_disconnection_visualization(
                        dataset, degraded_dataset, electrode_id, grid_size,
                        disconnection_method, noise_std, trial_idx=0,
                        output_dir=visualization_output_dir, experiment_type="exp2"
                    )
            except Exception as e:
                print(f"⚠️  Correlation visualization failed: {str(e)}")

        # Use the new _compared_datasets method to compare the degraded dataset with the original dataset
        #degraded_metrics = self._compare_datasets(dataset, degraded_dataset, "degraded_dataset")
        
        # 2. Evaluate model performance
        degraded_metrics = self._evaluate_dataset_performance(
            model, degraded_dataset, device, normalization_method
        )
        
        # 3. Calculate retention metrics using baseline from database
        baseline_f1 = self.baseline_metrics["f1_score"]
        baseline_precision = self.baseline_metrics["precision"]
        baseline_recall = self.baseline_metrics["recall"] 
        baseline_accuracy = self.baseline_metrics["accuracy"]
        
        f1_retention = degraded_metrics["f1"] / baseline_f1
        f1_drop = baseline_f1 - degraded_metrics["f1"]
        
        # Calculate retention for all metrics
        precision_retention = degraded_metrics["precision"] / baseline_precision if baseline_precision > 0 else 0
        recall_retention = degraded_metrics["recall"] / baseline_recall if baseline_recall > 0 else 0
        accuracy_retention = degraded_metrics["accuracy"] / baseline_accuracy if baseline_accuracy > 0 else 0
        
        # 4. Calculate feature impact (correlation features affected)
        features_affected = len(self._get_electrode_list_correlation_features(electrodes_to_zero))

        # 5. Do some cleanup
        del degraded_dataset
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        
        # 5. Return structured results with all metrics
        return {
            'f1_retention': f1_retention,
            'degraded_f1': degraded_metrics["f1"],
            'degraded_precision': degraded_metrics["precision"],
            'degraded_recall': degraded_metrics["recall"],
            'degraded_accuracy': degraded_metrics["accuracy"],
            'f1_drop': f1_drop,
            'baseline_f1': baseline_f1,
            'baseline_precision': baseline_precision,
            'baseline_recall': baseline_recall,
            'baseline_accuracy': baseline_accuracy,
            'precision_retention': precision_retention,
            'recall_retention': recall_retention,
            'accuracy_retention': accuracy_retention,
            'features_affected_count': features_affected,
            'electrodes_zeroed': electrodes_to_zero,
        }

    def _create_distribution_plots(self, ranked_df: pd.DataFrame):
        """Create histogram of marginal effects distribution across ALL features."""
        import matplotlib.pyplot as plt
        import plotly.graph_objects as go
        import seaborn as sns
        from plotly.subplots import make_subplots

        from src.visualization.professional_theme import ProfessionalTheme

        self.logger.info("📊 Creating marginal effects distribution plots...")

        # Calculate statistics once
        mean_effect = ranked_df["mean_marginal_effect"].mean()
        median_effect = ranked_df["mean_marginal_effect"].median()
        sorted_effects = ranked_df["mean_marginal_effect"].sort_values(ascending=False)
        n_features = len(sorted_effects)

        # ✅ 1. Create matplotlib version with white background  
        plt.rcParams.update({'figure.facecolor': 'white',
                             'axes.facecolor': 'white',
                             'savefig.facecolor': 'white'})
        plt.style.use("default")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor='white')
        
        # Ensure white background for both subplots
        ax1.set_facecolor('white')
        ax2.set_facecolor('white')

        # Plot 1: Histogram of marginal effects
        ax1.hist(
            ranked_df["mean_marginal_effect"],
            bins=50,
            alpha=0.7,
            color="steelblue",
            edgecolor="black",
        )
        ax1.set_xlabel("Mean Marginal Effect")
        ax1.set_ylabel("Number of Features")
        ax1.set_title(
            f"Distribution of Marginal Effects\n({len(ranked_df)} {self.feature_type} features)"
        )
        ax1.grid(True, alpha=0.3)

        # Add statistics to the plot - check if they're far enough apart to avoid overlap
        if abs(mean_effect - median_effect) > 0.0001:  # Only show both if they don't overlap
            ax1.axvline(
                mean_effect, color="red", linestyle="--", label=f"Mean: {mean_effect:.4f}"
            )
            ax1.axvline(
                median_effect,
                color="orange", 
                linestyle="--",
                label=f"Median: {median_effect:.4f}",
            )
            ax1.legend()
        else:
            # Only show mean if they would overlap
            ax1.axvline(
                mean_effect, color="red", linestyle="--", label=f"Mean: {mean_effect:.4f}"
            )
            ax1.legend()

        # Plot 2: Cumulative distribution (shows concentration)
        ax2.plot(
            range(len(sorted_effects)), sorted_effects, color="steelblue", linewidth=2
        )
        ax2.set_xlabel("Feature Rank")
        ax2.set_ylabel("Mean Marginal Effect")
        ax2.set_title("Ranked Feature Importance\n(Shows concentration vs uniformity)")
        ax2.grid(True, alpha=0.3)

        # Add percentile markers
        for pct in [0.01, 0.05, 0.10, 0.25]:  # Top 1%, 5%, 10%, 25%
            idx = int(pct * n_features)
            if idx < n_features:
                ax2.axvline(idx, color="red", alpha=0.5, linestyle=":")
                ax2.text(
                    idx,
                    sorted_effects.iloc[idx],
                    f"Top {pct*100:.0f}%",
                    rotation=90,
                    va="bottom",
                )

        plt.tight_layout()

        # Save PNG with white background
        plot_path_png = (
            self.output_dir / f"marginal_effects_distribution_{self.feature_type}.png"
        )
        plt.savefig(plot_path_png, dpi=300, bbox_inches="tight", facecolor='white')
        plt.close()

        # ✨ 2. Create professional HTML version using Plotly + ProfessionalTheme
        theme = ProfessionalTheme()
        plotly_fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                f"Distribution of Marginal Effects<br><sub>({n_features} {self.feature_type} features)</sub>",
                "Ranked Feature Importance<br><sub>(Shows concentration vs uniformity)</sub>",
            ),
            horizontal_spacing=0.12,
        )

        # Add histogram
        plotly_fig.add_trace(
            go.Histogram(
                x=ranked_df["mean_marginal_effect"],
                nbinsx=50,
                marker_color=theme.COLORS["accent_blue"],
                marker_line_color=theme.COLORS["primary_text"],
                marker_line_width=1,
                opacity=0.7,
                name="Distribution",
                hovertemplate="Effect: %{x:.6f}<br>Count: %{y}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Add mean and median lines to histogram
        plotly_fig.add_vline(
            x=mean_effect,
            line=dict(color=theme.COLORS["accent_red"], width=2, dash="dash"),
            annotation_text=f"Mean: {mean_effect:.4f}",
            annotation_position="top",
            row=1,
            col=1,
        )
        plotly_fig.add_vline(
            x=median_effect,
            line=dict(color=theme.COLORS["accent_orange"], width=2, dash="dash"),
            annotation_text=f"Median: {median_effect:.4f}",
            annotation_position="bottom",
            row=1,
            col=1,
        )

        # Add ranked importance curve
        plotly_fig.add_trace(
            go.Scatter(
                x=list(range(len(sorted_effects))),
                y=sorted_effects,
                mode="lines",
                line=dict(color=theme.COLORS["accent_blue"], width=3),
                name="Feature Importance",
                hovertemplate="Rank: %{x}<br>Effect: %{y:.6f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

        # Add percentile markers
        for pct in [0.01, 0.05, 0.10, 0.25]:
            idx = int(pct * n_features)
            if idx < n_features:
                plotly_fig.add_vline(
                    x=idx,
                    line=dict(color=theme.COLORS["accent_red"], width=1, dash="dot"),
                    annotation_text=f"Top {pct*100:.0f}%",
                    annotation_y=0.95,  # Position just below top border (95% of subplot height)
                    annotation_yref="y2 domain",  # Reference to subplot domain, not data values
                    annotation_yanchor="top",  # Anchor from top
                    annotation_textangle=90,  # Vertical text to prevent overlap
                    row=1,
                    col=2,
                )

        # Apply professional theme
        layout_config = theme.get_figure_layout(
            "Marginal Effects Distribution Analysis"
        )
        layout_config.update({"showlegend": False, "height": 600, "width": 1500})
        plotly_fig.update_layout(layout_config)

        # Update axes with professional styling
        plotly_fig.update_xaxes(
            row=1, col=1, **theme.get_axis_style("Mean Marginal Effect")
        )
        plotly_fig.update_yaxes(
            row=1, col=1, **theme.get_axis_style("Number of Features")
        )
        plotly_fig.update_xaxes(row=1, col=2, **theme.get_axis_style("Feature Rank"))
        plotly_fig.update_yaxes(
            row=1, col=2, **theme.get_axis_style("Mean Marginal Effect")
        )

        # Save HTML
        plot_path_html = (
            self.output_dir / f"marginal_effects_distribution_{self.feature_type}.html"
        )
        plotly_fig.write_html(str(plot_path_html))

        self.logger.info("📊 Saved distribution plots:")
        self.logger.info(f"   PNG: {plot_path_png}")
        self.logger.info(f"   HTML: {plot_path_html}")

        # Log key statistics
        self.logger.info("   Distribution stats:")
        self.logger.info(f"     Mean effect: {mean_effect:.4f}")
        self.logger.info(f"     Median effect: {median_effect:.4f}")
        self.logger.info(
            f"     Top 1% threshold: {sorted_effects.iloc[int(0.01 * n_features)]:.4f}"
        )
        self.logger.info(
            f"     Top 5% threshold: {sorted_effects.iloc[int(0.05 * n_features)]:.4f}"
        )

    def _create_electrode_participation_plot(self, ranked_df: pd.DataFrame):
        """Create electrode participation analysis for correlation features (top-128 only)."""
        import re

        import matplotlib.pyplot as plt
        import numpy as np

        self.logger.info("🧠 Creating electrode participation analysis...")

        # Focus on top-128 features for electrode participation
        top_128 = ranked_df.head(128)

        # Parse electrode pairs from feature names
        # Assumes correlation feature names like "corr_X_Y" or "electrode_X_electrode_Y"
        electrode_counts = {}

        for feature_name in top_128["feature_name"]:
            # Try different parsing patterns for correlation feature names
            # Pattern 1: corr_X_Y (where X,Y are electrode indices)
            match = re.search(r"corr_(\d+)_(\d+)", feature_name)
            if not match:
                # Pattern 2: electrode_X_electrode_Y
                match = re.search(r"electrode_(\d+)_electrode_(\d+)", feature_name)
            if not match:
                # Pattern 3: just numbers separated by underscore
                match = re.search(r"(\d+)_(\d+)", feature_name)

            if match:
                electrode_1 = int(match.group(1))
                electrode_2 = int(match.group(2))

                # Count mentions for both electrodes
                electrode_counts[electrode_1] = electrode_counts.get(electrode_1, 0) + 1
                electrode_counts[electrode_2] = electrode_counts.get(electrode_2, 0) + 1

        if not electrode_counts:
            self.logger.warning(
                "⚠️  Could not parse electrode indices from feature names"
            )
            return

        # Create electrode participation array (assuming 128 electrodes: 0-127)
        max_electrode = max(electrode_counts.keys())
        n_electrodes = max(128, max_electrode + 1)  # At least 128, or more if needed
        participation = np.zeros(n_electrodes)

        for electrode, count in electrode_counts.items():
            if electrode < n_electrodes:
                participation[electrode] = count

        # Create the plot
        plt.figure(figsize=(15, 8))

        # Bar plot of electrode participation
        electrode_indices = np.arange(n_electrodes)
        bars = plt.bar(
            electrode_indices,
            participation,
            color="steelblue",
            alpha=0.7,
            edgecolor="black",
            linewidth=0.5,
        )

        plt.xlabel("Electrode Index")
        plt.ylabel("Number of Top-128 Feature Mentions")
        plt.title(
            f"Electrode Participation in Top-128 Correlation Features\n"
            f"(Total mentions: {sum(participation):.0f}, Max: {max(participation):.0f})"
        )
        plt.grid(True, alpha=0.3, axis="y")

        # Highlight most active electrodes
        top_electrodes = np.argsort(participation)[-10:]  # Top 10 most active
        for electrode_idx in top_electrodes:
            if participation[electrode_idx] > 0:
                bars[electrode_idx].set_color("red")
                bars[electrode_idx].set_alpha(0.8)

        # Add statistics
        mean_participation = np.mean(
            participation[participation > 0]
        )  # Mean of active electrodes
        plt.axhline(
            mean_participation,
            color="orange",
            linestyle="--",
            alpha=0.7,
            label=f"Mean (active electrodes): {mean_participation:.1f}",
        )
        plt.legend()

        # Set x-axis ticks (show every 10th electrode for readability)
        if n_electrodes <= 128:
            plt.xticks(range(0, n_electrodes, 10))
        else:
            plt.xticks(range(0, n_electrodes, 20))

        plt.tight_layout()

        # Save plot
        plot_path = (
            self.output_dir / f"electrode_participation_top128_{self.feature_type}.png"
        )
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

        self.logger.info(f"🧠 Saved electrode participation plot: {plot_path}")

        # Log key statistics
        active_electrodes = np.sum(participation > 0)
        self.logger.info("   Electrode participation stats:")
        self.logger.info(f"     Active electrodes: {active_electrodes}/{n_electrodes}")
        self.logger.info(f"     Total mentions: {sum(participation):.0f}")
        self.logger.info(
            f"     Most active electrode: {np.argmax(participation)} ({max(participation):.0f} mentions)"
        )
        self.logger.info(f"     Mean participation (active): {mean_participation:.1f}")

    def _generate_systematic_electrode_sequences(
        self,
        removal_strategy: str,
        reference_point: str,
        start_electrodes: int,
        end_electrodes: int,
        step_size: int,
        electrode_grid_constraint: str = "all",
    ) -> List[Tuple[int, List[int]]]:
        """
        Generate ordered electrode removal sequences based on spatial criteria.
        
        This method creates deterministic electrode sequences for systematic analysis,
        unlike the random Monte Carlo sampling used in cross-dataset analysis.
        
        Args:
            removal_strategy: Strategy for electrode removal ("distance_based")
            reference_point: Reference point for distance calculation
            start_electrodes: Number of electrodes to start with
            end_electrodes: Number of electrodes to end with
            step_size: Step size for electrode count reduction
            electrode_grid_constraint: Grid constraint ("all", "ventral", "dorsal")
            
        Returns:
            List of (electrode_count, electrode_list) tuples for systematic removal
        """
        if removal_strategy == "distance_based":
            return self._generate_distance_based_sequences(
                reference_point, start_electrodes, end_electrodes, step_size, electrode_grid_constraint
            )
        else:
            raise ValueError(f"Unknown removal strategy: {removal_strategy}")
    
    def _generate_distance_based_sequences(
        self, 
        reference_point: str, 
        start_electrodes: int, 
        end_electrodes: int, 
        step_size: int,
        electrode_grid_constraint: str,
    ) -> List[Tuple[int, List[int]]]:
        """
        Generate electrode sequences based on distance rings from reference point.
        
        FIXED: Now uses distance thresholds to create spatial rings instead of 
        arbitrary electrode counts. This ensures spatially coherent degradation.
        
        Args:
            reference_point: Reference point for distance calculation
            start_electrodes: Not used (kept for compatibility)
            end_electrodes: Not used (kept for compatibility)  
            step_size: Not used (kept for compatibility)
            electrode_grid_constraint: Grid constraint applied during removal selection
            
        Returns:
            List of (electrode_count, electrode_list) tuples ordered by distance rings
        """
        from src.utils.spatial_utils import calculate_logical_distance, electrode_to_logical_position
        
        # Get reference coordinates
        ref_coords = self._get_reference_coordinates(reference_point)
        
        # Calculate distances for ALL electrodes (1-128) to create true spatial rings
        all_electrode_distances = []
        for electrode_id in range(1, 129):  # All electrodes 1-128
            coords = electrode_to_logical_position(electrode_id)
            distance = self._calculate_euclidean_distance(ref_coords, coords)
            all_electrode_distances.append((distance, electrode_id))
        
        # Sort ALL electrodes by distance (nearest first)
        all_electrode_distances.sort()
        
        # Create distance rings - find unique distance thresholds
        unique_distances = sorted(set(dist for dist, _ in all_electrode_distances))
        
        # Generate distance thresholds (from maximum inward to reference)
        max_distance = max(unique_distances)
        distance_thresholds = []
        
        # Create distance rings in 0.5 unit steps for good resolution
        current_threshold = max_distance
        while current_threshold >= 0:
            distance_thresholds.append(current_threshold)
            current_threshold -= 0.5
        
        # Get electrode pools for grid constraint application
        electrode_pools = self._get_electrode_pools()
        
        # Generate sequences using distance thresholds (spatial rings)
        sequences = []
        
        for distance_threshold in distance_thresholds:
            # Find all electrodes BEYOND this distance threshold
            electrodes_beyond_threshold = [
                electrode_id for dist, electrode_id in all_electrode_distances 
                if dist > distance_threshold
            ]
            
            # Apply grid constraint during removal selection
            if electrode_grid_constraint == "all":
                # Remove all electrodes beyond distance threshold
                electrodes_to_remove = electrodes_beyond_threshold
            elif electrode_grid_constraint == "dorsal":
                # SPATIAL COHERENCE: Same as "all" since outer rings are naturally dorsal
                electrodes_to_remove = electrodes_beyond_threshold
            elif electrode_grid_constraint == "ventral":
                # Remove only ventral electrodes beyond threshold, keep all dorsal ON
                ventral_electrodes = set(electrode_pools["ventral"])  # 1-64
                electrodes_to_remove = [
                    e for e in electrodes_beyond_threshold if e in ventral_electrodes
                ]
            else:
                raise ValueError(f"Unknown electrode_grid_constraint: {electrode_grid_constraint}")
            
            # Only include sequences with meaningful electrode counts
            electrode_count = len(electrodes_to_remove)
            if 0 < electrode_count <= 128:  # Skip empty or full removal
                sequences.append((electrode_count, electrodes_to_remove))
        
        # Sort sequences by electrode count for consistency with existing interface
        sequences.sort(key=lambda x: x[0], reverse=True)
        
        return sequences
    
    def _get_reference_coordinates(self, reference_point: str) -> Tuple[float, float]:
        """
        Get coordinates for named reference points in logical grid space.
        
        Args:
            reference_point: Named reference point ("ventral_center", "dorsal_center", "ventral_superior")
            
        Returns:
            Tuple of (row, col) coordinates in logical grid
        """
        if reference_point == "ventral_center":
            # Center of ventral-most row (electrodes 1-8, center around electrode 4-5)
            return (0.0, 3.5)  # Row 0 (ventral), center of 8 columns
        elif reference_point == "dorsal_center":
            # Center of dorsal-most row (electrodes 121-128, center around electrode 124-125)
            return (15.0, 3.5)  # Row 15 (dorsal), center of 8 columns
        elif reference_point == "grid_center":
            # Center of entire 16x8 logical grid
            return (7.5, 3.5)  # Middle of 16 rows, center of 8 columns
        elif reference_point == "ventral_superior":
            # Top left of ventral grid (electrode #57)
            return (7.0, 0.0)  # Row 7 (ventral top), column 0 (left)
        else:
            raise ValueError(f"Unknown reference point: {reference_point}")
    
    def _calculate_euclidean_distance(
        self, point1: Tuple[float, float], point2: Tuple[int, int]
    ) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            point1: First point coordinates (row, col)
            point2: Second point coordinates (row, col)
            
        Returns:
            Euclidean distance between points
        """
        row_diff = point1[0] - point2[0]
        col_diff = point1[1] - point2[1]
        return (row_diff**2 + col_diff**2) ** 0.5
    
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

    def _parse_normalization_method(self, method_str):
        """
        Parse normalization method string to extract base method and parameters.

        Args:
            method_str: Combined method like "quantile_mapping_35_gamma2.0" or base method like "quantile_mapping"

        Returns:
            tuple: (base_method, trim_percentage, power_gamma)
        """
        # Handle quantile_mapping methods with parameters
        if method_str.startswith("quantile_mapping"):
            base_method = "quantile_mapping"
            trim_percentage = 35  # Default
            power_gamma = None  # Default
            
            if "_" in method_str:
                # Parse complex format like "quantile_mapping_35_gamma2.0"
                parts = method_str.split("_")
                # parts = ['quantile', 'mapping', '35', 'gamma2.0']
                
                for i, part in enumerate(parts[2:], start=2):  # Skip 'quantile', 'mapping'
                    if part.isdigit():
                        # This is the trim_percentage
                        trim_percentage = int(part)
                    elif part.startswith("gamma"):
                        # This is the power_gamma: "gamma2.0" -> 2.0
                        try:
                            power_gamma = float(part[5:])  # Remove "gamma" prefix
                        except ValueError:
                            power_gamma = None
            
            return base_method, trim_percentage, power_gamma
        # Handle other trimmed method names (legacy EXP0 support)
        elif method_str.endswith("_trimmed") or "_trimmed_" in method_str:
            if "_trimmed_" in method_str:
                # Extract base method and trim percentage: "per_electrode_per_trial_trimmed_20" -> "per_electrode_per_trial_trimmed", 20
                parts = method_str.rsplit("_", 1)  # Split from right, max 1 split
                base_method = parts[0]  # "per_electrode_per_trial_trimmed"
                try:
                    trim_percentage = int(parts[1])  # 20
                except (ValueError, IndexError):
                    trim_percentage = 10  # Default fallback
            else:
                # Just "per_electrode_per_trial_trimmed" without percentage
                base_method = method_str
                trim_percentage = 10  # Default
            return base_method, trim_percentage, None  # No power_gamma for legacy methods
        else:
            # Base methods like "fisher_z_transform", "global", "per_electrode_per_trial", "none"
            base_method = method_str
            trim_percentage = 35  # Default for EXP2 (quantile_mapping default)
            return base_method, trim_percentage, None  # No power_gamma for base methods

    def _get_electrode_grid(self, electrode_ids: List[int], grid_size: int = 1) -> List[int]:
        """
        Expand electrode list to include grid neighbors, respecting dorsal/ventral boundaries.
        
        For each input electrode, adds all electrodes in a grid_size x grid_size neighborhood
        centered on that electrode. Respects 8x8 grid boundaries and dorsal/ventral separation.
        
        Args:
            electrode_ids: List of center electrode IDs
            grid_size: Size of neighborhood (1=just center, 3=3x3 grid, 5=5x5 grid)
            
        Returns:
            Expanded list of electrode IDs (no duplicates)
        """
        if grid_size == 1:
            return list(set(electrode_ids))  # No expansion, just remove duplicates
        
        expanded_electrodes = set()
        radius = grid_size // 2  # For 3x3: radius=1, for 5x5: radius=2
        
        for center_electrode in electrode_ids:
            # Determine if dorsal or ventral
            is_dorsal = center_electrode >= 65
            
            if is_dorsal:
                # Dorsal grid: electrodes 65-128 in 8x8 layout
                base_electrode = 65
                grid_electrodes = list(range(65, 129))
            else:
                # Ventral grid: electrodes 1-64 in 8x8 layout  
                base_electrode = 1
                grid_electrodes = list(range(1, 65))
            
            # Convert center electrode to row/col in 8x8 grid
            grid_idx = center_electrode - base_electrode  # 0-63 within grid
            center_row, center_col = divmod(grid_idx, 8)
            
            # Find all neighbors within radius
            for row_offset in range(-radius, radius + 1):
                for col_offset in range(-radius, radius + 1):
                    neighbor_row = center_row + row_offset
                    neighbor_col = center_col + col_offset
                    
                    # Stay within 8x8 grid bounds
                    if 0 <= neighbor_row < 8 and 0 <= neighbor_col < 8:
                        neighbor_idx = neighbor_row * 8 + neighbor_col
                        neighbor_electrode = base_electrode + neighbor_idx
                        expanded_electrodes.add(neighbor_electrode)
        
        return sorted(list(expanded_electrodes))
    

    def _compare_datasets(self, dataset1, dataset2, dataset_name="Dataset"):
        """
        Compare two datasets to detect data corruption during copying.
        
        Args:
            dataset1, dataset2: List[Tuple[torch.Tensor, torch.Tensor]] datasets
            dataset_name: Name for logging
            
        Returns:
            Dict with comparison statistics
        """
        if len(dataset1) != len(dataset2):
            print(f"❌ {dataset_name}: Different lengths! {len(dataset1)} vs {len(dataset2)}")
            return {"status": "length_mismatch"}
        
        print(f"🔍 Comparing {dataset_name} ({len(dataset1)} trials)...")
        
        ecog_diffs = []
        label_diffs = []
        ecog_mismatches = 0
        label_mismatches = 0
        total_ecog_elements = 0
        total_label_elements = 0
        
        for trial_idx, ((ecog1, labels1), (ecog2, labels2)) in enumerate(zip(dataset1, dataset2)):
            # Compare ECoG data (correlation features)
            if ecog1.shape != ecog2.shape:
                print(f"❌ Trial {trial_idx}: ECoG shape mismatch! {ecog1.shape} vs {ecog2.shape}")
                continue
                
            ecog_diff = (ecog1 - ecog2).abs()
            non_zero_mask = ecog_diff > 1e-10  # Tolerance for floating point
            
            if non_zero_mask.any():
                ecog_mismatches += non_zero_mask.sum().item()
                ecog_diffs.extend(ecog_diff[non_zero_mask].numpy().tolist())
            
            total_ecog_elements += ecog1.numel()
            
            # Compare labels
            if labels1.shape != labels2.shape:
                print(f"❌ Trial {trial_idx}: Label shape mismatch! {labels1.shape} vs {labels2.shape}")
                continue
                
            label_diff = (labels1 != labels2)
            if label_diff.any():
                label_mismatches += label_diff.sum().item()
                # For labels, just count mismatches (they're integers)
                
            total_label_elements += labels1.numel()
        
        # Compute statistics
        stats = {
            "ecog_total_elements": total_ecog_elements,
            "ecog_mismatches": ecog_mismatches,
            "ecog_mismatch_rate": ecog_mismatches / total_ecog_elements if total_ecog_elements > 0 else 0,
            "label_total_elements": total_label_elements,
            "label_mismatches": label_mismatches,
            "label_mismatch_rate": label_mismatches / total_label_elements if total_label_elements > 0 else 0,
        }
        
        if ecog_diffs:
            import numpy as np
            stats.update({
                "ecog_diff_mean": np.mean(ecog_diffs),
                "ecog_diff_std": np.std(ecog_diffs),
                "ecog_diff_max": np.max(ecog_diffs),
            })
        else:
            stats.update({
                "ecog_diff_mean": 0.0,
                "ecog_diff_std": 0.0,
                "ecog_diff_max": 0.0,
            })
        
        # Print summary
        if ecog_mismatches == 0 and label_mismatches == 0:
            print(f"✅ {dataset_name}: IDENTICAL datasets")
        else:
            print(f"❌ {dataset_name}: DATA CORRUPTION DETECTED!")
            print(f"   ECoG mismatches: {ecog_mismatches:,}/{total_ecog_elements:,} ({stats['ecog_mismatch_rate']:.2e})")
            print(f"   Label mismatches: {label_mismatches:,}/{total_label_elements:,} ({stats['label_mismatch_rate']:.2e})")
            if ecog_diffs:
                print(f"   ECoG diff stats: mean={stats['ecog_diff_mean']:.2e}, std={stats['ecog_diff_std']:.2e}, max={stats['ecog_diff_max']:.2e}")
        
        return stats

