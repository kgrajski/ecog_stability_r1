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

from src.models.exp0.training_utils import normalize_ecog_data
from src.models.exp0.vad_evaluator import create_vad_evaluator
from src.utils.feature_configs import get_feature_config


class MarginalEffectsAnalyzer:
    """
    Bootstrap permutation analysis for quantifying marginal effects of input features
    on VAD model performance.
    """

    def __init__(self, output_dir: Path, feature_type: str = "envelope"):
        """
        Initialize marginal effects analyzer.

        Args:
            output_dir: Directory to save analysis results
            feature_type: Feature type from FEATURE_CONFIGS
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.feature_type = feature_type
        self.feature_config = get_feature_config(feature_type)
        self.n_features = self.feature_config["n_features"]
        self.electrode_range = self.feature_config["electrode_range"]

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
        normalization_method: str = "fisher_z_transform",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run complete bootstrap marginal effects analysis on TEST SET ONLY.

        This follows the same methodology as threshold finding: use test set to
        determine feature importance, then apply selection to validation/online.

        Args:
            model: Trained VAD model
            test_dataloader: Test set dataloader (feature selection done on test only)
            baseline_metrics: Baseline threshold and metrics from original experiment
            n_bootstrap: Number of bootstrap repetitions per feature
            device: Device for model evaluation
            normalization_method: Data normalization method

        Returns:
            Tuple of (raw_results_df, summary_statistics_df)
        """
        # Store baseline metrics from consolidated data
        self.baseline_metrics = baseline_metrics
        self.baseline_threshold = baseline_metrics["threshold"]

        self.logger.info("🔬 Starting Marginal Effects Analysis")
        self.logger.info(
            f"   Feature type: {self.feature_type} ({self.n_features} features)"
        )
        self.logger.info(
            f"   Description: {self.feature_config['description']}"
        )
        self.logger.info(f"   Bootstrap repetitions: {n_bootstrap}")
        self.logger.info(f"   Baseline threshold: {self.baseline_threshold:.3f}")
        self.logger.info(f"   Baseline F1: {self.baseline_metrics['f1_score']:.4f}")

        # 1. Extract test set trials only (Phase 1: Feature Selection)
        test_dataset = self._extract_dataloader_trials(test_dataloader)
        self.logger.info(
            f"   Test dataset: {len(test_dataset)} trials (test set only for feature ranking)"
        )

        # 2. Bootstrap permutation analysis
        # Set random seed once for reproducible but varied permutations
        np.random.seed(42)  # Global seed for reproducibility
        results = []

        for feature_idx in tqdm(range(self.n_features), desc="Analyzing features"):
            for bootstrap_rep in range(n_bootstrap):
                # Permute this feature across test trials only
                permuted_dataset = self._permute_feature_bootstrap(
                    test_dataset, feature_idx
                )

                # Evaluate model on permuted data
                permuted_metrics = self._evaluate_permuted_dataset(
                    model, permuted_dataset, device, normalization_method
                )

                # Store result
                result = self._create_result_record(
                    feature_idx, bootstrap_rep, permuted_metrics, len(test_dataset)
                )
                results.append(result)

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
            shuffled_values = all_feature_values[value_idx : value_idx + seq_len]
            permuted_ecog[:, feature_idx] = torch.tensor(
                shuffled_values, dtype=trial_ecog.dtype
            )

            permuted_dataset.append((permuted_ecog, trial_labels.clone()))
            value_idx += seq_len

        return permuted_dataset

    def _evaluate_permuted_dataset(
        self,
        model: torch.nn.Module,
        dataset: List[Tuple[torch.Tensor, torch.Tensor]],
        device: str,
        normalization_method: str,
    ) -> Dict[str, float]:
        """Evaluate model performance on permuted dataset using the same pattern as training scripts."""
        model.eval()

        all_predicted_probabilities = []
        all_true_labels = []

        with torch.no_grad():
            for trial_ecog, trial_labels in dataset:
                # Normalize data (same as training) - parse combined method names
                base_method, trim_percentage = self._parse_normalization_method(
                    normalization_method
                )
                normalized_ecog = normalize_ecog_data(
                    trial_ecog.unsqueeze(0), base_method, trim_percentage
                )
                normalized_ecog = (
                    normalized_ecog.squeeze(0).to(device).float()
                )  # Convert to float32

                # FIXED: Explicitly create LSTM state (same as training/generation)
                init_state = model.create_new_initial_state(
                    batch_size=1, device=device
                )

                # Forward pass with explicit state (consistent with training scripts)
                logits, _ = model(
                    normalized_ecog.unsqueeze(0), init_state
                )  # Add batch dimension, pass explicit state

                # Convert to probabilities (same as training scripts)
                probs = F.softmax(logits, dim=2)  # Shape: (1, seq_len, 2)
                speech_probs = probs[
                    0, :, 1
                ]  # Extract speech class (index 1), remove batch dim

                # Collect probabilities and labels (same as training scripts)
                all_predicted_probabilities.extend(speech_probs.cpu().numpy().tolist())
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
        feature_idx: int,
        bootstrap_rep: int,
        permuted_metrics: Dict[str, float],
        n_trials: int,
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

        return {
            "feature_idx": feature_idx,
            "bootstrap_rep": bootstrap_rep,
            "feature_type": self.feature_type,
            "electrode_pair": self._get_electrode_pair_label(feature_idx),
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

    def _get_electrode_pair_label(self, feature_idx: int) -> str:
        """Get human-readable label for feature."""
        if self.feature_type == "correlation_matrix":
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

        For 128 electrodes, we have 128*127/2 = 8128 unique correlations.
        This reverses the mapping used in the correlation matrix generation.
        """
        # This implements the inverse of the correlation indexing scheme
        # Assumes correlations are stored as lower triangular matrix (i > j)

        count = 0
        for i in range(128):
            for j in range(i):
                if count == correlation_idx:
                    return (i, j)
                count += 1

        raise ValueError(f"Invalid correlation index: {correlation_idx}")

    def _compute_summary_statistics(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Compute bootstrap summary statistics for each feature."""
        summary = (
            results_df.groupby("feature_idx")
            .agg(
                {
                    "f1_marginal_effect": ["mean", "std", "count"],
                    "precision_marginal_effect": ["mean", "std"],
                    "recall_marginal_effect": ["mean", "std"],
                    "electrode_pair": "first",  # Same for all bootstrap reps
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
            "electrode_pair",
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

        # ✅ 1. Create matplotlib version (keep existing professional quality)
        plt.style.use("default")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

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

        # Add statistics to the plot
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

        # Save PNG
        plot_path_png = (
            self.output_dir / f"marginal_effects_distribution_{self.feature_type}.png"
        )
        plt.savefig(plot_path_png, dpi=300, bbox_inches="tight")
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

        # Add zero line to histogram for pos/neg boundary
        plotly_fig.add_vline(
            x=0,
            line=dict(color="black", width=2, dash="dot"),
            annotation_text="Zero",
            annotation_position="top right",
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
        
        # Add horizontal zero line to ranked curve for pos/neg boundary
        plotly_fig.add_hline(
            y=0,
            line=dict(color="black", width=2, dash="dot"),
            annotation_text="Zero",
            annotation_position="right",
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

        # Apply professional theme with white background
        layout_config = theme.get_figure_layout(
            "Marginal Effects Distribution Analysis"
        )
        layout_config.update({
            "showlegend": False, 
            "height": 600, 
            "width": 1500,
            "plot_bgcolor": "white",
            "paper_bgcolor": "white"
        })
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

    def _parse_normalization_method(self, method_str):
        """
        Parse normalization method string to extract base method and trim percentage.

        Args:
            method_str: Combined method like "per_electrode_per_trial_trimmed_20" or base method like "global"

        Returns:
            tuple: (base_method, trim_percentage)
        """
        # Handle combined method names like "per_electrode_per_trial_trimmed_20"
        if method_str.endswith("_trimmed") or "_trimmed_" in method_str:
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
        else:
            # Base methods like "global", "per_electrode_per_trial", "fisher_z_transform", "none"
            base_method = method_str
            trim_percentage = 10  # Default (not used for non-trimmed methods)

        return base_method, trim_percentage

    def _evaluate_dataset_performance(
        self,
        model: torch.nn.Module,
        dataset: List[Tuple[torch.Tensor, torch.Tensor]],
        device: str,
        normalization_method: str,
    ) -> Dict[str, float]:
        """Evaluate model performance on dataset using the same pattern as training scripts."""
        import torch.nn.functional as F
        import numpy as np
        from src.models.exp0.vad_evaluator import create_vad_evaluator
        # normalize_ecog_data already imported at top of file
        
        model.eval()

        all_predicted_probabilities = []
        all_true_labels = []

        with torch.no_grad():
            for trial_ecog, trial_labels in dataset:
                # Normalize data (same as training) - parse combined method names
                base_method, trim_percentage = self._parse_normalization_method(
                    normalization_method
                )
                normalized_ecog = normalize_ecog_data(
                    trial_ecog.unsqueeze(0), base_method, trim_percentage
                )
                normalized_ecog = (
                    normalized_ecog.squeeze(0).to(device).float()
                )  # Convert to float32

                # FIXED: Explicitly create LSTM state (same as training/generation)
                init_state = model.create_new_initial_state(
                    batch_size=1, device=device
                )

                # Forward pass with explicit state (consistent with training scripts)
                logits, _ = model(
                    normalized_ecog.unsqueeze(0), init_state
                )  # Add batch dimension, pass explicit state

                # Convert to probabilities (same as training scripts)
                probs = F.softmax(logits, dim=2)  # Shape: (1, seq_len, 2)
                speech_probs = probs[
                    0, :, 1
                ]  # Extract speech class (index 1), remove batch dim

                # Collect probabilities and labels (same as training scripts)
                all_predicted_probabilities.extend(speech_probs.cpu().numpy().tolist())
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

    # ============================================================================
    # ELECTRODE DISCONNECTION METHODS (Added for 05-kag electrode degradation)
    # ============================================================================

    def _get_electrode_envelope_features(self, electrode_id: int) -> List[int]:
        """
        Get envelope feature index for the specified electrode.
        
        For envelope features, there's a direct 1:1 mapping:
        electrode_id (1-128) → feature_index (0-127)
        
        Args:
            electrode_id: Electrode ID (1-128, following ECoG convention)
            
        Returns:
            List with single feature index for this electrode
        """
        # Convert to 0-based indexing for feature array
        feature_index = electrode_id - 1
        
        # Validate electrode range
        if not (0 <= feature_index < 128):
            raise ValueError(f"Invalid electrode_id {electrode_id}. Must be 1-128.")
            
        return [feature_index]

    def _disconnect_electrode_list(
        self, dataset: List[Tuple[torch.Tensor, torch.Tensor]], electrode_ids: List[int], grid_size: int = 1, 
        disconnection_method: str = "zero", noise_std: float = 1.0
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Disconnect multiple electrodes simultaneously.
        Replace envelope features for ALL electrodes in the list with either zeros or Gaussian noise.
        
        Args:
            dataset: List of (ecog_data, labels) tuples
            electrode_ids: List of electrode IDs (1-128) to disconnect
            grid_size: Size of electrode neighborhood (1=individual, 3=3x3 grid, etc.)
            disconnection_method: "zero" to set to 0.0, "gaussian_noise" to draw from N(0, noise_std)
            noise_std: Standard deviation for Gaussian noise (default: 1.0)
            
        Returns:
            Dataset with envelope features for specified electrodes replaced
        """
        # Expand electrodes to include grid neighbors
        if (grid_size is not None) and (grid_size > 1):
            original_count = len(electrode_ids)
            electrode_ids = self._get_electrode_grid(electrode_ids, grid_size)
            expanded_count = len(electrode_ids)
            print(f"   🔲 Grid expansion ({grid_size}x{grid_size}): {original_count} → {expanded_count} electrodes")
        
        # Collect ALL feature indices from all electrodes (use set to avoid duplicates)
        all_feature_indices = set()
        
        for electrode_id in electrode_ids:
            electrode_features = self._get_electrode_envelope_features(electrode_id)
            all_feature_indices.update(electrode_features)
            
        all_feature_indices = list(all_feature_indices)
        
        # Start with original dataset (deep copy)
        disconnected_dataset = [
            (trial_ecog.clone(), trial_labels.clone())
            for trial_ecog, trial_labels in dataset
        ]
        
        # Replace envelope features for disconnected electrodes
        for trial_idx, (trial_ecog, trial_labels) in enumerate(disconnected_dataset):
            for feature_idx in all_feature_indices:
                if disconnection_method == "zero":
                    # Set all time points for this electrode feature to zero
                    disconnected_dataset[trial_idx][0][:, feature_idx] = 0.0
                elif disconnection_method == "gaussian_noise":
                    # Replace with Gaussian noise N(0, noise_std)
                    noise = torch.randn_like(disconnected_dataset[trial_idx][0][:, feature_idx]) * noise_std
                    disconnected_dataset[trial_idx][0][:, feature_idx] = noise
                else:
                    raise ValueError(f"Unknown disconnection_method: {disconnection_method}. Must be 'zero' or 'gaussian_noise'.")
                
        return disconnected_dataset

    def _evaluate_electrode_disconnection(
        self,
        model: torch.nn.Module,
        dataset: List[Tuple[torch.Tensor, torch.Tensor]],
        electrodes_to_zero: List[int],
        device: str,
        normalization_method: str,
        grid_size: int = 1,
        grid_stride: int = 3,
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
        # 1. Disconnect electrodes
        degraded_dataset = self._disconnect_electrode_list(dataset, electrodes_to_zero, grid_size, disconnection_method, noise_std)
        
        # 1.5. Create visualization if enabled (for every electrode)
        if enable_visualization and len(electrodes_to_zero) > 0:
            try:
                from src.utils.disconnection_visualization import log_disconnection_details, create_disconnection_visualization
                
                # Create visualization for each electrode being disconnected
                for i, electrode_id in enumerate(electrodes_to_zero):
                    print(f"📊 Creating visualization for electrode {electrode_id} ({i+1}/{len(electrodes_to_zero)})")
                    # Log detailed disconnection information
                    if log_disconnection_details:
                        affected_electrodes = self._get_electrode_grid([electrode_id], grid_size)
                        feature_indices = []
                        for eid in affected_electrodes:
                            feature_indices.extend(self._get_electrode_envelope_features(eid))
                        
                        log_disconnection_details(
                            electrode_id, grid_size, disconnection_method, noise_std,
                            affected_electrodes, feature_indices
                        )
                    
                    # Create visualization for this electrode
                    create_disconnection_visualization(
                        dataset, degraded_dataset, electrode_id, grid_size,
                        disconnection_method, noise_std, trial_idx=0,
                        output_dir=visualization_output_dir, experiment_type="exp0"
                    )
            except Exception as e:
                print(f"⚠️  Visualization failed: {str(e)}")
        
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
        
        # 4. Return structured results for electrode degradation analysis
        return {
            # Degraded performance metrics
            "degraded_f1": degraded_metrics["f1"],
            "degraded_precision": degraded_metrics["precision"],
            "degraded_recall": degraded_metrics["recall"],
            "degraded_accuracy": degraded_metrics["accuracy"],
            
            # Baseline performance metrics (for reference)
            "baseline_f1": baseline_f1,
            "baseline_precision": baseline_precision,
            "baseline_recall": baseline_recall,
            "baseline_accuracy": baseline_accuracy,
            
            # Retention metrics (key electrode degradation measures)
            "f1_retention": f1_retention,
            "precision_retention": precision_retention,
            "recall_retention": recall_retention,
            "accuracy_retention": accuracy_retention,
            
            # Drop metrics (absolute performance loss)
            "f1_drop": f1_drop,
            "precision_drop": baseline_precision - degraded_metrics["precision"],
            "recall_drop": baseline_recall - degraded_metrics["recall"],
            "accuracy_drop": baseline_accuracy - degraded_metrics["accuracy"],
            
            # Electrode disconnection metadata
            "n_electrodes_disconnected": len(electrodes_to_zero),
            "disconnected_electrodes": electrodes_to_zero.copy(),
        }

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
            
            # Convert to row, col (1-64 = ventral 8x8, 65-128 = dorsal 8x8)
            if is_dorsal:
                # Dorsal: electrodes 65-128 → rows 0-7, cols 0-7
                electrode_offset = center_electrode - 65
            else:
                # Ventral: electrodes 1-64 → rows 0-7, cols 0-7  
                electrode_offset = center_electrode - 1
                
            center_row = electrode_offset // 8
            center_col = electrode_offset % 8
            
            # Add all electrodes in the grid
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    new_row = center_row + dr
                    new_col = center_col + dc
                    
                    # Check bounds (8x8 grid)
                    if 0 <= new_row < 8 and 0 <= new_col < 8:
                        # Convert back to electrode ID
                        if is_dorsal:
                            electrode_id = new_row * 8 + new_col + 65  # Dorsal: 65-128
                        else:
                            electrode_id = new_row * 8 + new_col + 1   # Ventral: 1-64
                        
                        expanded_electrodes.add(electrode_id)
        
        return sorted(list(expanded_electrodes))
