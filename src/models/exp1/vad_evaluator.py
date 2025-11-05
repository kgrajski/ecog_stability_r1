"""
VAD Evaluation Module for ECoG Stability Project

Comprehensive evaluation metrics for Voice Activity Detection models.
Provides detailed binary classification analysis beyond simple accuracy/loss.

Author: kag
Created: 2025-01-28
"""

import warnings
import pandas as pd
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Suppress sklearn warnings during imports for cleaner output
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from sklearn.metrics import (
        auc,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_curve,
    )


class VADEvaluator:
    """
    Comprehensive evaluation class for Voice Activity Detection models.

    Provides detailed binary classification metrics including:
    - Core metrics: Precision, Recall, F1, Confusion Matrix
    - Threshold analysis: Optimal threshold selection
    - Curve analysis: ROC and Precision-Recall curves with AUC
    - Per-session reporting: Aggregated metrics by dataset type
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize VAD evaluator.

        Args:
            config: Configuration dictionary for evaluation settings
        """
        # Default configuration
        self.config = {
            "default_threshold": 0.5,
            "threshold_range": np.arange(0.1, 1.0, 0.1),  # Thresholds to test
            "optimal_metric": "f1_score",  # Metric to optimize for threshold selection (changed from 'f1' to 'f1_score')
            "report_per_class": True,
            "compute_curves": True,
            "verbose": True,
        }

        if config:
            self.config.update(config)

        # Storage for session-level results
        self.session_results = defaultdict(dict)

        if self.config["verbose"]:
            print("VAD Evaluator initialized")
            print(f" -> Default threshold: {self.config['default_threshold']}")
            print(f" -> Threshold optimization: {self.config['optimal_metric']}")
            print(f" -> Compute ROC/PR curves: {self.config['compute_curves']}")

    def evaluate_session(
        self,
        true_labels: np.ndarray,
        predicted_probabilities: np.ndarray,
        session_name: str,
        trial_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation for a complete session (dataset).

        Args:
            true_labels: Ground truth binary labels (0=non-speech, 1=speech)
            predicted_probabilities: Model probabilities for speech class (0-1)
            session_name: Name of session/dataset (e.g., "train", "test", "online_1")
            trial_indices: Optional trial indices for detailed reporting

        Returns:
            Dictionary with comprehensive evaluation metrics
        """
        if len(true_labels) != len(predicted_probabilities):
            raise ValueError(
                f"Length mismatch: {len(true_labels)} labels vs {len(predicted_probabilities)} predictions"
            )

        results = {
            "session_name": session_name,
            "total_frames": len(true_labels),
            "speech_frames": int(np.sum(true_labels)),
            "non_speech_frames": int(len(true_labels) - np.sum(true_labels)),
            "class_balance": float(np.mean(true_labels)),  # Proportion of speech frames
        }

        # Core metrics with default threshold
        default_metrics = self._compute_core_metrics(
            true_labels, predicted_probabilities, self.config["default_threshold"]
        )
        results["default_threshold_metrics"] = default_metrics

        # Threshold analysis - find optimal threshold
        threshold_analysis = self._analyze_thresholds(
            true_labels, predicted_probabilities
        )
        results["threshold_analysis"] = threshold_analysis

        # ROC and Precision-Recall curves
        if self.config["compute_curves"]:
            curve_analysis = self._compute_curves(true_labels, predicted_probabilities)
            results["curve_analysis"] = curve_analysis

        # Store results for session
        self.session_results[session_name] = results

        # Print summary if verbose
        if self.config["verbose"]:
            self._print_session_summary(results)

        return results

    def set_fixed_threshold_from_validation(
        self,
        true_labels: np.ndarray,
        predicted_probabilities: np.ndarray,
        validation_session_name: str = "validation",
    ) -> float:
        """
        Determine optimal threshold from validation data for real-time evaluation.

        This threshold will be used for all subsequent test evaluations to simulate
        real-time performance where threshold must be determined ahead of time.

        Args:
            true_labels: Validation ground truth labels
            predicted_probabilities: Validation model predictions
            validation_session_name: Name for validation session

        Returns:
            Optimal threshold determined from validation data
        """
        print(
            f"\n🎯 DETERMINING FIXED THRESHOLD FROM {validation_session_name.upper()} DATA"
        )

        # Run full threshold analysis on validation data
        threshold_analysis = self._analyze_thresholds(
            true_labels, predicted_probabilities
        )
        optimal_threshold = threshold_analysis["optimal_threshold"]
        optimal_metrics = threshold_analysis["optimal_metrics"]

        # Store this as our fixed threshold
        self.config["fixed_threshold"] = optimal_threshold
        self.config["use_fixed_threshold"] = True

        print(f"✅ Fixed threshold determined: {optimal_threshold:.2f}")
        print(f"   Validation F1: {optimal_metrics['f1_score']:.4f}")
        print(f"   Validation Accuracy: {optimal_metrics['accuracy']:.4f}")
        print(
            "   This threshold will be used for ALL test sessions (real-time simulation)"
        )

        return optimal_threshold

    def evaluate_session_realtime(
        self,
        true_labels: np.ndarray,
        predicted_probabilities: np.ndarray,
        session_name: str,
        trial_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Real-time evaluation using fixed threshold (no hindsight optimization).

        For test sessions, determines the fixed threshold through optimization (hyperparameter search).
        For validation and online sessions, uses the fixed threshold for real-time evaluation.

        Args:
            true_labels: Ground truth binary labels (0=non-speech, 1=speech)
            predicted_probabilities: Model probabilities for speech class (0-1)
            session_name: Name of session/dataset (e.g., "train", "test", "validation", "online_1")
            trial_indices: Optional trial indices for detailed reporting

        Returns:
            Dictionary with evaluation metrics using appropriate threshold strategy
        """
        if len(true_labels) != len(predicted_probabilities):
            raise ValueError(
                f"Length mismatch: {len(true_labels)} labels vs {len(predicted_probabilities)} predictions"
            )

        results = {
            "session_name": session_name,
            "total_frames": len(true_labels),
            "speech_frames": int(np.sum(true_labels)),
            "non_speech_frames": int(len(true_labels) - np.sum(true_labels)),
            "class_balance": float(np.mean(true_labels)),  # Proportion of speech frames
        }

        # Determine evaluation strategy based on session type and configuration
        # Only test session is used for threshold optimization during hyperparameter search
        # All other sessions (validation, online_*) use real-time evaluation with fixed threshold
        is_real_time_session = session_name.startswith(("validation", "online_"))
        has_fixed_threshold = self.config.get("use_fixed_threshold", False)

        if is_real_time_session and has_fixed_threshold:
            # Real-time evaluation: use fixed threshold determined from validation
            fixed_threshold = self.config["fixed_threshold"]

            print(
                f"🎯 Real-time evaluation: {session_name} (threshold={fixed_threshold:.2f})"
            )

            # Only compute metrics with the fixed threshold
            realtime_metrics = self._compute_core_metrics(
                true_labels, predicted_probabilities, fixed_threshold
            )

            results["realtime_metrics"] = realtime_metrics
            results["evaluation_type"] = "realtime_fixed_threshold"
            results["threshold_used"] = fixed_threshold

            # Still compute curves for analysis (but don't use for threshold selection)
            if self.config["compute_curves"]:
                curve_analysis = self._compute_curves(
                    true_labels, predicted_probabilities
                )
                results["curve_analysis"] = curve_analysis

        else:
            # Test evaluation: optimize threshold (this becomes the fixed threshold)
            print(f"📊 Test evaluation: {session_name} (threshold optimization)")

            # Core metrics with default threshold
            default_metrics = self._compute_core_metrics(
                true_labels, predicted_probabilities, self.config["default_threshold"]
            )
            results["default_threshold_metrics"] = default_metrics

            # Threshold analysis - find optimal threshold
            threshold_analysis = self._analyze_thresholds(
                true_labels, predicted_probabilities
            )
            results["threshold_analysis"] = threshold_analysis
            results["evaluation_type"] = "validation_threshold_optimization"

            # ROC and Precision-Recall curves
            if self.config["compute_curves"]:
                curve_analysis = self._compute_curves(
                    true_labels, predicted_probabilities
                )
                results["curve_analysis"] = curve_analysis

        # Store results for session
        self.session_results[session_name] = results

        # Print summary if verbose
        if self.config["verbose"]:
            self._print_session_summary(results)

        return results

    def _compute_core_metrics(
        self,
        true_labels: np.ndarray,
        predicted_probabilities: np.ndarray,
        threshold: float,
    ) -> Dict[str, Any]:
        """
        Compute core binary classification metrics for given threshold.

        Args:
            true_labels: Ground truth binary labels
            predicted_probabilities: Model probabilities for speech class
            threshold: Decision threshold

        Returns:
            Dictionary with core metrics
        """
        # Apply threshold to get binary predictions
        predicted_labels = (predicted_probabilities >= threshold).astype(int)

        # For debugging purposes, let's dump all_predicted_probabilities and all_true_lables to a .csv file
        #df = pd.DataFrame({"all_predicted_probabilities": predicted_probabilities, "all_true_labels": true_labels, "predicted_labels": predicted_labels})
        #df.to_csv("all_predicted_probabilities.csv", index=False)

        # Core metrics
        precision = precision_score(true_labels, predicted_labels, zero_division=0)
        recall = recall_score(true_labels, predicted_labels, zero_division=0)
        f1 = f1_score(true_labels, predicted_labels, zero_division=0)
        balanced_acc = balanced_accuracy_score(true_labels, predicted_labels)
        mcc = matthews_corrcoef(true_labels, predicted_labels)

        # Confusion matrix
        cm = confusion_matrix(true_labels, predicted_labels)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        # Standard accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

        # Additional derived metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = recall  # Same as recall
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        miss_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        # Per-class accuracy
        speech_accuracy = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        non_speech_accuracy = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        return {
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "balanced_accuracy": balanced_acc,
            "matthews_corrcoef": mcc,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "false_alarm_rate": false_alarm_rate,
            "miss_rate": miss_rate,
            "speech_accuracy": speech_accuracy,
            "non_speech_accuracy": non_speech_accuracy,
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "matrix": cm.tolist(),
            },
        }

    def _analyze_thresholds(
        self, true_labels: np.ndarray, predicted_probabilities: np.ndarray
    ) -> Dict[str, Any]:
        """
        Analyze performance across different thresholds to find optimal.

        Args:
            true_labels: Ground truth binary labels
            predicted_probabilities: Model probabilities for speech class

        Returns:
            Dictionary with threshold analysis results
        """
        thresholds = self.config["threshold_range"]
        threshold_results = []

        for threshold in thresholds:
            metrics = self._compute_core_metrics(
                true_labels, predicted_probabilities, threshold
            )
            threshold_results.append(metrics)

        # Find optimal threshold based on specified metric
        optimal_metric = self.config["optimal_metric"]
        metric_values = [result[optimal_metric] for result in threshold_results]

        best_idx = np.argmax(metric_values)
        optimal_threshold = thresholds[best_idx]
        optimal_metrics = threshold_results[best_idx]

        return {
            "tested_thresholds": thresholds.tolist(),
            "threshold_results": threshold_results,
            "optimal_threshold": optimal_threshold,
            "optimal_metrics": optimal_metrics,
            "optimization_metric": optimal_metric,
            "improvement_over_default": {
                "threshold_change": optimal_threshold
                - self.config["default_threshold"],
                f"{optimal_metric}_improvement": optimal_metrics[optimal_metric]
                - threshold_results[4][optimal_metric],  # Index 4 should be 0.5
            },
        }

    def _compute_curves(
        self, true_labels: np.ndarray, predicted_probabilities: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compute ROC and Precision-Recall curves with AUC values.

        Args:
            true_labels: Ground truth binary labels
            predicted_probabilities: Model probabilities for speech class

        Returns:
            Dictionary with curve analysis results
        """
        # ROC Curve
        fpr, tpr, roc_thresholds = roc_curve(true_labels, predicted_probabilities)
        roc_auc = auc(fpr, tpr)

        # Precision-Recall Curve
        precision, recall, pr_thresholds = precision_recall_curve(
            true_labels, predicted_probabilities
        )
        pr_auc = auc(recall, precision)

        return {
            "roc_curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": roc_thresholds.tolist(),
                "auc": roc_auc,
            },
            "precision_recall_curve": {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "thresholds": pr_thresholds.tolist(),
                "auc": pr_auc,
            },
            # TODO: Add visualization generation for ROC and PR curves
            # "visualization_paths": {
            #     "roc_curve_plot": None,  # Placeholder for future plot path
            #     "pr_curve_plot": None,   # Placeholder for future plot path
            # }
        }

    def _print_session_summary(self, results: Dict[str, Any]) -> None:
        """Print a concise summary of session evaluation results."""
        session_name = results["session_name"]
        total_frames = results["total_frames"]
        class_balance = results["class_balance"]
        evaluation_type = results.get(
            "evaluation_type", "validation_threshold_optimization"
        )

        print(f"\n📊 VAD Evaluation Summary: {session_name}")
        print(f"   Total frames: {total_frames:,}")
        print(f"   Class balance: {class_balance:.1%} speech frames")

        if evaluation_type == "realtime_fixed_threshold":
            # Real-time evaluation summary
            realtime_metrics = results["realtime_metrics"]
            threshold_used = results["threshold_used"]
            print(
                f"   🎯 Real-time (fixed threshold {threshold_used:.1f}): F1={realtime_metrics['f1_score']:.3f}, Precision={realtime_metrics['precision']:.3f}, Recall={realtime_metrics['recall']:.3f}"
            )
        else:
            # Test evaluation summary (threshold optimization)
            # Default threshold performance
            if "default_threshold_metrics" in results:
                default_metrics = results["default_threshold_metrics"]
                print(
                    f"   Default (0.5): F1={default_metrics['f1_score']:.3f}, Precision={default_metrics['precision']:.3f}, Recall={default_metrics['recall']:.3f}"
                )

            # Optimal threshold performance
            if "threshold_analysis" in results:
                optimal_analysis = results["threshold_analysis"]
                optimal_metrics = optimal_analysis["optimal_metrics"]
                optimal_threshold = optimal_analysis["optimal_threshold"]
                print(
                    f"   📊 Optimal ({optimal_threshold:.1f}): F1={optimal_metrics['f1_score']:.3f}, Precision={optimal_metrics['precision']:.3f}, Recall={optimal_metrics['recall']:.3f}"
                )

        # Curve AUCs (available for both evaluation types)
        if "curve_analysis" in results:
            curves = results["curve_analysis"]
            print(f"   AUC-ROC: {curves['roc_curve']['auc']:.3f}")
            print(f"   AUC-PR: {curves['precision_recall_curve']['auc']:.3f}")

    def get_session_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get a summary table of key metrics across all evaluated sessions.
        Handles both test evaluation (with threshold optimization) and real-time evaluation.

        Returns:
            Dictionary mapping session names to key metrics
        """
        summary = {}

        for session_name, results in self.session_results.items():
            evaluation_type = results.get(
                "evaluation_type", "validation_threshold_optimization"
            )

            if evaluation_type == "realtime_fixed_threshold":
                # Real-time evaluation: use fixed threshold metrics
                realtime_metrics = results.get("realtime_metrics", {})
                curve_analysis = results.get("curve_analysis", {})
                threshold_used = results.get("threshold_used", 0.5)

                summary[session_name] = {
                    "total_frames": results["total_frames"],
                    "class_balance": results["class_balance"],
                    "threshold": threshold_used,
                    "accuracy": realtime_metrics.get("accuracy", 0.0),
                    "f1_score": realtime_metrics.get("f1_score", 0.0),
                    "precision": realtime_metrics.get("precision", 0.0),
                    "recall": realtime_metrics.get("recall", 0.0),
                    "balanced_accuracy": realtime_metrics.get("balanced_accuracy", 0.0),
                    "auc_roc": curve_analysis.get("roc_curve", {}).get("auc", 0.0),
                    "auc_pr": curve_analysis.get("precision_recall_curve", {}).get(
                        "auc", 0.0
                    ),
                    "evaluation_type": "realtime",
                }
            else:
                # Validation evaluation: use optimized threshold metrics
                optimal_metrics = results.get("threshold_analysis", {}).get(
                    "optimal_metrics", {}
                )
                curve_analysis = results.get("curve_analysis", {})

                summary[session_name] = {
                    "total_frames": results["total_frames"],
                    "class_balance": results["class_balance"],
                    "threshold": optimal_metrics.get("threshold", 0.5),
                    "accuracy": optimal_metrics.get("accuracy", 0.0),
                    "f1_score": optimal_metrics.get("f1_score", 0.0),
                    "precision": optimal_metrics.get("precision", 0.0),
                    "recall": optimal_metrics.get("recall", 0.0),
                    "balanced_accuracy": optimal_metrics.get("balanced_accuracy", 0.0),
                    "auc_roc": curve_analysis.get("roc_curve", {}).get("auc", 0.0),
                    "auc_pr": curve_analysis.get("precision_recall_curve", {}).get(
                        "auc", 0.0
                    ),
                    "evaluation_type": "validation",
                }

        return summary

    def print_comparison_table(self) -> None:
        """Print a formatted comparison table of all evaluated sessions."""
        summary = self.get_session_summary()

        if not summary:
            print("No sessions evaluated yet.")
            return

        print(f"\n{'='*80}")
        print("📈 VAD EVALUATION COMPARISON ACROSS SESSIONS")
        print(f"{'='*80}")

        # Header
        print(
            f"{'Session':<12} {'Frames':<8} {'Balance':<8} {'Thresh':<7} {'Acc':<6} {'F1':<6} {'Prec':<6} {'Rec':<6} {'AUC-ROC':<7} {'AUC-PR':<7} {'Type':<9}"
        )
        print("-" * 95)

        # Data rows
        for session_name, metrics in summary.items():
            eval_type = metrics.get("evaluation_type", "validation")
            type_display = "realtime" if eval_type == "realtime" else "optimized"

            print(
                f"{session_name:<12} "
                f"{metrics['total_frames']:<8,} "
                f"{metrics['class_balance']:<8.1%} "
                f"{metrics['threshold']:<7.1f} "
                f"{metrics['accuracy']:<6.3f} "
                f"{metrics['f1_score']:<6.3f} "
                f"{metrics['precision']:<6.3f} "
                f"{metrics['recall']:<6.3f} "
                f"{metrics['auc_roc']:<7.3f} "
                f"{metrics['auc_pr']:<7.3f} "
                f"{type_display:<9}"
            )

        print(f"{'='*80}")


def create_vad_evaluator(config: Optional[Dict] = None) -> VADEvaluator:
    """
    Factory function to create VAD evaluator with sensible defaults.

    Args:
        config: Optional configuration overrides

    Returns:
        Configured VADEvaluator instance
    """
    default_config = {
        "verbose": True,
        "optimal_metric": "f1_score",  # Changed from 'f1' to 'f1_score'
        "threshold_range": np.arange(0.1, 1.0, 0.05),  # More granular threshold testing
        "use_realtime_evaluation": True,  # Enable real-time evaluation by default
    }

    if config:
        default_config.update(config)

    return VADEvaluator(config=default_config)
