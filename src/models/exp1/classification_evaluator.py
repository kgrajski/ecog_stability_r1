"""
Classification Evaluation Module for ECoG Stability Project - EXP1

Comprehensive evaluation metrics for multi-class classification models
using High Gamma Correlation (HG-C) features.

Classes: Enter, Right, Left, Up, Back, Down, SILENCE
Features: 2016 ventral-ventral correlation pairs

Author: kag
Created: 2025-01-16
Based on: src/models/exp0/classification_evaluator.py
"""

import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Suppress sklearn warnings during imports for cleaner output
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

from src.models.exp0.classification_models_utils import KRT_CLASS_NAMES


class ClassificationEvaluator:
    """
    Comprehensive evaluation class for multi-class classification models.

    Provides detailed 7-class classification metrics including:
    - Core metrics: Accuracy, Precision, Recall, F1 (micro/macro/weighted)
    - Confusion matrix analysis with class-specific performance
    - Per-class and overall performance reporting
    - Session-level aggregation and comparison
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize classification evaluator.

        Args:
            config: Configuration dictionary for evaluation settings
        """
        # Default configuration
        self.config = {
            "num_classes": 7,
            "class_names": list(KRT_CLASS_NAMES.values()),  # [Enter, Right, Left, Up, Back, Down, SILENCE]
            "report_per_class": True,
            "verbose": False,
        }

        if config:
            self.config.update(config)

        # Storage for session-level results
        self.session_results = defaultdict(dict)

        if self.config["verbose"]:
            print("Classification Evaluator initialized")
            print(f" -> Number of classes: {self.config['num_classes']}")
            print(f" -> Class names: {self.config['class_names']}")

    def evaluate_session(
        self,
        true_labels: np.ndarray,
        predicted_labels: np.ndarray,
        session_name: str,
        trial_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation for a complete session (dataset).

        Args:
            true_labels: Ground truth class labels (0-6 for KRT classes)
            predicted_labels: Model predicted class labels (0-6)
            session_name: Name of session/dataset (e.g., "train", "test", "validation")
            trial_indices: Optional trial indices for detailed reporting

        Returns:
            Dictionary with comprehensive evaluation metrics
        """
        if len(true_labels) != len(predicted_labels):
            raise ValueError(
                f"Length mismatch: {len(true_labels)} true vs {len(predicted_labels)} predicted"
            )

        # Determine evaluation type based on session name
        evaluation_type = "optimized" if session_name == "test" else "realtime"
        
        results = {
            "session_name": session_name,
            "total_frames": len(true_labels),
            "total_predictions": len(predicted_labels),  # For trial count in summary
            "num_classes": self.config["num_classes"],
            "class_names": self.config["class_names"],
            "evaluation_type": evaluation_type,
        }

        # Class distribution analysis
        class_distribution = self._analyze_class_distribution(true_labels)
        results["class_distribution"] = class_distribution

        # Core classification metrics
        core_metrics = self._compute_core_metrics(true_labels, predicted_labels)
        results["core_metrics"] = core_metrics

        # Confusion matrix analysis
        confusion_analysis = self._compute_confusion_matrix_analysis(
            true_labels, predicted_labels
        )
        results["confusion_analysis"] = confusion_analysis

        # Per-class detailed analysis
        if self.config["report_per_class"]:
            per_class_metrics = self._compute_per_class_metrics(
                true_labels, predicted_labels
            )
            results["per_class_metrics"] = per_class_metrics

        # Store results for session
        self.session_results[session_name] = results

        # Print summary if verbose
        if self.config["verbose"]:
            self._print_session_summary(results)

        return results

    def _analyze_class_distribution(self, true_labels: np.ndarray) -> Dict[str, Any]:
        """Analyze distribution of true class labels."""
        unique_classes, class_counts = np.unique(true_labels, return_counts=True)
        total_samples = len(true_labels)

        distribution = {}
        for class_idx, count in zip(unique_classes, class_counts):
            class_name = self.config["class_names"][class_idx] if class_idx < len(self.config["class_names"]) else f"Class_{class_idx}"
            distribution[class_name] = {
                "count": int(count),
                "percentage": float(count / total_samples * 100),
            }

        return {
            "total_samples": total_samples,
            "unique_classes": len(unique_classes),
            "distribution": distribution,
        }

    def _compute_core_metrics(
        self, true_labels: np.ndarray, predicted_labels: np.ndarray
    ) -> Dict[str, float]:
        """Compute core multi-class classification metrics."""
        
        metrics = {}
        
        # Overall accuracy
        metrics["accuracy"] = float(accuracy_score(true_labels, predicted_labels))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(true_labels, predicted_labels))
        
        # F1 scores (different averaging methods)
        metrics["f1_micro"] = float(f1_score(true_labels, predicted_labels, average="micro"))
        metrics["f1_macro"] = float(f1_score(true_labels, predicted_labels, average="macro"))
        metrics["f1_weighted"] = float(f1_score(true_labels, predicted_labels, average="weighted"))
        
        # Precision scores
        metrics["precision_micro"] = float(precision_score(true_labels, predicted_labels, average="micro"))
        metrics["precision_macro"] = float(precision_score(true_labels, predicted_labels, average="macro"))
        metrics["precision_weighted"] = float(precision_score(true_labels, predicted_labels, average="weighted"))
        
        # Recall scores
        metrics["recall_micro"] = float(recall_score(true_labels, predicted_labels, average="micro"))
        metrics["recall_macro"] = float(recall_score(true_labels, predicted_labels, average="macro"))
        metrics["recall_weighted"] = float(recall_score(true_labels, predicted_labels, average="weighted"))
        
        return metrics

    def _compute_confusion_matrix_analysis(
        self, true_labels: np.ndarray, predicted_labels: np.ndarray
    ) -> Dict[str, Any]:
        """Compute and analyze confusion matrix."""
        
        # Compute confusion matrix
        cm = confusion_matrix(true_labels, predicted_labels, labels=list(range(self.config["num_classes"])))
        
        # Convert to standard Python types for JSON serialization
        cm_list = cm.tolist()
        
        # Compute per-class accuracy from confusion matrix
        per_class_accuracy = {}
        for i in range(self.config["num_classes"]):
            class_name = self.config["class_names"][i] if i < len(self.config["class_names"]) else f"Class_{i}"
            if cm[i, :].sum() > 0:  # Avoid division by zero
                accuracy = cm[i, i] / cm[i, :].sum()
                per_class_accuracy[class_name] = float(accuracy)
            else:
                per_class_accuracy[class_name] = 0.0
        
        # Overall metrics from confusion matrix
        total_correct = np.trace(cm)
        total_samples = np.sum(cm)
        overall_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return {
            "confusion_matrix": cm_list,
            "per_class_accuracy": per_class_accuracy,
            "overall_accuracy": float(overall_accuracy),
            "total_samples": int(total_samples),
            "total_correct": int(total_correct),
        }

    def _compute_per_class_metrics(
        self, true_labels: np.ndarray, predicted_labels: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """Compute detailed per-class metrics."""
        
        # Use sklearn's classification_report for detailed per-class metrics
        report = classification_report(
            true_labels, 
            predicted_labels,
            labels=list(range(self.config["num_classes"])),
            target_names=self.config["class_names"],
            output_dict=True,
            zero_division=0
        )
        
        # Extract per-class metrics
        per_class_metrics = {}
        for i, class_name in enumerate(self.config["class_names"]):
            if class_name in report:
                per_class_metrics[class_name] = {
                    "precision": float(report[class_name]["precision"]),
                    "recall": float(report[class_name]["recall"]),
                    "f1_score": float(report[class_name]["f1-score"]),
                    "support": int(report[class_name]["support"]),
                }
        
        # Add aggregate metrics
        if "macro avg" in report:
            per_class_metrics["macro_avg"] = {
                "precision": float(report["macro avg"]["precision"]),
                "recall": float(report["macro avg"]["recall"]),
                "f1_score": float(report["macro avg"]["f1-score"]),
                "support": int(report["macro avg"]["support"]),
            }
        
        if "weighted avg" in report:
            per_class_metrics["weighted_avg"] = {
                "precision": float(report["weighted avg"]["precision"]),
                "recall": float(report["weighted avg"]["recall"]),
                "f1_score": float(report["weighted avg"]["f1-score"]),
                "support": int(report["weighted avg"]["support"]),
            }
        
        return per_class_metrics

    def _print_session_summary(self, results: Dict[str, Any]) -> None:
        """Print formatted summary of session evaluation."""
        
        print(f"\n{'='*60}")
        print(f"Classification Evaluation Summary: {results['session_name']}")
        print(f"{'='*60}")
        
        # Basic info
        print(f"Total frames: {results['total_frames']:,}")
        print(f"Number of classes: {results['num_classes']}")
        
        # Core metrics
        core = results["core_metrics"]
        print(f"\nCore Metrics:")
        print(f"  Accuracy: {core['accuracy']:.4f}")
        print(f"  Balanced Accuracy: {core['balanced_accuracy']:.4f}")
        print(f"  F1 (macro): {core['f1_macro']:.4f}")
        print(f"  F1 (weighted): {core['f1_weighted']:.4f}")
        
        # Class distribution
        if "class_distribution" in results:
            print(f"\nClass Distribution:")
            for class_name, stats in results["class_distribution"]["distribution"].items():
                print(f"  {class_name}: {stats['count']} ({stats['percentage']:.1f}%)")
        
        # Per-class accuracy
        if "confusion_analysis" in results:
            print(f"\nPer-Class Accuracy:")
            for class_name, accuracy in results["confusion_analysis"]["per_class_accuracy"].items():
                print(f"  {class_name}: {accuracy:.4f}")

    def get_aggregate_metrics(self, session_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Get aggregated metrics across multiple sessions.
        
        Args:
            session_names: List of session names to aggregate (None for all)
            
        Returns:
            Dictionary with aggregated metrics
        """
        if session_names is None:
            session_names = list(self.session_results.keys())
        
        if not session_names:
            return {}
        
        # Aggregate core metrics
        aggregate_metrics = defaultdict(list)
        
        for session_name in session_names:
            if session_name in self.session_results:
                session_results = self.session_results[session_name]
                
                for metric_name, value in session_results["core_metrics"].items():
                    aggregate_metrics[metric_name].append(value)
        
        # Compute summary statistics
        summary = {}
        for metric_name, values in aggregate_metrics.items():
            if values:
                summary[metric_name] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "values": values,
                }
        
        return {
            "sessions": session_names,
            "metrics": summary,
            "num_sessions": len(session_names),
        }
    
    def get_summary(self):
        """Get summary of all evaluated sessions."""
        return self.session_results
    
    def print_comparison_table(self):
        """
        Print VAD-style comparison table for classification results across sessions.
        
        Implements hierarchical summary:
        1. Primary table with overall metrics per session
        2. Per-class performance breakdown  
        3. Key insights summary
        """
        summary = self.get_summary()
        
        if not summary:
            print("No sessions evaluated yet.")
            return

        print(f"\n{'='*84}")
        print("📊 CLASSIFICATION EVALUATION COMPARISON ACROSS SESSIONS")
        print(f"{'='*84}")

        # Header for primary table
        print(
            f"{'Session':<12} {'Trials':<7} {'Classes':<8} {'Acc':<6} {'F1-Mac':<6} {'F1-Wei':<6} {'Bal-Acc':<7} {'Type':<9}"
        )
        print("-" * 84)

        # Data rows for primary table
        for session_name, results in summary.items():
            core_metrics = results["core_metrics"]
            eval_type = results.get("evaluation_type", "realtime")
            type_display = "realtime" if eval_type == "realtime" else "optimized"
            
            # Calculate number of trials from total_predictions
            num_trials = results.get("total_predictions", 0)

            print(
                f"{session_name:<12} "
                f"{num_trials:<7} "
                f"{'7':<8} "  # Always 7 classes for KRT
                f"{core_metrics['accuracy']:<6.3f} "
                f"{core_metrics['f1_macro']:<6.3f} "
                f"{core_metrics['f1_weighted']:<6.3f} "
                f"{core_metrics['balanced_accuracy']:<7.3f} "
                f"{type_display:<9}"
            )

        print(f"{'='*84}")
        
        # Per-class performance breakdown
        print(f"\n📊 Per-Class Performance (F1 Scores):")
        
        # Class names header
        class_names = ["SILENCE", "Back", "Down", "Enter", "Left", "Right", "Up"]
        header = f"{'Session':<12} " + " ".join([f"{name:<7}" for name in class_names])
        print(header)
        print("-" * (12 + 7 * len(class_names) + len(class_names) - 1))
        
        # Per-class F1 scores for each session
        for session_name, results in summary.items():
            per_class_metrics = results["per_class_metrics"]
            
            # Format F1 scores for each class (using class names, not indices)
            f1_row = f"{session_name:<12} "
            for class_name in class_names:
                if class_name in per_class_metrics:
                    f1_score = per_class_metrics[class_name].get("f1_score", 0.0)
                else:
                    f1_score = 0.0
                f1_row += f"{f1_score:<7.3f} "
            
            print(f1_row.rstrip())
        
        # Key insights summary
        self._print_insights_summary(summary)
    
    def _print_insights_summary(self, summary):
        """Print key insights from classification results."""
        if not summary:
            return
            
        print(f"\n🎯 Classification Insights:")
        
        # Find best and worst performing classes across test session
        test_results = summary.get("test", summary.get("validation", None))
        if test_results:
            per_class_metrics = test_results["per_class_metrics"]
            class_names = ["SILENCE", "Back", "Down", "Enter", "Left", "Right", "Up"]
            
            # Find best and worst classes based on F1 scores
            valid_classes = [(name, per_class_metrics[name]["f1_score"]) 
                           for name in class_names if name in per_class_metrics]
            
            if valid_classes:
                best_class_name, best_f1 = max(valid_classes, key=lambda x: x[1])
                worst_class_name, worst_f1 = min(valid_classes, key=lambda x: x[1])
                
                print(f"   • Best performing class: {best_class_name} (F1: {best_f1:.3f} on test)")
                print(f"   • Most challenging class: {worst_class_name} (F1: {worst_f1:.3f} on test)")
            
            # Online degradation analysis if we have test and online_1
            if "test" in summary and "online_1" in summary:
                test_f1_macro = summary["test"]["core_metrics"]["f1_macro"]
                online1_f1_macro = summary["online_1"]["core_metrics"]["f1_macro"]
                degradation = ((test_f1_macro - online1_f1_macro) / test_f1_macro) * 100
                
                print(f"   • Online degradation: {degradation:+.1f}% F1-macro from test to online_1")
            
            # Class imbalance impact
            test_acc = test_results["core_metrics"]["accuracy"]
            test_f1_macro = test_results["core_metrics"]["f1_macro"]
            test_f1_weighted = test_results["core_metrics"]["f1_weighted"]
            
            if test_f1_weighted > test_f1_macro + 0.1:  # Significant difference
                print(f"   • Class imbalance impact: High weighted F1 ({test_f1_weighted:.3f}) vs macro F1 ({test_f1_macro:.3f})")
        
        print(f"{'='*84}")


def create_classification_evaluator(config: Optional[Dict] = None) -> ClassificationEvaluator:
    """
    Factory function to create classification evaluator.
    
    Args:
        config: Optional configuration dictionary
        
    Returns:
        ClassificationEvaluator instance
    """
    return ClassificationEvaluator(config=config)
