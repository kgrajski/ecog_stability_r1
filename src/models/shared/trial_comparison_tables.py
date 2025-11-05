"""
Professional table generation for trial-level classification comparison.

Generates formatted tables comparing feature types (HGLP vs HG-C), 
aggregation methods, sessions, and labeling conditions.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
from tabulate import tabulate


def generate_master_comparison_table(results: Dict[str, Any], method: str = "cumulative_log_odds") -> str:
    """
    Generate master comparison table across feature types and sessions.
    
    Args:
        results: Nested dictionary with analysis results
        method: Aggregation method to display
        
    Returns:
        Formatted table string
    """
    # Extract results for the specified method
    method_results = results.get(method, {})
    
    # Define feature types and sessions (match workflow naming)
    feature_types = [
        "exp0_classification_correct_labels", 
        "exp0_classification_permuted_labels",
        "exp1_classification_correct_labels", 
        "exp1_classification_permuted_labels"
    ]
    sessions = ["test", "validation", "online_1", "online_2", "online_3"]
    
    # Build table data
    table_data = []
    headers = ["Feature Type"] + [f"{sess.title()} F1|Acc" for sess in sessions] + ["Overall F1|Acc"]
    
    for feature_type in feature_types:
        if feature_type not in method_results:
            continue
        
        # Create readable display names
        if feature_type == "exp0_classification_correct_labels":
            display_name = "HGLP Normal"
        elif feature_type == "exp0_classification_permuted_labels":
            display_name = "HGLP Permuted"
        elif feature_type == "exp1_classification_correct_labels":
            display_name = "HG-C Normal"
        elif feature_type == "exp1_classification_permuted_labels":
            display_name = "HG-C Permuted"
        else:
            display_name = feature_type.replace("_", " ").title()
            
        row = [display_name]
        feature_results = method_results[feature_type]
        
        session_f1s = []
        session_accs = []
        
        # Session-wise metrics
        for session in sessions:
            if session in feature_results:
                f1 = feature_results[session].get("f1_macro", 0.0)
                acc = feature_results[session].get("accuracy", 0.0)
                row.append(f"{f1:.3f}|{acc:.3f}")
                session_f1s.append(f1)
                session_accs.append(acc)
            else:
                row.append("---|---")
        
        # Overall metrics (average across sessions)
        if session_f1s:
            overall_f1 = np.mean(session_f1s)
            overall_acc = np.mean(session_accs)
            row.append(f"{overall_f1:.3f}|{overall_acc:.3f}")
        else:
            row.append("---|---")
        
        table_data.append(row)
    
    # Add performance gap analysis
    if len(table_data) >= 4:  # Have all feature types
        gap_row = ["Performance Gap (Normal - Permuted)"]
        for col_idx in range(1, len(headers)):
            try:
                hglp_normal = float(table_data[0][col_idx].split("|")[0])
                hglp_permuted = float(table_data[1][col_idx].split("|")[0])
                hgc_normal = float(table_data[2][col_idx].split("|")[0])
                hgc_permuted = float(table_data[3][col_idx].split("|")[0])
                
                hglp_gap = hglp_normal - hglp_permuted
                hgc_gap = hgc_normal - hgc_permuted
                gap_row.append(f"{hglp_gap:.3f}|{hgc_gap:.3f}")
            except (ValueError, IndexError):
                gap_row.append("---|---")
        
        table_data.append([""] * len(headers))  # Separator
        table_data.append(gap_row)
    
    # Format table
    table_str = f"\n{'='*80}\n"
    table_str += f"TRIAL-LEVEL CLASSIFICATION COMPARISON - {method.upper()}\n"
    table_str += f"{'='*80}\n"
    table_str += tabulate(table_data, headers=headers, tablefmt="grid", stralign="center")
    table_str += f"\n{'='*80}\n"
    
    return table_str


def generate_method_comparison_table(results: Dict[str, Any], feature_type: str = "exp0_classification_correct_labels", session: str = "test") -> str:
    """
    Generate comparison table across aggregation methods for a specific feature type and session.
    
    Args:
        results: Nested dictionary with analysis results
        feature_type: Feature type to analyze
        session: Session to analyze
        
    Returns:
        Formatted table string
    """
    methods = ["cumulative_log_odds", "windowed_evidence", "viterbi_lite", "majority_vote_baseline"]
    metrics = ["accuracy", "f1_macro", "f1_weighted", "f1_micro", "precision_macro", "recall_macro"]
    
    # Build table data
    table_data = []
    headers = ["Method"] + [metric.replace("_", "-").title() for metric in metrics]
    
    for method in methods:
        if method not in results:
            continue
            
        method_results = results[method]
        if feature_type not in method_results or session not in method_results[feature_type]:
            continue
        
        session_results = method_results[feature_type][session]
        
        row = [method.replace("_", " ").title()]
        for metric in metrics:
            value = session_results.get(metric, 0.0)
            row.append(f"{value:.3f}")
        
        table_data.append(row)
    
    # Format table
    table_str = f"\n{'='*80}\n"
    table_str += f"AGGREGATION METHOD COMPARISON - {feature_type.upper()} - {session.upper()}\n"
    table_str += f"{'='*80}\n"
    table_str += tabulate(table_data, headers=headers, tablefmt="grid", stralign="center")
    table_str += f"\n{'='*80}\n"
    
    return table_str


def generate_confusion_matrix_comparison(results: Dict[str, Any], method: str = "cumulative_log_odds") -> str:
    """
    Generate side-by-side confusion matrix comparison.
    
    Args:
        results: Nested dictionary with analysis results
        method: Aggregation method to display
        
    Returns:
        Formatted comparison string
    """
    method_results = results.get(method, {})
    
    output = f"\n{'='*80}\n"
    output += f"CONFUSION MATRIX COMPARISON - {method.upper()}\n"
    output += f"{'='*80}\n"
    
    feature_types = ["exp0_classification_correct_labels", "exp1_classification_correct_labels"]  # Focus on normal labeling
    sessions = ["test", "validation", "online_1"]  # Key sessions
    
    for session in sessions:
        output += f"\n{session.upper()} SESSION:\n"
        output += f"{'-'*40}\n"
        
        for feature_type in feature_types:
            if feature_type not in method_results or session not in method_results[feature_type]:
                continue
                
            session_results = method_results[feature_type][session]
            conf_matrix = session_results.get("confusion_matrix", [])
            class_names = session_results.get("class_names", [])
            
            if conf_matrix and class_names:
                # Create readable display name for confusion matrix
                if feature_type == "exp0_classification_correct_labels":
                    display_name = "HGLP Normal"
                elif feature_type == "exp1_classification_correct_labels":
                    display_name = "HG-C Normal"
                else:
                    display_name = feature_type.replace('_', ' ').title()
                    
                output += f"\n{display_name}:\n"
                
                # Create DataFrame for better formatting
                df = pd.DataFrame(conf_matrix, index=class_names, columns=class_names)
                output += df.to_string()
                output += "\n"
    
    output += f"{'='*80}\n"
    return output


def generate_session_stability_report(results: Dict[str, Any], method: str = "cumulative_log_odds") -> str:
    """
    Generate session stability analysis report.
    
    Args:
        results: Nested dictionary with analysis results
        method: Aggregation method to analyze
        
    Returns:
        Formatted stability report string
    """
    method_results = results.get(method, {})
    
    output = f"\n{'='*80}\n"
    output += f"SESSION STABILITY ANALYSIS - {method.upper()}\n"
    output += f"{'='*80}\n"
    
    # Analyze performance degradation from test to online sessions
    feature_types = ["exp0_classification_correct_labels", "exp1_classification_correct_labels"]
    sessions = ["test", "validation", "online_1", "online_2", "online_3"]
    
    table_data = []
    headers = ["Feature Type", "Test→Val Drop", "Test→Online1 Drop", "Test→Online2 Drop", "Test→Online3 Drop", "Avg Degradation"]
    
    for feature_type in feature_types:
        if feature_type not in method_results:
            continue
            
        feature_results = method_results[feature_type]
        
        # Get test performance as baseline
        test_f1 = feature_results.get("test", {}).get("f1_macro", 0.0)
        
        # Create readable display names for stability analysis
        if feature_type == "exp0_classification_correct_labels":
            display_name = "HGLP Normal"
        elif feature_type == "exp1_classification_correct_labels":
            display_name = "HG-C Normal"
        else:
            display_name = feature_type.replace("_", " ").title()
            
        row = [display_name]
        drops = []
        
        for session in sessions[1:]:  # Skip test session
            if session in feature_results:
                session_f1 = feature_results[session].get("f1_macro", 0.0)
                drop = test_f1 - session_f1
                row.append(f"{drop:.3f}")
                drops.append(drop)
            else:
                row.append("---")
        
        # Average degradation
        if drops:
            avg_drop = np.mean(drops)
            row.append(f"{avg_drop:.3f}")
        else:
            row.append("---")
        
        table_data.append(row)
    
    output += tabulate(table_data, headers=headers, tablefmt="grid", stralign="center")
    output += f"\n{'='*80}\n"
    
    return output


def save_all_tables(results: Dict[str, Any], output_dir: Path) -> List[Path]:
    """
    Save all comparison tables to files.
    
    Args:
        results: Analysis results dictionary
        output_dir: Directory to save tables
        
    Returns:
        List of saved file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    
    # Save master comparison for each method
    methods = ["cumulative_log_odds", "windowed_evidence", "viterbi_lite", "majority_vote_baseline"]
    
    for method in methods:
        if method in results:
            # Master comparison table
            table_str = generate_master_comparison_table(results, method)
            file_path = output_dir / f"master_comparison_{method}.txt"
            with open(file_path, "w") as f:
                f.write(table_str)
            saved_files.append(file_path)
            
            # Method comparison (for first method only to avoid duplication)
            if method == methods[0]:
                method_table = generate_method_comparison_table(results, "exp0_classification_correct_labels", "test")
                file_path = output_dir / "method_comparison_hglp_test.txt"
                with open(file_path, "w") as f:
                    f.write(method_table)
                saved_files.append(file_path)
            
            # Confusion matrix comparison
            conf_table = generate_confusion_matrix_comparison(results, method)
            file_path = output_dir / f"confusion_matrices_{method}.txt"
            with open(file_path, "w") as f:
                f.write(conf_table)
            saved_files.append(file_path)
            
            # Session stability report
            stability_report = generate_session_stability_report(results, method)
            file_path = output_dir / f"session_stability_{method}.txt"
            with open(file_path, "w") as f:
                f.write(stability_report)
            saved_files.append(file_path)
    
    # Save summary CSV for further analysis
    summary_df = create_summary_dataframe(results)
    csv_path = output_dir / "trial_analysis_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    saved_files.append(csv_path)
    
    print(f"📊 Saved {len(saved_files)} analysis tables to: {output_dir}")
    for file_path in saved_files:
        print(f"   📄 {file_path.name}")
    
    return saved_files


def create_summary_dataframe(results: Dict[str, Any]) -> pd.DataFrame:
    """
    Create a summary DataFrame with all results for further analysis.
    
    Args:
        results: Analysis results dictionary
        
    Returns:
        Summary DataFrame
    """
    rows = []
    
    for method, method_results in results.items():
        for feature_type, feature_results in method_results.items():
            for session, session_results in feature_results.items():
                row = {
                    "method": method,
                    "feature_type": feature_type,
                    "session": session,
                    "accuracy": session_results.get("accuracy", 0.0),
                    "f1_macro": session_results.get("f1_macro", 0.0),
                    "f1_weighted": session_results.get("f1_weighted", 0.0),
                    "f1_micro": session_results.get("f1_micro", 0.0),
                    "precision_macro": session_results.get("precision_macro", 0.0),
                    "recall_macro": session_results.get("recall_macro", 0.0),
                    "num_trials": session_results.get("num_trials", 0),
                }
                rows.append(row)
    
    return pd.DataFrame(rows)


# TODO: Statistical significance testing
def compare_feature_performance_significance(hglp_results: Dict, hgc_results: Dict) -> Dict[str, Any]:
    """
    TODO: Implement statistical testing methods:
    - McNemar's test for paired trial classifications
    - Bootstrap confidence intervals for metric differences  
    - Wilcoxon signed-rank test for session-wise comparisons
    - Bonferroni correction for multiple comparisons
    """
    return {
        "todo": "Statistical significance testing not yet implemented",
        "methods_to_implement": [
            "McNemar's test",
            "Bootstrap confidence intervals", 
            "Wilcoxon signed-rank test",
            "Bonferroni correction"
        ]
    }


def compute_effect_sizes(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    TODO: Effect size calculations:
    - Cohen's d for metric differences
    - Cliff's delta for non-parametric effect sizes
    """
    return {
        "todo": "Effect size calculations not yet implemented",
        "methods_to_implement": [
            "Cohen's d",
            "Cliff's delta"
        ]
    }


# TODO: AUC/AUC-PR analysis for binary classification scenarios
def compute_binary_classification_aucs(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    TODO: Implement AUC analysis for:
    1. SILENCE vs NOT-SILENCE (primary clinical relevance)
    2. Each word vs ALL-OTHER-CLASSES (one-vs-rest)
    3. High-confidence vs Low-confidence predictions
    4. Correct vs Incorrect trial classifications
    
    Metrics to compute:
    - ROC-AUC for each binary scenario
    - Precision-Recall AUC for imbalanced scenarios
    - Calibration curves for probability quality assessment
    """
    return {
        "todo": "AUC analysis not yet implemented",
        "binary_scenarios": [
            "SILENCE vs NOT-SILENCE",
            "Each word vs ALL-OTHER-CLASSES", 
            "High-confidence vs Low-confidence",
            "Correct vs Incorrect classifications"
        ],
        "metrics_to_implement": [
            "ROC-AUC",
            "Precision-Recall AUC",
            "Calibration curves"
        ]
    }


def generate_auc_comparison_tables(results: Dict[str, Any]) -> str:
    """
    TODO: Professional tables showing:
    Feature Type | SIL-vs-REST AUC | Word1-vs-REST AUC | ... | Overall AUC
    """
    return "TODO: AUC comparison tables not yet implemented"
