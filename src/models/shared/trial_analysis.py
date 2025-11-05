"""
Core trial-level analysis methods for frame-based predictions.

Feature-agnostic methods for aggregating frame-level predictions into trial decisions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix


# Class mapping for consistent analysis (following EXP0 pattern)
KRT_CLASS_MAPPING = {
    "SILENCE": 0,
    "Back": 1,
    "Down": 2,
    "Enter": 3,
    "Left": 4,
    "Right": 5,
    "Up": 6
}
KRT_CLASS_NAMES = {v: k for k, v in KRT_CLASS_MAPPING.items()}


def compute_cumulative_log_odds(
    trial_probabilities: np.ndarray, 
    silence_gate_threshold: float = 0.2
) -> Dict[str, float]:
    """
    Compute cumulative log-odds scores vs SILENCE for each class.
    
    Args:
        trial_probabilities: Shape (seq_len, num_classes) probability matrix
        silence_gate_threshold: Only include frames where P(SILENCE) < threshold
        
    Returns:
        Dictionary mapping class names to cumulative log-odds scores
    """
    # Gate frames by speechiness (exclude strong SILENCE frames)
    silence_probs = trial_probabilities[:, 0]  # SILENCE is class 0
    speech_mask = silence_probs < silence_gate_threshold
    
    if not np.any(speech_mask):
        # All frames are SILENCE - return zero scores for all words
        return {KRT_CLASS_NAMES[i]: 0.0 for i in range(1, len(KRT_CLASS_NAMES))}
    
    # Compute log-odds vs SILENCE for gated frames
    gated_probs = trial_probabilities[speech_mask]
    scores = {}
    
    for class_idx in range(1, trial_probabilities.shape[1]):  # Skip SILENCE (class 0)
        class_name = KRT_CLASS_NAMES[class_idx]
        
        # Log-odds: log(P_class) - log(P_SILENCE)
        log_odds = np.log(gated_probs[:, class_idx] + 1e-8) - np.log(gated_probs[:, 0] + 1e-8)
        scores[class_name] = np.sum(log_odds)
    
    return scores


def predict_trial_from_log_odds(
    log_odds_scores: Dict[str, float], 
    decision_threshold: float = 0.0
) -> str:
    """
    Make trial-level prediction from log-odds scores.
    
    Args:
        log_odds_scores: Dictionary of class names to cumulative scores
        decision_threshold: Minimum score required to predict a word (vs SILENCE)
        
    Returns:
        Predicted class name
    """
    if not log_odds_scores:
        return "SILENCE"
    
    max_class = max(log_odds_scores.keys(), key=lambda k: log_odds_scores[k])
    max_score = log_odds_scores[max_class]
    
    if max_score > decision_threshold:
        return max_class
    else:
        return "SILENCE"


def apply_viterbi_lite(
    trial_probabilities: np.ndarray,
    lambda_onset: float = 2.0,
    lambda_offset: float = 2.0, 
    lambda_hop: float = 10.0,
    min_segment_length: int = 20,
    segment_quality_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Apply Viterbi-lite decoding with mini finite state machine.
    
    States: {SILENCE} ∪ {WORD_k}
    Enforces SILENCE→WORD→SILENCE structure with transition penalties.
    
    Args:
        trial_probabilities: Shape (seq_len, num_classes) probability matrix
        lambda_onset: Penalty for SILENCE → WORD transitions
        lambda_offset: Penalty for WORD → SILENCE transitions
        lambda_hop: Penalty for WORD → WORD transitions (different words)
        min_segment_length: Minimum frames for valid word segment
        segment_quality_threshold: Minimum avg log-odds vs SILENCE for valid segment
        
    Returns:
        Dictionary mapping class names to segment quality scores
    """
    seq_len, num_classes = trial_probabilities.shape
    num_states = num_classes  # SILENCE + 6 words
    
    # Emission costs (negative log probabilities)
    emission_costs = -np.log(trial_probabilities + 1e-8)  # (seq_len, num_states)
    
    # Viterbi tables
    viterbi_costs = np.full((seq_len, num_states), np.inf)
    viterbi_path = np.full((seq_len, num_states), -1, dtype=int)
    
    # Initialize first frame (start in SILENCE)
    viterbi_costs[0, 0] = emission_costs[0, 0]  # SILENCE state
    for state in range(1, num_states):  # Word states
        viterbi_costs[0, state] = emission_costs[0, state] + lambda_onset
    
    # Forward pass
    for t in range(1, seq_len):
        for curr_state in range(num_states):
            best_cost = np.inf
            best_prev = -1
            
            for prev_state in range(num_states):
                if viterbi_costs[t-1, prev_state] == np.inf:
                    continue
                    
                # Transition cost
                if prev_state == curr_state:
                    transition_cost = 0  # Stay in same state
                elif prev_state == 0 and curr_state > 0:
                    transition_cost = lambda_onset  # SILENCE → WORD
                elif prev_state > 0 and curr_state == 0:
                    transition_cost = lambda_offset  # WORD → SILENCE
                elif prev_state > 0 and curr_state > 0 and prev_state != curr_state:
                    transition_cost = lambda_hop  # WORD → WORD (different)
                else:
                    transition_cost = 0
                
                total_cost = viterbi_costs[t-1, prev_state] + transition_cost + emission_costs[t, curr_state]
                
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_prev = prev_state
            
            viterbi_costs[t, curr_state] = best_cost
            viterbi_path[t, curr_state] = best_prev
    
    # Backward pass - find best ending state
    best_final_state = np.argmin(viterbi_costs[-1, :])
    
    # Reconstruct path
    path = []
    state = best_final_state
    for t in range(seq_len-1, -1, -1):
        path.append(state)
        if t > 0:
            state = viterbi_path[t, state]
    path.reverse()
    
    # Analyze segments and compute quality scores
    scores = {}
    
    # Find word segments in the path
    segments = []
    current_segment = None
    
    for t, state in enumerate(path):
        if state == 0:  # SILENCE
            if current_segment is not None:
                current_segment['end'] = t
                segments.append(current_segment)
                current_segment = None
        else:  # WORD state
            if current_segment is None or current_segment['state'] != state:
                if current_segment is not None:
                    current_segment['end'] = t
                    segments.append(current_segment)
                current_segment = {'state': state, 'start': t, 'end': t+1}
            else:
                current_segment['end'] = t+1
    
    if current_segment is not None:
        current_segment['end'] = seq_len
        segments.append(current_segment)
    
    # Evaluate segment quality and assign scores
    for class_idx in range(1, num_classes):  # Skip SILENCE
        class_name = KRT_CLASS_NAMES[class_idx]
        
        # Find best segment for this class
        best_score = -np.inf
        
        for segment in segments:
            if segment['state'] == class_idx:
                start, end = segment['start'], segment['end']
                length = end - start
                
                if length >= min_segment_length:
                    # Compute average log-odds vs SILENCE for this segment
                    segment_probs = trial_probabilities[start:end]
                    log_odds = np.mean(
                        np.log(segment_probs[:, class_idx] + 1e-8) - 
                        np.log(segment_probs[:, 0] + 1e-8)
                    )
                    
                    if log_odds > best_score:
                        best_score = log_odds
        
        scores[class_name] = best_score if best_score > -np.inf else -10.0
    
    return scores


def apply_windowed_evidence(
    trial_probabilities: np.ndarray,
    window_size: int = 90,
    step_size: int = 1
) -> Dict[str, float]:
    """
    Compute windowed evidence aggregation for each class.
    
    Args:
        trial_probabilities: Shape (seq_len, num_classes) probability matrix
        window_size: Size of sliding window in frames
        step_size: Step size for sliding window
        
    Returns:
        Dictionary mapping class names to maximum windowed log-odds scores
    """
    seq_len = trial_probabilities.shape[0]
    
    if seq_len < window_size:
        # Fall back to cumulative if trial is shorter than window
        return compute_cumulative_log_odds(trial_probabilities)
    
    max_scores = {}
    
    for class_idx in range(1, trial_probabilities.shape[1]):  # Skip SILENCE
        class_name = KRT_CLASS_NAMES[class_idx]
        window_scores = []
        
        for start_idx in range(0, seq_len - window_size + 1, step_size):
            end_idx = start_idx + window_size
            window_probs = trial_probabilities[start_idx:end_idx]
            
            # Compute log-odds for this window
            log_odds = np.log(window_probs[:, class_idx] + 1e-8) - np.log(window_probs[:, 0] + 1e-8)
            window_score = np.sum(log_odds)
            window_scores.append(window_score)
        
        max_scores[class_name] = max(window_scores) if window_scores else 0.0
    
    return max_scores


def apply_majority_vote_baseline(
    trial_probabilities: np.ndarray,
    confidence_threshold: float = 0.7
) -> Dict[str, float]:
    """
    Simple majority vote baseline with confidence threshold.
    
    Args:
        trial_probabilities: Shape (seq_len, num_classes) probability matrix
        confidence_threshold: Minimum average probability for word prediction
        
    Returns:
        Dictionary mapping class names to confidence scores
    """
    # Get frame-wise predictions
    frame_predictions = np.argmax(trial_probabilities, axis=1)
    
    # Count votes for each class
    unique_classes, counts = np.unique(frame_predictions, return_counts=True)
    total_frames = len(frame_predictions)
    
    scores = {}
    
    for class_idx in range(1, trial_probabilities.shape[1]):  # Skip SILENCE
        class_name = KRT_CLASS_NAMES[class_idx]
        
        # Find count for this class
        class_count = 0
        if class_idx in unique_classes:
            class_count = counts[unique_classes == class_idx][0]
        
        # Compute average probability for frames where this class was predicted
        if class_count > 0:
            class_frames = frame_predictions == class_idx
            avg_confidence = np.mean(trial_probabilities[class_frames, class_idx])
            vote_fraction = class_count / total_frames
            
            # Combined score: vote fraction * average confidence
            scores[class_name] = vote_fraction * avg_confidence
        else:
            scores[class_name] = 0.0
    
    return scores


def evaluate_trial_predictions(
    true_labels: List[str], 
    predicted_labels: List[str]
) -> Dict[str, Any]:
    """
    Evaluate trial-level predictions using standard metrics.
    
    Args:
        true_labels: List of true class names
        predicted_labels: List of predicted class names
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Convert class names to indices for sklearn
    true_indices = [KRT_CLASS_MAPPING[label] for label in true_labels]
    pred_indices = [KRT_CLASS_MAPPING[label] for label in predicted_labels]
    
    # Compute metrics
    accuracy = accuracy_score(true_indices, pred_indices)
    f1_macro = f1_score(true_indices, pred_indices, average='macro', zero_division=0)
    f1_weighted = f1_score(true_indices, pred_indices, average='weighted', zero_division=0)
    f1_micro = f1_score(true_indices, pred_indices, average='micro', zero_division=0)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        true_indices, pred_indices, average=None, zero_division=0
    )
    
    # Macro-averaged metrics
    precision_macro, recall_macro, _, _ = precision_recall_fscore_support(
        true_indices, pred_indices, average='macro', zero_division=0
    )
    
    per_class_metrics = {}
    for i, class_name in KRT_CLASS_NAMES.items():
        if i < len(precision):
            per_class_metrics[class_name] = {
                "precision": precision[i],
                "recall": recall[i],
                "f1_score": f1[i],
                "support": support[i]
            }
    
    # Confusion matrix
    conf_matrix = confusion_matrix(
        true_indices, pred_indices, 
        labels=list(range(len(KRT_CLASS_NAMES)))
    )
    
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "f1_micro": f1_micro,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": conf_matrix.tolist(),
        "class_names": list(KRT_CLASS_NAMES.values()),
        "num_trials": len(true_labels)
    }


def analyze_trial_dataframe(
    df: pd.DataFrame, 
    aggregation_method: str = "cumulative_log_odds",
    **method_kwargs
) -> Dict[str, Any]:
    """
    Analyze trial-level performance from a predictions DataFrame.
    
    Args:
        df: DataFrame with frame predictions (from load_frame_predictions_csv)
        aggregation_method: Method to use ("cumulative_log_odds", "windowed_evidence")
        **method_kwargs: Additional arguments for aggregation method
        
    Returns:
        Dictionary with analysis results
    """
    from src.models.shared.frame_predictions_io import get_trial_frame_data  # noqa: E402
    
    true_labels = []
    predicted_labels = []
    trial_scores = []
    
    print(f"🔍 Analyzing {len(df)} trials using {aggregation_method}")
    
    for trial_idx in range(len(df)):
        # Get trial data
        trial_data = get_trial_frame_data(df, trial_idx)
        probabilities = trial_data["probabilities"]
        true_stimulus = trial_data["metadata"]["stimulus_name"]
        
        # Apply aggregation method
        if aggregation_method == "cumulative_log_odds":
            # Split kwargs: some for compute function, some for predict function
            silence_gate_threshold = method_kwargs.get("silence_gate_threshold", 0.2)
            decision_threshold = method_kwargs.get("decision_threshold", 0.0)
            scores = compute_cumulative_log_odds(probabilities, silence_gate_threshold=silence_gate_threshold)
            predicted_stimulus = predict_trial_from_log_odds(scores, decision_threshold=decision_threshold)
        elif aggregation_method == "windowed_evidence":
            # Only pass relevant kwargs to each function
            window_kwargs = {k: v for k, v in method_kwargs.items() if k in ["window_size", "step_size"]}
            decision_threshold = method_kwargs.get("decision_threshold", 0.0)
            scores = apply_windowed_evidence(probabilities, **window_kwargs)
            predicted_stimulus = predict_trial_from_log_odds(scores, decision_threshold=decision_threshold)
        elif aggregation_method == "viterbi_lite":
            # Viterbi handles decision internally, no separate predict step needed
            viterbi_kwargs = {k: v for k, v in method_kwargs.items() if k != "decision_threshold"}
            scores = apply_viterbi_lite(probabilities, **viterbi_kwargs)
            predicted_stimulus = predict_trial_from_log_odds(scores)
        elif aggregation_method == "majority_vote_baseline":
            # Majority vote handles decision internally
            majority_kwargs = {k: v for k, v in method_kwargs.items() if k != "decision_threshold"}
            scores = apply_majority_vote_baseline(probabilities, **majority_kwargs)
            predicted_stimulus = predict_trial_from_log_odds(scores)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation_method}")
        
        true_labels.append(true_stimulus)
        predicted_labels.append(predicted_stimulus)
        trial_scores.append(scores)
    
    # Evaluate predictions
    evaluation_results = evaluate_trial_predictions(true_labels, predicted_labels)
    
    # Add method-specific information
    evaluation_results["aggregation_method"] = aggregation_method
    evaluation_results["method_kwargs"] = method_kwargs
    evaluation_results["trial_scores"] = trial_scores
    evaluation_results["predictions"] = predicted_labels
    evaluation_results["true_labels"] = true_labels
    
    return evaluation_results


def print_trial_evaluation_summary(results: Dict[str, Any]) -> None:
    """Print a formatted summary of trial evaluation results."""
    print(f"\n📊 Trial-Level Evaluation Results")
    print(f"   Method: {results['aggregation_method']}")
    print(f"   Trials: {results['num_trials']}")
    print(f"   Accuracy: {results['accuracy']:.3f}")
    print(f"   F1-Macro: {results['f1_macro']:.3f}")
    print(f"   F1-Weighted: {results['f1_weighted']:.3f}")
    print(f"   F1-Micro: {results['f1_micro']:.3f}")
    
    print(f"\n🎯 Per-Class Performance:")
    for class_name, metrics in results["per_class_metrics"].items():
        print(f"   {class_name:8}: F1={metrics['f1_score']:.3f}, "
              f"Prec={metrics['precision']:.3f}, "
              f"Rec={metrics['recall']:.3f}, "
              f"Support={int(metrics['support']):3d}")
