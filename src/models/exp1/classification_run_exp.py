"""
Experiment orchestration functions for classification models in ECoG Stability Project - EXP1

Contains the main experiment coordination functions for High Gamma Correlation (HG-C) features:
- run_classification_exp(): Main experiment coordinator (manages epoch loop)
- classification_training(): Training manager for one epoch (implements BPTT)
- classification_generation(): Evaluation manager for metrics and visualization

Classes: Enter, Right, Left, Up, Back, Down, SILENCE
Features: 2016 ventral-ventral correlation pairs
Architecture: Linear+LSTM with correlation feature reduction

Author: kag
Created: 2025-01-16
Based on: src/models/exp0/classification_run_exp.py and src/models/exp1/run_exp.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.models.exp1.training_diagnostics import VADTrainingDiagnostics  # Reuse existing diagnostics
from src.models.exp1.training_utils import (
    normalize_ecog_data,
)
from src.models.exp1.classification_training_utils import (
    compute_classification_accuracy,
    extract_trial_and_session_metadata,
    generate_classification_trial_visualization,
)
from src.models.exp1.classification_evaluator import create_classification_evaluator


def run_classification_exp(
    exp_name,
    classification_model,
    device,
    dataloaders,
    num_epochs=None,
    learning_rate=None,
    lr_scheduler_config=None,
    normalization_method=None,
    trim_percentage=10,
    model_dir=None,
    truncated_sequence_length=None,
    visualization_interval=None,
    diagnostics_config=None,
    experiment_tracker=None,
    experiment_id=None,
    **kwargs,
):
    """
    Main experiment runner for classification - manages epoch loop.

    Args:
        exp_name: Name of the experiment
        classification_model: Classification model instance (LSTMClassificationModel)
        device: torch device ("cuda" or "cpu")
        dataloaders: Dictionary of DataLoaders from create_classification_dataloaders()
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        lr_scheduler_config: Dict with scheduler configuration {"enabled": bool, "type": str, "params": dict}
        normalization_method: ECoG normalization method ("global", "per_electrode_per_trial", "per_trial")
        model_dir: Directory to save models and results
        truncated_sequence_length: Sequence length for BPTT
        visualization_interval: Generate visualizations for first epoch and every N epochs (0 to disable)
        diagnostics_config: Configuration for training diagnostics

    Returns:
        Tuple of (trained_model, training_history, best_model_path, final_model_path, session_results)
    """
    print(f"\n=== Starting Classification Experiment: {exp_name} ===")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"BPTT Sequence Length: {truncated_sequence_length}")

    # Initialize comprehensive training diagnostics (or disable them)
    if diagnostics_config is not None and diagnostics_config.get("enabled", True):
        diagnostics = VADTrainingDiagnostics(config=diagnostics_config)
        print("🔍 Training diagnostics enabled")
    else:
        diagnostics = None
        print("⚡ Training diagnostics DISABLED for maximum speed")

    # Move model to device
    classification_model = classification_model.to(device)

    # Setup optimizer and loss function 
    optimizer = torch.optim.RMSprop(classification_model.parameters(), lr=learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()
    print("🎯 Using CrossEntropyLoss")

    # Setup learning rate scheduler from config dictionary
    scheduler = None
    if lr_scheduler_config and lr_scheduler_config.get("enabled", False):
        scheduler_type = lr_scheduler_config.get("type", "ReduceLROnPlateau")
        scheduler_params = lr_scheduler_config.get("params", {})

        if scheduler_type == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, **scheduler_params
            )
            print(f"✅ {scheduler_type} scheduler enabled: {scheduler_params}")
        else:
            print(f"⚠️  Unknown scheduler type: {scheduler_type}")
    else:
        print("📌 Learning rate scheduler disabled - using fixed LR")

    # Setup model directory
    if model_dir:
        model_dir = Path(model_dir)
        model_dir.mkdir(exist_ok=True)

    # Track training history
    training_history = {
        "train_loss": [],
        "train_accuracy": [],
        "train_f1": [],
        "test_metrics": [],
        "epochs": [],
        "learning_rates": [],
        "diagnostic_reports": [],
    }

    # Track best model
    best_test_f1 = 0.0
    best_model_path = None
    final_model_path = None

    print("\nStarting training loop...")

    # Main training loop - epoch level with progress bar
    epoch_pbar = tqdm(range(num_epochs), desc="Training Epochs", unit="epoch")
    for epoch in epoch_pbar:
        # Start epoch diagnostics monitoring (if enabled)
        if diagnostics is not None:
            diagnostics.start_epoch(epoch, classification_model)

        epoch_pbar.set_description(f"Epoch {epoch + 1}/{num_epochs}")

        # Training phase with diagnostics
        train_stats = classification_training(
            description=f"Epoch {epoch + 1} Training",
            classification_model=classification_model,
            dataloader=dataloaders["train"],
            optimizer=optimizer,
            loss_function=loss_function,
            device=device,
            epoch=epoch,
            truncated_sequence_length=truncated_sequence_length,
            normalization_method=normalization_method,
            trim_percentage=trim_percentage,
            diagnostics=diagnostics,
        )

        # Evaluation phase with diagnostics
        test_stats = classification_generation(
            description=f"Epoch {epoch + 1} Test Evaluation",
            classification_model=classification_model,
            dataloader=dataloaders["test"],
            model_dir=model_dir,
            device=device,
            epoch=epoch,
            visualization_interval=visualization_interval,
            normalization_method=normalization_method,
            trim_percentage=trim_percentage,
            diagnostics=diagnostics,
            experiment_tracker=experiment_tracker,
            experiment_id=experiment_id,
        )

        # Learning rate scheduling
        current_lr = optimizer.param_groups[0]["lr"]
        training_history["learning_rates"].append(current_lr)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # Use test loss for plateau detection
                test_loss = test_stats.get("total_loss", float("inf"))
                scheduler.step(test_loss)
            else:
                scheduler.step()

        # Save diagnostic report (if diagnostics enabled)
        if model_dir and diagnostics is not None:
            diagnostics.save_diagnostic_report(model_dir, epoch)

        # Store training history
        training_history["train_loss"].append(train_stats.get("total_loss", 0))
        training_history["train_accuracy"].append(train_stats.get("accuracy", 0))
        training_history["train_f1"].append(train_stats.get("f1_score", 0))
        training_history["test_metrics"].append(test_stats)
        training_history["epochs"].append(epoch)

        # Save best model based on test F1 score
        test_f1 = test_stats.get("f1_score", 0)
        if test_f1 > best_test_f1:
            best_test_f1 = test_f1
            if experiment_tracker and experiment_id:
                exp_dir = experiment_tracker.model_dir / experiment_id
                best_model_path = exp_dir / "models" / "best_model.pth"
            else:
                best_model_path = model_dir / f"{exp_name}_best_model.pth"
            torch.save(classification_model.state_dict(), best_model_path)
            best_model_path = str(best_model_path)

        # Update progress bar
        epoch_pbar.set_postfix({
            'Train Loss': f"{train_stats.get('total_loss', 0):.4f}",
            'Train Acc': f"{train_stats.get('accuracy', 0):.4f}",
            'Test F1': f"{test_f1:.4f}",
            'Best F1': f"{best_test_f1:.4f}"
        })

    # Save CSV epoch metrics for analysis
    csv_path = _save_epoch_metrics_csv(training_history, model_dir, experiment_tracker, experiment_id, exp_name)
    
    # Generate training curves dashboard
    if csv_path:
        _generate_training_dashboard(csv_path, experiment_tracker, experiment_id, exp_name)
    
    # Initialize trial data collector for final evaluation
    all_trial_data = []
    
    # Save final model
    if experiment_tracker and experiment_id:
        exp_dir = experiment_tracker.model_dir / experiment_id
        final_model_path = exp_dir / "models" / "final_model.pth"
    else:
        final_model_path = model_dir / f"{exp_name}_final_model.pth"
    torch.save(classification_model.state_dict(), final_model_path)
    final_model_path = str(final_model_path)
    print(f"\nSaved final model: {final_model_path}")

    print(f"\n=== Experiment Complete: {exp_name} ===")
    print(f"Best test F1 score: {best_test_f1:.4f}")

    # Print learning rate summary
    if training_history["learning_rates"]:
        initial_lr = training_history["learning_rates"][0]
        final_lr = training_history["learning_rates"][-1]
        print(f"Learning rate: {initial_lr:.2e} → {final_lr:.2e}")
        if scheduler is not None:
            lr_reductions = sum(
                1
                for i in range(1, len(training_history["learning_rates"]))
                if training_history["learning_rates"][i]
                < training_history["learning_rates"][i - 1]
            )
            print(f"LR reductions: {lr_reductions}")

    # Final evaluation on all sessions
    print("\n" + "=" * 80)
    print("📈 FINAL MODEL CLASSIFICATION EVALUATION ACROSS SESSIONS")
    print("=" * 80)
    
    # Load final model
    final_state_dict = torch.load(final_model_path, map_location=device)
    classification_model.load_state_dict(final_state_dict)

    # Initialize a global evaluator for cross-session comparison (FINAL MODEL ONLY)
    global_evaluator = create_classification_evaluator(
        config={"verbose": False}
    )

    # Apply final model to all available sessions
    session_evaluations = {}
    all_trial_data = []  # NEW: Collect trial data from all sessions
    print(f"🔍 Available dataloaders: {list(dataloaders.keys())}")
    for session_type in ["test", "validation", "online_1", "online_2", "online_3"]:
        if session_type in dataloaders:
            print(f"🎯 Evaluating final model on: {session_type}")
            final_eval = classification_generation(
                description=f"Final Model {session_type} Evaluation",
                classification_model=classification_model,
                dataloader=dataloaders[session_type],
                model_dir=model_dir,
                device=device,
                epoch=num_epochs,
                visualization_interval=1,  # Generate visualizations for final evaluation
                normalization_method=normalization_method,
                trim_percentage=trim_percentage,
                diagnostics=None,
                experiment_tracker=experiment_tracker,
                experiment_id=experiment_id,
                global_evaluator=global_evaluator,
            )

            if "classification_evaluation" in final_eval:
                session_evaluations[session_type] = final_eval["classification_evaluation"]
            
            # NEW: Collect trial data from this session
            if "trial_data" in final_eval:
                all_trial_data.extend(final_eval["trial_data"])

    # Create comprehensive classification evaluation summary across all sessions (FINAL MODEL)
    evaluated_sessions = list(global_evaluator.session_results.keys())
    print(f"📊 Sessions evaluated: {evaluated_sessions}")
    print(f"📊 Global evaluator sessions count: {len(global_evaluator.session_results)}")
    for session_name, results in global_evaluator.session_results.items():
        print(f"📊   - {session_name}: {results.get('total_predictions', 0)} predictions")

    if global_evaluator.session_results:
        # Print comprehensive comparison table (VAD-style)
        global_evaluator.print_comparison_table()
    else:
        print("❌ No classification evaluations available for comparison.")

    # NEW: Export frame-level predictions CSV after final evaluation
    if all_trial_data:
        from src.models.shared.frame_predictions_io import export_frame_predictions_csv
        
        # Determine output path following established pattern
        if experiment_tracker and experiment_id:
            csv_path = experiment_tracker.model_dir / experiment_id / "results" / "frame_predictions_all_sessions.csv"
        else:
            csv_path = model_dir / "frame_predictions_all_sessions.csv"
        
        # Export CSV with experiment type identification
        experiment_type = "HG-C_exp1"  # EXP1 uses HG-C (correlation) features
        export_frame_predictions_csv(all_trial_data, csv_path, experiment_type)
    else:
        print("⚠️  No trial data collected for CSV export")

    return (
        classification_model,
        training_history,
        best_model_path,
        final_model_path,
        global_evaluator.session_results,
    )


def classification_training(
    description,
    classification_model,
    dataloader,
    optimizer,
    loss_function,
    device,
    epoch,
    truncated_sequence_length,
    normalization_method,
    trim_percentage=10,
    diagnostics=None,
):
    """
    Training manager for one epoch (implements BPTT for classification).

    Args:
        description: Description for progress bar
        classification_model: Classification model instance
        dataloader: Training dataloader
        optimizer: Optimizer instance
        loss_function: Loss function (CrossEntropyLoss)
        device: torch device
        epoch: Current epoch number
        truncated_sequence_length: Sequence length for BPTT
        normalization_method: ECoG normalization method
        trim_percentage: Percentage for trimmed normalization
        diagnostics: Optional training diagnostics instance

    Returns:
        Dictionary with training statistics
    """
    classification_model.train()

    total_loss = 0.0
    total_accuracy = 0.0
    total_f1 = 0.0
    num_batches = 0
    num_samples = 0

    # Training loop with progress bar
    pbar = tqdm(dataloader, desc=description, leave=False)
    for batch_idx, batch in enumerate(pbar):
        samples = batch["samples"].to(device).float()  # (batch_size, time_steps, channels)
        labels = batch["labels"].to(device)    # (batch_size, time_steps)

        # Normalize ECoG data
        samples = normalize_ecog_data(
            samples, method=normalization_method, trim_percentage=trim_percentage
        )

        batch_size, time_steps, channels = samples.shape

        # Initialize LSTM state
        state = classification_model.create_new_initial_state(
            batch_size=batch_size, device=device
        )

        optimizer.zero_grad()
        batch_loss = 0.0

        # BPTT loop
        for start_idx in range(0, time_steps, truncated_sequence_length):
            end_idx = min(start_idx + truncated_sequence_length, time_steps)
            
            # Extract sequence slice
            sequence_slice = samples[:, start_idx:end_idx, :]
            label_slice = labels[:, start_idx:end_idx]

            # Forward pass
            logits, state = classification_model(sequence_slice, state)
            
            # Detach state for truncated BPTT
            state = tuple(s.detach() for s in state)

            # Reshape for loss computation: (batch_size * seq_len, num_classes)
            logits_flat = logits.reshape(-1, logits.size(-1))
            labels_flat = label_slice.reshape(-1)

            # Compute loss
            slice_loss = loss_function(logits_flat, labels_flat)
            batch_loss += slice_loss

        # Backward pass and optimization
        batch_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(classification_model.parameters(), max_norm=1.0)
        
        optimizer.step()

        # Compute metrics for the full batch
        with torch.no_grad():
            # Forward pass for metrics (without state detachment)
            full_logits, _ = classification_model(samples)
            
            # Compute accuracy
            batch_accuracy = compute_classification_accuracy(full_logits, labels)
            
            # Simple F1 approximation (accuracy for now - full F1 computed in evaluation)
            batch_f1 = batch_accuracy

        # Update statistics
        total_loss += batch_loss.item()
        total_accuracy += batch_accuracy
        total_f1 += batch_f1
        num_batches += 1
        num_samples += batch_size

        # Update progress bar
        pbar.set_postfix({
            'Loss': f"{batch_loss.item():.4f}",
            'Acc': f"{batch_accuracy:.4f}",
            'F1': f"{batch_f1:.4f}"
        })

        # Training diagnostics
        if diagnostics is not None:
            diagnostics.log_batch_metrics(
                batch_idx=batch_idx,
                loss=batch_loss.item(),
                accuracy=batch_accuracy,
                learning_rate=optimizer.param_groups[0]["lr"],
            )

    # Compute average statistics
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_accuracy = total_accuracy / num_batches if num_batches > 0 else 0.0
    avg_f1 = total_f1 / num_batches if num_batches > 0 else 0.0

    print(f"  Training - Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}, F1: {avg_f1:.4f}")

    return {
        "total_loss": avg_loss,
        "accuracy": avg_accuracy,
        "f1_score": avg_f1,
        "num_batches": num_batches,
        "num_samples": num_samples,
    }


def classification_generation(
    description,
    classification_model,
    dataloader,
    model_dir,
    device,
    epoch,
    visualization_interval=None,
    normalization_method=None,
    trim_percentage=10,
    diagnostics=None,
    experiment_tracker=None,
    experiment_id=None,
    global_evaluator=None,
):
    """
    Evaluation manager for classification metrics and visualization.

    Args:
        description: Description for progress bar
        classification_model: Classification model instance
        dataloader: Evaluation dataloader
        model_dir: Directory for saving outputs
        device: torch device
        epoch: Current epoch number
        visualization_interval: Visualization generation interval
        normalization_method: ECoG normalization method
        trim_percentage: Percentage for trimmed normalization
        diagnostics: Optional training diagnostics instance
        experiment_tracker: Optional experiment tracker
        experiment_id: Optional experiment ID
        global_evaluator: Optional global evaluator for cross-session comparison

    Returns:
        Dictionary with evaluation statistics
    """
    classification_model.eval()

    total_loss = 0.0
    all_predictions = []
    all_true_labels = []
    trial_data_collector = []  # NEW: Collect trial-level data for CSV export
    num_batches = 0

    loss_function = torch.nn.CrossEntropyLoss()

    # Determine if we should generate visualizations this epoch (following VAD pattern)
    should_visualize = (
        epoch is not None
        and visualization_interval > 0
        and (epoch == 1 or epoch % visualization_interval == 0)
        and model_dir is not None
    )

    # Extract dataloader type from description
    dataloader_type = "unknown"
    if "test" in description.lower():
        dataloader_type = "test"
    elif "validation" in description.lower():
        dataloader_type = "validation"
    elif "online" in description.lower():
        # Extract online_1, online_2, etc.
        parts = description.lower().split()
        for part in parts:
            if "online" in part:
                dataloader_type = part.replace(":", "")
                break

    visualization_paths = []

    # Evaluation loop
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=description, leave=False)
        for batch_idx, batch in enumerate(pbar):
            samples = batch["samples"].to(device).float()
            labels = batch["labels"].to(device)

            batch_size = samples.size(0)

            # Normalize ECoG data
            samples = normalize_ecog_data(
                samples, method=normalization_method, trim_percentage=trim_percentage
            )

            # Forward pass
            logits, _ = classification_model(samples)

            # Compute loss
            logits_flat = logits.reshape(-1, logits.size(-1))
            labels_flat = labels.reshape(-1)
            batch_loss = loss_function(logits_flat, labels_flat)

            total_loss += batch_loss.item()
            num_batches += 1

            # Convert predictions to class indices
            predictions = torch.argmax(logits, dim=-1)  # (batch_size, time_steps)
            
            # Collect ALL frame predictions and labels (following VAD pattern)
            batch_predictions = predictions.flatten().cpu().numpy()  # All frames flattened
            batch_labels = labels.flatten().cpu().numpy()  # All frames flattened
            
            all_predictions.extend(batch_predictions)
            all_true_labels.extend(batch_labels)

            # Process each trial in the batch (following VAD pattern)
            for trial_idx_in_batch in range(batch_size):
                # Extract single trial data
                trial_ecog = samples[trial_idx_in_batch]  # Shape: (seq_len, 2016)
                trial_labels = labels[trial_idx_in_batch]  # Shape: (seq_len,)
                trial_logits = logits[trial_idx_in_batch]  # Shape: (seq_len, 7)
                trial_predictions = predictions[trial_idx_in_batch]  # Shape: (seq_len,)

                # Extract trial metadata for this specific trial
                from src.models.exp0.training_utils import extract_trial_and_session_metadata
                trial_metadata, session_metadata = extract_trial_and_session_metadata(
                    batch, trial_idx_in_batch, batch_idx
                )

                # NEW: Collect trial data for CSV export
                from torch.nn.functional import softmax
                trial_probabilities = softmax(trial_logits, dim=-1)
                
                trial_record = {
                    "metadata": {
                        "experiment_id": experiment_id,
                        "session_name": dataloader_type,
                        "trial_metadata": trial_metadata,
                        "session_metadata": session_metadata,
                        "trial_f1_macro": 0.0,  # Will be computed in post-processing
                    },
                    "logits": trial_logits.detach().cpu().numpy(),
                    "probabilities": trial_probabilities.detach().cpu().numpy(),
                    "predictions": trial_predictions.detach().cpu().numpy(),
                    "true_labels": trial_labels.detach().cpu().numpy(),
                }
                trial_data_collector.append(trial_record)

                # Visualization (only if requested)
                if should_visualize:
                    # Calculate global trial index for visualization naming
                    global_trial_idx = batch_idx * batch_size + trial_idx_in_batch

                    viz_path = generate_classification_trial_visualization(
                        trial_ecog=trial_ecog.detach().cpu().numpy(),
                        trial_labels=trial_labels.detach().cpu().numpy(),
                        predicted_logits=trial_logits.detach().cpu().numpy(),
                        trial_metadata=trial_metadata,
                        session_metadata=session_metadata,
                        epoch=epoch,
                        trial_index=global_trial_idx,
                        output_dir=(
                            experiment_tracker.model_dir
                            / experiment_id
                            / "visualizations"
                            if experiment_tracker and experiment_id
                            else model_dir
                        ),
                        dataloader_type=dataloader_type,
                    )
                    if viz_path:
                        visualization_paths.append(viz_path)

            # Update progress bar
            pbar.set_postfix({'Loss': f"{batch_loss.item():.4f}"})

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_true_labels = np.array(all_true_labels)

    # Compute evaluation metrics
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # Create evaluator and compute metrics
    evaluator = create_classification_evaluator()
    
    # Determine session name from description or use epoch info  
    if "test" in description.lower():
        session_name = "test"
    elif "validation" in description.lower():
        session_name = "validation"
    elif "online_1" in description.lower():
        session_name = "online_1"
    elif "online_2" in description.lower():
        session_name = "online_2"
    elif "online_3" in description.lower():
        session_name = "online_3"
    else:
        # Fallback to dataset attribute or epoch info
        session_name = getattr(dataloader.dataset, 'session_name', f"epoch_{epoch}")
    
    evaluation_results = evaluator.evaluate_session(
        true_labels=all_true_labels,
        predicted_labels=all_predictions,
        session_name=session_name
    )

    # Add to global evaluator if provided
    if global_evaluator is not None:
        global_evaluator.evaluate_session(
            true_labels=all_true_labels,
            predicted_labels=all_predictions,
            session_name=session_name
        )

    # Extract key metrics
    core_metrics = evaluation_results["core_metrics"]
    accuracy = core_metrics["accuracy"]
    f1_macro = core_metrics["f1_macro"]

    print(f"  Evaluation - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}, F1: {f1_macro:.4f}")

    # Log visualization paths
    if visualization_paths:
        print(f"📊 Generated {len(visualization_paths)} trial visualizations for epoch {epoch}")

    return {
        "total_loss": avg_loss,
        "accuracy": accuracy,
        "f1_score": f1_macro,
        "classification_evaluation": evaluation_results,
        "num_batches": num_batches,
        "num_samples": len(all_predictions),
        "trial_data": trial_data_collector,  # NEW: Return trial data for CSV export
    }


def _save_epoch_metrics_csv(training_history, model_dir, experiment_tracker, experiment_id, exp_name):
    """Save per-epoch training metrics to CSV file for analysis and plotting."""
    try:
        # Determine output path following established pattern
        if experiment_tracker and experiment_id:
            exp_dir = experiment_tracker.model_dir / experiment_id
            csv_path = exp_dir / "results" / "epoch_metrics.csv"
        else:
            csv_path = model_dir / f"{exp_name}_epoch_metrics.csv"
        
        # Ensure directory exists
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data following existing training_history structure
        epochs = training_history.get("epochs", [])
        train_losses = training_history.get("train_loss", [])
        train_accuracies = training_history.get("train_accuracy", [])
        train_f1s = training_history.get("train_f1", [])
        learning_rates = training_history.get("learning_rates", [])
        test_metrics_list = training_history.get("test_metrics", [])
        
        # Extract test metrics (following existing patterns)
        test_losses = []
        test_accuracies = []
        test_f1_macros = []
        test_f1_weighteds = []
        test_f1_micros = []
        test_precisions = []
        test_recalls = []
        test_balanced_accs = []
        
        for test_metrics in test_metrics_list:
            test_losses.append(test_metrics.get("total_loss", 0))
            test_accuracies.append(test_metrics.get("accuracy", 0))
            
            # Extract classification evaluation metrics
            eval_results = test_metrics.get("classification_evaluation", {})
            test_f1_macros.append(eval_results.get("f1_macro", 0))
            test_f1_weighteds.append(eval_results.get("f1_weighted", 0))
            test_f1_micros.append(eval_results.get("f1_micro", 0))
            test_precisions.append(eval_results.get("precision_macro", 0))
            test_recalls.append(eval_results.get("recall_macro", 0))
            test_balanced_accs.append(eval_results.get("balanced_accuracy", 0))
        
        # Create DataFrame following project naming conventions
        df = pd.DataFrame({
            "epoch": [e + 1 for e in epochs],  # 1-indexed epochs for readability
            "train_loss": train_losses,
            "train_accuracy": train_accuracies,
            "train_f1": train_f1s,
            "test_loss": test_losses,
            "test_accuracy": test_accuracies,
            "test_f1_macro": test_f1_macros,
            "test_f1_weighted": test_f1_weighteds,
            "test_f1_micro": test_f1_micros,
            "test_precision_macro": test_precisions,
            "test_recall_macro": test_recalls,
            "test_balanced_accuracy": test_balanced_accs,
            "learning_rate": learning_rates,
        })
        
        # Save CSV with proper formatting
        df.to_csv(csv_path, index=False, float_format="%.6f")
        print(f"📊 Saved epoch metrics CSV: {csv_path}")
        print(f"   📈 {len(df)} epochs of training data captured")
        
        return str(csv_path)
        
    except Exception as e:
        print(f"⚠️  Warning: Failed to save epoch metrics CSV: {e}")
        # Don't raise - this is supplementary functionality
        return None


def _generate_training_dashboard(csv_path, experiment_tracker, experiment_id, exp_name):
    """Generate Plotly training curves dashboard from CSV metrics."""
    try:
        from src.models.exp1.classification_training_curves import generate_training_curves_dashboard
        
        # Determine output directory following established pattern
        if experiment_tracker and experiment_id:
            exp_dir = experiment_tracker.model_dir / experiment_id
            output_dir = exp_dir / "visualizations"
        else:
            output_dir = Path(csv_path).parent / "visualizations"
        
        # Generate dashboard
        dashboard_path = generate_training_curves_dashboard(
            csv_path=csv_path,
            output_dir=output_dir,
            experiment_name=exp_name or "classification_experiment"
        )
        
        print(f"🎯 Generated HG-C training dashboard: {dashboard_path}")
        
    except Exception as e:
        print(f"⚠️  Warning: Failed to generate training dashboard: {e}")
        # Don't raise - this is supplementary functionality
