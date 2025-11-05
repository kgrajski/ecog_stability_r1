"""
Experiment orchestration functions for VAD models in ECoG Stability Project

Contains the main experiment coordination functions:
- run_exp(): Main experiment coordinator (manages epoch loop)
- training(): Training manager for one epoch (implements BPTT)
- generation(): Evaluation manager for metrics and visualization

Based on delayed-speech-synthesis VAD training approach.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.models.exp2.training_diagnostics import VADTrainingDiagnostics
from src.models.exp2.training_utils import (
    extract_trial_and_session_metadata,
    generate_trial_visualization,
    normalize_ecog_data,
)
from src.models.exp2.vad_evaluator import create_vad_evaluator


def run_exp(
    exp_name,
    vad_model,
    device,
    dataloaders,
    num_epochs=None,
    learning_rate=None,
    lr_scheduler_config=None,
    normalization_config=None,  # Updated to use complete config dict
    model_dir=None,
    truncated_sequence_length=None,
    visualization_interval=None,
    diagnostics_config=None,
    experiment_tracker=None,
    experiment_id=None,
    # Legacy compatibility (deprecated)
    normalization_method=None,
    trim_percentage=10,
    **kwargs,
):
    """
    Main experiment runner - manages epoch loop.

    Args:
        exp_name: Name of the experiment
        vad_model: VAD model instance (LSTMVADModel)
        device: torch device ("cuda" or "cpu")
        dataloaders: Dictionary of DataLoaders from create_dataloaders()
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        lr_scheduler_config: Dict with scheduler configuration {"enabled": bool, "type": str, "params": dict}
        normalization_method: ECoG normalization method ("global", "per_electrode_per_trial", "per_trial")
        model_dir: Directory to save models and results
        truncated_sequence_length: Sequence length for BPTT
        visualization_interval: Generate visualizations for first epoch and every N epochs (0 to disable)
        diagnostics_config: Configuration for training diagnostics

    Returns:
        Tuple of (trained_model, training_history)
    """
    print(f"\n=== Starting VAD Experiment: {exp_name} ===")
    # 🔄 BACKWARD COMPATIBILITY: Handle normalization config vs legacy parameters
    if normalization_config is None and normalization_method is not None:
        # Legacy mode: convert old parameters to new config format
        normalization_config = {
            "method": normalization_method,
            "trim_percentage": trim_percentage,
        }
        print(f"⚠️  Using legacy normalization parameters (deprecated)")
    elif normalization_config is None:
        # Default configuration
        normalization_config = {
            "method": "per_electrode_per_trial",
            "trim_percentage": 10,
        }
        print(f"🔧 Using default normalization configuration")
    
    # Extract values for backward compatibility with existing code
    normalization_method = normalization_config["method"]
    trim_percentage = normalization_config["trim_percentage"]
    
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"BPTT Sequence Length: {truncated_sequence_length}")
    print(f"Normalization: {normalization_config['method']} (trim: {normalization_config['trim_percentage']}%)")

    # Initialize comprehensive training diagnostics (or disable them)
    if diagnostics_config is not None and diagnostics_config.get("enabled", True):
        diagnostics = VADTrainingDiagnostics(config=diagnostics_config)
        print("🔍 Training diagnostics enabled")
    else:
        diagnostics = None
        print("⚡ Training diagnostics DISABLED for maximum speed")

    # Move model to device
    vad_model = vad_model.to(device)

    # Setup optimizer and loss function (following delayed-speech-synthesis)
    optimizer = torch.optim.RMSprop(vad_model.parameters(), lr=learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()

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
            diagnostics.start_epoch(epoch, vad_model)

        epoch_pbar.set_description(f"Epoch {epoch + 1}/{num_epochs}")

        # Training phase with diagnostics
        train_stats = training(
            description=f"Epoch {epoch + 1} Training",
            vad_model=vad_model,
            dataloader=dataloaders["train"],
            optimizer=optimizer,
            loss_function=loss_function,
            device=device,
            epoch=epoch,
            truncated_sequence_length=truncated_sequence_length,
            normalization_config=normalization_config,
            diagnostics=diagnostics,
        )

        # Evaluation phase with diagnostics
        test_stats = generation(
            description=f"Epoch {epoch + 1} Test Evaluation",
            vad_model=vad_model,
            dataloader=dataloaders["test"],
            model_dir=model_dir,
            device=device,
            epoch=epoch + 1,
            visualization_interval=visualization_interval,
            normalization_config=normalization_config,
            diagnostics=diagnostics,
            experiment_tracker=experiment_tracker,
            experiment_id=experiment_id,
        )

        # Comprehensive epoch health analysis (if diagnostics enabled)
        if diagnostics is not None:
            health_report = diagnostics.analyze_epoch_health(vad_model, epoch)
            training_history["diagnostic_reports"].append(health_report)

            # Check if training should be stopped due to critical issues
            should_stop, stop_reason = diagnostics.should_stop_training()
            if should_stop:
                print(f"\n🛑 STOPPING TRAINING: {stop_reason}")
                # DISABLED: Let training continue despite warnings
                # break

        # Step learning rate scheduler with test loss
        if scheduler is not None:
            test_loss = test_stats.get("loss", 0)
            scheduler.step(test_loss)

        # Track current learning rate
        current_lr = optimizer.param_groups[0]["lr"]
        training_history["learning_rates"].append(current_lr)

        # Save best model
        current_f1 = test_stats.get("vad_evaluation", {}).get("threshold_analysis", {}).get("optimal_metrics", {}).get("f1_score", 0.0)
        if current_f1 > best_test_f1:
            best_test_f1 = current_f1
            if model_dir:
                if experiment_tracker and experiment_id:
                    exp_dir = experiment_tracker.model_dir / experiment_id
                    model_path = exp_dir / "models" / "best_model.pth"
                else:
                    model_path = model_dir / f"{exp_name}_best_model.pth"
                torch.save(vad_model.state_dict(), model_path)
                best_model_path = str(model_path)
                print(f" -> Saved best model: {model_path} (F1={current_f1:.4f})")

        # Save diagnostic report (if diagnostics enabled)
        if model_dir and diagnostics is not None:
            diagnostics.save_diagnostic_report(model_dir, epoch)

        # Store training history
        training_history["train_loss"].append(train_stats.get("total_loss", 0))
        training_history["train_accuracy"].append(train_stats.get("accuracy", 0))
        training_history["test_metrics"].append(test_stats)
        training_history["epochs"].append(epoch)

    # Save final model
    if experiment_tracker and experiment_id:
        exp_dir = experiment_tracker.model_dir / experiment_id
        final_model_path = exp_dir / "models" / "final_model.pth"
    else:
        final_model_path = model_dir / f"{exp_name}_final_model.pth"
    torch.save(vad_model.state_dict(), final_model_path)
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

    # Comprehensive best model evaluation on all sessions (load from disk)
    if best_model_path is not None:
        print("\n" + "=" * 80)
        print("🏆 BEST MODEL VAD EVALUATION COMPARISON ACROSS SESSIONS")
        print(f"Loading best model from: {best_model_path}")
        print("=" * 80)
        
        # Load best model from disk
        best_state_dict = torch.load(best_model_path, map_location=device)
        vad_model.load_state_dict(best_state_dict)
        
        # Create best model evaluator
        best_model_evaluator = create_vad_evaluator(
            config={"verbose": False, "use_realtime_evaluation": True}
        )
        
        # Evaluate best model on all sessions
        for session_type in ["test", "validation", "online_1", "online_2", "online_3"]:
            if session_type in dataloaders:
                generation(
                    description=f"Best Model Application: {session_type}",
                    vad_model=vad_model,
                    dataloader=dataloaders[session_type],
                    model_dir=model_dir,
                    device=device,
                    epoch=num_epochs,
                    visualization_interval=0,  # No visualizations for best model evaluation
                    normalization_config=normalization_config,
                    diagnostics=None,  # No diagnostics for best model evaluation
                    experiment_tracker=experiment_tracker,
                    experiment_id=experiment_id,
                    global_evaluator=best_model_evaluator,
                )
        
        # Print best model comparison table
        best_model_evaluator.print_comparison_table()

    # Create comprehensive VAD evaluation summary across all sessions (FINAL MODEL)
    print("\n" + "=" * 80)
    print("📈 FINAL MODEL VAD EVALUATION COMPARISON ACROSS SESSIONS")
    print("=" * 80)
    
    # Load final model (in case best model was loaded previously)
    final_state_dict = torch.load(final_model_path, map_location=device)
    vad_model.load_state_dict(final_state_dict)

    # Initialize a global evaluator for cross-session comparison with real-time evaluation
    global_evaluator = create_vad_evaluator(
        config={"verbose": False, "use_realtime_evaluation": True}
    )

    # Apply final model to sessions with proper real-time evaluation
    # Order is critical: "test" session determines threshold for subsequent sessions
    session_evaluations = {}
    for session_type in ["test", "validation", "online_1", "online_2", "online_3"]:
        if session_type in dataloaders:  # Check if dataloader exists
            final_eval = generation(
                description=f"Final Model Application: {session_type}",
                vad_model=vad_model,
                dataloader=dataloaders[session_type],
                model_dir=model_dir,
                device=device,
                epoch=num_epochs,  # Use final epoch number
                visualization_interval=visualization_interval,  # Use the passed parameter
                normalization_config=normalization_config,  # Use the complete config instead of legacy parameters
                diagnostics=diagnostics,
                experiment_tracker=experiment_tracker,
                experiment_id=experiment_id,
                global_evaluator=global_evaluator,  # Pass shared evaluator for real-time evaluation
            )

            # Extract VAD evaluation results
            if "vad_evaluation" in final_eval and final_eval["vad_evaluation"]:
                session_evaluations[session_type] = final_eval["vad_evaluation"]
                # Results are already added to global_evaluator within generation()

    # Ensure all session results are properly collected
    # The generation() calls above should have populated global_evaluator.session_results
    # Don't overwrite with older results from training history

    # For debugging: print what sessions were actually evaluated
    evaluated_sessions = list(global_evaluator.session_results.keys())
    print(f"📊 Sessions evaluated: {evaluated_sessions}")

    # Print comprehensive comparison table
    if global_evaluator.session_results:
        global_evaluator.print_comparison_table()
    else:
        print("❌ No comprehensive VAD evaluations available for comparison.")
        print("🔍 Debugging info:")
        print(f"   - Available dataloaders: {list(dataloaders.keys())}")
        print(f"   - Session evaluations collected: {list(session_evaluations.keys())}")

    return (
        vad_model,
        training_history,
        best_model_path,
        final_model_path,
        global_evaluator.session_results,
    )


def training(
    description,
    vad_model,
    dataloader,
    optimizer,
    loss_function,
    device,
    epoch,
    truncated_sequence_length=None,
    normalization_config=None,
    diagnostics=None,
    # Legacy compatibility (deprecated)
    normalization_method=None,
    trim_percentage=10,
):
    """
    Training loop for one epoch - manages batch loop with BPTT.

    Args:
        description: Description for progress bar
        vad_model: VAD model instance
        dataloader: Training DataLoader (supports batch_size >= 1)
        optimizer: Torch optimizer
        loss_function: Loss function (CrossEntropyLoss)
        device: torch device
        epoch: Current epoch number
        truncated_sequence_length: Sequence length for BPTT chunks
        normalization_method: ECoG normalization method ("global", "per_electrode_per_trial", "per_trial")
        diagnostics: VADTrainingDiagnostics instance for health monitoring

    Returns:
        Dictionary of training statistics
    """
    # Handle normalization config vs legacy parameters (backward compatibility)
    if normalization_config is None and normalization_method is not None:
        normalization_config = {
            "method": normalization_method,
            "trim_percentage": trim_percentage,
        }
    elif normalization_config is None:
        normalization_config = {
            "method": "per_electrode_per_trial",
            "trim_percentage": 10,
        }

    vad_model.train()

    total_loss = 0.0
    total_samples = 0
    correct_predictions = 0
    num_batches = 0

    # Outer loop: iterate over batches
    pbar = tqdm(dataloader, desc=description)
    for batch_idx, batch in enumerate(pbar):
        # Extract batch data
        batch_ecog = batch["samples"]  # Shape: (batch_size, seq_len, 128)
        batch_labels = batch["labels"]  # Shape: (batch_size, seq_len)

        # Move to device and normalize entire batch
        batch_ecog = batch_ecog.to(device).float()
        batch_labels = batch_labels.to(device).float()

        # Apply normalization to entire batch using complete config
        from src.models.exp2.training_utils import apply_normalization_with_config
        batch_ecog_normalized = apply_normalization_with_config(
            batch_ecog, normalization_config
        )

        # Initialize LSTM state for this batch
        state = vad_model.create_new_initial_state(
            batch_size=batch_ecog.size(0), device=device
        )
        state = (
            state[0].to(device).requires_grad_(True),
            state[1].to(device).requires_grad_(True),
        )
        state[0].requires_grad = True
        state[1].requires_grad = True

        # Split normalized batch into truncated sequences (chunks)
        sequences = zip(
            batch_ecog_normalized.split(truncated_sequence_length, dim=1),
            batch_labels.split(truncated_sequence_length, dim=1),
        )

        # Inner loop: iterate over chunks within this batch
        for chunk_idx, (ecog_seq, label_seq) in enumerate(sequences):
            # SAFETY: Skip empty chunks to prevent tensor shape mismatches
            if ecog_seq.size(1) == 0 or label_seq.size(1) == 0:
                continue

            # Zero-out gradients
            for param in vad_model.parameters():
                param.grad = None

            # Move sequences to device and set types
            ecog_seq = ecog_seq.to(device).float()
            label_seq = label_seq.to(device).float()

            # Forward pass
            output, state = vad_model(ecog_seq, state)

            # Compute loss (batch-compatible version)
            # Flatten both output and labels for CrossEntropyLoss
            loss = loss_function(output.reshape(-1, 2), label_seq.reshape(-1).long())

            # CRITICAL HEALTH CHECK: Run diagnostics after forward pass
            if diagnostics is not None:
                diagnostics.check_critical_health(
                    model=vad_model,
                    output=output,
                    loss=loss,
                    batch_idx=batch_idx,
                    phase="train",
                    input_data=ecog_seq,
                    trial_metadata=batch.get("trial_metadata", {}),
                    check_gradients=False,  # Skip gradient checks before backward pass
                )

                # Note: Continue training despite critical issues since model shows good learning
                # if health_status["status"] == "critical":
                #     print(f"\n🚨 CRITICAL ISSUE DETECTED - Stopping batch processing")
                #     pass

            # Backward pass
            loss.backward()

            # POST-BACKWARD HEALTH CHECK: Now check gradients after they exist
            if diagnostics is not None:
                diagnostics.check_critical_health(
                    model=vad_model,
                    output=output,
                    loss=loss,
                    batch_idx=batch_idx,
                    phase="train",
                    input_data=ecog_seq,
                    trial_metadata=batch.get("trial_metadata", {}),
                    check_gradients=True,  # Now gradients exist
                )

            # Apply gradient clipping to prevent vanishing/exploding gradients
            torch.nn.utils.clip_grad_norm_(vad_model.parameters(), max_norm=1.0)

            optimizer.step()

            # Detach state from computational graph (critical for truncated BPTT)
            state = (state[0].detach(), state[1].detach())

            # Track statistics
            total_loss += loss.item()

            # Calculate accuracy for this chunk (batch-compatible)
            predictions = output.argmax(dim=-1)  # Shape: (batch_size, seq_len)
            correct = (predictions == label_seq.long()).sum().item()
            chunk_size = label_seq.numel()  # Total elements across batch and sequence
            correct_predictions += correct
            total_samples += chunk_size

        num_batches += 1

        # Update progress bar
        avg_loss = total_loss / max(total_samples, 1)
        accuracy = correct_predictions / max(total_samples, 1)
        pbar.set_postfix({"Loss": f"{avg_loss:.4f}", "Acc": f"{accuracy:.3f}"})

    # Calculate final statistics
    final_stats = {
        "total_loss": total_loss / max(total_samples, 1),
        "accuracy": correct_predictions / max(total_samples, 1),
        "num_batches": num_batches,
        "num_samples": total_samples,
    }

    return final_stats


def generation(
    description,
    vad_model,
    dataloader,
    model_dir,
    device,
    epoch=None,
    visualization_interval=None,
    normalization_config=None,
    diagnostics=None,
    experiment_tracker=None,
    experiment_id=None,
    global_evaluator=None,
    # Legacy compatibility (deprecated)
    normalization_method=None,
    trim_percentage=10,
):
    """
    Evaluation on validation/test data with VAD metrics.

    Args:
        description: Description for progress bar
        vad_model: VAD model instance
        dataloader: Evaluation DataLoader (supports batch_size >= 1)
        model_dir: Directory to save visualizations
        device: torch device
        epoch: Current epoch number (for visualization)
        visualization_interval: Generate visualizations every N epochs (0 to disable)
        normalization_method: ECoG normalization method ("global", "per_electrode_per_trial", "per_trial")
        diagnostics: VADTrainingDiagnostics instance for health monitoring
        experiment_tracker: ExperimentTracker instance for logging
        experiment_id: Experiment ID for tracking
        global_evaluator: Shared VADEvaluator for real-time evaluation across sessions
                         (if provided, enables proper real-time threshold handling)

    Returns:
        Dictionary of evaluation metrics including comprehensive VAD analysis

    Notes:
        Real-time evaluation behavior when global_evaluator is provided:
        - "test" session: Optimizes threshold and sets it as fixed for subsequent sessions
        - "validation"/"online_*" sessions: Use fixed threshold from test session (no hindsight optimization)
    """
    # Handle normalization config vs legacy parameters (backward compatibility)
    if normalization_config is None and normalization_method is not None:
        normalization_config = {
            "method": normalization_method,
            "trim_percentage": trim_percentage,
        }
    elif normalization_config is None:
        normalization_config = {
            "method": "per_electrode_per_trial",
            "trim_percentage": 10,
        }

    vad_model.eval()

    # Following delayed-speech-synthesis pattern lines 182-210
    loss_function = torch.nn.CrossEntropyLoss()
    valid_loss = 0.0
    valid_acc = []

    # Initialize comprehensive VAD evaluator (or use provided global evaluator)
    if global_evaluator is not None:
        vad_evaluator = (
            global_evaluator  # Use shared evaluator for real-time evaluation
        )
    else:
        vad_evaluator = create_vad_evaluator(
            config={"verbose": False}
        )  # Fallback to individual evaluator

    # Collect all predictions and labels for comprehensive evaluation
    all_true_labels = []
    all_predicted_probabilities = []

    # Determine if we should generate visualizations this epoch
    # Visualize first epoch (epoch 1) and then every visualization_interval epochs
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

    pbar = tqdm(dataloader, desc=description)

    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            # Extract batch data (supports batch_size >= 1)
            batch_ecog = batch["samples"]  # Shape: (batch_size, seq_len, 128)
            batch_labels = batch["labels"]  # Shape: (batch_size, seq_len)

            batch_size = batch_ecog.size(0)

            # Initialize LSTM state for this batch
            init_state = vad_model.create_new_initial_state(
                batch_size=batch_size, device=device
            )

            # Move data to device and apply same normalization as training
            batch_ecog = batch_ecog.to(device=device).float()
            batch_labels = batch_labels.to(device=device).float()

            # Apply same normalization as training using complete config
            from src.models.exp2.training_utils import apply_normalization_with_config
            batch_ecog = apply_normalization_with_config(
                batch_ecog, normalization_config
            )

            # Forward pass through entire batch (no BPTT needed for evaluation)
            output, _ = vad_model(batch_ecog, init_state)

            # Compute loss using batch-compatible operations
            loss = loss_function(output.reshape(-1, 2), batch_labels.reshape(-1).long())
            valid_loss += loss.item()

            # HEALTH CHECK: Run diagnostics to detect issues (but don't skip visualization)
            if diagnostics is not None:
                diagnostics.check_critical_health(
                    model=vad_model,
                    output=output,
                    loss=loss,
                    batch_idx=batch_idx,
                    phase="eval",
                    input_data=batch_ecog,
                    trial_metadata=batch.get("trial_metadata", {}),
                )

            # Extract probabilities for comprehensive evaluation
            batch_softmax_output = (
                F.softmax(output, dim=2).detach().cpu().numpy()
            )  # Shape: (batch_size, seq_len, 2)
            batch_speech_probs = batch_softmax_output[
                :, :, 1
            ]  # Take speech probabilities (class 1)
            batch_true_labels = batch_labels.long().detach().cpu().numpy()

            # Flatten and collect for session-level evaluation
            all_predicted_probabilities.extend(batch_speech_probs.flatten())
            all_true_labels.extend(batch_true_labels.flatten())

            # Process each trial in the batch for visualization and accuracy
            for trial_idx_in_batch in range(batch_size):
                # Extract single trial data
                trial_ecog = batch_ecog[trial_idx_in_batch]  # Shape: (seq_len, 128)
                trial_labels = batch_labels[trial_idx_in_batch]  # Shape: (seq_len,)
                trial_output = output[trial_idx_in_batch]  # Shape: (seq_len, 2)

                # Extract trial metadata for this specific trial
                trial_metadata, session_metadata = extract_trial_and_session_metadata(
                    batch, trial_idx_in_batch, batch_idx
                )

                # Process predictions and probabilities for this trial
                trial_pred = (
                    F.softmax(trial_output.unsqueeze(0), dim=2)
                    .argmax(dim=2)
                    .squeeze()
                    .long()
                    .detach()
                    .cpu()
                    .numpy()
                )

                # Extract speech probabilities (class 1) for this trial
                trial_softmax_output = (
                    F.softmax(trial_output.unsqueeze(0), dim=2).detach().cpu().numpy()
                )  # Shape: (1, seq_len, 2)
                trial_prob = trial_softmax_output[
                    0, :, 1
                ]  # Take speech probability (class 1)

                trial_orig = trial_labels.long().detach().cpu().numpy()

                # Generate visualization if enabled
                if should_visualize:
                    # Calculate global trial index for visualization naming
                    global_trial_idx = batch_idx * batch_size + trial_idx_in_batch

                    viz_path = generate_trial_visualization(
                        trial_ecog=trial_ecog.detach().cpu().numpy(),
                        trial_labels=trial_orig,
                        predictions=trial_pred,
                        probabilities=trial_prob,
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

                # Compute frame-level accuracy for this trial
                valid_acc.extend(list(trial_pred == trial_orig))

            # Update progress bar
            current_acc = valid_acc.count(True) / len(valid_acc) if valid_acc else 0.0
            pbar.set_postfix(
                {"Loss": f"{valid_loss/(batch_idx+1):.4f}", "Acc": f"{current_acc:.3f}"}
            )

    # Calculate basic metrics
    val_score = valid_acc.count(True) / len(valid_acc) if valid_acc else 0.0
    avg_loss = valid_loss / len(dataloader) if len(dataloader) > 0 else 0.0

    # Comprehensive VAD evaluation
    comprehensive_metrics = {}
    if len(all_true_labels) > 0 and len(all_predicted_probabilities) > 0:
        # Convert to numpy arrays
        true_labels_array = np.array(all_true_labels)
        pred_probs_array = np.array(all_predicted_probabilities)

        # Run comprehensive evaluation with real-time approach if using global evaluator
        if global_evaluator is not None and hasattr(
            vad_evaluator, "evaluate_session_realtime"
        ):
            # Real-time evaluation: "test" session determines threshold, others use fixed threshold
            if dataloader_type == "test":
                # For test session: do threshold optimization and set fixed threshold
                comprehensive_metrics = vad_evaluator.evaluate_session(
                    true_labels=true_labels_array,
                    predicted_probabilities=pred_probs_array,
                    session_name=dataloader_type,
                )
                # Set fixed threshold from test session results
                if "threshold_analysis" in comprehensive_metrics:
                    optimal_threshold = comprehensive_metrics["threshold_analysis"][
                        "optimal_threshold"
                    ]
                    # The threshold is already determined, just mark that we should use fixed threshold for subsequent sessions
                    vad_evaluator.config["fixed_threshold"] = optimal_threshold
                    vad_evaluator.config["use_fixed_threshold"] = True
                    print(
                        f"🎯 Fixed threshold set from test session: {optimal_threshold:.2f}"
                    )
            else:
                # For validation/online sessions: use fixed threshold (real-time evaluation)
                comprehensive_metrics = vad_evaluator.evaluate_session_realtime(
                    true_labels=true_labels_array,
                    predicted_probabilities=pred_probs_array,
                    session_name=dataloader_type,
                )
        else:
            # Fallback to original evaluation (allows individual threshold optimization)
            comprehensive_metrics = vad_evaluator.evaluate_session(
                true_labels=true_labels_array,
                predicted_probabilities=pred_probs_array,
                session_name=dataloader_type,
            )

    # Return comprehensive metrics following delayed-speech-synthesis pattern
    metrics = {
        # Basic metrics (backward compatibility)
        "accuracy": val_score,
        "loss": avg_loss,
        "num_trials": len(dataloader),
        "num_samples": len(valid_acc),
        "visualizations_generated": len(visualization_paths),
        # Comprehensive VAD metrics
        "vad_evaluation": comprehensive_metrics,
    }

    # Enhanced completion message with key VAD metrics
    completion_msg = (
        f" -> Evaluation complete: Accuracy={val_score:.4f}, Loss={avg_loss:.4f}"
    )

    if comprehensive_metrics:
        # Add key VAD metrics to completion message
        optimal_metrics = comprehensive_metrics.get("threshold_analysis", {}).get(
            "optimal_metrics", {}
        )
        curve_analysis = comprehensive_metrics.get("curve_analysis", {})

        if optimal_metrics:
            f1_score = optimal_metrics.get("f1_score", 0.0)
            precision = optimal_metrics.get("precision", 0.0)
            recall = optimal_metrics.get("recall", 0.0)
            completion_msg += (
                f", F1={f1_score:.3f}, Precision={precision:.3f}, Recall={recall:.3f}"
            )

        if curve_analysis:
            auc_roc = curve_analysis.get("roc_curve", {}).get("auc", 0.0)
            auc_pr = curve_analysis.get("precision_recall_curve", {}).get("auc", 0.0)
            completion_msg += f", AUC-ROC={auc_roc:.3f}, AUC-PR={auc_pr:.3f}"

    if visualization_paths:
        completion_msg += f", Generated {len(visualization_paths)} visualizations"

    print(completion_msg)

    return metrics
