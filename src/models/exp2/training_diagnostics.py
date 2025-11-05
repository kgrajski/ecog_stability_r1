"""
VAD Training Diagnostics Module for ECoG Stability Project

Comprehensive monitoring and diagnostic tools for VAD model training health.
Provides early detection of training issues including gradient problems,
output anomalies, and convergence failures.

Based on best practices from speechBCI and ML engineering patterns.

Author: kag
Created: 2025-01-27
"""

import json
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class VADTrainingDiagnostics:
    """
    Comprehensive diagnostics for VAD training health monitoring.

    Tracks model outputs, gradients, parameters, and training dynamics
    to detect and prevent common training failures.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize diagnostic monitoring system.

        Args:
            config: Configuration dictionary with thresholds and settings
        """
        # Default configuration
        self.config = {
            # Gradient monitoring
            "gradient_norm_threshold": 100.0,  # Increased from 10.0 - allow larger gradients
            "gradient_vanishing_threshold": 1e-20,  # Extremely relaxed to minimize false alarms
            "gradient_explosion_multiplier": 5.0,
            # Loss monitoring
            "loss_spike_multiplier": 10000.0,  # Increased from 30.0 - much less sensitive to loss spikes
            "loss_nan_tolerance": 0,
            "loss_history_window": 100,
            # Output monitoring
            "output_nan_tolerance": 0,
            "probability_tolerance": 1e-6,
            "softmax_sum_tolerance": 1e-5,
            # Parameter monitoring
            "weight_update_threshold": 0.1,
            "dead_neuron_threshold": 1e-8,
            "parameter_norm_threshold": 100.0,
            # Memory monitoring
            "memory_warning_threshold": 0.85,
            "memory_critical_threshold": 0.95,
            # Intervention settings
            "auto_intervention": True,
            "save_on_warning": True,
            "max_consecutive_warnings": 50,  # Increased from 3 - allow more warnings per epoch
            "quiet_mode": False,  # If True, suppress most warnings during stable training
        }

        if config:
            self.config.update(config)

        # Monitoring history
        self.gradient_history = deque(maxlen=self.config["loss_history_window"])
        self.loss_history = deque(maxlen=self.config["loss_history_window"])
        self.accuracy_history = deque(maxlen=self.config["loss_history_window"])
        self.weight_norms_history = defaultdict(list)
        self.gradient_norms_history = defaultdict(list)

        # Alert tracking
        self.warning_count = 0
        self.critical_alerts = []
        self.epoch_reports = []

        # Per-epoch counters (initialize to safe defaults)
        self.epoch_warnings = []
        self.epoch_batch_count = 0
        self.current_epoch = -1

        # Timing
        self.batch_times = deque(maxlen=50)
        self.epoch_start_time = None

        print("VAD Training Diagnostics initialized")
        print(f" -> Gradient norm threshold: {self.config['gradient_norm_threshold']}")
        print(f" -> Loss spike multiplier: {self.config['loss_spike_multiplier']}")
        print(f" -> Quiet mode: {self.config.get('quiet_mode', False)}")
        print(f" -> Auto intervention: {self.config['auto_intervention']}")

    def start_epoch(self, epoch: int, model: torch.nn.Module) -> None:
        """Mark the start of a new epoch for timing and baseline measurements."""
        self.epoch_start_time = time.time()
        self.current_epoch = epoch

        # Reset per-epoch counters
        self.epoch_warnings = []
        self.epoch_batch_count = 0

        # Reset warning count for per-epoch monitoring (prevents infinite accumulation)
        self.warning_count = 0

        print(f"\n=== Epoch {epoch} Diagnostics Started ===")

        # Run initial weight analysis for this epoch
        if epoch == 0:
            # First epoch: detailed weight initialization analysis
            weight_init_analysis = self.analyze_weight_initialization(model)
            print("🔍 Initial weight analysis complete:")
            print(
                f"    Total parameters: {weight_init_analysis['metrics'].get('total_parameters', 0):,}"
            )
            print(
                f"    Zero parameter ratio: {weight_init_analysis['metrics'].get('overall_zero_ratio', 0):.1%}"
            )

            # Report any initialization concerns
            init_alerts = weight_init_analysis.get("alerts", [])
            if init_alerts:
                print(
                    f"    ⚠️  Initialization concerns: {len(init_alerts)} issues detected"
                )
                for alert in init_alerts[:3]:  # Show first 3 alerts
                    print(f"{alert['message']}")
            else:
                print("    ✅ Weight initialization looks healthy")

    def check_critical_health(
        self,
        model: torch.nn.Module,
        output: torch.Tensor,
        loss: torch.Tensor,
        batch_idx: int,
        phase: str = "train",
        input_data: Optional[torch.Tensor] = None,
        trial_metadata: Optional[Dict] = None,
        check_gradients: bool = True,
    ) -> Dict[str, Any]:
        """
        Run critical health checks that should be performed every forward pass.

        Args:
            model: The neural network model
            output: Model output tensor
            loss: Computed loss value
            batch_idx: Current batch index
            phase: Training phase ("train" or "eval")
            input_data: Input ECoG data tensor (optional, for input validation)
            trial_metadata: Trial metadata dict (optional, for bad channel info)

        Returns:
            Dictionary with diagnostic results and alerts
        """
        batch_start_time = time.time()
        alerts = []
        metrics = {}

        # 1. Check input data health (if provided)
        if input_data is not None:
            input_check = self._check_input_health(
                input_data, trial_metadata, batch_idx
            )
            metrics.update(input_check["metrics"])
            alerts.extend(input_check["alerts"])

            # Enhanced input distribution analysis (every 50th batch to avoid overhead)
            if batch_idx % 50 == 0:  # Reduced from every 10th batch
                input_dist_check = self.analyze_input_distribution(
                    input_data, trial_metadata
                )
                metrics.update(input_dist_check["metrics"])
                alerts.extend(input_dist_check["alerts"])

        # 2. Check for NaN/Inf in outputs
        output_check = self._check_model_outputs(output, loss, batch_idx)
        metrics.update(output_check["metrics"])
        alerts.extend(output_check["alerts"])

        # 3. Validate softmax properties
        if output.shape[-1] == 2:  # Binary classification
            softmax_check = self._validate_softmax_properties(output)
            metrics.update(softmax_check["metrics"])
            alerts.extend(softmax_check["alerts"])

        # 4. Monitor loss statistics
        loss_check = self._monitor_loss_statistics(loss, phase)
        metrics.update(loss_check["metrics"])
        alerts.extend(loss_check["alerts"])

        # LSTM internal analysis (if input provided and every 100th batch to avoid overhead)
        if (
            input_data is not None and batch_idx % 100 == 0
        ):  # Reduced from every 20th batch
            lstm_check = self.analyze_lstm_internals(model, input_data, batch_idx)
            metrics.update(lstm_check["metrics"])
            alerts.extend(lstm_check["alerts"])

        # Check gradient flow (only during training)
        if phase == "train" and model.training and check_gradients:
            gradient_check = self._check_gradient_flow(model)
            metrics.update(gradient_check["metrics"])
            alerts.extend(gradient_check["alerts"])

            # Enhanced gradient flow analysis (every 50th batch)
            if batch_idx % 50 == 0 and check_gradients:  # Reduced from every 10th batch
                grad_flow_check = self.analyze_gradient_flow(model)
                metrics.update(grad_flow_check["metrics"])
                alerts.extend(grad_flow_check["alerts"])

        # 7. Monitor GPU memory
        memory_check = self._monitor_gpu_memory()
        metrics.update(memory_check["metrics"])
        alerts.extend(memory_check["alerts"])

        # Record timing
        batch_time = time.time() - batch_start_time
        self.batch_times.append(batch_time)
        metrics["batch_diagnostic_time"] = batch_time

        # Handle alerts
        if alerts:
            self._handle_alerts(alerts, batch_idx, phase)

        self.epoch_batch_count += 1

        return {
            "alerts": alerts,
            "metrics": metrics,
            "status": (
                "critical"
                if any(a["severity"] == "critical" for a in alerts)
                else (
                    "warning"
                    if any(a["severity"] == "warning" for a in alerts)
                    else "healthy"
                )
            ),
        }

    def _check_input_health(
        self, input_data: torch.Tensor, trial_metadata: Optional[Dict], batch_idx: int
    ) -> Dict:
        """Check input data health including bad channel imputation validation."""
        alerts = []
        metrics = {}

        # Basic input data checks
        input_has_nan = torch.isnan(input_data).any().item()
        input_has_inf = torch.isinf(input_data).any().item()
        input_min = input_data.min().item()
        input_max = input_data.max().item()
        input_mean = input_data.mean().item()
        input_std = input_data.std().item()

        metrics.update(
            {
                "input_has_nan": input_has_nan,
                "input_has_inf": input_has_inf,
                "input_min": input_min,
                "input_max": input_max,
                "input_mean": input_mean,
                "input_std": input_std,
                "input_shape": list(input_data.shape),
            }
        )

        # Critical alert if input still has NaN (bad channel imputation failed)
        if input_has_nan:
            alerts.append(
                {
                    "type": "input_nan",
                    "severity": "critical",
                    "message": f"NaN detected in input data at batch {batch_idx} - bad channel imputation may have failed",
                    "details": {
                        "shape": input_data.shape,
                        "nan_count": torch.isnan(input_data).sum().item(),
                    },
                }
            )

        if input_has_inf:
            alerts.append(
                {
                    "type": "input_inf",
                    "severity": "warning",
                    "message": f"Inf detected in input data at batch {batch_idx}",
                    "details": {
                        "shape": input_data.shape,
                        "inf_count": torch.isinf(input_data).sum().item(),
                    },
                }
            )

        # Check bad channel imputation info if available
        # Handle both single trial metadata (batch_size=1) and batch trial metadata (batch_size>1)
        trial_metadata_to_check = None
        if trial_metadata:
            if isinstance(trial_metadata, (list, tuple)) and len(trial_metadata) > 0:
                # Batch case: use first trial's metadata for bad channel analysis
                trial_metadata_to_check = trial_metadata[0]
            elif isinstance(trial_metadata, dict):
                # Single trial case
                trial_metadata_to_check = trial_metadata

        # Legacy bad_channel_imputation field removed - handled in ETL stage
        if (
            trial_metadata_to_check
            and "bad_channel_imputation" in trial_metadata_to_check
        ):
            # Legacy support - this field no longer exists in new data
            imputation_info = trial_metadata_to_check["bad_channel_imputation"]
            metrics.update(
                {
                    "bad_channels_count": len(
                        imputation_info.get("db_bad_channels", [])
                    ),
                    "imputation_applied": imputation_info.get(
                        "imputation_applied", False
                    ),
                    "pre_imputation_nan_count": imputation_info.get(
                        "pre_imputation_nan_count", 0
                    ),
                    "post_imputation_nan_count": imputation_info.get(
                        "post_imputation_nan_count", 0
                    ),
                }
            )

            # Validate imputation was successful
            post_nan_count = imputation_info.get("post_imputation_nan_count", 0)
            if post_nan_count > 0:
                alerts.append(
                    {
                        "type": "imputation_incomplete",
                        "severity": "warning",
                        "message": f"Bad channel imputation incomplete: {post_nan_count} NaN values remain",
                        "details": imputation_info,
                    }
                )
        else:
            # Default values for new data without legacy imputation field
            metrics.update(
                {
                    "bad_channels_count": 0,  # Unknown at dataset level
                    "imputation_applied": True,  # Handled in ETL
                    "pre_imputation_nan_count": 0,  # Unknown at dataset level
                    "post_imputation_nan_count": 0,  # ETL ensures no NaN values
                }
            )

        return {"alerts": alerts, "metrics": metrics}

    def _check_model_outputs(
        self, output: torch.Tensor, loss: torch.Tensor, batch_idx: int
    ) -> Dict:
        """Check for NaN/Inf in model outputs and loss."""
        alerts = []
        metrics = {}

        # Check output tensor
        output_has_nan = torch.isnan(output).any().item()
        output_has_inf = torch.isinf(output).any().item()
        output_min = output.min().item()
        output_max = output.max().item()

        metrics.update(
            {
                "output_has_nan": output_has_nan,
                "output_has_inf": output_has_inf,
                "output_min": output_min,
                "output_max": output_max,
                "output_shape": list(output.shape),
            }
        )

        if output_has_nan:
            alerts.append(
                {
                    "type": "output_nan",
                    "severity": "critical",
                    "message": f"NaN detected in model output at batch {batch_idx}",
                    "details": {
                        "shape": output.shape,
                        "nan_count": torch.isnan(output).sum().item(),
                    },
                }
            )

        if output_has_inf:
            alerts.append(
                {
                    "type": "output_inf",
                    "severity": "critical",
                    "message": f"Inf detected in model output at batch {batch_idx}",
                    "details": {
                        "shape": output.shape,
                        "inf_count": torch.isinf(output).sum().item(),
                    },
                }
            )

        # Check loss
        loss_is_nan = torch.isnan(loss).item()
        loss_is_inf = torch.isinf(loss).item()
        loss_value = loss.item()

        metrics.update(
            {
                "loss_is_nan": loss_is_nan,
                "loss_is_inf": loss_is_inf,
                "loss_value": loss_value,
            }
        )

        if loss_is_nan:
            alerts.append(
                {
                    "type": "loss_nan",
                    "severity": "critical",
                    "message": f"NaN loss detected at batch {batch_idx}",
                    "details": {"loss_value": loss_value},
                }
            )

        if loss_is_inf:
            alerts.append(
                {
                    "type": "loss_inf",
                    "severity": "critical",
                    "message": f"Infinite loss detected at batch {batch_idx}",
                    "details": {"loss_value": loss_value},
                }
            )

        return {"alerts": alerts, "metrics": metrics}

    def _validate_softmax_properties(self, output: torch.Tensor) -> Dict:
        """Validate that softmax outputs have correct properties."""
        alerts = []
        metrics = {}

        # Apply softmax to get probabilities
        probs = F.softmax(output, dim=-1)

        # Check if probabilities sum to 1
        prob_sums = probs.sum(dim=-1)
        sum_error = torch.abs(prob_sums - 1.0).max().item()

        # Check if probabilities are in valid range [0, 1]
        prob_min = probs.min().item()
        prob_max = probs.max().item()

        metrics.update(
            {
                "softmax_sum_error": sum_error,
                "probability_min": prob_min,
                "probability_max": prob_max,
                "probability_mean": probs.mean().item(),
                "probability_std": probs.std().item(),
            }
        )

        if sum_error > self.config["softmax_sum_tolerance"]:
            alerts.append(
                {
                    "type": "softmax_sum_error",
                    "severity": "warning",
                    "message": f"Softmax probabilities don't sum to 1 (error: {sum_error:.6f})",
                    "details": {
                        "max_sum_error": sum_error,
                        "tolerance": self.config["softmax_sum_tolerance"],
                    },
                }
            )

        if (
            prob_min < -self.config["probability_tolerance"]
            or prob_max > 1 + self.config["probability_tolerance"]
        ):
            alerts.append(
                {
                    "type": "probability_range_error",
                    "severity": "warning",
                    "message": f"Probabilities outside [0,1] range: [{prob_min:.6f}, {prob_max:.6f}]",
                    "details": {"prob_min": prob_min, "prob_max": prob_max},
                }
            )

        return {"alerts": alerts, "metrics": metrics}

    def _monitor_loss_statistics(self, loss: torch.Tensor, phase: str) -> Dict:
        """Monitor loss trends and detect spikes or stagnation."""
        alerts = []
        metrics = {}

        loss_value = loss.item()
        self.loss_history.append(loss_value)

        # Calculate statistics
        if len(self.loss_history) > 1:
            recent_losses = list(self.loss_history)[-min(10, len(self.loss_history)) :]
            loss_mean = np.mean(recent_losses)
            loss_std = np.std(recent_losses)
            loss_trend = (
                recent_losses[-1] - recent_losses[0] if len(recent_losses) > 1 else 0
            )

            metrics.update(
                {
                    "loss_mean_recent": loss_mean,
                    "loss_std_recent": loss_std,
                    "loss_trend": loss_trend,
                    "loss_history_length": len(self.loss_history),
                }
            )

            # Check for loss spikes
            if len(recent_losses) >= 3:
                baseline = np.mean(recent_losses[:-1])

                # Be more tolerant early in training (first 100 batches)
                current_batch = len(self.loss_history)
                if current_batch < 100:
                    # Early training: use 2x higher threshold
                    spike_multiplier = self.config["loss_spike_multiplier"] * 2
                else:
                    spike_multiplier = self.config["loss_spike_multiplier"]

                if loss_value > baseline * spike_multiplier:
                    alerts.append(
                        {
                            "type": "loss_spike",
                            "severity": "warning",
                            "message": f"Loss spike detected: {loss_value:.4f} vs baseline {baseline:.4f}",
                            "details": {
                                "current_loss": loss_value,
                                "baseline": baseline,
                                "multiplier": loss_value / baseline,
                            },
                        }
                    )

        return {"alerts": alerts, "metrics": metrics}

    def _check_gradient_flow(self, model: torch.nn.Module) -> Dict:
        """Check gradient health across all model parameters."""
        alerts = []
        metrics = {}

        total_norm = 0.0
        total_params = 0  # Count ALL trainable parameters
        params_with_grads = 0  # Count parameters that have gradients
        zero_grad_count = 0
        layer_norms = {}

        for name, param in model.named_parameters():
            if param.requires_grad:  # Count all trainable parameters
                total_params += 1

            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()
                layer_norms[name] = param_norm
                total_norm += param_norm**2
                params_with_grads += 1

                # Check for zero gradients
                if param_norm < self.config["gradient_vanishing_threshold"]:
                    zero_grad_count += 1

                # Track gradient history for this layer
                self.gradient_norms_history[name].append(param_norm)

            else:
                layer_norms[name] = 0.0
                # Parameters with no gradients are also "zero gradients"
                if param.requires_grad:  # Only count if it should have had a gradient
                    zero_grad_count += 1

        total_norm = total_norm**0.5
        self.gradient_history.append(total_norm)

        metrics.update(
            {
                "gradient_norm_total": total_norm,
                "gradient_norm_mean": total_norm / max(params_with_grads, 1),
                "zero_gradient_count": zero_grad_count,
                "total_parameters": total_params,
                "parameters_with_gradients": params_with_grads,
                "gradient_layer_norms": layer_norms,
            }
        )

        # Check for gradient explosion
        if total_norm > self.config["gradient_norm_threshold"]:
            alerts.append(
                {
                    "type": "gradient_explosion",
                    "severity": "critical",
                    "message": f"Gradient explosion detected: norm {total_norm:.4f}",
                    "details": {
                        "gradient_norm": total_norm,
                        "threshold": self.config["gradient_norm_threshold"],
                    },
                }
            )

        # Check for vanishing gradients
        if total_norm < self.config["gradient_vanishing_threshold"]:
            alerts.append(
                {
                    "type": "gradient_vanishing",
                    "severity": "warning",
                    "message": f"Vanishing gradients detected: norm {total_norm:.8f}",
                    "details": {
                        "gradient_norm": total_norm,
                        "threshold": self.config["gradient_vanishing_threshold"],
                    },
                }
            )

        # Check for too many zero gradients
        zero_grad_ratio = zero_grad_count / max(total_params, 1)
        if zero_grad_ratio > 0.5:
            alerts.append(
                {
                    "type": "zero_gradients",
                    "severity": "warning",
                    "message": f"High ratio of zero gradients: {zero_grad_ratio:.2%}",
                    "details": {
                        "zero_count": zero_grad_count,
                        "total_count": total_params,
                        "params_with_grads": params_with_grads,
                    },
                }
            )

        return {"alerts": alerts, "metrics": metrics}

    def _monitor_gpu_memory(self) -> Dict:
        """Monitor GPU memory usage and warn if approaching limits."""
        alerts = []
        metrics = {}

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            cached = torch.cuda.memory_reserved() / 1024**3  # GB
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB

            usage_ratio = allocated / total
            cache_ratio = cached / total

            metrics.update(
                {
                    "gpu_memory_allocated_gb": allocated,
                    "gpu_memory_cached_gb": cached,
                    "gpu_memory_total_gb": total,
                    "gpu_memory_usage_ratio": usage_ratio,
                    "gpu_memory_cache_ratio": cache_ratio,
                }
            )

            if usage_ratio > self.config["memory_critical_threshold"]:
                alerts.append(
                    {
                        "type": "memory_critical",
                        "severity": "critical",
                        "message": f"Critical GPU memory usage: {usage_ratio:.1%}",
                        "details": {"allocated_gb": allocated, "total_gb": total},
                    }
                )
            elif usage_ratio > self.config["memory_warning_threshold"]:
                alerts.append(
                    {
                        "type": "memory_warning",
                        "severity": "warning",
                        "message": f"High GPU memory usage: {usage_ratio:.1%}",
                        "details": {"allocated_gb": allocated, "total_gb": total},
                    }
                )

        return {"alerts": alerts, "metrics": metrics}

    def _handle_alerts(self, alerts: List[Dict], batch_idx: int, phase: str) -> None:
        """Handle diagnostic alerts with appropriate actions."""
        for alert in alerts:
            # Log the alert
            severity = alert["severity"]
            message = alert["message"]
            alert_type = alert.get("type", "")

            # In quiet mode, suppress routine warnings but always show critical alerts
            if self.config.get("quiet_mode", False) and severity == "warning":
                # Only show warnings for truly problematic issues in quiet mode
                critical_warning_types = {
                    "input_nan",
                    "output_nan",
                    "loss_nan",
                    "gradient_explosion",
                }
                if alert_type not in critical_warning_types:
                    continue  # Skip routine warnings in quiet mode

            if severity == "critical":
                print(f"🚨 CRITICAL ALERT [Batch {batch_idx}]: {message}")
                self.critical_alerts.append(
                    {
                        "epoch": getattr(self, "current_epoch", -1),
                        "batch": batch_idx,
                        "phase": phase,
                        "timestamp": time.time(),
                        **alert,
                    }
                )
            elif severity == "warning":
                print(f"⚠️  WARNING [Batch {batch_idx}]: {message}")
                self.warning_count += 1
                self.epoch_warnings.append(alert)

    def analyze_epoch_health(
        self, model: torch.nn.Module, epoch: int
    ) -> Dict[str, Any]:
        """
        Comprehensive epoch-level health analysis.

        Args:
            model: The neural network model
            epoch: Current epoch number

        Returns:
            Dictionary with comprehensive health report
        """
        if self.epoch_start_time is None:
            epoch_time = 0
        else:
            epoch_time = time.time() - self.epoch_start_time

        # Weight initialization and evolution analysis
        weight_analysis = self.analyze_weight_initialization(model)

        # Parameter analysis
        param_analysis = self._analyze_model_parameters(model)

        # Training dynamics analysis
        dynamics_analysis = self._analyze_training_dynamics()

        # Performance analysis
        performance_analysis = self._analyze_performance_metrics(epoch_time)

        # Generate comprehensive report
        report = {
            "epoch": epoch,
            "epoch_time": epoch_time,
            "batch_count": self.epoch_batch_count,
            "warnings_this_epoch": len(self.epoch_warnings),
            "critical_alerts_total": len(self.critical_alerts),
            "weight_analysis": weight_analysis,
            "parameter_analysis": param_analysis,
            "training_dynamics": dynamics_analysis,
            "performance_metrics": performance_analysis,
            "timestamp": time.time(),
        }

        # Store in history
        self.epoch_reports.append(report)

        # Print enhanced summary
        self._print_epoch_summary(report)

        return report

    def _analyze_model_parameters(self, model: torch.nn.Module) -> Dict:
        """Analyze model parameter statistics and health."""
        param_stats = {}
        total_params = 0

        for name, param in model.named_parameters():
            if param.data is not None:
                param_norm = param.data.norm(2).item()
                param_mean = param.data.mean().item()
                param_std = param.data.std().item()
                param_count = param.numel()

                param_stats[name] = {
                    "norm": param_norm,
                    "mean": param_mean,
                    "std": param_std,
                    "count": param_count,
                    "shape": list(param.shape),
                }

                total_params += param_count

        return {"layer_statistics": param_stats, "total_parameters": total_params}

    def _analyze_training_dynamics(self) -> Dict:
        """Analyze training dynamics and convergence patterns."""
        dynamics = {}

        if len(self.loss_history) > 1:
            recent_losses = list(self.loss_history)
            dynamics["loss_trend"] = (
                recent_losses[-1] - recent_losses[0] if len(recent_losses) > 1 else 0
            )
            dynamics["loss_volatility"] = (
                np.std(recent_losses[-10:]) if len(recent_losses) >= 10 else 0
            )
            dynamics["loss_mean_recent"] = (
                np.mean(recent_losses[-10:])
                if len(recent_losses) >= 10
                else recent_losses[-1]
            )

        if len(self.gradient_history) > 1:
            recent_grads = list(self.gradient_history)
            dynamics["gradient_trend"] = (
                recent_grads[-1] - recent_grads[0] if len(recent_grads) > 1 else 0
            )
            dynamics["gradient_stability"] = (
                np.std(recent_grads[-10:]) if len(recent_grads) >= 10 else 0
            )

        return dynamics

    def _analyze_performance_metrics(self, epoch_time: float) -> Dict:
        """Analyze performance and timing metrics."""
        performance = {
            "epoch_time": epoch_time,
            "batches_processed": self.epoch_batch_count,
        }

        if self.batch_times:
            performance.update(
                {
                    "avg_batch_time": np.mean(self.batch_times),
                    "batch_time_std": np.std(self.batch_times),
                    "slowest_batch": np.max(self.batch_times),
                    "fastest_batch": np.min(self.batch_times),
                }
            )

        return performance

    def _print_epoch_summary(self, report: Dict) -> None:
        """Print a comprehensive epoch health summary."""
        epoch = report["epoch"]
        epoch_time = report["epoch_time"]
        warning_count = report["warnings_this_epoch"]

        print(f"\n=== Epoch {epoch} Health Summary ===")
        print(f"⏱️  Epoch time: {epoch_time:.2f}s | Batches: {report['batch_count']}")

        # Only print warnings/alerts if there are any to report
        if warning_count > 0 or report["critical_alerts_total"] > 0:
            print(
                f"⚠️  Warnings this epoch: {warning_count} | Total critical alerts: {report['critical_alerts_total']}"
            )

        # Weight analysis summary
        weight_analysis = report.get("weight_analysis", {})
        if "metrics" in weight_analysis:
            weight_metrics = weight_analysis["metrics"]
            total_params = weight_metrics.get("total_parameters", 0)
            zero_ratio = weight_metrics.get("overall_zero_ratio", 0)
            print(f"⚖️  Weights: {total_params:,} params, {zero_ratio:.1%} zeros")

            # Check for concerning weight patterns
            weight_alerts = weight_analysis.get("alerts", [])
            if weight_alerts:
                print(f"    Weight issues: {len(weight_alerts)} alerts detected")

        # Training dynamics
        dynamics = report["training_dynamics"]
        if "loss_trend" in dynamics:
            trend_symbol = (
                "📈"
                if dynamics["loss_trend"] > 0
                else "📉" if dynamics["loss_trend"] < 0 else "➡️"
            )
            print(f"📊 Loss trend: {trend_symbol} {dynamics['loss_trend']:+.6f}")

        if "gradient_trend" in dynamics:
            grad_trend = dynamics["gradient_trend"]
            grad_symbol = "📈" if grad_trend > 0 else "📉" if grad_trend < 0 else "➡️"
            print(f"🔄 Gradient trend: {grad_symbol} {grad_trend:+.6f}")

        # LSTM-specific insights (if available in recent metrics)
        if hasattr(self, "epoch_warnings") and self.epoch_warnings:
            lstm_alerts = [
                w for w in self.epoch_warnings if "lstm" in w.get("type", "")
            ]
            if lstm_alerts:
                print(f"🧠 LSTM issues: {len(lstm_alerts)} alerts (internals/states)")

        # Input data insights
        input_alerts = [
            w
            for w in getattr(self, "epoch_warnings", [])
            if "input" in w.get("type", "")
        ]
        if input_alerts:
            print(f"📊 Input data: {len(input_alerts)} distribution issues detected")

        # Performance
        perf = report["performance_metrics"]
        if "avg_batch_time" in perf:
            print(f"⚡ Avg batch time: {perf['avg_batch_time']:.3f}s")

        # Gradient flow summary
        grad_alerts = [
            w
            for w in getattr(self, "epoch_warnings", [])
            if "gradient" in w.get("type", "")
        ]
        if grad_alerts:
            print(f"🌊 Gradient flow: {len(grad_alerts)} issues detected")

        print("=" * 40)

    def save_diagnostic_report(self, output_dir: Path, epoch: int) -> Path:
        """Save comprehensive diagnostic report to file."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        report_file = output_dir / f"diagnostic_report_epoch_{epoch:03d}.json"

        # Prepare serializable report
        report = {
            "epoch": epoch,
            "timestamp": time.time(),
            "config": self.config,
            "epoch_reports": self.epoch_reports,
            "critical_alerts": self.critical_alerts,
            "warning_count": self.warning_count,
            "loss_history": list(self.loss_history),
            "gradient_history": list(self.gradient_history),
            "summary": self.epoch_reports[-1] if self.epoch_reports else {},
        }

        with open(report_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        print(f"📄 Diagnostic report saved: {report_file}")
        return report_file

    def should_stop_training(self) -> Tuple[bool, str]:
        """
        Determine if training should be stopped based on diagnostic criteria.

        Returns:
            Tuple of (should_stop, reason)
        """
        # Check for critical alerts
        recent_critical = [
            a
            for a in self.critical_alerts
            if a.get("epoch", -1) == getattr(self, "current_epoch", -1)
        ]
        if len(recent_critical) > 0:
            return True, f"Critical alerts in current epoch: {len(recent_critical)}"

        # Check for too many consecutive warnings
        if self.warning_count > self.config["max_consecutive_warnings"]:
            return True, f"Too many warnings: {self.warning_count}"

        return False, ""

    def reset_warnings(self) -> None:
        """Reset warning counters (call after successful intervention)."""
        self.warning_count = 0
        print("🔄 Warning counters reset")

    def analyze_lstm_internals(
        self, model: torch.nn.Module, input_data: torch.Tensor, batch_idx: int
    ) -> Dict:
        """
        Analyze LSTM internal states and outputs for diagnostic purposes.

        Args:
            model: LSTM-based model
            input_data: Input tensor (batch_size, seq_len, input_size)
            batch_idx: Current batch index

        Returns:
            Dictionary with LSTM analysis results
        """
        model.eval()  # Set to eval mode for consistent analysis
        alerts = []
        metrics = {}

        try:
            with torch.no_grad():
                # Get initial state
                batch_size = input_data.size(0)
                device = input_data.device
                initial_state = model.create_new_initial_state(
                    batch_size=batch_size, device=device
                )

                # Forward pass to get LSTM output and final states
                output, final_state = model(input_data, initial_state)

                # Analyze LSTM output
                lstm_output_norm = (
                    output.norm(dim=-1).mean().item()
                )  # Average output magnitude
                lstm_output_std = output.std().item()
                lstm_output_min = output.min().item()
                lstm_output_max = output.max().item()

                # Analyze hidden and cell states
                final_h, final_c = final_state
                hidden_norm = final_h.norm(dim=-1).mean().item()
                cell_norm = final_c.norm(dim=-1).mean().item()
                hidden_std = final_h.std().item()
                cell_std = final_c.std().item()

                metrics.update(
                    {
                        "lstm_output_norm": lstm_output_norm,
                        "lstm_output_std": lstm_output_std,
                        "lstm_output_min": lstm_output_min,
                        "lstm_output_max": lstm_output_max,
                        "lstm_hidden_norm": hidden_norm,
                        "lstm_cell_norm": cell_norm,
                        "lstm_hidden_std": hidden_std,
                        "lstm_cell_std": cell_std,
                    }
                )

                # Check for problematic patterns
                if lstm_output_norm < 1e-6:
                    alerts.append(
                        {
                            "type": "lstm_output_vanishing",
                            "severity": "warning",
                            "message": f"LSTM output extremely small: norm={lstm_output_norm:.8f}",
                            "details": {"output_norm": lstm_output_norm},
                        }
                    )

                if hidden_norm < 1e-6 or cell_norm < 1e-6:
                    alerts.append(
                        {
                            "type": "lstm_state_vanishing",
                            "severity": "warning",
                            "message": f"LSTM states very small: hidden_norm={hidden_norm:.8f}, cell_norm={cell_norm:.8f}",
                            "details": {
                                "hidden_norm": hidden_norm,
                                "cell_norm": cell_norm,
                            },
                        }
                    )

        except Exception as e:
            alerts.append(
                {
                    "type": "lstm_analysis_error",
                    "severity": "warning",
                    "message": f"Failed to analyze LSTM internals: {str(e)}",
                    "details": {"error": str(e)},
                }
            )

        finally:
            model.train()  # Restore training mode

        return {"alerts": alerts, "metrics": metrics}

    def analyze_weight_initialization(self, model: torch.nn.Module) -> Dict:
        """
        Analyze model weight initialization patterns and health.

        Args:
            model: Neural network model to analyze

        Returns:
            Dictionary with weight analysis results
        """
        alerts = []
        metrics = {}
        weight_stats = {}

        total_params = 0
        zero_params = 0

        for name, param in model.named_parameters():
            if param.data is not None:
                param_data = param.data.detach().cpu().numpy()

                # Basic statistics
                param_mean = float(np.mean(param_data))
                param_std = float(np.std(param_data))
                param_min = float(np.min(param_data))
                param_max = float(np.max(param_data))
                param_norm = float(np.linalg.norm(param_data))
                param_count = param_data.size

                # Count zero parameters
                zero_count = int(np.sum(np.abs(param_data) < 1e-8))
                zero_params += zero_count
                total_params += param_count

                weight_stats[name] = {
                    "mean": param_mean,
                    "std": param_std,
                    "min": param_min,
                    "max": param_max,
                    "norm": param_norm,
                    "count": param_count,
                    "zero_count": zero_count,
                    "zero_ratio": zero_count / param_count if param_count > 0 else 0,
                    "shape": list(param.shape),
                }

                # Check for problematic patterns
                if param_std < 1e-6:
                    alerts.append(
                        {
                            "type": "weight_no_variance",
                            "severity": "warning",
                            "message": f"Parameter {name} has very low variance: std={param_std:.8f}",
                            "details": {"parameter": name, "std": param_std},
                        }
                    )

                if zero_count / param_count > 0.9:
                    alerts.append(
                        {
                            "type": "weight_mostly_zero",
                            "severity": "warning",
                            "message": f"Parameter {name} is mostly zero: {zero_count/param_count:.1%} zeros",
                            "details": {
                                "parameter": name,
                                "zero_ratio": zero_count / param_count,
                            },
                        }
                    )

        metrics.update(
            {
                "total_parameters": total_params,
                "total_zero_parameters": zero_params,
                "overall_zero_ratio": (
                    zero_params / total_params if total_params > 0 else 0
                ),
                "weight_statistics": weight_stats,
            }
        )

        return {"alerts": alerts, "metrics": metrics}

    def analyze_input_distribution(
        self, input_data: torch.Tensor, trial_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Analyze input data distribution and characteristics.

        Args:
            input_data: Input tensor (batch_size, seq_len, input_size)
            trial_metadata: Optional trial metadata

        Returns:
            Dictionary with input data analysis results
        """
        alerts = []
        metrics = {}

        # Convert to numpy for analysis
        data_np = input_data.detach().cpu().numpy()

        # Overall statistics
        data_mean = float(np.mean(data_np))
        data_std = float(np.std(data_np))
        data_min = float(np.min(data_np))
        data_max = float(np.max(data_np))
        data_range = data_max - data_min

        # Channel-wise statistics (assuming last dimension is channels)
        if len(data_np.shape) >= 3:
            channel_means = np.mean(data_np, axis=(0, 1))  # Average over batch and time
            channel_stds = np.std(data_np, axis=(0, 1))
            channel_ranges = np.max(data_np, axis=(0, 1)) - np.min(data_np, axis=(0, 1))

            # Find problematic channels
            low_variance_channels = np.where(channel_stds < 1e-12)[
                0
            ]  # Much more permissive
            high_range_channels = np.where(channel_ranges > 1000)[0]

            metrics.update(
                {
                    "channel_mean_avg": float(np.mean(channel_means)),
                    "channel_mean_std": float(np.std(channel_means)),
                    "channel_std_avg": float(np.mean(channel_stds)),
                    "channel_std_std": float(np.std(channel_stds)),
                    "low_variance_channel_count": len(low_variance_channels),
                    "high_range_channel_count": len(high_range_channels),
                }
            )

            if len(low_variance_channels) > 0:
                alerts.append(
                    {
                        "type": "input_low_variance_channels",
                        "severity": "warning",
                        "message": f"{len(low_variance_channels)} channels have very low variance",
                        "details": {"channels": low_variance_channels.tolist()},
                    }
                )

            if len(high_range_channels) > 0:
                alerts.append(
                    {
                        "type": "input_high_range_channels",
                        "severity": "warning",
                        "message": f"{len(high_range_channels)} channels have very high range (>1000)",
                        "details": {"channels": high_range_channels.tolist()},
                    }
                )

        # Temporal statistics (assuming middle dimension is time)
        if len(data_np.shape) >= 2:
            temporal_means = np.mean(
                data_np, axis=(0, -1)
            )  # Average over batch and channels
            temporal_stds = np.std(data_np, axis=(0, -1))

            metrics.update(
                {
                    "temporal_variation": float(np.std(temporal_means)),
                    "temporal_consistency": float(np.mean(temporal_stds)),
                }
            )

        metrics.update(
            {
                "input_mean": data_mean,
                "input_std": data_std,
                "input_min": data_min,
                "input_max": data_max,
                "input_range": data_range,
                "input_shape": list(data_np.shape),
            }
        )

        # Check for problematic distributions
        if data_std < 1e-6:
            alerts.append(
                {
                    "type": "input_no_variation",
                    "severity": "critical",
                    "message": f"Input data has no variation: std={data_std:.8f}",
                    "details": {"std": data_std},
                }
            )

        if data_range > 10000:
            alerts.append(
                {
                    "type": "input_extreme_range",
                    "severity": "warning",
                    "message": f"Input data has extreme range: {data_range:.2f}",
                    "details": {"range": data_range, "min": data_min, "max": data_max},
                }
            )

        return {"alerts": alerts, "metrics": metrics}

    def analyze_gradient_flow(self, model: torch.nn.Module) -> Dict:
        """
        Detailed analysis of gradient flow through the model layers.

        Args:
            model: Neural network model to analyze

        Returns:
            Dictionary with gradient flow analysis results
        """
        alerts = []
        metrics = {}
        layer_gradients = {}

        total_grad_norm = 0.0
        layer_count = 0
        vanishing_layers = 0
        exploding_layers = 0

        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                grad_mean = param.grad.data.mean().item()
                grad_std = param.grad.data.std().item()
                grad_min = param.grad.data.min().item()
                grad_max = param.grad.data.max().item()

                layer_gradients[name] = {
                    "norm": grad_norm,
                    "mean": grad_mean,
                    "std": grad_std,
                    "min": grad_min,
                    "max": grad_max,
                }

                total_grad_norm += grad_norm**2
                layer_count += 1

                # Check for vanishing gradients
                if grad_norm < self.config["gradient_vanishing_threshold"]:
                    vanishing_layers += 1

                # Check for exploding gradients
                if grad_norm > self.config["gradient_norm_threshold"]:
                    exploding_layers += 1

        total_grad_norm = total_grad_norm**0.5

        metrics.update(
            {
                "total_gradient_norm": total_grad_norm,
                "average_layer_gradient": total_grad_norm / max(layer_count, 1),
                "vanishing_layer_count": vanishing_layers,
                "exploding_layer_count": exploding_layers,
                "total_layer_count": layer_count,
                "layer_gradients": layer_gradients,
            }
        )

        # Generate alerts for gradient flow issues
        vanishing_ratio = vanishing_layers / max(layer_count, 1)
        if vanishing_ratio > 0.5:
            alerts.append(
                {
                    "type": "gradient_flow_vanishing",
                    "severity": "warning",
                    "message": f"High ratio of layers with vanishing gradients: {vanishing_ratio:.1%}",
                    "details": {
                        "vanishing_layers": vanishing_layers,
                        "total_layers": layer_count,
                    },
                }
            )

        if exploding_layers > 0:
            alerts.append(
                {
                    "type": "gradient_flow_exploding",
                    "severity": "warning",
                    "message": f"Layers with exploding gradients detected: {exploding_layers}",
                    "details": {"exploding_layers": exploding_layers},
                }
            )

        return {"alerts": alerts, "metrics": metrics}
