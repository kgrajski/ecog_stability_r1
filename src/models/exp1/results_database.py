"""
Experiment tracking and results database for VAD model hyperparameter tuning.

This module provides functionality to track experiments, store results,
and manage hyperparameter optimization data.
"""

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class ExperimentTracker:
    """Tracks experiments and stores results in SQLite database."""

    def __init__(self, model_dir: str):
        """Initialize experiment tracker.

        Args:
            model_dir: Base directory for experiments and database
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.db_path = self.model_dir / "experiments.db"
        self._init_database()

    def _init_database(self):
        """Initialize SQLite database with required tables."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    status TEXT,
                    num_epochs INTEGER,
                    learning_rate REAL,
                    batch_size INTEGER,
                    truncated_sequence_length INTEGER,
                    normalization_method TEXT,
                    model_nb_layer INTEGER,
                    model_nb_hidden_units INTEGER,
                    model_dropout REAL,
                    lr_scheduler_enabled BOOLEAN,
                    lr_scheduler_patience INTEGER,
                    best_test_accuracy REAL,
                    final_train_loss REAL,
                    final_test_loss REAL,
                    training_duration_seconds REAL,
                    experiment_dir TEXT,
                    best_model_path TEXT,
                    final_model_path TEXT,
                    hyperparameters_json TEXT,
                    created_at TEXT,
                    completed_at TEXT
                )
            """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_metrics (
                    experiment_id TEXT,
                    session_name TEXT,
                    frames INTEGER,
                    balance_percent REAL,
                    optimal_threshold REAL,
                    accuracy REAL,
                    f1_score REAL,
                    precision REAL,
                    recall REAL,
                    auc_roc REAL,
                    auc_pr REAL,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
                )
            """
            )

            # Classification-specific metrics table (additive, preserves VAD compatibility)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS classification_session_metrics (
                    experiment_id TEXT,
                    session_name TEXT,
                    trials INTEGER,
                    num_classes INTEGER,
                    accuracy REAL,
                    f1_macro REAL,
                    f1_weighted REAL,
                    f1_micro REAL,
                    balanced_accuracy REAL,
                    precision_macro REAL,
                    recall_macro REAL,
                    experiment_type TEXT,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
                )
            """
            )

            # Per-class metrics for classification experiments
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS classification_per_class_metrics (
                    experiment_id TEXT,
                    session_name TEXT,
                    class_id INTEGER,
                    class_name TEXT,
                    f1_score REAL,
                    precision REAL,
                    recall REAL,
                    support INTEGER,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
                )
            """
            )

    def create_experiment_id(self) -> str:
        """Generate unique experiment ID with microsecond precision and random suffix."""
        import os
        import random
        
        timestamp = datetime.now()
        # Include microseconds for better uniqueness in parallel execution
        base_id = timestamp.strftime("exp_%Y%m%d_%H%M%S") + f"_{timestamp.microsecond:06d}"
        
        # Add process ID and random suffix for guaranteed uniqueness across Ray workers
        pid = os.getpid()
        random_suffix = random.randint(1000, 9999)
        experiment_id = f"{base_id}_pid{pid}_{random_suffix}"

        # Fallback: if by some miracle this still exists, add sequence number
        sequence = 1
        original_id = experiment_id
        while self._experiment_exists(experiment_id):
            sequence += 1
            experiment_id = f"{original_id}_{sequence:03d}"

        return experiment_id

    def _experiment_exists(self, experiment_id: str) -> bool:
        """Check if experiment ID already exists."""
        with sqlite3.connect(self.db_path) as conn:
            result = conn.execute(
                "SELECT 1 FROM experiments WHERE experiment_id = ?", (experiment_id,)
            ).fetchone()
            return result is not None

    def create_experiment_dir(self, experiment_id: str) -> Path:
        """Create directory structure for experiment."""
        exp_dir = self.model_dir / experiment_id
        exp_dir.mkdir(exist_ok=True)
        (exp_dir / "models").mkdir(exist_ok=True)
        (exp_dir / "results").mkdir(exist_ok=True)
        (exp_dir / "visualizations").mkdir(exist_ok=True)
        return exp_dir

    def start_experiment(
        self, experiment_id: str, hyperparameters: Dict[str, Any]
    ) -> Path:
        """Start tracking a new experiment."""
        exp_dir = self.create_experiment_dir(experiment_id)

        # Save hyperparameters
        hyperparams_path = exp_dir / "results" / "hyperparameters.json"
        with open(hyperparams_path, "w") as f:
            json.dump(hyperparameters, f, indent=2)

        # Insert initial experiment record
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, timestamp, status,
                    num_epochs, learning_rate, batch_size, truncated_sequence_length,
                    normalization_method, model_nb_layer, model_nb_hidden_units,
                    model_dropout, lr_scheduler_enabled, lr_scheduler_patience,
                    experiment_dir, hyperparameters_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    experiment_id,
                    datetime.now().isoformat(),
                    "running",
                    hyperparameters.get("num_epochs"),
                    hyperparameters.get("learning_rate"),
                    hyperparameters.get("batch_size"),
                    hyperparameters.get("truncated_sequence_length"),
                    hyperparameters.get("normalization_method"),
                    hyperparameters.get("model_nb_layer"),
                    hyperparameters.get("model_nb_hidden_units"),
                    hyperparameters.get("model_dropout"),
                    hyperparameters.get("lr_scheduler_config", {}).get(
                        "enabled", False
                    ),
                    hyperparameters.get("lr_scheduler_config", {})
                    .get("params", {})
                    .get("patience"),
                    str(exp_dir),
                    json.dumps(hyperparameters),
                    datetime.now().isoformat(),
                ),
            )

        return exp_dir

    def complete_experiment(
        self,
        experiment_id: str,
        training_history: Dict[str, Any],
        vad_evaluation: Dict[str, Any],
        training_duration: float,
        best_model_path: str,
        final_model_path: str,
    ):
        """Complete experiment tracking with results."""
        exp_dir = self.model_dir / experiment_id

        # Save training history
        history_path = exp_dir / "results" / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(training_history, f, indent=2)

        # Save VAD evaluation
        vad_path = exp_dir / "results" / "vad_evaluation.json"
        with open(vad_path, "w") as f:
            json.dump(vad_evaluation, f, indent=2)

        # Extract key metrics
        best_test_accuracy = (
            max(
                [
                    metrics.get("accuracy", 0)
                    for metrics in training_history.get("test_metrics", [])
                ]
            )
            if training_history.get("test_metrics")
            else 0
        )

        final_train_loss = (
            training_history.get("train_loss", [])[-1]
            if training_history.get("train_loss")
            else 0
        )
        final_test_loss = (
            training_history.get("test_metrics", [])[-1].get("loss", 0)
            if training_history.get("test_metrics")
            else 0
        )

        # Update experiment record
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE experiments SET
                    status = ?, best_test_accuracy = ?, final_train_loss = ?,
                    final_test_loss = ?, training_duration_seconds = ?,
                    best_model_path = ?, final_model_path = ?, completed_at = ?
                WHERE experiment_id = ?
            """,
                (
                    "completed",
                    best_test_accuracy,
                    final_train_loss,
                    final_test_loss,
                    training_duration,
                    best_model_path,
                    final_model_path,
                    datetime.now().isoformat(),
                    experiment_id,
                ),
            )

            # Save session metrics
            for session_name, metrics in vad_evaluation.items():
                if isinstance(metrics, dict):
                    # Handle both optimized (threshold_analysis) and realtime (realtime_metrics) evaluation formats
                    if "threshold_analysis" in metrics:
                        # Optimized evaluation (test session)
                        optimal = metrics.get("threshold_analysis", {}).get(
                            "optimal_metrics", {}
                        )
                        threshold = optimal.get("threshold", 0)
                        accuracy = optimal.get("accuracy", 0)
                        f1_score = optimal.get("f1_score", 0)
                        precision = optimal.get("precision", 0)
                        recall = optimal.get("recall", 0)
                    elif "realtime_metrics" in metrics:
                        # Realtime evaluation (validation/online sessions)
                        realtime = metrics.get("realtime_metrics", {})
                        threshold = metrics.get("threshold_used", 0)
                        accuracy = realtime.get("accuracy", 0)
                        f1_score = realtime.get("f1_score", 0)
                        precision = realtime.get("precision", 0)
                        recall = realtime.get("recall", 0)
                    else:
                        # Skip sessions without proper metrics
                        continue

                    # Common curve analysis for both formats
                    curve = metrics.get("curve_analysis", {})

                    # Safely extract class balance - handle different data structures
                    class_balance = metrics.get("class_balance", {})
                    if isinstance(class_balance, dict):
                        balance_percent = (
                            class_balance.get("speech_percentage", 0.0) * 100
                        )
                    elif isinstance(class_balance, (int, float)):
                        balance_percent = float(class_balance) * 100
                    else:
                        balance_percent = 0.0

                    conn.execute(
                        """
                        INSERT INTO session_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                        (
                            experiment_id,
                            session_name,
                            metrics.get("total_frames", 0),
                            balance_percent,
                            threshold,
                            accuracy,
                            f1_score,
                            precision,
                            recall,
                            curve.get("roc_curve", {}).get("auc", 0),
                            curve.get("precision_recall_curve", {}).get("auc", 0),
                        ),
                    )

    def get_best_experiments(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get best performing experiments by test accuracy."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            results = conn.execute(
                """
                SELECT * FROM experiments
                WHERE status = 'completed'
                ORDER BY best_test_accuracy DESC
                LIMIT ?
            """,
                (limit,),
            ).fetchall()
            return [dict(row) for row in results]

    def query_experiments(
        self, where_clause: str = "", params: tuple = ()
    ) -> List[Dict[str, Any]]:
        """Query experiments with custom conditions."""
        query = "SELECT * FROM experiments"
        if where_clause:
            query += f" WHERE {where_clause}"
        query += " ORDER BY created_at DESC"

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            results = conn.execute(query, params).fetchall()
            return [dict(row) for row in results]

    def complete_classification_experiment(
        self,
        experiment_id: str,
        training_history: Dict[str, Any],
        classification_evaluation: Dict[str, Any],
        training_duration: float,
        best_model_path: str,
        final_model_path: str,
    ):
        """Complete classification experiment tracking with results."""
        exp_dir = self.model_dir / experiment_id

        # NOTE: Skip JSON saving - not used anywhere in workflow and causes NumPy serialization issues
        # All important metrics are extracted and stored in SQLite database below

        # Extract key metrics for experiments table
        best_test_accuracy = (
            max(
                [
                    metrics.get("accuracy", 0)
                    for metrics in training_history.get("test_metrics", [])
                ]
            )
            if training_history.get("test_metrics")
            else 0
        )

        final_train_loss = (
            training_history.get("train_loss", [])[-1]
            if training_history.get("train_loss")
            else 0
        )
        final_test_loss = (
            training_history.get("test_metrics", [])[-1].get("loss", 0)
            if training_history.get("test_metrics")
            else 0
        )

        # Update experiment record
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE experiments SET
                    status = ?, best_test_accuracy = ?, final_train_loss = ?,
                    final_test_loss = ?, training_duration_seconds = ?,
                    best_model_path = ?, final_model_path = ?, completed_at = ?
                WHERE experiment_id = ?
            """,
                (
                    "completed",
                    best_test_accuracy,
                    final_train_loss,
                    final_test_loss,
                    training_duration,
                    best_model_path,
                    final_model_path,
                    datetime.now().isoformat(),
                    experiment_id,
                ),
            )

            # Store classification session metrics
            self._store_classification_session_metrics(conn, experiment_id, classification_evaluation)

    def _store_classification_session_metrics(self, conn, experiment_id: str, classification_evaluation: Dict[str, Any]):
        """Store classification metrics in classification-specific tables."""
        for session_name, results in classification_evaluation.items():
            if isinstance(results, dict) and "core_metrics" in results:
                core_metrics = results["core_metrics"]
                
                # Store session-level metrics
                conn.execute(
                    """
                    INSERT INTO classification_session_metrics (
                        experiment_id, session_name, trials, num_classes,
                        accuracy, f1_macro, f1_weighted, f1_micro, balanced_accuracy,
                        precision_macro, recall_macro, experiment_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        experiment_id,
                        session_name,
                        results.get("total_predictions", 0),
                        results.get("num_classes", 7),
                        core_metrics.get("accuracy", 0),
                        core_metrics.get("f1_macro", 0),
                        core_metrics.get("f1_weighted", 0),
                        core_metrics.get("f1_micro", 0),
                        core_metrics.get("balanced_accuracy", 0),
                        core_metrics.get("precision_macro", 0),
                        core_metrics.get("recall_macro", 0),
                        "classification",
                    ),
                )

                # Store per-class metrics if available
                if "per_class_metrics" in results:
                    per_class = results["per_class_metrics"]
                    class_names = results.get("class_names", [])
                    
                    # Iterate through each class and store its metrics
                    for class_name, class_metrics in per_class.items():
                        # Skip aggregate metrics (macro_avg, weighted_avg)
                        if class_name in ["macro_avg", "weighted_avg", "micro_avg"]:
                            continue
                            
                        # Find class_id from class_names list
                        try:
                            class_id = class_names.index(class_name)
                        except (ValueError, IndexError):
                            # If class_name not in list, skip
                            continue
                        
                        if isinstance(class_metrics, dict):
                            conn.execute(
                                """
                                INSERT INTO classification_per_class_metrics (
                                    experiment_id, session_name, class_id, class_name,
                                    f1_score, precision, recall, support
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                                (
                                    experiment_id,
                                    session_name,
                                    class_id,
                                    class_name,
                                    class_metrics.get("f1_score", 0.0),
                                    class_metrics.get("precision", 0.0),
                                    class_metrics.get("recall", 0.0),
                                    class_metrics.get("support", 0),
                                ),
                            )
