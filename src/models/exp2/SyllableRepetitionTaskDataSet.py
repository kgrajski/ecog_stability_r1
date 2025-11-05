import collections
import gc
import math
import os
import pickle
import random
import sqlite3
import string
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from torch.utils.data import Dataset
from tqdm import tqdm

from src.etl.trial_data import TrialData
from src.etl.vad_override_loader import VADOverrideLoader

# Optional import for memory monitoring
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


class SyllableRepetitionTaskDataSet(Dataset):
    def __init__(
        self,
        etl_dir,
        out_dir,
        feature_type="envelope",
        plot_trials=False,
        use_cache=True,
        transform=None,
        target_transform=None,
        permute_labels=False,
        permutation_seed=42,
        task_filter=None,
        use_vad_overrides=True,
    ):
        self.feature_type = feature_type
        self.transform = transform
        self.target_transform = target_transform
        self.permute_labels = permute_labels
        self.permutation_seed = permutation_seed
        self.task_filter = task_filter  # "KRT", "SRT", or None for all tasks
        self.use_vad_overrides = use_vad_overrides
        
        # Initialize VAD override loader if enabled
        if use_vad_overrides:
            self.vad_override_loader = VADOverrideLoader(etl_dir)
        else:
            self.vad_override_loader = None
            print("📋 VAD overrides disabled")

        # Generate the dataset by chopping up trial data into samples and labels
        # Keep the session metadata so that we know how to split the data into:
        # training, testing, validation, and so-called online sets.
        # If permute_labels=True, labels will be scrambled per-session for null hypothesis testing
        dataset = self.gen_dataset(
            etl_dir,
            use_cache,
            permute_labels,
            permutation_seed,
        )
        self.session_metadata = dataset["session_metadata"]
        self.trial_metadata = dataset["trial_metadata"]
        self.samples = dataset["samples"]
        self.labels = dataset["labels"]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        session_meta = self.session_metadata[idx]
        trial_meta = self.trial_metadata[idx]

        return {
            "session_metadata": {
                "session_date": session_meta[
                    "session_date"
                ],  # str - needed for traceability
                "session_type": session_meta[
                    "session_type"
                ],  # int - already encoded in gen_dataset()
            },
            "trial_metadata": {
                "trial_id": trial_meta["trial_id"],  # int - needed for traceability
                "stimulus_code": trial_meta[
                    "stimulus_code"
                ],  # int - potentially useful
                "stimulus_name": trial_meta[
                    "stimulus_name"
                ],  # str - needed for visualization
                "valid_trial": trial_meta["valid_trial"],  # bool - potentially useful
                # NOTE: bad_channel_imputation removed - it's preprocessing metadata, not needed during training
            },
            "samples": torch.tensor(self.samples[idx], dtype=torch.float64)
            .clone()
            .detach(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long).clone().detach(),
        }

    def gen_dataset(
        self, etl_dir, use_cache=True, permute_labels=False, permutation_seed=42
    ):
        """Generate dataset from ETL CSV files and database metadata.

        Args:
            etl_dir: Directory containing ETL CSV files
            use_cache: Whether to use cached dataset if available
            permute_labels: If True, scramble labels per-session for null hypothesis testing
            permutation_seed: Random seed for reproducible label permutation
        """

        # Feature-type-aware cache handling (backward compatible) - use separate cache for permuted labels
        cache_file = self._get_cache_file(etl_dir, permute_labels)
        if use_cache and cache_file.exists():
            print(f"Loading dataset from cache: {cache_file}")
            dataset = self._load_dataset_cache_robust(cache_file)
            if dataset is not None:
                return dataset
            else:
                print("⚠️  Cache load failed, regenerating dataset from source...")

        print("Generating dataset from source data...")
        if self.task_filter:
            print(f"📋 Task filter active: {self.task_filter}")
        etl_path = Path(etl_dir)
        db_path = etl_path.parent / "ecog_processed_metadata.db"

        # Load session metadata and trial records from database
        sessions = self._load_session_metadata(db_path)
        all_trial_records = self._load_trial_metadata(db_path)

        # Load bad channel information from database
        bad_channels_map = self._load_bad_channels_mapping(db_path)

        # Group trials by session_date
        trials_by_session = collections.defaultdict(list)
        for trial_record in all_trial_records:
            session_date = trial_record["session_date"]
            trials_by_session[session_date].append(trial_record)

        # Create session type encoding: assign integers to session types
        # Standard session types get fixed integers
        session_type_to_int = {
            "train": 0,
            "test": 1,
            "validation": 2,
            "online_1": 3,
            "online_2": 4,
            "online_3": 5,
        }

        # Check for online sessions and report what we found
        online_sessions = [
            (date, info)
            for date, info in sessions.items()
            if info["session_type"] in ["online_1", "online_2", "online_3"]
        ]
        online_sessions.sort(key=lambda x: x[0])  # Sort by date

        print(f"Found {len(online_sessions)} online sessions:")
        for date, info in online_sessions:
            session_type = info["session_type"]
            session_type_int = session_type_to_int[session_type]
            print(f"  {session_type}: {date} → session_type={session_type_int}")

        session_metadata = []
        trial_metadata = []
        samples = []
        labels = []

        # Outer loop: iterate over sessions with progress bar
        session_pbar = tqdm(
            sessions.items(), desc="Processing sessions", unit="session"
        )
        for session_date, session_info in session_pbar:
            # Determine integer session type - all session types now map directly
            session_type_int = session_type_to_int[
                session_info["session_type"]
            ]  # Direct mapping for all session types

            session_meta = {
                "session_date": session_info["session_date"],
                "session_type": session_type_int,  # Now an integer
            }

            # Update outer progress bar description
            session_pbar.set_description(
                f"Session {session_date} ({session_info['session_type']})"
            )

            # Inner loop: iterate over trials within this session with nested progress bar
            session_trials = trials_by_session.get(session_date, [])
            trial_pbar = tqdm(
                session_trials,
                desc="Processing trials",
                unit="trial",
                leave=False,
                position=1,
            )

            for trial_record in trial_pbar:
                # Always load targets from envelope file
                envelope_filename = self._get_envelope_filename(trial_record)
                envelope_file = etl_path / envelope_filename

                # Load features from appropriate file based on feature_type
                feature_filename = self._get_trial_filename(trial_record)
                feature_file = etl_path / feature_filename

                # Update inner progress bar description
                trial_pbar.set_description(f"Trial {trial_record['stimulus_name']}")

                # Load target labels from envelope file
                envelope_df = pd.read_csv(envelope_file)
                
                # Apply VAD overrides if available
                if self.vad_override_loader and self.vad_override_loader.has_override_from_metadata(trial_record):
                    envelope_df = self.vad_override_loader.apply_overrides_to_dataframe(envelope_df, trial_record)
                
                trial_labels = self._extract_labels(envelope_df)

                # Load features from feature file
                feature_df = pd.read_csv(feature_file)
                ecog_data = self._prepare_ecog_samples(feature_df)

                # ETL has already performed proper spatial imputation
                # No additional imputation needed at dataset stage

                # Use trial metadata from database
                trial_meta = {
                    "trial_id": trial_record["trial_id"],
                    "stimulus_code": trial_record["stimulus_code"],
                    "stimulus_name": trial_record["stimulus_name"],
                    "valid_trial": trial_record["valid_trial"],
                    # bad_channel_imputation removed - handled in ETL stage
                }

                # Create one entry per trial
                session_metadata.append(session_meta)
                trial_metadata.append(trial_meta)
                samples.append(ecog_data)  # Full trial: Nw x 128
                labels.append(trial_labels)  # Full label sequence: Nw

            trial_pbar.close()

        dataset = {
            "session_metadata": session_metadata,
            "trial_metadata": trial_metadata,
            "samples": samples,  # List of Nw x 128 arrays (different trials may have different Nw)
            "labels": labels,  # List of Nw arrays
        }

        # Apply label permutation for null hypothesis testing if requested
        if permute_labels:
            print(
                f"🎲 Applying per-session label permutation (seed={permutation_seed})"
            )
            dataset = self._apply_label_permutation(dataset, permutation_seed)

        # Print VAD override usage summary
        if self.vad_override_loader:
            self.vad_override_loader.print_usage_summary()

        # Save to cache with robust handling for large files
        if use_cache:
            print(f"Saving dataset to cache: {cache_file}")
            success = self._save_dataset_cache_robust(dataset, cache_file)
            if not success:
                print("⚠️  Cache save failed, continuing without cache...")
                # Don't fail the entire process, just proceed without caching

        return dataset

    def _apply_label_permutation(self, dataset, permutation_seed):
        """Apply per-session label permutation for null hypothesis testing.

        This scrambles labels within each session type independently, breaking the
        neural-speech relationship while preserving temporal structure and session-level
        label distributions.

        Args:
            dataset: Dataset dictionary with session_metadata, trial_metadata, samples, labels
            permutation_seed: Random seed for reproducible permutation

        Returns:
            Dataset with permuted labels
        """
        import random

        # Set random seed for reproducibility
        random.seed(permutation_seed)
        np.random.seed(permutation_seed)

        session_metadata = dataset["session_metadata"]
        trial_metadata = dataset["trial_metadata"]
        samples = dataset["samples"]
        labels = dataset["labels"]

        # Group trials by session type
        session_groups = collections.defaultdict(list)
        for trial_idx, session_meta in enumerate(session_metadata):
            session_type = session_meta["session_type"]
            session_groups[session_type].append(trial_idx)

        # Apply permutation within each session type
        permuted_labels = labels.copy()  # Start with original labels

        for session_type, trial_indices in session_groups.items():
            # Session type names for logging
            session_names = {
                0: "train",
                1: "test",
                2: "validation",
                3: "online_1",
                4: "online_2",
                5: "online_3",
            }
            session_name = session_names.get(session_type, f"session_{session_type}")

            # Collect all labels from this session type
            session_labels = []
            for trial_idx in trial_indices:
                session_labels.extend(labels[trial_idx])

            # Shuffle the collected labels
            shuffled_labels = session_labels.copy()
            random.shuffle(shuffled_labels)

            print(
                f"   🔀 Permuted {len(session_labels):,} labels in {session_name} session ({len(trial_indices)} trials)"
            )

            # Redistribute shuffled labels back to trials in this session
            label_idx = 0
            for trial_idx in trial_indices:
                trial_length = len(labels[trial_idx])
                # Take the next batch of shuffled labels for this trial
                permuted_labels[trial_idx] = np.array(
                    shuffled_labels[label_idx : label_idx + trial_length]
                )
                label_idx += trial_length

        # Create new dataset with permuted labels
        permuted_dataset = {
            "session_metadata": session_metadata,
            "trial_metadata": trial_metadata,
            "samples": samples,
            "labels": permuted_labels,
        }

        return permuted_dataset

    def _get_cache_file(self, etl_dir, permute_labels=False):
        """Get cache file path with feature type, task filtering, and permutation suffix."""
        cache_suffix = f"_{self.feature_type}"
        if self.task_filter:
            cache_suffix += f"_{self.task_filter}"
        if permute_labels:
            cache_suffix += "_permuted"
        if self.use_vad_overrides:
            cache_suffix += "_overrides"
        return Path(etl_dir) / f"study_dataset_cache{cache_suffix}.pkl"

    def _load_session_metadata(self, db_path):
        """Load session metadata from database."""
        session_map = {}

        with sqlite3.connect(db_path) as conn:
            if self.task_filter:
                cursor = conn.execute(
                    "SELECT session_date, session_type FROM sessions WHERE task = ? ORDER BY session_date",
                    (self.task_filter,)
                )
            else:
                cursor = conn.execute(
                    "SELECT session_date, session_type FROM sessions ORDER BY session_date"
                )
            for row in cursor:
                session_date, session_type = row
                session_map[session_date] = {
                    "session_date": session_date,
                    "session_type": session_type,
                }

        return session_map

    def _load_trial_metadata(self, db_path):
        """Load trial metadata and CSV filenames from database."""
        trial_records = []

        with sqlite3.connect(db_path) as conn:
            if self.task_filter:
                cursor = conn.execute(
                    """
                    SELECT trial_id, session_date, stimulus_code, stimulus_name,
                           valid_trial, trial_data_fname, covariance_fname, correlation_fname,
                           ventral_partial_correlation_fname, task, block_id, repetition_index
                    FROM trials
                    WHERE task = ?
                    ORDER BY session_date, trial_id
                """,
                    (self.task_filter,)
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT trial_id, session_date, stimulus_code, stimulus_name,
                           valid_trial, trial_data_fname, covariance_fname, correlation_fname,
                           ventral_partial_correlation_fname, task, block_id, repetition_index
                    FROM trials
                    ORDER BY session_date, trial_id
                """
                )

            for row in cursor:
                (
                    trial_id,
                    session_date,
                    stimulus_code,
                    stimulus_name,
                    valid_trial,
                    trial_data_fname,
                    covariance_fname,
                    correlation_fname,
                    ventral_partial_correlation_fname,
                    task,
                    block_id,
                    repetition_index,
                ) = row
                trial_records.append(
                    {
                        "trial_id": trial_id,
                        "session_date": session_date,
                        "stimulus_code": stimulus_code,
                        "stimulus_name": stimulus_name,
                        "valid_trial": valid_trial,
                        "trial_data_fname": trial_data_fname,
                        "covariance_fname": covariance_fname,
                        "correlation_fname": correlation_fname,
                        "ventral_partial_correlation_fname": ventral_partial_correlation_fname,
                        "task": task,
                        "block_id": block_id,
                        "repetition_index": repetition_index,
                    }
                )

        return trial_records

    def _load_bad_channels_mapping(self, db_path):
        """Load bad channel information from database per session.

        Args:
            db_path: Path to the SQLite database

        Returns:
            Dictionary mapping session_date -> list of bad channel IDs
        """
        bad_channels_map = {}

        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                """
                SELECT session_date, channel_id, is_bad_channel
                FROM channels
                WHERE is_bad_channel = 1
                ORDER BY session_date, channel_id
            """
            )

            for row in cursor:
                session_date, channel_id, is_bad_channel = row
                if session_date not in bad_channels_map:
                    bad_channels_map[session_date] = []
                bad_channels_map[session_date].append(channel_id)

        print(f"Loaded bad channels for {len(bad_channels_map)} sessions:")
        for session_date, bad_channels in bad_channels_map.items():
            print(f"  {session_date}: {len(bad_channels)} bad channels {bad_channels}")

        return bad_channels_map

    # Legacy _apply_bad_channel_imputation method removed
    # ETL stage now handles all bad channel imputation using proper spatial neighbor interpolation
    # CSV files already contain properly imputed data with no NaN values

    def _prepare_ecog_samples(self, df):
        """Convert trial DataFrame to frames x features array."""
        if self.feature_type == "envelope":
            return self._prepare_envelope_features(df)
        elif self.feature_type in ["correlation_matrix", "ventral_partial_correlation_matrix"]:
            return self._prepare_correlation_features(df)
        else:
            raise ValueError(f"Unsupported feature_type: {self.feature_type}")

    def _prepare_envelope_features(self, df):
        """Convert trial DataFrame to frames x channels array (envelope features)."""

        # Get maximum window_idx to determine number of frames
        max_window_idx = df["window_idx"].max()
        num_frames = max_window_idx + 1  # window_idx is 0-based

        # Initialize array: frames x channels (1-128)
        ecog_samples = np.full((num_frames, 128), np.nan)

        # Fill in data for each electrode
        for _, row in df.iterrows():
            electrode_id = int(row["electrode_id"])
            window_idx = int(row["window_idx"])

            if 1 <= electrode_id <= 128:  # Valid electrode range
                channel_idx = (
                    electrode_id - 1
                )  # Convert to 0-based indexing (electrode 1 -> column 0)
                ecog_samples[window_idx, channel_idx] = row["envelope_power"]

        return ecog_samples

    def _prepare_correlation_features(self, df):
        """Convert trial DataFrame to frames x correlation_pairs array (correlation features)."""

        # Get correlation columns (cor_X_Y or pcor_X_Y format)
        cor_columns = [col for col in df.columns if col.startswith("cor_")]
        pcor_columns = [col for col in df.columns if col.startswith("pcor_")]
        
        # Use whichever type is present
        if cor_columns:
            correlation_columns = cor_columns
        elif pcor_columns:
            correlation_columns = pcor_columns
        else:
            raise ValueError("No correlation or partial correlation columns found in DataFrame")

        # Sort by window_idx to ensure proper frame ordering
        df_sorted = df.sort_values("window_idx")

        # Direct conversion: CSV is already organized as rows=frames, cols=correlation_values
        corr_samples = df_sorted[
            correlation_columns
        ].values  # Shape: (num_frames, num_correlation_pairs)

        return corr_samples

    def _extract_labels(self, df):
        """Extract target labels for each frame."""

        # Get maximum window_idx to determine number of frames
        max_window_idx = df["window_idx"].max()
        num_frames = max_window_idx + 1  # window_idx is 0-based

        # Initialize labels array
        labels = np.full(num_frames, -1)  # Use -1 as placeholder for missing labels

        # Get unique window indices and their corresponding labels
        unique_windows = df["window_idx"].unique()
        for window_idx in unique_windows:
            # Get target for this window (should be same across all electrodes)
            frame_data = df[df["window_idx"] == window_idx]
            target = frame_data["target"].iloc[0]  # Take first electrode's target
            labels[window_idx] = int(target)

        return labels

    def _get_trial_filename(self, trial_record):
        """Get the appropriate CSV filename from trial_record based on feature_type."""
        feature_type_to_column = {
            "envelope": "trial_data_fname",
            "covariance_matrix": "covariance_fname",
            "correlation_matrix": "correlation_fname",
            "ventral_partial_correlation_matrix": "ventral_partial_correlation_fname",
        }

        column_name = feature_type_to_column[self.feature_type]
        return trial_record[column_name]

    def _get_envelope_filename(self, trial_record):
        """Get the envelope CSV filename for target labels (always from envelope)."""
        return trial_record["trial_data_fname"]

    def plot_trial(self, trial_idx, out_dir):
        """Create debug visualization for a trial using __getitem__."""

        # Get trial data using __getitem__
        sample = self[trial_idx]
        sample_data = sample["samples"]  # Nw x 128 array
        trial_labels = sample["labels"]  # Nw array
        trial_meta = sample["trial_metadata"]
        session_meta = sample["session_metadata"]

        # Create time axis
        num_frames = len(sample_data)
        time_axis = np.arange(num_frames)

        # Split into dorsal (electrode_id 65-128) and ventral (electrode_id 1-64)
        ventral_data = sample_data[:, 0:64]  # Columns 0-63 = electrode_id 1-64
        dorsal_data = sample_data[:, 64:128]  # Columns 64-127 = electrode_id 65-128

        # Create subplots: 3 rows, 1 column with synchronized x-axes
        fig = make_subplots(
            rows=3,
            cols=1,
            subplot_titles=[
                "Dorsal ECoG Grid (Electrode 65-128)",
                "Ventral ECoG Grid (Electrode 1-64)",
                "Target Labels",
            ],
            vertical_spacing=0.1,
            row_heights=[0.4, 0.4, 0.2],
            shared_xaxes=True,  # Enable synchronized x-axis zooming across all subplots
        )

        # Top row: Dorsal heatmap
        dorsal_channels = [f"Ch{i}" for i in range(65, 129)]
        fig.add_trace(
            go.Heatmap(
                z=dorsal_data.T,  # Transpose to get channels on y-axis
                x=time_axis,
                y=dorsal_channels,
                colorscale="RdBu_r",
                showscale=True,
                colorbar=dict(
                    x=1.02, y=0.75, len=0.4
                ),  # Center colorbar with top two rows (3-row layout)
                hovertemplate="Frame: %{x}<br>Channel: %{y}<br>Power: %{z:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Middle row: Ventral heatmap
        ventral_channels = [f"Ch{i}" for i in range(1, 65)]
        fig.add_trace(
            go.Heatmap(
                z=ventral_data.T,  # Transpose to get channels on y-axis
                x=time_axis,
                y=ventral_channels,
                colorscale="RdBu_r",
                showscale=False,  # Don't duplicate colorbar
                hovertemplate="Frame: %{x}<br>Channel: %{y}<br>Power: %{z:.2f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

        # Bottom row: Labels line plot
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=trial_labels,
                mode="lines+markers",
                name="Target Labels",
                line=dict(color="orange", width=3),
                marker=dict(size=4),
                hovertemplate="Frame: %{x}<br>Label: %{y}<extra></extra>",
            ),
            row=3,
            col=1,
        )

        # Update layout
        fig.update_layout(
            title=dict(
                text=f"Trial Debug Plot | {session_meta['session_date']} | "
                f"{trial_meta['stimulus_name']} | Trial {trial_meta['trial_id']} | "
                f"Session Type: {session_meta['session_type']} | Valid: {trial_meta['valid_trial']}",
                font=dict(size=14),
                x=0.5,
            ),
            height=800,
            width=800,  # Same width as one column in 2x2 layout (1600/2)
            showlegend=False,
        )

        # Update axes - only show x-axis title and labels on bottom subplot due to shared_xaxes
        fig.update_xaxes(
            title_text="Frame Index", row=3, col=1
        )  # Only bottom subplot gets x-axis title
        fig.update_xaxes(
            showticklabels=False, row=1, col=1
        )  # Hide x-axis labels on top subplots
        fig.update_xaxes(showticklabels=False, row=2, col=1)
        fig.update_xaxes(
            showticklabels=True, row=3, col=1
        )  # Show x-axis labels only on bottom

        fig.update_yaxes(title_text="Channel", row=1, col=1)
        fig.update_yaxes(title_text="Channel", row=2, col=1)
        fig.update_yaxes(title_text="Label", row=3, col=1)

        # Save HTML file using consistent naming convention
        output_filename = TrialData.generate_filename(
            session_date=session_meta["session_date"],
            stimulus_name=trial_meta["stimulus_name"],
            repetition_idx=0,  # TODO: Get actual repetition_idx from metadata
            trial_id=trial_meta["trial_id"],
            feature_type="envelope",
            preprocessing_method="high_gamma",  # TODO: Get actual preprocessing method
            extension="html",
        ).replace(".html", "_dataset_debug.html")

        output_path = Path(out_dir) / output_filename
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        fig.write_html(str(output_path))
        print(f"Saved debug plot: {output_filename}")

        return fig

    def _save_dataset_cache_robust(self, dataset, cache_file, max_retries=3):
        """Save dataset cache with robust error handling for large files."""
        cache_file = Path(cache_file)
        
        # Monitor memory usage
        if PSUTIL_AVAILABLE:
            memory_info = psutil.virtual_memory()
            print(f"💾 Memory: {memory_info.percent:.1f}% used ({memory_info.available / 1024**3:.1f} GB available)")
        else:
            print("💾 psutil not available, skipping memory check")
        
        # Estimate dataset size
        dataset_size_mb = self._estimate_dataset_size(dataset)
        print(f"📊 Estimated dataset size: {dataset_size_mb:.1f} MB")
        
        for attempt in range(max_retries):
            try:
                print(f"💾 Cache save attempt {attempt + 1}/{max_retries}")
                
                # Force garbage collection before large operation
                gc.collect()
                
                # Use atomic write approach with temporary file
                success = self._save_with_temp_file(dataset, cache_file)
                
                if success:
                    print(f"✅ Successfully saved dataset cache: {cache_file}")
                    return True
                else:
                    print(f"⚠️  Attempt {attempt + 1} failed, retrying...")
                    
            except Exception as e:
                print(f"❌ Cache save attempt {attempt + 1} failed: {str(e)}")
                
                if attempt < max_retries - 1:
                    # Exponential backoff
                    sleep_time = 2 ** attempt
                    print(f"⏳ Waiting {sleep_time} seconds before retry...")
                    time.sleep(sleep_time)
                    gc.collect()
                
        print(f"❌ Failed to save cache after {max_retries} attempts")
        return False

    def _save_with_temp_file(self, dataset, cache_file):
        """Save dataset using temporary file with atomic rename."""
        cache_dir = cache_file.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        temp_file = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir, 
                prefix=f".{cache_file.stem}_tmp_",
                suffix=".pkl",
                delete=False
            ) as temp_file:
                temp_path = Path(temp_file.name)
                
                print(f"💾 Writing to temporary file: {temp_path.name}")
                
                # Use highest protocol for better performance
                pickle.dump(dataset, temp_file, protocol=pickle.HIGHEST_PROTOCOL)
                temp_file.flush()
                os.fsync(temp_file.fileno())  # Force write to disk
                
            # Atomic rename
            print(f"🔄 Atomically moving {temp_path.name} -> {cache_file.name}")
            temp_path.rename(cache_file)
            
            # Verify the file was created
            if cache_file.exists() and cache_file.stat().st_size > 1000:
                file_size_mb = cache_file.stat().st_size / 1024**2
                print(f"✅ Cache file created: {file_size_mb:.1f} MB")
                return True
            else:
                return False
                
        except Exception as e:
            print(f"❌ Error during temp file save: {str(e)}")
            
            # Clean up temp file if it exists
            if temp_file and Path(temp_file.name).exists():
                try:
                    Path(temp_file.name).unlink()
                except:
                    pass
                    
            return False

    def _estimate_dataset_size(self, dataset):
        """Estimate dataset size in MB."""
        try:
            total_size = 0
            
            if "samples" in dataset:
                samples = dataset["samples"]
                if isinstance(samples, list) and len(samples) > 0:
                    # Estimate based on first few samples
                    sample_sizes = []
                    for i, sample in enumerate(samples[:min(5, len(samples))]):
                        if hasattr(sample, 'nbytes'):
                            sample_sizes.append(sample.nbytes)
                    
                    if sample_sizes:
                        avg_sample_size = sum(sample_sizes) / len(sample_sizes)
                        total_size += avg_sample_size * len(samples)
            
            # Add metadata size
            total_size += 1024 * 1024  # 1MB for metadata
            
            return total_size / 1024**2  # Convert to MB
            
        except Exception:
            return 1000.0  # Conservative 1GB estimate

    def _load_dataset_cache_robust(self, cache_file, max_retries=3):
        """Load dataset cache with robust error handling for large files."""
        cache_file = Path(cache_file)
        
        if not cache_file.exists():
            print(f"❌ Cache file does not exist: {cache_file}")
            return None
        
        file_size_mb = cache_file.stat().st_size / 1024**2
        print(f"📂 Loading cache file: {cache_file.name} ({file_size_mb:.1f} MB)")
        
        # Monitor memory before loading large file
        if PSUTIL_AVAILABLE:
            memory_info = psutil.virtual_memory()
            print(f"💾 Memory before load: {memory_info.percent:.1f}% used ({memory_info.available / 1024**3:.1f} GB available)")
            
            # Check if we have enough memory (rough estimate: need 2x file size)
            required_memory_gb = (file_size_mb * 2) / 1024
            if memory_info.available / 1024**3 < required_memory_gb:
                print(f"⚠️  Low memory warning: {memory_info.available / 1024**3:.1f} GB available, ~{required_memory_gb:.1f} GB recommended")
        
        for attempt in range(max_retries):
            try:
                print(f"📂 Cache load attempt {attempt + 1}/{max_retries}")
                
                # Force garbage collection before loading
                gc.collect()
                
                with open(cache_file, "rb") as f:
                    dataset = pickle.load(f)
                    
                print(f"✅ Successfully loaded dataset cache ({len(dataset.get('samples', []))} trials)")
                return dataset
                
            except (EOFError, pickle.UnpicklingError) as e:
                print(f"❌ Cache corruption detected (attempt {attempt + 1}): {str(e)}")
                if attempt == max_retries - 1:
                    print(f"💥 Cache file appears corrupted, will regenerate dataset")
                    return None
                    
            except MemoryError as e:
                print(f"❌ Out of memory loading cache (attempt {attempt + 1}): {str(e)}")
                gc.collect()  # Aggressive cleanup
                if attempt == max_retries - 1:
                    print(f"💥 Insufficient memory to load cache, will regenerate dataset")
                    return None
                    
            except Exception as e:
                print(f"❌ Cache load attempt {attempt + 1} failed: {str(e)}")
                
                if attempt < max_retries - 1:
                    sleep_time = 2 ** attempt
                    print(f"⏳ Waiting {sleep_time} seconds before retry...")
                    time.sleep(sleep_time)
                    gc.collect()
        
        print(f"❌ Failed to load cache after {max_retries} attempts")
        return None
