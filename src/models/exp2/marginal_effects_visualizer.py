"""
Marginal Effects Visualization and Spatial Analysis

Provides comprehensive visualization and neighborhood analysis for marginal effects results.
Includes electrode clustering, spatial heatmaps, and anatomical layout visualization.

Author: kag  
Created: 2025-01-27
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from scipy.ndimage import gaussian_filter

# Add project root to path for theme import
import sys
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))
from src.visualization.professional_theme import ProfessionalTheme


class MarginalEffectsVisualizer:
    """
    Visualization and spatial analysis for marginal effects results.
    """
    
    def __init__(self, feature_type: str = "correlation_matrix"):
        """
        Initialize visualizer.
        
        Args:
            feature_type: "correlation_matrix" or "envelope"
        """
        self.feature_type = feature_type
        self.logger = logging.getLogger(__name__)
        
        # Electrode grid configuration (8x8 grids for dorsal and ventral)
        self.grid_size = 8
        self.n_electrodes_per_grid = 64
        self.n_total_electrodes = 128
        
    def create_comprehensive_analysis(
        self, summary_df: pd.DataFrame, output_dir: Path, top_percentile: float = 10.0
    ) -> Dict[str, Any]:
        """
        Create comprehensive marginal effects analysis with all visualizations.
        
        Args:
            summary_df: Summary statistics DataFrame from marginal effects analysis
            output_dir: Directory to save visualizations
            top_percentile: Percentage of top features to analyze spatially
            
        Returns:
            Dictionary containing analysis results and clustering information
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("🎨 Creating comprehensive marginal effects visualization")
        self.logger.info(f"   Feature type: {self.feature_type}")
        self.logger.info(
            f"   Top {top_percentile}% features: {int(len(summary_df) * top_percentile / 100)}"
        )
        
        analysis_results = {}
        
        # 1. Overall importance ranking visualization
        self._create_importance_ranking_plot(summary_df, output_dir)
        
        if self.feature_type == "correlation_matrix":
            # 2. Electrode pair analysis
            top_features = summary_df.head(int(len(summary_df) * top_percentile / 100))
            
            # 3. Spatial clustering analysis
            clustering_results = self._analyze_spatial_clustering(
                top_features, output_dir
            )
            analysis_results["clustering"] = clustering_results
            
            # 4. Electrode grid heatmaps
            self._create_electrode_grid_heatmaps(summary_df, output_dir, top_percentile)
            
            # 5. Correlation matrix visualization
            self._create_correlation_importance_matrix(summary_df, output_dir)
            
            # 6. Distance-based analysis
            distance_analysis = self._analyze_correlation_distances(
                summary_df, output_dir
            )
            analysis_results["distance_analysis"] = distance_analysis
            
        else:  # envelope features
            # Electrode-level analysis
            self._create_electrode_importance_maps(summary_df, output_dir)
        
        # 7. Statistical summary report
        self._create_summary_report(summary_df, analysis_results, output_dir)
        
        self.logger.info(f"✅ Comprehensive analysis saved to: {output_dir}")
        return analysis_results
    
    def create_electrode_degradation_analysis(
        self,
        correct_experiment_dir: Path,
        permuted_experiment_dir: Path,
        output_dir: Optional[Path] = None,
        title_suffix: str = "",
    ) -> Dict[str, Any]:
        """
        Create focused electrode degradation performance visualization.
        
        Shows performance curves in a 2x3 grid layout:
        - Top row: Test, Validation, Legend
        - Bottom row: Online 1, Online 2, Online 3
        
        Args:
            correct_experiment_dir: Directory containing correct model electrode degradation results
            permuted_experiment_dir: Directory containing permuted model electrode degradation results  
            output_dir: Directory to save visualizations (defaults to correct_experiment_dir if None)
            title_suffix: Optional suffix for plot titles
            
        Returns:
            Dictionary containing analysis results and plot metadata
        """
        # Default to saving visualizations in the correct experiment directory
        if output_dir is None:
            output_dir = correct_experiment_dir
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("🎨 Creating focused 2x3 electrode degradation visualization")
        self.logger.info(f"   Correct model: {correct_experiment_dir}")
        self.logger.info(f"   Permuted model: {permuted_experiment_dir}")
        
        # Load and combine data from both experiments
        data_combined = self._load_electrode_degradation_data(
            correct_experiment_dir, permuted_experiment_dir
        )
        
        # Create only the focused 2x3 grid layout
        fig_performance_grid = self._create_electrode_performance_curves_grid(
            data_combined, title_suffix
        )
        performance_grid_path = output_dir / "electrode_degradation_performance_curves_grid.html"
        fig_performance_grid.write_html(str(performance_grid_path))
        
        # Generate summary statistics
        summary_stats = self._analyze_electrode_degradation_patterns(data_combined)
        
        self.logger.info(f"✅ Focused electrode degradation visualization saved to: {performance_grid_path}")
        
        return {
            "performance_curves_grid": str(performance_grid_path),
            "summary_statistics": summary_stats,
            "total_files_created": 1,
        }
    
    def _load_electrode_degradation_data(
        self, correct_dir: Path, permuted_dir: Path
    ) -> pd.DataFrame:
        """Load and combine electrode degradation data from both experiments."""
        
        grid_constraints = ["ventral", "dorsal", "all"]
        combined_data = []
        
        for experiment_type, exp_dir in [("correct", correct_dir), ("permuted", permuted_dir)]:
            for grid in grid_constraints:
                file_path = exp_dir / f"electrode_degradation_{grid}_grid_results.csv"
                
                if file_path.exists():
                    df = pd.read_csv(file_path)
                    df["experiment_type"] = experiment_type
                    df["grid_constraint"] = grid
                    combined_data.append(df)
                    self.logger.info(f"   Loaded {len(df)} records: {experiment_type} {grid}")
                else:
                    self.logger.warning(f"   Missing file: {file_path}")
        
        if not combined_data:
            raise FileNotFoundError("No electrode degradation data files found")
        
        # Combine and aggregate across Monte Carlo samples
        df_combined = pd.concat(combined_data, ignore_index=True)
        
        # Aggregate Monte Carlo samples by taking mean and std
        agg_data = (
            df_combined.groupby([
                "experiment_type", "grid_constraint", "dataset_name", "n_electrodes_zeroed"
            ])
            .agg({
                "f1_retention": ["mean", "std", "count"],
                "degraded_f1": ["mean", "std"],
                "f1_drop": ["mean", "std"],
                "baseline_f1": "first",  # Should be constant
                "features_affected_count": "mean",
                "electrode_pool_size": "first",
            })
            .reset_index()
        )
        
        # Flatten column names
        agg_data.columns = [
            "_".join(col).strip("_") if col[1] else col[0] for col in agg_data.columns
        ]
        
        return agg_data
    
    def _create_electrode_performance_curves(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create main electrode degradation performance curves plot."""
        
        # Get unique datasets
        datasets = sorted(data["dataset_name"].unique())
        n_datasets = len(datasets)
        
        # Create subplots: one row per dataset
        fig = make_subplots(
            rows=n_datasets,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=[f"Dataset: {ds.upper()}" for ds in datasets],
        )
        
        # Color mapping for grid constraints and experiment types
        colors = {
            ("correct", "ventral"): ProfessionalTheme.COLORS["accent_green"],
            ("correct", "dorsal"): ProfessionalTheme.COLORS["accent_red"],
            ("correct", "all"): ProfessionalTheme.COLORS["accent_blue"],
            ("permuted", "ventral"): ProfessionalTheme.COLORS["accent_green"],
            ("permuted", "dorsal"): ProfessionalTheme.COLORS["accent_red"],
            ("permuted", "all"): ProfessionalTheme.COLORS["accent_blue"],
        }
        
        # Line styles for experiment types
        line_styles = {"correct": "solid", "permuted": "dash"}
        
        for row_idx, dataset in enumerate(datasets, 1):
            dataset_data = data[data["dataset_name"] == dataset]
            
            # Add baseline F1 reference lines
            for exp_type in ["correct", "permuted"]:
                exp_data = dataset_data[dataset_data["experiment_type"] == exp_type]
                if not exp_data.empty:
                    baseline_f1 = exp_data["baseline_f1_first"].iloc[0]
                    
                    fig.add_hline(
                        y=baseline_f1,
                        line_dash="dot",
                        line_color=colors[(exp_type, "all")],
                        opacity=0.6,
                        row=row_idx,
                        col=1,
                        annotation_text=f"{exp_type.title()} Baseline (F1={baseline_f1:.3f})",
                        annotation_position="right",
                    )
            
            # Plot each grid constraint and experiment type combination
            for exp_type in ["correct", "permuted"]:
                for grid in ["ventral", "dorsal", "all"]:
                    subset = dataset_data[
                        (dataset_data["experiment_type"] == exp_type) &
                        (dataset_data["grid_constraint"] == grid)
                    ]
                    
                    if subset.empty:
                        continue
                    
                    # Sort by electrode count for smooth curves
                    subset = subset.sort_values("n_electrodes_zeroed")
                    
                    # Create trace name
                    trace_name = f"{exp_type.title()} {grid.title()}"
                    
                    # Add main line
                    fig.add_trace(
                        go.Scatter(
                            x=subset["n_electrodes_zeroed"],
                            y=subset["degraded_f1_mean"],
                            mode="lines+markers",
                            name=trace_name,
                            line=dict(
                                color=colors[(exp_type, grid)],
                                dash=line_styles[exp_type],
                                width=2.5 if exp_type == "correct" else 2,
                            ),
                            marker=dict(
                                size=6 if exp_type == "correct" else 4,
                                symbol="circle" if exp_type == "correct" else "diamond",
                            ),
                            error_y=dict(
                                type="data",
                                array=subset["degraded_f1_std"],
                                visible=True,
                                thickness=1,
                                width=3,
                            ),
                            hovertemplate=(
                                f"<b>{trace_name}</b><br>"
                                "Electrodes Zeroed: %{x}<br>"
                                "F1 Score: %{y:.3f}<br>"
                                "Baseline: %{customdata[0]:.3f}<br>"
                                "Retention: %{customdata[1]:.1f}%<br>"
                                "<extra></extra>"
                            ),
                            customdata=np.column_stack([
                                subset["baseline_f1_first"],
                                subset["f1_retention_mean"] * 100,
                            ]),
                            showlegend=(row_idx == 1),  # Only show legend for first subplot
                        ),
                        row=row_idx,
                        col=1,
                    )
        
        # Update layout with professional styling
        fig.update_layout(
            **ProfessionalTheme.get_figure_layout(
                f"Electrode Degradation Performance Curves{title_suffix}",
                height=400 * n_datasets,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5,
                ),
            )
        )
        
        # Update axes
        for row_idx in range(1, n_datasets + 1):
            fig.update_xaxes(
                **ProfessionalTheme.get_axis_style("Number of Electrodes Zeroed"),
                row=row_idx,
                col=1,
            )
            fig.update_yaxes(
                **ProfessionalTheme.get_axis_style("F1 Score"),
                row=row_idx,
                col=1,
            )
        
        return fig
    
    def _create_electrode_performance_curves_grid(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create focused 3x2 grid layout for electrode degradation performance curves."""
        
        # Define exact dataset positioning: Test, Validation | Online 1, Online 2 | Online 3, Legend
        dataset_positions = {
            "test": (1, 1),
            "validation": (1, 2), 
            "online_1": (2, 1),
            "online_2": (2, 2),
            "online_3": (3, 1),
        }
        
        # Create 3x2 subplots with shared y-axes
        subplot_titles = ["Test", "Validation", "Online 1", "Online 2", "Online 3", None]
        
        fig = make_subplots(
            rows=3,
            cols=2,
            shared_yaxes=True,
            shared_xaxes=True,
            horizontal_spacing=0.10,
            vertical_spacing=0.08,
            subplot_titles=subplot_titles,
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}]
            ]
        )
        
        # Color mapping - Original clean scheme: Blue=All, Red=Dorsal, Green=Ventral
        grid_colors = {
            "all": ProfessionalTheme.COLORS["accent_blue"],
            "dorsal": ProfessionalTheme.COLORS["accent_red"], 
            "ventral": ProfessionalTheme.COLORS["accent_green"],
        }
        
        # Create lighter shades for permuted results
        def lighten_color(hex_color: str, factor: float = 0.6) -> str:
            """Create a lighter shade by mixing with white."""
            hex_color = hex_color.lstrip('#')
            r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Mix with white (255,255,255) based on factor
            r = int(r * factor + 255 * (1 - factor))
            g = int(g * factor + 255 * (1 - factor))
            b = int(b * factor + 255 * (1 - factor))
            
            return f"#{r:02x}{g:02x}{b:02x}"
        
        # Color mapping for both correct and permuted
        colors = {
            ("correct", "all"): grid_colors["all"],
            ("correct", "dorsal"): grid_colors["dorsal"],
            ("correct", "ventral"): grid_colors["ventral"],
            ("permuted", "all"): lighten_color(grid_colors["all"]),
            ("permuted", "dorsal"): lighten_color(grid_colors["dorsal"]),
            ("permuted", "ventral"): lighten_color(grid_colors["ventral"]),
        }

        # Line width mapping: same thickness for both correct and permuted
        line_width = 2.5
        
        # Track legend addition (only add once per trace type)
        legend_added = set()
        
        # Plot data for each positioned dataset
        for dataset, (row, col) in dataset_positions.items():
            dataset_data = data[data["dataset_name"] == dataset]
            
            if dataset_data.empty:
                continue
            
            # Add baseline reference lines
            baselines_added = set()
            for exp_type in ["correct", "permuted"]:
                exp_data = dataset_data[dataset_data["experiment_type"] == exp_type]
                if not exp_data.empty and exp_type not in baselines_added:
                    baseline_f1 = exp_data["baseline_f1_first"].iloc[0]
                    
                    fig.add_hline(
                        y=baseline_f1,
                        line_dash="dot",
                        line_color="#CCCCCC",
                        opacity=0.3,
                        row=row,
                        col=col,
                    )
                    baselines_added.add(exp_type)
            
            # Plot curves for each combination
            for exp_type in ["correct", "permuted"]:
                for grid in ["ventral", "dorsal", "all"]:
                    subset = dataset_data[
                        (dataset_data["experiment_type"] == exp_type) &
                        (dataset_data["grid_constraint"] == grid)
                    ]
                    
                    if subset.empty:
                        continue
                    
                    subset = subset.sort_values("n_electrodes_zeroed")
                    
                    # Subsample data to show every other electrode count for cleaner visualization
                    subset = subset[subset["n_electrodes_zeroed"] % 2 == 0]  # Show even counts only
                    
                    # Use original color scheme for all sessions
                    line_color = colors[(exp_type, grid)]
                    
                    # Create trace name for legend (generic, not session-specific)
                    trace_key = f"{exp_type}_{grid}"
                    trace_name = f"{exp_type.title()} {grid.title()}"
                    
                    # Show in legend only if not added yet (avoid duplicates)
                    show_legend = trace_key not in legend_added
                    if show_legend:
                        legend_added.add(trace_key)
                    
                    fig.add_trace(
                        go.Scatter(
                            x=subset["n_electrodes_zeroed"],
                            y=subset["degraded_f1_mean"],
                            mode="lines+markers",
                            name=trace_name,
                            line=dict(
                                color=line_color,
                                dash="solid",
                                width=line_width,
                            ),
                            marker=dict(
                                size=4,
                                color=line_color,
                            ),
                            error_y=dict(
                                type="data",
                                array=subset["degraded_f1_std"],
                                visible=True,  # Show error bars for all sessions
                                thickness=1,
                                width=2,
                                color=line_color,
                            ),
                            hovertemplate=(
                                f"<b>{trace_name}</b><br>"
                                f"Session: {dataset.title()}<br>"
                                "Electrodes Zeroed: %{x}<br>"
                                "F1 Score: %{y:.3f}<br>"
                                "Baseline: %{customdata[0]:.3f}<br>"
                                "Retention: %{customdata[1]:.1f}%<br>"
                                "<extra></extra>"
                            ),
                            customdata=np.column_stack([
                                subset["baseline_f1_first"],
                                subset["f1_retention_mean"] * 100,
                            ]),
                            showlegend=show_legend,
                        ),
                        row=row,
                        col=col,
                    )
        
        # Update layout
        layout_params = ProfessionalTheme.get_figure_layout(
            f"F1 Score vs Count of Randomly Disconnected Electrodes{title_suffix}",
            height=950,  # Increased for 3x2 layout (3 rows vs 2 rows)
            width=1400,  # Slightly reduced width for 2 columns vs 3 columns
        )
        
        # Position legend to the right of the top row (plenty of space there)
        legend_config = dict(
            orientation="v",
            yanchor="top",
            y=0.98,  # Top of the figure, aligned with top row
            xanchor="left", 
            x=1.02,  # Just to the right of the plot area
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
            font=dict(size=10),
            itemsizing="constant",
            traceorder="normal",
        )
        
        layout_params["legend"] = legend_config
        fig.update_layout(**layout_params)
        
        # Update axes - X-axis label only on bottom-left (2,1)
        for row in range(1, 3):
            for col in range(1, 4):
                # Skip the legend subplot (1,3) - no data plotted there
                if row == 1 and col == 3:
                    continue
                    
                # X-axis title only on bottom-left subplot
                x_title = "Random Number of Electrodes Disconnected" if (row == 2 and col == 1) else None
                
                # Y-axis title only on bottom-left subplot  
                y_title = "F1 Score" if (row == 2 and col == 1) else None
                
                fig.update_xaxes(
                    **ProfessionalTheme.get_axis_style(x_title),
                    row=row,
                    col=col,
                )
                fig.update_yaxes(
                    **ProfessionalTheme.get_axis_style(y_title),
                    range=[0, 1.05],  # 0 to 1 with headroom for error bars
                    row=row,
                    col=col,
                )
        
        return fig
    
    def _create_electrode_performance_curves_single(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create single plot with all datasets combined for direct comparison."""
        
        fig = go.Figure()
        
        # Color mapping - Test session will be grey, others will use grid colors with intensity variations
        grid_colors = {
            "ventral": ProfessionalTheme.COLORS["accent_green"],
            "dorsal": ProfessionalTheme.COLORS["accent_red"],
            "all": ProfessionalTheme.COLORS["accent_blue"],
        }
        
        # Grey colors for test session (focus point)
        test_colors = {
            "ventral": "#606060",  # Medium grey
            "dorsal": "#404040",   # Darker grey 
            "all": "#808080",      # Light grey
        }
        
        # Dataset intensity mapping for non-test datasets (lighter shades of base colors)
        dataset_intensities = {
            "validation": 0.8,    # Slightly lighter
            "online_1": 0.6,      # Lighter  
            "online_2": 0.4,      # Much lighter
            "online_3": 0.3,      # Very light
        }
        
        def get_color_with_intensity(base_color: str, intensity: float) -> str:
            """Create lighter shade of color by mixing with white."""
            # Convert hex to RGB
            base_color = base_color.lstrip('#')
            r, g, b = tuple(int(base_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Mix with white (255,255,255) based on intensity
            r = int(r * intensity + 255 * (1 - intensity))
            g = int(g * intensity + 255 * (1 - intensity))
            b = int(b * intensity + 255 * (1 - intensity))
            
            return f"#{r:02x}{g:02x}{b:02x}"
        
        # Dataset line width mapping
        dataset_widths = {
            "test": 3,           # Thickest (focus)
            "validation": 2.5,   # Medium-thick
            "online_1": 2,       # Medium
            "online_2": 1.8,     # Thinner
            "online_3": 1.5,     # Thinnest
        }
        
        # Dataset symbols for differentiation
        dataset_symbols = {
            "test": "circle",
            "validation": "square", 
            "online_1": "diamond",
            "online_2": "triangle-up",
            "online_3": "star",
        }
        
        datasets = sorted(data["dataset_name"].unique())
        
        # Add baseline reference lines (only once)
        baselines_added = set()
        
        for dataset in datasets:
            dataset_data = data[data["dataset_name"] == dataset]
            
            for exp_type in ["correct", "permuted"]:
                exp_data = dataset_data[dataset_data["experiment_type"] == exp_type]
                if not exp_data.empty and exp_type not in baselines_added:
                    baseline_f1 = exp_data["baseline_f1_first"].iloc[0]
                    
                    # Use grey for baseline lines to avoid clutter
                    fig.add_hline(
                        y=baseline_f1,
                        line_dash="dot",
                        line_color="#CCCCCC",
                        opacity=0.3,
                        annotation_text=f"{exp_type.title()} Baseline",
                        annotation_position="top right" if exp_type == "correct" else "bottom right",
                        annotation=dict(font=dict(size=10, color="#666666"))
                    )
                    baselines_added.add(exp_type)
            
            # Plot curves for each combination
            for exp_type in ["correct", "permuted"]:
                for grid in ["ventral", "dorsal", "all"]:
                    subset = dataset_data[
                        (dataset_data["experiment_type"] == exp_type) &
                        (dataset_data["grid_constraint"] == grid)
                    ]
                    
                    if subset.empty:
                        continue
                    
                    subset = subset.sort_values("n_electrodes_zeroed")
                    
                    # Determine colors based on dataset
                    if dataset == "test":
                        line_color = test_colors[grid]
                        opacity = 1.0
                    else:
                        intensity = dataset_intensities[dataset]
                        line_color = get_color_with_intensity(grid_colors[grid], intensity)
                        opacity = 0.7
                    
                    # Line width: thicker for correct model, thinner for permuted (instead of dashed)
                    base_width = dataset_widths[dataset]
                    line_width = base_width if exp_type == "correct" else base_width * 0.6
                    
                    # Create comprehensive trace name with better grouping
                    if dataset == "test":
                        trace_name = f"{exp_type.title()} {grid.title()} (TEST)"
                    else:
                        trace_name = f"{exp_type.title()} {grid.title()} ({dataset.upper()})"
                    
                    # Marker size based on dataset priority
                    marker_size = 6 if dataset == "test" else 4
                    
                    fig.add_trace(
                        go.Scatter(
                            x=subset["n_electrodes_zeroed"],
                            y=subset["degraded_f1_mean"],
                            mode="lines+markers",
                            name=trace_name,
                            line=dict(
                                color=line_color,
                                dash="solid",  # Always solid, use width to distinguish correct/permuted
                                width=line_width,
                            ),
                            marker=dict(
                                size=marker_size,
                                symbol=dataset_symbols.get(dataset, "circle"),
                                color=line_color,
                                opacity=opacity,
                            ),
                            opacity=opacity,
                            error_y=dict(
                                type="data",
                                array=subset["degraded_f1_std"],
                                visible=(dataset == "test"),  # Only show error bars for test
                                thickness=1,
                                width=3,
                                color=line_color,
                            ),
                            hovertemplate=(
                                f"<b>{trace_name}</b><br>"
                                "Electrodes Zeroed: %{x}<br>"
                                "F1 Score: %{y:.3f}<br>"
                                "Baseline: %{customdata[0]:.3f}<br>"
                                "Retention: %{customdata[1]:.1f}%<br>"
                                "<extra></extra>"
                            ),
                            customdata=np.column_stack([
                                subset["baseline_f1_first"],
                                subset["f1_retention_mean"] * 100,
                            ]),
                        )
                    )
        
        # Update layout with improved legend positioning
        layout_params = ProfessionalTheme.get_figure_layout(
            f"Electrode Degradation Performance (All Datasets){title_suffix}",
            height=700,
            width=1400,  # Slightly wider to accommodate better legend
        )
        
        # Override legend settings for better organization  
        legend_config = dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left", 
            x=1.01,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
            font=dict(size=10),
            itemsizing="constant",
            traceorder="grouped",
            tracegroupgap=10,
        )
        
        layout_params["legend"] = legend_config
        
        fig.update_layout(**layout_params)
        
        fig.update_xaxes(**ProfessionalTheme.get_axis_style("Number of Electrodes Zeroed"))
        fig.update_yaxes(**ProfessionalTheme.get_axis_style("F1 Score"))
        
        return fig
    
    def _create_electrode_retention_analysis(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create retention percentage analysis plot."""
        
        datasets = sorted(data["dataset_name"].unique())
        n_datasets = len(datasets)
        
        fig = make_subplots(
            rows=n_datasets,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=[f"Retention Analysis: {ds.upper()}" for ds in datasets],
        )
        
        colors = {
            ("correct", "ventral"): ProfessionalTheme.COLORS["accent_green"],
            ("correct", "dorsal"): ProfessionalTheme.COLORS["accent_red"],
            ("correct", "all"): ProfessionalTheme.COLORS["accent_blue"],
            ("permuted", "ventral"): ProfessionalTheme.COLORS["accent_green"],
            ("permuted", "dorsal"): ProfessionalTheme.COLORS["accent_red"],
            ("permuted", "all"): ProfessionalTheme.COLORS["accent_blue"],
        }
        
        line_styles = {"correct": "solid", "permuted": "dash"}
        
        for row_idx, dataset in enumerate(datasets, 1):
            dataset_data = data[data["dataset_name"] == dataset]
            
            # Add 100% retention reference line
            fig.add_hline(
                y=100,
                line_dash="dot",
                line_color=ProfessionalTheme.COLORS["muted_text"],
                opacity=0.8,
                row=row_idx,
                col=1,
                annotation_text="100% Retention",
                annotation_position="right",
            )
            
            # Plot retention curves
            for exp_type in ["correct", "permuted"]:
                for grid in ["ventral", "dorsal", "all"]:
                    subset = dataset_data[
                        (dataset_data["experiment_type"] == exp_type) &
                        (dataset_data["grid_constraint"] == grid)
                    ]
                    
                    if subset.empty:
                        continue
                    
                    subset = subset.sort_values("n_electrodes_zeroed")
                    trace_name = f"{exp_type.title()} {grid.title()}"
                    
                    fig.add_trace(
                        go.Scatter(
                            x=subset["n_electrodes_zeroed"],
                            y=subset["f1_retention_mean"] * 100,
                            mode="lines+markers",
                            name=trace_name,
                            line=dict(
                                color=colors[(exp_type, grid)],
                                dash=line_styles[exp_type],
                                width=2.5 if exp_type == "correct" else 2,
                            ),
                            marker=dict(
                                size=6 if exp_type == "correct" else 4,
                                symbol="circle" if exp_type == "correct" else "diamond",
                            ),
                            error_y=dict(
                                type="data",
                                array=subset["f1_retention_std"] * 100,
                                visible=True,
                                thickness=1,
                                width=3,
                            ),
                            hovertemplate=(
                                f"<b>{trace_name}</b><br>"
                                "Electrodes Zeroed: %{x}<br>"
                                "Retention: %{y:.1f}%<br>"
                                "F1 Score: %{customdata[0]:.3f}<br>"
                                "Baseline: %{customdata[1]:.3f}<br>"
                                "<extra></extra>"
                            ),
                            customdata=np.column_stack([
                                subset["degraded_f1_mean"],
                                subset["baseline_f1_first"],
                            ]),
                            showlegend=(row_idx == 1),
                        ),
                        row=row_idx,
                        col=1,
                    )
        
        # Update layout
        fig.update_layout(
            **ProfessionalTheme.get_figure_layout(
                f"Electrode Degradation Retention Analysis{title_suffix}",
                height=400 * n_datasets,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5,
                ),
            )
        )
        
        # Update axes
        for row_idx in range(1, n_datasets + 1):
            fig.update_xaxes(
                **ProfessionalTheme.get_axis_style("Number of Electrodes Zeroed"),
                row=row_idx,
                col=1,
            )
            fig.update_yaxes(
                **ProfessionalTheme.get_axis_style("F1 Retention (%)"),
                row=row_idx,
                col=1,
            )
        
        return fig
    
    def _create_electrode_baseline_comparison(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create baseline F1 comparison between correct and permuted models."""
        
        # Get baseline F1 scores for each experiment type and dataset
        baseline_comparison = (
            data.groupby(["experiment_type", "dataset_name"])["baseline_f1_first"]
            .first()
            .reset_index()
        )
        
        datasets = sorted(baseline_comparison["dataset_name"].unique())
        
        fig = go.Figure()
        
        # Add bars for each experiment type
        for exp_type in ["correct", "permuted"]:
            exp_data = baseline_comparison[
                baseline_comparison["experiment_type"] == exp_type
            ].sort_values("dataset_name")
            
            color = (
                ProfessionalTheme.COLORS["accent_blue"]
                if exp_type == "correct"
                else ProfessionalTheme.COLORS["accent_orange"]
            )
            
            fig.add_trace(
                go.Bar(
                    x=exp_data["dataset_name"],
                    y=exp_data["baseline_f1_first"],
                    name=f"{exp_type.title()} Labels",
                    marker_color=color,
                    text=[f"{f1:.3f}" for f1 in exp_data["baseline_f1_first"]],
                    textposition="outside",
                    hovertemplate=(
                        f"<b>{exp_type.title()} Labels</b><br>"
                        "Dataset: %{x}<br>"
                        "Baseline F1: %{y:.3f}<br>"
                        "<extra></extra>"
                    ),
                )
            )
        
        # Update layout
        fig.update_layout(
            **ProfessionalTheme.get_figure_layout(
                f"Baseline F1 Score Comparison{title_suffix}",
                height=500,
                barmode="group",
            )
        )
        
        fig.update_xaxes(**ProfessionalTheme.get_axis_style("Dataset"))
        fig.update_yaxes(**ProfessionalTheme.get_axis_style("Baseline F1 Score"))
        
        return fig
    
    def _analyze_electrode_degradation_patterns(
        self, data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Analyze patterns in electrode degradation data."""
        
        summary = {}
        
        # Calculate cliff detection statistics
        for exp_type in ["correct", "permuted"]:
            for grid in ["ventral", "dorsal", "all"]:
                subset = data[
                    (data["experiment_type"] == exp_type) &
                    (data["grid_constraint"] == grid)
                ]
                
                if subset.empty:
                    continue
                
                key = f"{exp_type}_{grid}"
                
                # Find retention range
                retention_values = subset["f1_retention_mean"]
                summary[f"{key}_retention_range"] = {
                    "min": float(retention_values.min()),
                    "max": float(retention_values.max()),
                    "range": float(retention_values.max() - retention_values.min()),
                }
                
                # Detect potential cliffs (>20% drop)
                subset_sorted = subset.sort_values("n_electrodes_zeroed")
                retention_sorted = subset_sorted["f1_retention_mean"].values
                cliff_threshold = 0.2  # 20% drop
                
                cliff_detected = False
                cliff_start = None
                
                for i in range(1, len(retention_sorted)):
                    if retention_sorted[i-1] - retention_sorted[i] > cliff_threshold:
                        cliff_detected = True
                        cliff_start = subset_sorted.iloc[i]["n_electrodes_zeroed"]
                        break
                
                summary[f"{key}_cliff"] = {
                    "detected": cliff_detected,
                    "start_electrode_count": cliff_start,
                }
        
        return summary

    def _create_importance_ranking_plot(
        self, summary_df: pd.DataFrame, output_dir: Path
    ):
        """Create overall importance ranking visualization with professional styling."""
        # Initialize professional theme
        theme = ProfessionalTheme()

        # Create subplots with professional styling
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                f"Top 20 Most Important Features<br><sub>({self.feature_type} features)</sub>",
                f"Distribution of Marginal Effects<br><sub>({len(summary_df)} total features)</sub>",
            ),
            horizontal_spacing=0.15,
        )
        
        # Top 20 features horizontal bar plot
        top_20 = summary_df.head(20)
        electrode_labels = [f"{row['electrode_pair']}" for _, row in top_20.iterrows()]
        
        fig.add_trace(
            go.Bar(
                y=list(range(len(top_20)))[::-1],  # Reverse order for top-to-bottom
                x=top_20["f1_marginal_effect_mean"],
                orientation="h",
                name="F1 Marginal Effect",
                marker_color=theme.COLORS["accent_blue"],
                marker_line_color=theme.COLORS["primary_text"],
                marker_line_width=1,
                text=electrode_labels[::-1],  # Reverse to match y order
                textposition="outside",
                textfont=dict(color=theme.COLORS["primary_text"]),
                hovertemplate="<b>%{text}</b><br>F1 Effect: %{x:.6f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        
        # Distribution histogram
        fig.add_trace(
            go.Histogram(
                x=summary_df["f1_marginal_effect_mean"],
                nbinsx=50,
                name="Distribution",
                marker_color=theme.COLORS["accent_blue"],
                marker_line_color=theme.COLORS["primary_text"],
                marker_line_width=1,
                opacity=0.7,
                hovertemplate="F1 Effect: %{x:.6f}<br>Count: %{y}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        
        # Add mean line to histogram with professional styling
        mean_effect = summary_df["f1_marginal_effect_mean"].mean()
        fig.add_vline(
            x=mean_effect,
            line=dict(color=theme.COLORS["accent_red"], width=2, dash="dash"),
            annotation_text=f"Mean: {mean_effect:.6f}",
            annotation_position="top",
            row=1,
            col=2,
        )

        # Apply professional theme layout
        layout_config = theme.get_figure_layout(
            "Marginal Effects Analysis - Feature Importance"
        )
        layout_config.update({"showlegend": False, "height": 600, "width": 1600})
        fig.update_layout(layout_config)

        # Update axes with professional styling
        fig.update_xaxes(
            row=1,
            col=1,
            tickvals=[],
            **theme.get_axis_style("F1 Marginal Effect (Mean)"),
        )
        fig.update_yaxes(
            row=1, col=1, tickvals=[], **theme.get_axis_style("Feature Rank")
        )  # Hide y-ticks, use text labels

        fig.update_xaxes(
            row=1, col=2, **theme.get_axis_style("F1 Marginal Effect (Mean)")
        )
        fig.update_yaxes(row=1, col=2, **theme.get_axis_style("Frequency"))

        # Save both HTML and PNG with proper naming
        html_path = output_dir / f"marginal_effects_ranking_{self.feature_type}.html"
        png_path = output_dir / f"marginal_effects_ranking_{self.feature_type}.png"

        fig.write_html(str(html_path))
        # DISABLED: fig.write_image() requires Chrome/Chromium via Kaleido
        # fig.write_image(
        #     str(png_path), width=1600, height=600, scale=2
        # )  # High-resolution PNG

        self.logger.info("   📊 Created importance ranking plots:")
        self.logger.info(f"     HTML: {html_path}")
        # self.logger.info(f"     PNG: {png_path}")  # PNG disabled (Chrome dependency)

    def _analyze_spatial_clustering(
        self, top_features_df: pd.DataFrame, output_dir: Path
    ) -> Dict[str, Any]:
        """Analyze spatial clustering of top marginal effects."""
        if self.feature_type != "correlation_matrix":
            return {}
        
        # Extract electrode pairs and compute spatial coordinates
        electrode_pairs = []
        for _, row in top_features_df.iterrows():
            pair_str = row["electrode_pair"].strip("()")
            i, j = map(int, pair_str.split(","))
            electrode_pairs.append((i, j))
        
        # Get electrode spatial coordinates
        spatial_coords = self._get_electrode_coordinates(electrode_pairs)
        
        # DBSCAN clustering
        dbscan = DBSCAN(eps=15.0, min_samples=3)  # 15mm radius, min 3 pairs
        dbscan_labels = dbscan.fit_predict(spatial_coords)
        
        # Hierarchical clustering
        distance_matrix = pdist(spatial_coords, metric="euclidean")
        linkage_matrix = linkage(distance_matrix, method="ward")
        
        # Create clustering visualization
        self._visualize_spatial_clustering(
            electrode_pairs, spatial_coords, dbscan_labels, linkage_matrix, output_dir
        )
        
        clustering_results = {
            "electrode_pairs": electrode_pairs,
            "spatial_coords": spatial_coords,
            "dbscan_labels": dbscan_labels,
            "linkage_matrix": linkage_matrix,
            "n_clusters": len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0),
            "clustered_pairs": sum(dbscan_labels != -1),
            "noise_pairs": sum(dbscan_labels == -1),
        }

        self.logger.info(
            f"   🔬 Spatial clustering: {clustering_results['n_clusters']} clusters, "
            f"{clustering_results['noise_pairs']} noise points"
        )
        
        return clustering_results
    
    def _get_electrode_coordinates(
        self, electrode_pairs: List[Tuple[int, int]]
    ) -> np.ndarray:
        """
        Get spatial coordinates for electrode pairs.
        
        Assumes 8x8 grids arranged as:
        - Electrodes 0-63: Ventral grid (8x8) [0-based indexing of electrodes 1-64]
        - Electrodes 64-127: Dorsal grid (8x8) [0-based indexing of electrodes 65-128]
        """
        coords = []
        
        for i, j in electrode_pairs:
            # Get 2D coordinates for each electrode
            coord_i = self._electrode_to_2d_coord(i)
            coord_j = self._electrode_to_2d_coord(j)
            
            # Use midpoint of electrode pair as spatial coordinate
            midpoint = ((coord_i[0] + coord_j[0]) / 2, (coord_i[1] + coord_j[1]) / 2)
            coords.append(midpoint)
        
        return np.array(coords)
    
    def _electrode_to_2d_coord(self, electrode_idx: int) -> Tuple[float, float]:
        """Convert electrode index to 2D spatial coordinate."""
        if electrode_idx < 64:  # Ventral grid (0-based indexing of electrodes 1-64)
            grid_row = electrode_idx // 8
            grid_col = electrode_idx % 8
            # Assume 4mm spacing between electrodes
            return (grid_col * 4.0, grid_row * 4.0)
        else:  # Dorsal grid (0-based indexing of electrodes 65-128)
            grid_electrode = electrode_idx - 64
            grid_row = grid_electrode // 8
            grid_col = grid_electrode % 8
            # Offset dorsal grid by 40mm (10 electrode spacings)
            return (grid_col * 4.0 + 40.0, grid_row * 4.0)
    
    def _visualize_spatial_clustering(
        self, 
        electrode_pairs: List[Tuple[int, int]], 
        spatial_coords: np.ndarray,
        dbscan_labels: np.ndarray,
        linkage_matrix: np.ndarray,
        output_dir: Path,
    ):
        """Create spatial clustering visualizations."""
        # Create 2x2 subplots
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "DBSCAN Spatial Clustering of Top Electrode Pairs",
                "Electrode Grid Layout (Dorsal | Ventral)",
                "Hierarchical Clustering Dendrogram", 
                "Cluster Size Distribution",
            ),
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}],
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.10,
        )
        
        # 1. DBSCAN clusters scatter plot
        unique_labels = sorted(set(dbscan_labels))
        colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
        ]
        
        for i, label in enumerate(unique_labels):
            mask = dbscan_labels == label
            if label == -1:  # Noise points
                fig.add_trace(
                    go.Scatter(
                        x=spatial_coords[mask, 0],
                        y=spatial_coords[mask, 1],
                        mode="markers",
                        marker=dict(color="black", symbol="x", size=8),
                        name="Noise",
                        hovertemplate="Noise Point<br>X: %{x:.1f}mm<br>Y: %{y:.1f}mm<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
            else:
                color = colors[i % len(colors)]
                fig.add_trace(
                    go.Scatter(
                        x=spatial_coords[mask, 0],
                        y=spatial_coords[mask, 1],
                        mode="markers",
                        marker=dict(color=color, size=8),
                        name=f"Cluster {label}",
                        hovertemplate=f"Cluster {label}<br>X: %{{x:.1f}}mm<br>Y: %{{y:.1f}}mm<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
        
        # 2. Electrode grid heatmap (simplified for plotly)
        self._add_electrode_grid_heatmap(
            fig, electrode_pairs, dbscan_labels, row=1, col=2
        )
        
        # 3. Hierarchical clustering dendrogram
        dendro_fig = ff.create_dendrogram(
            spatial_coords, 
            linkagefun=lambda x: linkage_matrix,
            labels=[f"P{i}" for i in range(len(electrode_pairs))],
        )
        
        # Add dendrogram traces to subplot
        for trace in dendro_fig.data:
            fig.add_trace(trace, row=2, col=1)
        
        # 4. Cluster size distribution
        cluster_sizes = [
            sum(dbscan_labels == label) for label in set(dbscan_labels) if label != -1
        ]
        if cluster_sizes:
            fig.add_trace(
                go.Histogram(
                    x=cluster_sizes,
                    nbinsx=int(max(cluster_sizes)) if cluster_sizes else 1,
                    name="Cluster Sizes",
                    marker_color="#3498DB",
                    showlegend=False,
                    hovertemplate="Cluster Size: %{x}<br>Count: %{y}<extra></extra>",
                ),
                row=2,
                col=2,
            )
        else:
            fig.add_annotation(
                text="No clusters found",
                x=0.5,
                y=0.5,
                xref="x4",
                yref="y4",
                showarrow=False,
                font=dict(size=14),
            )
        
        # Update layout
        fig.update_layout(
            title="Spatial Clustering Analysis of Top Marginal Effects",
            height=1000,
            width=1600,
            showlegend=True,
        )
        
        # Update axes
        fig.update_xaxes(title_text="X Coordinate (mm)", row=1, col=1)
        fig.update_yaxes(title_text="Y Coordinate (mm)", row=1, col=1)
        
        fig.update_xaxes(title_text="Grid Position", row=1, col=2)
        fig.update_yaxes(title_text="Grid Position", row=1, col=2)
        
        fig.update_xaxes(title_text="Electrode Pair Index", row=2, col=1)
        fig.update_yaxes(title_text="Distance", row=2, col=1)
        
        fig.update_xaxes(title_text="Cluster Size", row=2, col=2)
        fig.update_yaxes(title_text="Number of Clusters", row=2, col=2)
        
        # Save as HTML
        fig.write_html(str(output_dir / "spatial_clustering_analysis.html"))
        
        self.logger.info("   🗺️ Created spatial clustering visualization")
    
    def _add_electrode_grid_heatmap(
        self,
        fig: go.Figure,
        electrode_pairs: List[Tuple[int, int]],
        cluster_labels: np.ndarray,
        row: int,
        col: int,
    ):
        """Add electrode grid heatmap with cluster color coding."""
        # Create 8x16 combined grid (8x8 ventral + 8x8 dorsal)
        combined_grid = np.zeros((8, 16))
        
        # Map electrode pairs to grid positions with cluster labels
        for (i, j), label in zip(electrode_pairs, cluster_labels):
            cluster_val = (
                max(0, label) if label != -1 else 0
            )  # Convert -1 to 0 for visualization
            
            # Mark both electrodes in the pair
            for electrode in [i, j]:
                if electrode < 64:  # Ventral (left 8x8) - 0-based indexing of electrodes 1-64
                    grid_row, grid_col = electrode // 8, electrode % 8
                    combined_grid[grid_row, grid_col] = (
                        cluster_val + 1
                    )  # +1 to avoid 0 (background)
                else:  # Dorsal (right 8x8) - 0-based indexing of electrodes 65-128
                    electrode_offset = electrode - 64
                    grid_row, grid_col = (
                        electrode_offset // 8,
                        (electrode_offset % 8) + 8,
                    )
                    combined_grid[grid_row, grid_col] = cluster_val + 1
        
        # Create heatmap
        fig.add_trace(
            go.Heatmap(
                z=combined_grid,
                colorscale="Viridis",
                showscale=False,
                hovertemplate="Grid Position: (%{x}, %{y})<br>Cluster: %{z}<extra></extra>",
            ),
            row=row,
            col=col,
        )
    
    def _create_electrode_grid_heatmaps(
        self, summary_df: pd.DataFrame, output_dir: Path, top_percentile: float
    ):
        """Create electrode grid heatmaps showing marginal effects."""
        if self.feature_type != "correlation_matrix":
            return
        
        # Create electrode-level importance aggregation
        electrode_importance = np.zeros(128)
        electrode_counts = np.zeros(128)
        
        for _, row in summary_df.iterrows():
            pair_str = row["electrode_pair"].strip("()")
            i, j = map(int, pair_str.split(","))
            importance = row["f1_marginal_effect_mean"]
            
            # Add importance to both electrodes in the pair
            electrode_importance[i] += importance
            electrode_importance[j] += importance
            electrode_counts[i] += 1
            electrode_counts[j] += 1
        
        # Average importance per electrode
        electrode_avg_importance = np.divide(
            electrode_importance,
            electrode_counts,
            out=np.zeros_like(electrode_importance),
            where=electrode_counts != 0,
        )
        
        # Create subplots
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Dorsal Grid - Average Marginal Effects",
                "Ventral Grid - Average Marginal Effects",
            ),
            horizontal_spacing=0.15,
        )
        
        # Dorsal grid heatmap (electrodes 65-128, indices 64-127)
        dorsal_grid = electrode_avg_importance[64:].reshape(8, 8)
        fig.add_trace(
            go.Heatmap(
                z=dorsal_grid,
                colorscale="Viridis",
                showscale=False,
                hovertemplate="Row: %{y}<br>Col: %{x}<br>Avg F1 Effect: %{z:.6f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        
        # Ventral grid heatmap (electrodes 1-64, indices 0-63)
        ventral_grid = electrode_avg_importance[:64].reshape(8, 8)
        fig.add_trace(
            go.Heatmap(
                z=ventral_grid,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Avg F1 Marginal Effect", x=1.02),
                hovertemplate="Row: %{y}<br>Col: %{x}<br>Avg F1 Effect: %{z:.6f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        
        # Update layout
        fig.update_layout(
            title="Electrode Grid Heatmaps - Average Marginal Effects",
            height=600,
            width=1400,
        )
        
        # Update axes
        fig.update_xaxes(title_text="Grid Column", row=1, col=1)
        fig.update_yaxes(title_text="Grid Row", row=1, col=1)
        fig.update_xaxes(title_text="Grid Column", row=1, col=2)
        fig.update_yaxes(title_text="Grid Row", row=1, col=2)
        
        # Save as HTML
        fig.write_html(str(output_dir / "electrode_grid_heatmaps.html"))
        
        self.logger.info("   🔥 Created electrode grid heatmaps")
    
    def _create_correlation_importance_matrix(self, summary_df: pd.DataFrame, output_dir: Path):
        """Create correlation matrix visualization showing importance."""
        if self.feature_type != "correlation_matrix":
            return
        
        # Detect if this is ventral-only data by checking electrode pairs
        sample_pair = summary_df.iloc[0]["electrode_pair"].strip("()")
        max_electrode = max(map(int, sample_pair.split(",")))
        
        # Determine matrix size and title based on data
        if max_electrode <= 64:
            matrix_size = 64
            title_base = "Correlation Importance Matrix (64x64 Ventral Electrodes)"
        else:
            matrix_size = 128
            title_base = "Correlation Importance Matrix (128x128 Electrodes)"
        
        # Create importance matrix with detected size
        importance_matrix = np.zeros((matrix_size, matrix_size))
        
        for _, row in summary_df.iterrows():
            pair_str = row["electrode_pair"].strip("()")
            i, j = map(int, pair_str.split(","))
            importance = row["f1_marginal_effect_mean"]
            
            # Convert from 1-based electrode IDs to 0-based matrix indices
            i = i - 1
            j = j - 1
            
            # Symmetric matrix (both off-diagonal positions)
            if 0 <= i < matrix_size and 0 <= j < matrix_size and i != j:
                importance_matrix[i, j] = importance
                importance_matrix[j, i] = importance
        
        # Set diagonal to zero (self-correlations are not included in triangular storage)
        np.fill_diagonal(importance_matrix, 0)
        
        # Calculate average effect for delta scaling
        avg_effect = np.mean(summary_df["f1_marginal_effect_mean"])
        
        # Create delta matrix (deviation from average)
        delta_matrix = importance_matrix - avg_effect
        
        # Calculate global color range for consistency across all versions
        global_abs_max = np.max(np.abs(delta_matrix))
        global_range = [-global_abs_max, global_abs_max] if global_abs_max > 0 else [-1e-6, 1e-6]
        
        # 🎨 EXPERIMENT 1: Original heatmap with delta scaling
        self._create_heatmap_version(importance_matrix, delta_matrix, avg_effect, 
                                   title_base, matrix_size, output_dir, "original", global_range)
        
        # 🎨 EXPERIMENT 2: Smoothed heatmap
        from scipy.ndimage import gaussian_filter
        smoothed_matrix = gaussian_filter(delta_matrix, sigma=1.0)
        self._create_heatmap_version(importance_matrix, smoothed_matrix, avg_effect, 
                                   title_base, matrix_size, output_dir, "smoothed", global_range)
        
        # 🎨 EXPERIMENT 3: Circle markers
        self._create_circle_version(importance_matrix, delta_matrix, avg_effect, 
                                  title_base, matrix_size, output_dir)
        
        self.logger.info(f"   📊 Created 3 experimental correlation importance matrices ({matrix_size}x{matrix_size})")
    
    def _create_heatmap_version(self, raw_matrix, plot_matrix, avg_effect, title_base, 
                               matrix_size, output_dir, version, global_range=None):
        """Create heatmap version of correlation matrix."""
        
        # Use global range if provided, otherwise calculate locally
        if global_range is not None:
            color_range = global_range
        else:
            abs_max = np.max(np.abs(plot_matrix))
            color_range = [-abs_max, abs_max] if abs_max > 0 else [-1e-6, 1e-6]
        
        fig = go.Figure(
            data=go.Heatmap(
                z=plot_matrix,
                colorscale="RdBu",
                showscale=True,
                zmid=0,  # Center the colorscale at zero
                zmin=color_range[0],
                zmax=color_range[1],
                colorbar=dict(
                    title="F1 Marginal Effect",
                    tickformat=".1e"
                ),
                hovertemplate="Electrode Pair: (%{x}, %{y})<br>" +
                            f"Raw Effect: %{{customdata:.2e}}<br>" +
                            f"Average: {avg_effect:.2e}<br>" +
                            "Effect: %{z:.2e}<extra></extra>",
                customdata=raw_matrix
            )
        )
        
        title_suffix = " - Smoothed" if version == "smoothed" else ""
        
        fig.update_layout(
            title=f"{title_base}{title_suffix}<br><sub>Effects shown as deviation from average ({avg_effect:.2e})</sub>",
            xaxis_title="Electrode Index",
            yaxis_title="Electrode Index",
            width=800,
            height=800,
            font=dict(size=12)
        )
        
        # Add diagonal reference line for self-correlation
        fig.add_shape(
            type="line",
            x0=0, y0=0,
            x1=matrix_size-1, y1=matrix_size-1,
            line=dict(color="white", width=1, dash="dot"),
            opacity=0.6
        )
        
        # Save version
        filename = f"correlation_importance_matrix_{version}.html"
        fig.write_html(output_dir / filename)
    
    def _create_circle_version(self, raw_matrix, delta_matrix, avg_effect, title_base, 
                              matrix_size, output_dir):
        """Create circle marker versions showing effect magnitude as circle size."""
        
        # Create coordinate grids
        x_coords, y_coords = np.meshgrid(range(matrix_size), range(matrix_size))
        
        # Flatten for scatter plot
        x_flat = x_coords.flatten()
        y_flat = y_coords.flatten()
        delta_flat = delta_matrix.flatten()
        raw_flat = raw_matrix.flatten()
        
        # Filter to only show non-zero effects (correlation pairs that exist)
        non_zero_mask = raw_flat != 0
        x_plot = x_flat[non_zero_mask]
        y_plot = y_flat[non_zero_mask]
        delta_plot = delta_flat[non_zero_mask]
        raw_plot = raw_flat[non_zero_mask]
        
        # 🎨 VERSION 1: Absolute value circles
        self._create_absolute_circles(x_plot, y_plot, delta_plot, raw_plot, avg_effect, 
                                    title_base, matrix_size, output_dir)
        
        # 🎨 VERSION 2: Side-by-side positive/negative plots  
        self._create_split_circles(x_plot, y_plot, delta_plot, raw_plot, avg_effect, 
                                 title_base, matrix_size, output_dir)
        
        # 🎨 VERSION 3: Improved original with better scaling
        self._create_improved_circles(x_plot, y_plot, delta_plot, raw_plot, avg_effect, 
                                    title_base, matrix_size, output_dir)
    
    def _create_absolute_circles(self, x_plot, y_plot, delta_plot, raw_plot, avg_effect, 
                               title_base, matrix_size, output_dir):
        """Create circles sized by absolute deviation, colored by magnitude."""
        
        abs_delta = np.abs(delta_plot)
        max_abs_delta = np.max(abs_delta) if len(abs_delta) > 0 else 1e-6
        
        # Size range: 8-35 pixels for better visibility
        circle_sizes = 8 + 27 * (abs_delta / max_abs_delta)
        
        # Use RdBu for neuroscience consistency
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=x_plot,
                y=y_plot,
                mode='markers',
                marker=dict(
                    size=circle_sizes,
                    color=delta_plot,  # Use signed values for RdBu
                    colorscale='RdBu',  # Neuroscience standard
                    cmid=0,  # Center at zero
                    opacity=0.8,
                    line=dict(width=1, color='black'),
                    colorbar=dict(title="F1 Marginal Effect")
                ),
                hovertemplate="Electrode Pair: (%{x}, %{y})<br>" +
                            f"Raw Effect: %{{customdata:.2e}}<br>" +
                            f"Average: {avg_effect:.2e}<br>" +
                            "Effect: %{marker.color:.2e}<extra></extra>",
                customdata=raw_plot,
                showlegend=False
            )
        )
        
        fig.update_layout(
            title=f"{title_base} - Magnitude Circles<br><sub>Circle size ∝ |effect|, color = signed effect</sub>",
            xaxis_title="Electrode Index",
            yaxis_title="Electrode Index", 
            width=800,
            height=800,
            xaxis=dict(range=[-1, matrix_size]),
            yaxis=dict(range=[-1, matrix_size])
        )
        
        fig.write_html(output_dir / "correlation_importance_matrix_circles_absolute.html")
    
    def _create_split_circles(self, x_plot, y_plot, delta_plot, raw_plot, avg_effect, 
                            title_base, matrix_size, output_dir):
        """Create side-by-side plots for positive and negative deviations."""
        
        # Split data
        pos_mask = delta_plot > 0
        neg_mask = delta_plot < 0
        
        pos_data = {
            'x': x_plot[pos_mask], 'y': y_plot[pos_mask], 
            'delta': delta_plot[pos_mask], 'raw': raw_plot[pos_mask]
        }
        neg_data = {
            'x': x_plot[neg_mask], 'y': y_plot[neg_mask], 
            'delta': delta_plot[neg_mask], 'raw': raw_plot[neg_mask]
        }
        
        # Create subplots
        from plotly.subplots import make_subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Above Average Effects", "Below Average Effects"],
            horizontal_spacing=0.1
        )
        
        # Positive effects (left panel)
        if len(pos_data['x']) > 0:
            abs_pos = np.abs(pos_data['delta'])
            max_pos = np.max(abs_pos) if len(abs_pos) > 0 else 1e-6
            pos_sizes = 10 + 25 * (abs_pos / max_pos)
            
            fig.add_trace(
                go.Scatter(
                    x=pos_data['x'],
                    y=pos_data['y'],
                    mode='markers',
                    marker=dict(
                        size=pos_sizes,
                        color='#d62728',  # Red
                        opacity=0.7,
                        line=dict(width=1, color='black')
                    ),
                    hovertemplate="Electrode Pair: (%{x}, %{y})<br>" +
                                f"Raw Effect: %{{customdata:.2e}}<br>" +
                                f"Average: {avg_effect:.2e}<br>" +
                                "Delta: %{text:.2e}<extra></extra>",
                    text=pos_data['delta'],
                    customdata=pos_data['raw'],
                    name="Above Average",
                    showlegend=False
                ),
                row=1, col=1
            )
        
        # Negative effects (right panel)
        if len(neg_data['x']) > 0:
            abs_neg = np.abs(neg_data['delta'])
            max_neg = np.max(abs_neg) if len(abs_neg) > 0 else 1e-6
            neg_sizes = 10 + 25 * (abs_neg / max_neg)
            
            fig.add_trace(
                go.Scatter(
                    x=neg_data['x'],
                    y=neg_data['y'],
                    mode='markers',
                    marker=dict(
                        size=neg_sizes,
                        color='#1f77b4',  # Blue
                        opacity=0.7,
                        line=dict(width=1, color='black')
                    ),
                    hovertemplate="Electrode Pair: (%{x}, %{y})<br>" +
                                f"Raw Effect: %{{customdata:.2e}}<br>" +
                                f"Average: {avg_effect:.2e}<br>" +
                                "Delta: %{text:.2e}<extra></extra>",
                    text=neg_data['delta'],
                    customdata=neg_data['raw'],
                    name="Below Average",
                    showlegend=False
                ),
                row=1, col=2
            )
        
        fig.update_layout(
            title=f"{title_base} - Split View<br><sub>Left: above average, Right: below average (separate scaling)</sub>",
            width=1200,
            height=600
        )
        
        # Update both x and y axes
        fig.update_xaxes(title_text="Electrode Index", range=[-1, matrix_size])
        fig.update_yaxes(title_text="Electrode Index", range=[-1, matrix_size])
        
        fig.write_html(output_dir / "correlation_importance_matrix_circles_split.html")
    
    def _create_improved_circles(self, x_plot, y_plot, delta_plot, raw_plot, avg_effect, 
                               title_base, matrix_size, output_dir):
        """Create improved version with separate scaling for positive and negative."""
        
        # Separate positive and negative for independent scaling
        pos_mask = delta_plot > 0
        neg_mask = delta_plot < 0
        
        fig = go.Figure()
        
        # Positive effects (if any)
        if np.any(pos_mask):
            pos_delta = delta_plot[pos_mask]
            max_pos = np.max(pos_delta)
            pos_sizes = 15 + 20 * (pos_delta / max_pos)  # Larger base size
            
            fig.add_trace(
                go.Scatter(
                    x=x_plot[pos_mask],
                    y=y_plot[pos_mask],
                    mode='markers',
                    marker=dict(
                        size=pos_sizes,
                        color='#d62728',  # Red
                        opacity=0.8,
                        line=dict(width=2, color='darkred')
                    ),
                    hovertemplate="Electrode Pair: (%{x}, %{y})<br>" +
                                f"Raw Effect: %{{customdata:.2e}}<br>" +
                                f"Average: {avg_effect:.2e}<br>" +
                                "Delta: %{text:.2e}<extra></extra>",
                    text=pos_delta,
                    customdata=raw_plot[pos_mask],
                    name="Above Average",
                    showlegend=True
                )
            )
        
        # Negative effects
        if np.any(neg_mask):
            neg_delta = delta_plot[neg_mask]
            abs_neg = np.abs(neg_delta)
            max_neg = np.max(abs_neg)
            neg_sizes = 8 + 15 * (abs_neg / max_neg)  # Smaller to avoid overwhelming
            
            fig.add_trace(
                go.Scatter(
                    x=x_plot[neg_mask],
                    y=y_plot[neg_mask],
                    mode='markers',
                    marker=dict(
                        size=neg_sizes,
                        color='#1f77b4',  # Blue
                        opacity=0.6,
                        line=dict(width=1, color='darkblue')
                    ),
                    hovertemplate="Electrode Pair: (%{x}, %{y})<br>" +
                                f"Raw Effect: %{{customdata:.2e}}<br>" +
                                f"Average: {avg_effect:.2e}<br>" +
                                "Delta: %{text:.2e}<extra></extra>",
                    text=neg_delta,
                    customdata=raw_plot[neg_mask],
                    name="Below Average",
                    showlegend=True
                )
            )
        
        fig.update_layout(
            title=f"{title_base} - Enhanced Circles<br><sub>Independent scaling for positive (red) and negative (blue) deviations</sub>",
            xaxis_title="Electrode Index",
            yaxis_title="Electrode Index",
            width=800,
            height=800,
            xaxis=dict(range=[-1, matrix_size]),
            yaxis=dict(range=[-1, matrix_size]),
            legend=dict(x=1.02, y=1)
        )
        
        fig.write_html(output_dir / "correlation_importance_matrix_circles_enhanced.html")
    
    def _analyze_correlation_distances(
        self, summary_df: pd.DataFrame, output_dir: Path
    ) -> Dict[str, Any]:
        """Analyze marginal effects as function of electrode distance."""
        if self.feature_type != "correlation_matrix":
            return {}
        
        distances = []
        marginal_effects = []
        
        for _, row in summary_df.iterrows():
            pair_str = row["electrode_pair"].strip("()")
            i, j = map(int, pair_str.split(","))
            
            # Compute euclidean distance between electrodes
            coord_i = self._electrode_to_2d_coord(i)
            coord_j = self._electrode_to_2d_coord(j)
            distance = np.sqrt(
                (coord_i[0] - coord_j[0]) ** 2 + (coord_i[1] - coord_j[1]) ** 2
            )
            
            distances.append(distance)
            marginal_effects.append(row["f1_marginal_effect_mean"])
        
        distances = np.array(distances)
        marginal_effects = np.array(marginal_effects)
        
        # Create distance vs importance plot
        fig = go.Figure()
        
        # Scatter plot
        fig.add_trace(
            go.Scatter(
                x=distances,
                y=marginal_effects,
                mode="markers",
                marker=dict(color="#3498DB", size=6, opacity=0.6),
                name="Electrode Pairs",
                hovertemplate="Distance: %{x:.1f}mm<br>F1 Effect: %{y:.6f}<extra></extra>",
            )
        )
        
        # Add trend line
        z = np.polyfit(distances, marginal_effects, 1)
        trend_line = np.poly1d(z)
        fig.add_trace(
            go.Scatter(
                x=distances,
                y=trend_line(distances),
                mode="lines",
                line=dict(color="red", width=2, dash="dash"),
                name=f"Trend: slope={z[0]:.6f}",
                hovertemplate="Distance: %{x:.1f}mm<br>Trend: %{y:.6f}<extra></extra>",
            )
        )
        
        # Update layout
        fig.update_layout(
            title="Marginal Effects vs Electrode Distance",
            xaxis_title="Electrode Distance (mm)",
            yaxis_title="F1 Marginal Effect",
            height=600,
            width=1000,
            showlegend=True,
        )
        
        # Save as HTML
        fig.write_html(str(output_dir / "distance_vs_marginal_effects.html"))
        
        # Compute correlation
        correlation = np.corrcoef(distances, marginal_effects)[0, 1]
        
        distance_analysis = {
            "correlation_distance_importance": correlation,
            "mean_distance": np.mean(distances),
            "std_distance": np.std(distances),
            "distance_range": (np.min(distances), np.max(distances)),
        }
        
        self.logger.info(f"   📏 Distance analysis: correlation = {correlation:.4f}")
        return distance_analysis
    
    def _create_electrode_importance_maps(
        self, summary_df: pd.DataFrame, output_dir: Path
    ):
        """Create electrode importance maps for envelope features."""
        if self.feature_type != "envelope":
            return
        
        # Extract electrode importance from summary
        electrode_importance = summary_df["f1_marginal_effect_mean"].values
        
        # Create subplots
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Dorsal Grid - Electrode Importance",
                "Ventral Grid - Electrode Importance",
            ),
            horizontal_spacing=0.15,
        )
        
        # Dorsal grid heatmap (electrodes 65-128, indices 64-127)
        dorsal_importance = electrode_importance[64:].reshape(8, 8)
        fig.add_trace(
            go.Heatmap(
                z=dorsal_importance,
                colorscale="Viridis",
                showscale=False,
                hovertemplate="Row: %{y}<br>Col: %{x}<br>F1 Effect: %{z:.6f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        
        # Ventral grid heatmap (electrodes 1-64, indices 0-63)
        ventral_importance = electrode_importance[:64].reshape(8, 8)
        fig.add_trace(
            go.Heatmap(
                z=ventral_importance,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="F1 Marginal Effect", x=1.02),
                hovertemplate="Row: %{y}<br>Col: %{x}<br>F1 Effect: %{z:.6f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        
        # Update layout
        fig.update_layout(
            title="Envelope Feature Electrode Importance Maps", height=600, width=1400
        )
        
        # Update axes
        fig.update_xaxes(title_text="Grid Column", row=1, col=1)
        fig.update_yaxes(title_text="Grid Row", row=1, col=1)
        fig.update_xaxes(title_text="Grid Column", row=1, col=2)
        fig.update_yaxes(title_text="Grid Row", row=1, col=2)
        
        # Save as HTML
        fig.write_html(str(output_dir / "envelope_electrode_importance.html"))
        
        self.logger.info("   ⚡ Created envelope electrode importance maps")
    
    def _create_summary_report(
        self, 
        summary_df: pd.DataFrame, 
        analysis_results: Dict[str, Any], 
        output_dir: Path,
    ):
        """Create text summary report of marginal effects analysis."""
        report_lines = [
            "MARGINAL EFFECTS ANALYSIS SUMMARY",
            "=" * 50,
            f"Feature Type: {self.feature_type}",
            f"Total Features Analyzed: {len(summary_df)}",
            f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "STATISTICAL SUMMARY:",
            f"  Mean F1 Marginal Effect: {summary_df['f1_marginal_effect_mean'].mean():.6f}",
            f"  Std F1 Marginal Effect: {summary_df['f1_marginal_effect_mean'].std():.6f}",
            f"  Max F1 Marginal Effect: {summary_df['f1_marginal_effect_mean'].max():.6f}",
            f"  Min F1 Marginal Effect: {summary_df['f1_marginal_effect_mean'].min():.6f}",
            "",
            "TOP 10 MOST IMPORTANT FEATURES:",
        ]
        
        for i, (_, row) in enumerate(summary_df.head(10).iterrows()):
            report_lines.append(
                f"  {i+1:2d}. {row['electrode_pair']:>12} | "
                f"F1 Effect: {row['f1_marginal_effect_mean']:8.6f} ± {row['f1_marginal_effect_std']:8.6f}"
            )
        
        if "clustering" in analysis_results:
            clustering = analysis_results["clustering"]
            report_lines.extend(
                [
                "",
                "SPATIAL CLUSTERING ANALYSIS:",
                f"  Number of Clusters: {clustering['n_clusters']}",
                f"  Clustered Pairs: {clustering['clustered_pairs']}",
                f"  Noise Pairs: {clustering['noise_pairs']}",
                ]
            )

        if "distance_analysis" in analysis_results:
            distance = analysis_results["distance_analysis"]
            report_lines.extend(
                [
                "",
                "DISTANCE ANALYSIS:",
                f"  Distance-Importance Correlation: {distance['correlation_distance_importance']:.4f}",
                f"  Mean Electrode Distance: {distance['mean_distance']:.2f} mm",
                f"  Distance Range: {distance['distance_range'][0]:.1f} - {distance['distance_range'][1]:.1f} mm",
                ]
            )
        
        # Save report
        report_path = output_dir / "marginal_effects_summary_report.txt"
        with open(report_path, "w") as f:
            f.write("\n".join(report_lines))
        
        self.logger.info(f"   📝 Created summary report: {report_path}") 

    def create_systematic_electrode_degradation_distance_plot(
        self,
        correct_experiment_dir: Path,
        permuted_experiment_dir: Path,
        output_dir: Optional[Path] = None,
        title_suffix: str = "",
    ) -> Dict[str, Any]:
        """
        Create focused distance-based electrode degradation visualization.
        
        Single plot showing F1-score vs distance from ventral center reference point.
        Overlays 6 lines per dataset (normal/permuted × all/dorsal/ventral) across 
        5 evaluation datasets for comprehensive comparison.
        
        Key insights:
        - Distance-based spatial degradation patterns
        - Normal vs permuted model comparison
        - All vs dorsal overlap analysis (first 64 electrodes)
        - Cross-dataset generalization
        
        Args:
            correct_experiment_dir: Directory containing correct model results
            permuted_experiment_dir: Directory containing permuted model results
            output_dir: Directory to save visualizations
            title_suffix: Optional suffix for plot titles
            
        Returns:
            Dictionary containing analysis results and plot metadata
        """
        # Default to saving visualizations in the correct experiment directory
        if output_dir is None:
            output_dir = correct_experiment_dir
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("🎨 Creating systematic electrode degradation distance visualization")
        self.logger.info(f"   Correct model: {correct_experiment_dir}")
        self.logger.info(f"   Permuted model: {permuted_experiment_dir}")
        
        # Load systematic degradation data only
        data_systematic = self._load_systematic_data_only(
            correct_experiment_dir, permuted_experiment_dir
        )
        
        # Create focused distance-based plot
        fig_distance = self._create_distance_based_degradation_plot(
            data_systematic, title_suffix
        )
        distance_plot_path = output_dir / "systematic_distance_based_degradation.html"
        fig_distance.write_html(str(distance_plot_path))
        
        # Generate analysis summary
        distance_analysis = self._analyze_distance_degradation_patterns(data_systematic)
        
        self.logger.info("✅ Systematic distance-based electrode degradation visualization complete!")
        self.logger.info(f"   Distance Plot: {distance_plot_path}")
        
        return {
            "distance_plot": str(distance_plot_path),
            "distance_analysis": distance_analysis,
            "data_systematic": data_systematic,
        }
    
    def _load_systematic_data_only(
        self, correct_dir: Path, permuted_dir: Path
    ) -> pd.DataFrame:
        """Load systematic electrode degradation data only."""
        
        grid_constraints = ["ventral", "dorsal", "all"]
        combined_data = []
        
        # Load systematic data for each experiment
        for experiment_type, exp_dir in [("correct", correct_dir), ("permuted", permuted_dir)]:
            for grid in grid_constraints:
                # Systematic sampling data (distance-based electrode degradation)
                systematic_file = exp_dir / f"systematic_electrode_degradation_distance_based_{grid}_grid_results.csv"
                if systematic_file.exists():
                    df_systematic = pd.read_csv(systematic_file)
                    df_systematic["experiment_type"] = experiment_type
                    df_systematic["grid_constraint"] = grid
                    combined_data.append(df_systematic)
                    self.logger.info(f"   Loaded systematic {len(df_systematic)} records: {experiment_type} {grid}")
        
        if not combined_data:
            raise FileNotFoundError("No systematic electrode degradation data files found")
        
        # Combine all data
        df_combined = pd.concat(combined_data, ignore_index=True)
        
        return df_combined
    
    def _create_distance_based_degradation_plot(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create focused distance-based electrode degradation plot."""
        
        # Color mapping for grid constraints
        colors = {
            "ventral": ProfessionalTheme.COLORS["accent_green"],
            "dorsal": ProfessionalTheme.COLORS["accent_red"],
            "all": ProfessionalTheme.COLORS["accent_blue"],
        }
        
        # Create single plot
        fig = go.Figure()
        
        # Add lines for each dataset × experiment type × grid combination
        datasets = sorted(data["dataset_name"].unique())
        
        for dataset in datasets:
            dataset_data = data[data["dataset_name"] == dataset]
            
            for exp_type in ["correct", "permuted"]:
                exp_data = dataset_data[dataset_data["experiment_type"] == exp_type]
                
                for grid in ["ventral", "dorsal", "all"]:
                    grid_data = exp_data[exp_data["grid_constraint"] == grid]
                    
                    if grid_data.empty:
                        continue
                    
                    # Sort by number of electrodes zeroed (distance-based removal)
                    grid_data = grid_data.sort_values("n_electrodes_zeroed")
                    
                    # Calculate mean distance for each electrode count level
                    # Since electrodes are removed farthest first, we can estimate distance
                    distances = self._calculate_mean_distances_for_electrode_counts(
                        grid_data["n_electrodes_zeroed"], grid
                    )
                    
                    # Line style: solid for correct, dashed for permuted
                    line_dash = "solid" if exp_type == "correct" else "dash"
                    
                    # Show legend only for first dataset
                    show_legend = (dataset == datasets[0])
                    
                    # Line name for legend
                    line_name = f"{grid.title()} ({exp_type.title()})"
                    
                    fig.add_trace(
                        go.Scatter(
                            x=distances,
                            y=grid_data["degraded_f1"],
                            mode="lines+markers",
                            name=line_name,
                            line=dict(
                                color=colors[grid],
                                width=2.5 if exp_type == "correct" else 2.0,
                                dash=line_dash,
                            ),
                            marker=dict(
                                size=6 if exp_type == "correct" else 4,
                                symbol="circle" if exp_type == "correct" else "square",
                                opacity=0.8,
                            ),
                            legendgroup=f"{grid}_{exp_type}",
                            showlegend=show_legend,
                            customdata=list(zip(
                                grid_data["degraded_precision"],
                                grid_data["degraded_recall"], 
                                grid_data["degraded_accuracy"],
                                grid_data["n_electrodes_zeroed"]
                            )),
                                            hovertemplate=(
                    f"<b>{line_name}</b><br>"
                    f"Dataset: {dataset}<br>"
                    "Mean Distance: %{x:.1f} grid units<br>"
                    "F1-Score: %{y:.3f}<br>"
                    "Precision: %{customdata[0]:.3f}<br>"
                    "Recall: %{customdata[1]:.3f}<br>"
                    "Accuracy: %{customdata[2]:.3f}<br>"
                    "Electrodes Zeroed: %{customdata[3]}<br>"
                    "<extra></extra>"
                ),
                        )
                    )
        
        # Update layout
        layout_params = ProfessionalTheme.get_figure_layout(
            f"Distance-Based Electrode Degradation{title_suffix}",
            height=700,
            width=1200,
        )
        
        # Override legend settings
        layout_params["legend"] = dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
        )
        
        fig.update_layout(
            **layout_params,
            xaxis_title="Distance Threshold for Electrode Removal (grid units)",
            yaxis_title="F1-Score",
        )
        
        # Style axes
        fig.update_xaxes(**ProfessionalTheme.get_axis_style("Distance from Ventral Center (grid units)"))
        fig.update_yaxes(**ProfessionalTheme.get_axis_style("F1-Score"))
        
        return fig
    
    def _calculate_mean_distances_for_electrode_counts(
        self, electrode_counts: pd.Series, grid_constraint: str
    ) -> List[float]:
        """
        Calculate distance thresholds for each electrode count level.
        
        FIXED: Now returns actual distance thresholds used for spatial ring removal
        rather than artificial mean distances, matching the distance-based approach.
        """
        
        from src.utils.spatial_utils import electrode_to_logical_position
        
        # Calculate distances for ALL electrodes to match electrode sequence generation
        ventral_center = (3.5, 7.5)  # Center of ventral grid in logical coordinates
        all_electrode_distances = []
        
        for electrode_id in range(1, 129):  # All electrodes 1-128
            coords = electrode_to_logical_position(electrode_id)
            distance = np.sqrt((coords[0] - ventral_center[0])**2 + (coords[1] - ventral_center[1])**2)
            all_electrode_distances.append((distance, electrode_id))
        
        # Sort by distance (nearest first, same as electrode sequence generation)
        all_electrode_distances.sort()
        
        # Create distance thresholds matching the electrode sequence generation logic
        unique_distances = sorted(set(dist for dist, _ in all_electrode_distances))
        max_distance = max(unique_distances)
        
        # Generate same distance thresholds as sequence generation (0.5 unit steps)
        distance_thresholds = []
        current_threshold = max_distance
        while current_threshold >= 0:
            distance_thresholds.append(current_threshold)
            current_threshold -= 0.5
        
        # Map electrode counts to their corresponding distance thresholds
        threshold_distances = []
        
        for count in electrode_counts:
            if count == 0:
                threshold_distances.append(max_distance + 0.5)  # No removal case
            else:
                # Find the distance threshold that produces this electrode count
                best_threshold = max_distance
                
                for threshold in distance_thresholds:
                    # Count electrodes beyond this threshold for the given grid constraint
                    electrodes_beyond = [
                        electrode_id for dist, electrode_id in all_electrode_distances 
                        if dist > threshold
                    ]
                    
                    # Apply same grid constraint logic as sequence generation
                    if grid_constraint == "all" or grid_constraint == "dorsal":
                        filtered_electrodes = electrodes_beyond
                    elif grid_constraint == "ventral":
                        ventral_electrodes = set(range(1, 65))  # Electrodes 1-64
                        filtered_electrodes = [e for e in electrodes_beyond if e in ventral_electrodes]
                    else:
                        filtered_electrodes = electrodes_beyond
                    
                    # Find threshold that produces closest electrode count
                    if len(filtered_electrodes) == count:
                        best_threshold = threshold
                        break
                    elif len(filtered_electrodes) > count:
                        best_threshold = threshold
                
                threshold_distances.append(best_threshold)
        
        return threshold_distances
    
    def _analyze_distance_degradation_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze distance-based degradation patterns."""
        
        distance_analysis = {
            "f1_range_summary": {},
            "model_comparison": {},
            "grid_overlap_analysis": {},
        }
        
        # F1 range summary for each condition
        for (exp_type, grid), group in data.groupby(["experiment_type", "grid_constraint"]):
            f1_values = group["degraded_f1"]
            distance_analysis["f1_range_summary"][f"{exp_type}_{grid}"] = {
                "min_f1": f1_values.min(),
                "max_f1": f1_values.max(),
                "f1_range": f1_values.max() - f1_values.min(),
                "mean_f1": f1_values.mean(),
                "std_f1": f1_values.std(),
            }
        
        # Model comparison (correct vs permuted)
        for grid in ["ventral", "dorsal", "all"]:
            grid_data = data[data["grid_constraint"] == grid]
            
            correct_data = grid_data[grid_data["experiment_type"] == "correct"]
            permuted_data = grid_data[grid_data["experiment_type"] == "permuted"]
            
            if not correct_data.empty and not permuted_data.empty:
                # Aggregate across datasets
                correct_mean = correct_data["degraded_f1"].mean()
                permuted_mean = permuted_data["degraded_f1"].mean()
                
                distance_analysis["model_comparison"][grid] = {
                    "correct_mean_f1": correct_mean,
                    "permuted_mean_f1": permuted_mean,
                    "f1_difference": correct_mean - permuted_mean,
                    "relative_difference": (correct_mean - permuted_mean) / correct_mean if correct_mean > 0 else 0,
                }
        
        # Grid overlap analysis (all vs dorsal for first 64 electrodes)
        all_data = data[data["grid_constraint"] == "all"]
        dorsal_data = data[data["grid_constraint"] == "dorsal"]
        
        # Find overlapping electrode counts (first 64 for all vs dorsal)
        for exp_type in ["correct", "permuted"]:
            exp_all = all_data[all_data["experiment_type"] == exp_type]
            exp_dorsal = dorsal_data[dorsal_data["experiment_type"] == exp_type]
            
            # Filter to comparable electrode counts (≤64)
            comparable_all = exp_all[exp_all["n_electrodes_zeroed"] <= 64]
            comparable_dorsal = exp_dorsal[exp_dorsal["n_electrodes_zeroed"] <= 64]
            
            if not comparable_all.empty and not comparable_dorsal.empty:
                # Calculate correlation in F1 patterns
                all_f1_by_count = comparable_all.groupby("n_electrodes_zeroed")["degraded_f1"].mean()
                dorsal_f1_by_count = comparable_dorsal.groupby("n_electrodes_zeroed")["degraded_f1"].mean()
                
                # Align by electrode count
                common_counts = set(all_f1_by_count.index) & set(dorsal_f1_by_count.index)
                if len(common_counts) > 1:
                    all_aligned = [all_f1_by_count[count] for count in sorted(common_counts)]
                    dorsal_aligned = [dorsal_f1_by_count[count] for count in sorted(common_counts)]
                    
                    correlation = np.corrcoef(all_aligned, dorsal_aligned)[0, 1] if len(all_aligned) > 1 else 0
                    
                    distance_analysis["grid_overlap_analysis"][exp_type] = {
                        "all_dorsal_correlation": correlation,
                        "common_electrode_counts": sorted(list(common_counts)),
                        "count_comparison": len(common_counts),
                    }
        
        return distance_analysis

    def create_systematic_electrode_degradation_grid_plot(
        self,
        correct_experiment_dir: Path,
        permuted_experiment_dir: Path,
        output_dir: Optional[Path] = None,
        title_suffix: str = "",
    ) -> str:
        """
        Create a 1x2 grid plot showing systematic electrode degradation results
        for All and Ventral grid constraints separately.
        
        Args:
            correct_experiment_dir: Directory containing correct model results
            permuted_experiment_dir: Directory containing permuted model results  
            output_dir: Optional output directory (defaults to correct_experiment_dir)
            title_suffix: Optional suffix for plot title
            
        Returns:
            str: Path to saved visualization file
        """
        print("🎨 Creating 1x2 grid systematic electrode degradation visualization...")
        
        # Determine output directory
        if output_dir is None:
            output_dir = correct_experiment_dir
        
        # Load systematic data for both experiments
        combined_data = self._load_systematic_data_only(correct_experiment_dir, permuted_experiment_dir)
        
        if combined_data is None or combined_data.empty:
            raise ValueError("Could not load systematic degradation data for visualization")
        
        # Create 1x2 subplot figure with shared y-axis
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=[
                "All Grid: Systematic Removal from Both Grids",
                "Ventral Grid: Keep Dorsal Intact, Remove Ventral"
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}]],
            shared_yaxes=True,
            horizontal_spacing=0.15
        )
        
        # Grid constraints to plot (removed dorsal - redundant with all)
        grid_constraints = ["all", "ventral"]
        subplot_positions = [(1, 1), (1, 2)]  # (row, col)
        
        # Color mapping by dataset (each dataset gets unique color)
        dataset_colors = {
            "test": ProfessionalTheme.COLORS["accent_blue"],
            "validation": ProfessionalTheme.COLORS["accent_red"], 
            "online_1": ProfessionalTheme.COLORS["accent_green"],
            "online_2": ProfessionalTheme.COLORS["accent_orange"],
            "online_3": ProfessionalTheme.COLORS["accent_purple"],
        }
        
        # Line styles by experiment type
        line_styles = {
            "correct": "solid",
            "permuted": "dash",
        }
        
        # Process each grid constraint
        for grid_constraint, (row, col) in zip(grid_constraints, subplot_positions):
            # Filter data for this grid constraint
            grid_data = combined_data[combined_data["electrode_grid_constraint"] == grid_constraint]
            
            if grid_data.empty:
                print(f"⚠️ No data found for grid constraint: {grid_constraint}")
                continue
                
            # Group by dataset and model type
            datasets = sorted(grid_data["dataset_name"].unique())
            
            for dataset in datasets:
                dataset_data = grid_data[grid_data["dataset_name"] == dataset]
                
                for experiment_type in ["correct", "permuted"]:
                    model_data = dataset_data[dataset_data["experiment_type"] == experiment_type]
                    
                    if model_data.empty:
                        continue
                    
                    # Sort by number of electrodes zeroed (distance-based removal)
                    model_data = model_data.sort_values("n_electrodes_zeroed")
                    
                    # Calculate mean distance for each electrode count level  
                    distances = self._calculate_mean_distances_for_electrode_counts(
                        model_data["n_electrodes_zeroed"], grid_constraint
                    )
                    
                    # Create line name
                    line_name = f"{dataset.title()} ({experiment_type.title()})"
                    
                    # Add trace to appropriate subplot
                    fig.add_trace(
                        go.Scatter(
                            x=distances,
                            y=model_data["degraded_f1"],
                            mode="lines+markers",
                            name=line_name,
                            line=dict(
                                color=dataset_colors[dataset],
                                width=2,
                                dash=line_styles[experiment_type]
                            ),
                            marker=dict(size=6, color=dataset_colors[dataset]),
                            customdata=np.column_stack((
                                model_data["degraded_precision"],
                                model_data["degraded_recall"], 
                                model_data["degraded_accuracy"],
                                model_data["n_electrodes_zeroed"]
                            )),
                            hovertemplate=(
                                f"<b>{line_name}</b><br>"
                                f"Dataset: {dataset}<br>"
                                "Mean Distance: %{x:.1f} grid units<br>"
                                "F1-Score: %{y:.3f}<br>"
                                "Precision: %{customdata[0]:.3f}<br>"
                                "Recall: %{customdata[1]:.3f}<br>"
                                "Accuracy: %{customdata[2]:.3f}<br>"
                                "Electrodes Zeroed: %{customdata[3]}<br>"
                                "<extra></extra>"
                            ),
                            showlegend=(col == 1),  # Only show legend for left subplot
                            legendgroup=f"{dataset}_{experiment_type}",
                        ),
                        row=row, col=col
                    )
        
        # Update layout with professional styling
        title = f"Systematic Electrode Degradation by Anatomical Region{title_suffix}"
        layout_params = ProfessionalTheme.get_figure_layout(
            title=title,
            width=1200,
            height=600
        )
        
        # Override legend configuration
        layout_params["legend"] = dict(
            orientation="v",
            yanchor="top",
            y=0.95,
            xanchor="left", 
            x=1.02,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
            font=dict(size=10)
        )
        
        # Update layout
        fig.update_layout(**layout_params)
        
        # Update all axes with shared y-axis range
        for col in [1, 2]:
            fig.update_xaxes(
                title_text="Distance Threshold for Electrode Removal (grid units)",
                row=1, col=col,
                **ProfessionalTheme.get_axis_style("Distance Threshold for Electrode Removal (grid units)")
            )
            fig.update_yaxes(
                title_text="F1-Score",
                row=1, col=col,
                **ProfessionalTheme.get_axis_style("F1-Score")
            )
        
        # Save visualization
        output_path = output_dir / "systematic_electrode_degradation_1x2_grid.html"
        fig.write_html(str(output_path))
        
        print(f"💾 Saved 1x2 grid visualization: {output_path}")
        
        return str(output_path)

    def create_systematic_electrode_degradation_all_grid_focus(
        self,
        correct_experiment_dir: Path,
        permuted_experiment_dir: Path,
        output_dir: Optional[Path] = None,
        title_suffix: str = "",
    ) -> str:
        """
        Create focused plot showing only "All Grid" electrode degradation results
        with dataset-based color coding and line thickness for correct vs permuted.
        
        Args:
            correct_experiment_dir: Directory containing correct model results
            permuted_experiment_dir: Directory containing permuted model results  
            output_dir: Optional output directory (defaults to correct_experiment_dir)
            title_suffix: Optional suffix for plot title
            
        Returns:
            str: Path to saved visualization file
        """
        print("🎨 Creating focused All Grid electrode degradation visualization...")
        
        # Determine output directory
        if output_dir is None:
            output_dir = correct_experiment_dir
        
        # Load systematic data for both experiments
        combined_data = self._load_systematic_data_only(correct_experiment_dir, permuted_experiment_dir)
        
        if combined_data is None or combined_data.empty:
            raise ValueError("Could not load systematic degradation data for visualization")
        
        # Filter to only "all" grid constraint
        all_grid_data = combined_data[combined_data["grid_constraint"] == "all"]
        
        if all_grid_data.empty:
            raise ValueError("No 'all' grid constraint data found")
        
        # Dataset-specific colors (5 unique colors for 5 datasets)
        dataset_colors = {
            "test": ProfessionalTheme.COLORS["accent_blue"],
            "validation": ProfessionalTheme.COLORS["accent_red"], 
            "online_1": ProfessionalTheme.COLORS["accent_green"],
            "online_2": ProfessionalTheme.COLORS["accent_orange"],
            "online_3": ProfessionalTheme.COLORS["accent_purple"],
        }
        
        # Create 2x1 subplot figure
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=[
                "Correct Target Labels",
                "Permuted Target Labels"
            ],
            specs=[[{"secondary_y": False}], [{"secondary_y": False}]],
            shared_xaxes=True,
            shared_yaxes=True,  # Add shared y-axes for direct comparison
            vertical_spacing=0.12
        )
        
        # Get datasets
        datasets = sorted(all_grid_data["dataset_name"].unique())
        
        # Process each experiment type in separate subplots
        for exp_idx, experiment_type in enumerate(["correct", "permuted"], 1):
            exp_data_all = all_grid_data[all_grid_data["experiment_type"] == experiment_type]
            
            for dataset in datasets:
                dataset_data = exp_data_all[exp_data_all["dataset_name"] == dataset]
                
                if dataset_data.empty:
                    continue
                
                # Sort by number of electrodes zeroed
                dataset_data = dataset_data.sort_values("n_electrodes_zeroed")
                
                # Calculate mean distance for each electrode count level
                distances = self._calculate_mean_distances_for_electrode_counts(
                    dataset_data["n_electrodes_zeroed"], "all"
                )
                
                # Set consistent line properties
                line_width = 2.5  # Same width for both subplots
                marker_size = 4   # Smaller dots as requested
                
                # Create line name (just dataset name since experiment type is in subplot title)
                line_name = dataset.title()
                
                # Add trace to appropriate subplot
                fig.add_trace(
                    go.Scatter(
                        x=distances,
                        y=dataset_data["degraded_f1"],
                        mode="lines+markers",
                        name=line_name,
                        line=dict(
                            color=dataset_colors[dataset],
                            width=line_width,
                            dash="solid"
                        ),
                        marker=dict(
                            size=marker_size,
                            color=dataset_colors[dataset],
                            opacity=0.8
                        ),
                        customdata=np.column_stack((
                            dataset_data["degraded_precision"],
                            dataset_data["degraded_recall"], 
                            dataset_data["degraded_accuracy"],
                            dataset_data["n_electrodes_zeroed"]
                        )),
                        hovertemplate=(
                            f"<b>{line_name}</b><br>"
                            f"Dataset: {dataset}<br>"
                            "Mean Distance: %{x:.1f} grid units<br>"
                            "F1-Score: %{y:.3f}<br>"
                            "Precision: %{customdata[0]:.3f}<br>"
                            "Recall: %{customdata[1]:.3f}<br>"
                            "Accuracy: %{customdata[2]:.3f}<br>"
                            "Electrodes Zeroed: %{customdata[3]}<br>"
                            "<extra></extra>"
                        ),
                        legendgroup=f"{dataset}_{experiment_type}",
                        showlegend=True,  # Each subplot gets its own legend
                    ),
                    row=exp_idx, col=1
                )
        
        # Update layout with professional styling
        title = f"All Grid Systematic Electrode Degradation{title_suffix}"
        layout_params = ProfessionalTheme.get_figure_layout(
            title=title,
            width=1000,
            height=1000  # Taller for 2x1 layout
        )
        
        # Configure legend (will appear for each subplot separately)
        layout_params["showlegend"] = True
        
        fig.update_layout(**layout_params)
        
        # Find overall F1 range across all data for consistent y-axis
        all_f1_values = all_grid_data["degraded_f1"].values
        y_min = max(0, all_f1_values.min() - 0.05)  # Small buffer below minimum
        y_max = min(1, all_f1_values.max() + 0.05)  # Small buffer above maximum
        
        # Update axes for both subplots with consistent y-axis range
        for row in [1, 2]:
            # Only bottom subplot gets x-axis title
            if row == 2:
                fig.update_xaxes(
                                title_text="Distance Threshold for Electrode Removal (grid units)",
            row=row, col=1,
            **ProfessionalTheme.get_axis_style("Distance Threshold for Electrode Removal (grid units)")
                )
            else:
                fig.update_xaxes(
                    row=row, col=1,
                    **ProfessionalTheme.get_axis_style("Distance Threshold for Electrode Removal (grid units)")
                )
            
            # Both subplots get y-axis title and SAME range
            fig.update_yaxes(
                title_text="F1-Score",
                range=[y_min, y_max],  # Force same range for both subplots
                row=row, col=1,
                **ProfessionalTheme.get_axis_style("F1-Score")
            )
        
        # Save visualization
        output_path = output_dir / "systematic_electrode_degradation_all_grid_2x1.html"
        fig.write_html(str(output_path))
        
        print(f"💾 Saved 2x1 All Grid visualization: {output_path}")
        
        return str(output_path)

    def create_systematic_electrode_degradation_grid_2x3(
        self,
        correct_experiment_dir: Path,
        permuted_experiment_dir: Path,
        output_dir: Optional[Path] = None,
        title_suffix: str = "",
    ) -> Dict[str, Any]:
        """
        Create focused 2x3 systematic electrode degradation visualization.
        
        Shows performance curves in a 2x3 grid layout:
        - Top row: Test, Validation, Legend
        - Bottom row: Online 1, Online 2, Online 3
        - X-axis: Manhattan distance from reference point
        - Same color scheme as random degradation (blue=all, red=dorsal, green=ventral)
        
        Args:
            correct_experiment_dir: Directory containing correct model systematic degradation results
            permuted_experiment_dir: Directory containing permuted model systematic degradation results  
            output_dir: Directory to save visualizations (defaults to correct_experiment_dir if None)
            title_suffix: Optional suffix for plot titles
            
        Returns:
            Dictionary containing analysis results and plot metadata
        """
        # Default to saving visualizations in the correct experiment directory
        if output_dir is None:
            output_dir = correct_experiment_dir
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("🎨 Creating focused 2x3 systematic electrode degradation visualization")
        self.logger.info(f"   Correct model: {correct_experiment_dir}")
        self.logger.info(f"   Permuted model: {permuted_experiment_dir}")
        
        # Load systematic degradation data only
        data_systematic = self._load_systematic_data_only(
            correct_experiment_dir, permuted_experiment_dir
        )
        
        if data_systematic is None or data_systematic.empty:
            raise ValueError("Could not load systematic degradation data for visualization")
        
        # Create the focused 2x3 grid layout
        fig_systematic_grid = self._create_systematic_electrode_performance_curves_grid_2x3(
            data_systematic, title_suffix
        )
        systematic_grid_path = output_dir / "systematic_electrode_degradation_performance_grid_2x3.html"
        fig_systematic_grid.write_html(str(systematic_grid_path))
        
        # Generate summary statistics (reuse existing analysis)
        summary_stats = self._analyze_distance_degradation_patterns(data_systematic)
        
        self.logger.info(f"✅ Focused systematic electrode degradation visualization saved to: {systematic_grid_path}")
        
        return {
            "systematic_grid_2x3": str(systematic_grid_path),
            "summary_statistics": summary_stats,
            "total_files_created": 1,
        }
    
    def _create_systematic_electrode_performance_curves_grid_2x3(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create focused 2x3 grid layout for systematic electrode degradation performance curves."""
        
        # Define exact dataset positioning: Test, Validation, Legend | Online 1, Online 2, Online 3
        dataset_positions = {
            "test": (1, 1),
            "validation": (1, 2), 
            "online_1": (2, 1),
            "online_2": (2, 2),
            "online_3": (2, 3),
        }
        
        # Create 2x3 subplots with shared y-axes
        subplot_titles = ["Test", "Validation", None, "Online 1", "Online 2", "Online 3"]
        
        fig = make_subplots(
            rows=2,
            cols=3,
            shared_yaxes=True,
            shared_xaxes=True,
            horizontal_spacing=0.08,
            vertical_spacing=0.12,
            subplot_titles=subplot_titles,
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]
            ]
        )
        
        # Color mapping - Make correct colors bolder/more saturated
        def make_color_bolder(hex_color: str, factor: float = 1.2) -> str:
            """Make a color bolder by increasing saturation."""
            hex_color = hex_color.lstrip('#')
            r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Increase saturation by moving away from grey (128,128,128)
            r = max(0, min(255, int((r - 128) * factor + 128)))
            g = max(0, min(255, int((g - 128) * factor + 128)))
            b = max(0, min(255, int((b - 128) * factor + 128)))
            
            return f"#{r:02x}{g:02x}{b:02x}"
        
        grid_colors = {
            "all": make_color_bolder(ProfessionalTheme.COLORS["accent_blue"]),
            "dorsal": make_color_bolder(ProfessionalTheme.COLORS["accent_red"]),
            "ventral": make_color_bolder(ProfessionalTheme.COLORS["accent_green"]),
        }
        
        # Create lighter shades for permuted results
        def lighten_color(hex_color: str, factor: float = 0.6) -> str:
            """Create a lighter shade by mixing with white."""
            hex_color = hex_color.lstrip('#')
            r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Mix with white (255,255,255) based on factor
            r = int(r * factor + 255 * (1 - factor))
            g = int(g * factor + 255 * (1 - factor))
            b = int(b * factor + 255 * (1 - factor))
            
            return f"#{r:02x}{g:02x}{b:02x}"
        
        # Color mapping for both correct and permuted
        colors = {
            ("correct", "all"): grid_colors["all"],
            ("correct", "dorsal"): grid_colors["dorsal"],
            ("correct", "ventral"): grid_colors["ventral"],
            ("permuted", "all"): lighten_color(grid_colors["all"]),
            ("permuted", "dorsal"): lighten_color(grid_colors["dorsal"]),
            ("permuted", "ventral"): lighten_color(grid_colors["ventral"]),
        }

        # Line width mapping: same thickness for both correct and permuted
        line_width = 2.5
        
        # Track legend addition (only add once per trace type)
        legend_added = set()
        
        # Plot data for each positioned dataset
        for dataset, (row, col) in dataset_positions.items():
            dataset_data = data[data["dataset_name"] == dataset]
            
            if dataset_data.empty:
                continue
            
            # Add baseline reference lines
            baselines_added = set()
            for exp_type in ["correct", "permuted"]:
                exp_data = dataset_data[dataset_data["experiment_type"] == exp_type]
                if not exp_data.empty and exp_type not in baselines_added:
                    baseline_f1 = exp_data["baseline_f1"].iloc[0]
                    
                    fig.add_hline(
                        y=baseline_f1,
                        line_dash="dot",
                        line_color="#CCCCCC",
                        opacity=0.3,
                        row=row,
                        col=col,
                    )
                    baselines_added.add(exp_type)
            
            # Plot curves for each combination
            for exp_type in ["correct", "permuted"]:
                for grid in ["ventral", "dorsal", "all"]:
                    subset = dataset_data[
                        (dataset_data["experiment_type"] == exp_type) &
                        (dataset_data["grid_constraint"] == grid)
                    ]
                    
                    if subset.empty:
                        continue
                    
                    # For systematic degradation, use n_electrodes_zeroed and sort ascending
                    subset = subset.sort_values("n_electrodes_zeroed")
                    x_data = subset["n_electrodes_zeroed"]
                    x_label = "Electrodes Zeroed"
                    
                    # Use original color scheme for all sessions
                    line_color = colors[(exp_type, grid)]
                    line_width = line_width
                    
                    # Create trace name for legend (generic, not session-specific)
                    trace_key = f"{exp_type}_{grid}"
                    trace_name = f"{exp_type.title()} {grid.title()}"
                    
                    # Show in legend only if not added yet (avoid duplicates)
                    show_legend = trace_key not in legend_added
                    if show_legend:
                        legend_added.add(trace_key)
                    
                    fig.add_trace(
                        go.Scatter(
                            x=x_data,
                            y=subset["degraded_f1"],
                            mode="lines+markers",
                            name=trace_name,
                            line=dict(
                                color=line_color,
                                dash="solid",
                                width=line_width,
                            ),
                            marker=dict(
                                size=4,
                                color=line_color,
                            ),
                            error_y=dict(
                                type="data",
                                array=[0] * len(subset),  # No error bars for systematic (single evaluations)
                                visible=False,
                                thickness=1,
                                width=2,
                                color=line_color,
                            ),
                            hovertemplate=(
                                f"<b>{trace_name}</b><br>"
                                f"Session: {dataset.title()}<br>"
                                f"{x_label}: %{{x}}<br>"
                                "F1 Score: %{y:.3f}<br>"
                                "Baseline: %{customdata[0]:.3f}<br>"
                                "Retention: %{customdata[1]:.1f}%<br>"
                                "<extra></extra>"
                            ),
                            customdata=np.column_stack([
                                subset["baseline_f1"],
                                subset["f1_retention"] * 100,
                            ]),
                            showlegend=show_legend,
                        ),
                        row=row,
                        col=col,
                    )
        
        # Update layout
        layout_params = ProfessionalTheme.get_figure_layout(
            f"Systematic Electrode Degradation Performance{title_suffix}",
            height=650,
            width=1200,
        )
        
        # Position legend to the right of the top row (plenty of space there)
        legend_config = dict(
            orientation="v",
            yanchor="top",
            y=0.98,  # Top of the figure, aligned with top row
            xanchor="left", 
            x=1.02,  # Just to the right of the plot area
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
            font=dict(size=10),
            itemsizing="constant",
            traceorder="normal",
        )
        
        layout_params["legend"] = legend_config
        fig.update_layout(**layout_params)
        
        # Update axes - X-axis label only on bottom-left (3,1), Y-axis label only on bottom-left
        for row in range(1, 4):
            for col in range(1, 3):
                # Skip the legend subplot (3,2) - no data plotted there  
                if row == 3 and col == 2:
                    continue
                    
                # X-axis title only on bottom-left subplot (3,1)
                x_title = "Random Number of Electrodes Disconnected" if (row == 3 and col == 1) else None
                
                # Y-axis title only on bottom-left subplot (3,1)
                y_title = "F1 Score" if (row == 3 and col == 1) else None
                
                fig.update_xaxes(
                    **ProfessionalTheme.get_axis_style(x_title),
                    row=row,
                    col=col,
                )
                fig.update_yaxes(
                    **ProfessionalTheme.get_axis_style(y_title),
                    range=[0, 1.05],  # 0 to 1 with headroom for error bars
                    row=row,
                    col=col,
                )
        
        return fig

    def _create_electrode_performance_curves_single_online3(
        self, data: pd.DataFrame, title_suffix: str
    ) -> go.Figure:
        """Create focused single-panel layout showing only Online #3 session."""
        
        # Create single subplot
        fig = go.Figure()
        
        # Color mapping - Make correct colors bolder/more saturated
        def make_color_bolder(hex_color: str, factor: float = 1.2) -> str:
            """Make a color bolder by increasing saturation."""
            hex_color = hex_color.lstrip('#')
            r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Increase saturation by moving away from grey (128,128,128)
            r = max(0, min(255, int((r - 128) * factor + 128)))
            g = max(0, min(255, int((g - 128) * factor + 128)))
            b = max(0, min(255, int((b - 128) * factor + 128)))
            
            return f"#{r:02x}{g:02x}{b:02x}"
        
        grid_colors = {
            "all": make_color_bolder(ProfessionalTheme.COLORS["accent_blue"]),
            "dorsal": make_color_bolder(ProfessionalTheme.COLORS["accent_red"]),
            "ventral": make_color_bolder(ProfessionalTheme.COLORS["accent_green"]),
        }
        
        # Create lighter shades for permuted results
        def lighten_color(hex_color: str, factor: float = 0.6) -> str:
            """Create a lighter shade by mixing with white."""
            hex_color = hex_color.lstrip('#')
            r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            
            # Mix with white (255,255,255) based on factor
            r = int(r * factor + 255 * (1 - factor))
            g = int(g * factor + 255 * (1 - factor))
            b = int(b * factor + 255 * (1 - factor))
            
            return f"#{r:02x}{g:02x}{b:02x}"
        
        # Color mapping for both correct and permuted
        colors = {
            ("correct", "all"): grid_colors["all"],
            ("correct", "dorsal"): grid_colors["dorsal"],
            ("correct", "ventral"): grid_colors["ventral"],
            ("permuted", "all"): lighten_color(grid_colors["all"]),
            ("permuted", "dorsal"): lighten_color(grid_colors["dorsal"]),
            ("permuted", "ventral"): lighten_color(grid_colors["ventral"]),
        }

        # Line width mapping: same thickness for both correct and permuted
        line_width = 2.5
        
        # Track legend addition (only add once per trace type)
        legend_added = set()
        
        # Focus only on Online #3 session - using the CORRECT column name from working code
        dataset_data = data[data["dataset_name"] == "online_3"]
        
        if dataset_data.empty:
            print("Warning: No data found for online_3 dataset")
            return fig
        
        # Add baseline reference lines
        baselines_added = set()
        for exp_type in ["correct", "permuted"]:
            exp_data = dataset_data[dataset_data["experiment_type"] == exp_type]
            if not exp_data.empty and exp_type not in baselines_added:
                baseline_f1 = exp_data["baseline_f1_first"].iloc[0]
                
                fig.add_hline(
                    y=baseline_f1,
                    line_dash="dot",
                    line_color="#CCCCCC",
                    opacity=0.3,
                )
                baselines_added.add(exp_type)
        
        # Plot curves for each combination - using CORRECT column name from working code
        for exp_type in ["correct", "permuted"]:
            for grid in ["ventral", "dorsal", "all"]:
                subset = dataset_data[
                    (dataset_data["experiment_type"] == exp_type) &
                    (dataset_data["grid_constraint"] == grid)  # CORRECT column name!
                ]
                
                if subset.empty:
                    continue
                
                subset = subset.sort_values("n_electrodes_zeroed")
                
                # Use all data points (no subsampling) for detailed single-panel view
                
                # Use bolder colors for correct labeling
                line_color = colors[(exp_type, grid)]
                
                # Create trace name for legend (generic, not session-specific)
                trace_key = f"{exp_type}_{grid}"
                trace_name = f"{exp_type.title()} {grid.title()}"
                
                # Show in legend only if not added yet (avoid duplicates)
                show_legend = trace_key not in legend_added
                if show_legend:
                    legend_added.add(trace_key)
                
                # Add performance curve
                fig.add_trace(
                    go.Scatter(
                        x=subset["n_electrodes_zeroed"],
                        y=subset["degraded_f1_mean"],
                        error_y=dict(
                            type="data",
                            array=subset["degraded_f1_std"],
                            visible=True,
                            thickness=1,
                            width=2,
                            color=line_color,
                        ),
                        mode="lines+markers",
                        line=dict(color=line_color, width=line_width),
                        marker=dict(size=4, color=line_color),
                        name=trace_name,
                        showlegend=show_legend,
                        hovertemplate=(
                            f"<b>{trace_name}</b><br>"
                            "Electrodes Disconnected: %{x}<br>"
                            "F1 Score: %{y:.3f}<br>"
                            "Std Dev: %{error_y.array:.3f}<br>"
                            "<extra></extra>"
                        ),
                    )
                )
        
        # Update layout for single panel with full horizontal space
        layout_params = ProfessionalTheme.get_figure_layout(
            f"F1 Score vs Count of Randomly Disconnected Electrodes (Online Session #3){title_suffix}",
            height=600,  # Single panel height
            width=1400,  # Full width usage
        )
        
        # Set white background
        layout_params["plot_bgcolor"] = "white"
        layout_params["paper_bgcolor"] = "white"
        
        # Position legend to the right with plenty of space
        legend_config = dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left", 
            x=1.02,  # Just to the right of the plot area
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1,
            font=dict(size=12),  # Slightly larger font for single panel
            itemsizing="constant",
            traceorder="normal",
        )
        
        layout_params["legend"] = legend_config
        fig.update_layout(**layout_params)
        
        # Update axes for single panel
        fig.update_xaxes(
            **ProfessionalTheme.get_axis_style("Random Number of Electrodes Disconnected"),
        )
        fig.update_yaxes(
            **ProfessionalTheme.get_axis_style("F1 Score"),
            range=[0, 1.05],  # 0 to 1 with headroom for error bars
        )
        
        return fig

    def create_electrode_degradation_single_online3(
        self, 
        correct_experiment_dir: Path,
        permuted_experiment_dir: Path,
        output_dir: Optional[Path] = None,
        title_suffix: str = ""
    ) -> str:
        """
        Create single-panel electrode degradation visualization focusing on Online #3 session.
        
        Args:
            correct_experiment_dir: Directory containing correct model electrode degradation results
            permuted_experiment_dir: Directory containing permuted model electrode degradation results
            output_dir: Directory to save visualizations (defaults to correct_experiment_dir if None)
            title_suffix: Optional suffix to add to the plot title
            
        Returns:
            str: Path to the generated HTML file
        """
        print("Creating single-panel electrode degradation performance curves (Online #3)...")
        
        # Default to saving visualizations in the correct experiment directory
        if output_dir is None:
            output_dir = correct_experiment_dir
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir  # Set the instance variable
        
        # Load and process the data from both experiments
        data = self._load_electrode_degradation_data(correct_experiment_dir, permuted_experiment_dir)
        
        # Create the single panel visualization
        fig = self._create_electrode_performance_curves_single_online3(data, title_suffix)
        
        # Save the figure
        output_path = self.output_dir / "electrode_degradation_performance_curves_online3_single.html"
        fig.write_html(str(output_path))
        
        print(f"Single-panel electrode degradation figure saved: {output_path}")
        return str(output_path)
