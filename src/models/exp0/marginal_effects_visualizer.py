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

from src.utils.feature_configs import get_feature_config
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN

from src.visualization.professional_theme import ProfessionalTheme


class MarginalEffectsVisualizer:
    """
    Visualization and spatial analysis for marginal effects results.
    """

    def __init__(self, feature_type: str = "envelope"):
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
            # Pass feature_type if available from analyzer
            feature_type = getattr(self, 'feature_type', 'envelope')  # Default fallback
            self._create_electrode_importance_maps(summary_df, output_dir, feature_type)

        # 7. Statistical summary report
        self._create_summary_report(summary_df, analysis_results, output_dir)

        self.logger.info(f"✅ Comprehensive analysis saved to: {output_dir}")
        return analysis_results

    def _create_importance_ranking_plot(
        self, summary_df: pd.DataFrame, output_dir: Path
    ):
        """Create overall importance ranking visualization with professional styling."""
        from src.visualization.professional_theme import ProfessionalTheme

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
        fig.write_image(
            str(png_path), width=1600, height=600, scale=2
        )  # High-resolution PNG

        self.logger.info("   📊 Created importance ranking plots:")
        self.logger.info(f"     HTML: {html_path}")
        self.logger.info(f"     PNG: {png_path}")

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
        """Convert electrode index to 2D spatial coordinate.
        
        Args:
            electrode_idx: 1-based electrode ID (1-64 ventral, 65-128 dorsal)
        """
        if electrode_idx <= 64:  # Ventral grid (electrodes 1-64)
            # Convert to 0-based for grid calculation
            grid_electrode = electrode_idx - 1
            grid_row = grid_electrode // 8
            grid_col = grid_electrode % 8
            # Assume 4mm spacing between electrodes
            return (grid_col * 4.0, grid_row * 4.0)
        else:  # Dorsal grid (electrodes 65-128)
            # Convert to 0-based for grid calculation
            grid_electrode = electrode_idx - 65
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

        # FIXED: Calculate global min/max for consistent color mapping
        global_min = electrode_avg_importance.min()
        global_max = electrode_avg_importance.max()
        abs_max = max(abs(global_min), abs(global_max))
        z_min, z_max = -abs_max, abs_max
        
        # Dorsal grid heatmap (electrodes 65-128, indices 64-127)
        dorsal_grid = electrode_avg_importance[64:].reshape(8, 8)
        fig.add_trace(
            go.Heatmap(
                z=dorsal_grid,
                colorscale="RdBu",  # FIXED: Diverging colorscale
                zmin=z_min,  # FIXED: Global range
                zmax=z_max,  # FIXED: Global range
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
                colorscale="RdBu",  # FIXED: Diverging colorscale
                zmin=z_min,  # FIXED: Global range
                zmax=z_max,  # FIXED: Global range
                showscale=True,
                colorbar=dict(
                    title="Avg F1 Marginal Effect<br><span style='font-size:10px'>Red: Harmful (negative)<br>Blue: Helpful (positive)</span>", 
                    x=1.02
                ),
                hovertemplate="Row: %{y}<br>Col: %{x}<br>Avg F1 Effect: %{z:.6f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

        # Update layout with clearer interpretation
        fig.update_layout(
            title="Electrode Grid Heatmaps - Average Marginal Effects<br><sub>Positive = Helpful Features, Negative = Harmful Features</sub>",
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

    def _create_correlation_importance_matrix(
        self, summary_df: pd.DataFrame, output_dir: Path
    ):
        """Create correlation matrix visualization showing importance."""
        if self.feature_type != "correlation_matrix":
            return

        # Detect if this is ventral-only data by checking electrode pairs
        sample_pair = summary_df.iloc[0]["electrode_pair"].strip("()")
        max_electrode = max(map(int, sample_pair.split(",")))
        
        # Determine matrix size based on data
        if max_electrode <= 64:
            matrix_size = 64
            title_suffix = " (64x64 Ventral Electrodes)"
        else:
            matrix_size = 128
            title_suffix = " (128x128 Electrodes)"
        
        # Create importance matrix with detected size
        importance_matrix = np.zeros((matrix_size, matrix_size))

        for _, row in summary_df.iterrows():
            pair_str = row["electrode_pair"].strip("()")
            i, j = map(int, pair_str.split(","))
            importance = row["f1_marginal_effect_mean"]

            # Convert from 1-based electrode IDs to 0-based matrix indices
            if matrix_size == 64:
                i = i - 1
                j = j - 1
            
            # Symmetric matrix (with bounds checking)
            if 0 <= i < matrix_size and 0 <= j < matrix_size:
                importance_matrix[i, j] = importance
                importance_matrix[j, i] = importance

        # Plot with plotly for interactivity
        fig = go.Figure(
            data=go.Heatmap(
                z=importance_matrix,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="F1 Marginal Effect"),
            )
        )

        fig.update_layout(
            title="Correlation Importance Matrix" + title_suffix,
            xaxis_title="Electrode Index",
            yaxis_title="Electrode Index",
            width=800,
            height=800,
        )

        # Save as HTML
        fig.write_html(output_dir / "correlation_importance_matrix.html")

        self.logger.info("   📊 Created correlation importance matrix")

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
        self, summary_df: pd.DataFrame, output_dir: Path, feature_type: str = "envelope"
    ):
        """Create electrode importance maps for envelope features."""
        # Use passed feature_type parameter instead of self.feature_type
        if not (feature_type == "envelope" or feature_type == "envelope_ventral"):
            return

        # Extract electrode importance from summary
        electrode_importance = summary_df["f1_marginal_effect_mean"].values

        # FIXED: Calculate global min/max for consistent color mapping across both grids
        global_min = electrode_importance.min()
        global_max = electrode_importance.max()
        
        # FIXED: Use diverging colorscale centered at zero for better pos/neg discrimination
        # RdBu: Red = negative (harmful features), Blue = positive (helpful features)
        colorscale = "RdBu"
        
        # Extend range slightly around zero if needed for better centering
        abs_max = max(abs(global_min), abs(global_max))
        z_min, z_max = -abs_max, abs_max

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

        # Get feature configuration to determine layout
        feature_config = get_feature_config(feature_type)
        
        if feature_type == "envelope_ventral":
            # Ventral-only analysis: create single ventral grid (all 64 features)
            ventral_importance = electrode_importance.reshape(8, 8)
            
            # Update subplot layout for single grid
            fig = make_subplots(
                rows=1,
                cols=1,
                subplot_titles=("Ventral Grid - Electrode Importance (Electrodes 1-64)",),
            )
            
            fig.add_trace(
                go.Heatmap(
                    z=ventral_importance,
                    colorscale=colorscale,
                    zmin=z_min,
                    zmax=z_max,
                    showscale=True,  # Show colorbar for single plot
                    hovertemplate="Row: %{y}<br>Col: %{x}<br>F1 Effect: %{z:.6f}<br>Electrode: %{customdata}<extra></extra>",
                    customdata=[[f"Ch{i*8 + j + 1}" for j in range(8)] for i in range(8)],
                ),
                row=1,
                col=1,
            )
            
        else:
            # Full grid analysis: create both dorsal and ventral grids
            # Dorsal grid heatmap (electrodes 65-128, indices 64-127)
            dorsal_importance = electrode_importance[64:].reshape(8, 8)
            fig.add_trace(
                go.Heatmap(
                    z=dorsal_importance,
                    colorscale=colorscale,
                    zmin=z_min,  # FIXED: Use global range
                    zmax=z_max,  # FIXED: Use global range
                    showscale=False,
                    hovertemplate="Row: %{y}<br>Col: %{x}<br>F1 Effect: %{z:.6f}<br>Electrode: %{customdata}<extra></extra>",
                    customdata=[[f"Ch{i*8 + j + 65}" for j in range(8)] for i in range(8)],  # FIXED: dorsal electrodes start at 65
                ),
                row=1,
                col=1,
            )

            # Ventral grid heatmap (electrodes 1-64, indices 0-63)
            ventral_importance = electrode_importance[:64].reshape(8, 8)
            
            fig.add_trace(
                go.Heatmap(
                    z=ventral_importance,
                    colorscale=colorscale,
                    zmin=z_min,  # FIXED: Use global range
                zmax=z_max,  # FIXED: Use global range
                showscale=True,
                colorbar=dict(
                    title="F1 Marginal Effect<br><span style='font-size:10px'>Red: Harmful (negative)<br>Blue: Helpful (positive)</span>", 
                    x=1.02
                ),
                hovertemplate="Row: %{y}<br>Col: %{x}<br>F1 Effect: %{z:.6f}<br>Electrode: %{customdata}<extra></extra>",
                customdata=[[f"Ch{(i+8)*8 + j + 1}" for j in range(8)] for i in range(8)],
            ),
            row=1,
            col=2,
        )

        # Update layout with clearer interpretation
        fig.update_layout(
            title="Envelope Feature Electrode Importance Maps<br><sub>Positive = Helpful Features, Negative = Harmful Features</sub>", 
            height=600, 
            width=1400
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

    # ========================================================================
    # ELECTRODE DEGRADATION ANALYSIS METHODS (backported from exp1)
    # ========================================================================

    def _load_electrode_degradation_data(
        self, correct_dir: Path, permuted_dir: Path
    ) -> pd.DataFrame:
        """Load and combine electrode degradation data from both experiments."""
        
        # Determine grid constraints based on feature type
        if self.feature_type == "envelope_ventral":
            # Ventral-only analysis uses different naming convention
            grid_constraints = ["all_ventral"]
        else:
            # Standard full-grid analysis
            grid_constraints = ["ventral", "dorsal", "all"]
            
        combined_data = []
        
        for experiment_type, exp_dir in [("correct", correct_dir), ("permuted", permuted_dir)]:
            for grid in grid_constraints:
                file_path = exp_dir / f"electrode_degradation_{grid}_grid_results.csv"
                
                if file_path.exists():
                    df = pd.read_csv(file_path)
                    df["experiment_type"] = experiment_type
                    # Normalize grid constraint name for consistent plotting
                    if grid == "all_ventral":
                        df["grid_constraint"] = "ventral"  # Map to standard name for plotting
                    else:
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
        # Note: exp0 data structure is simpler than exp1 (envelope vs correlation matrix features)
        agg_data = (
            df_combined.groupby([
                "experiment_type", "grid_constraint", "dataset_name", "n_electrodes_zeroed"
            ])
            .agg({
                "f1_retention": ["mean", "std", "count"],
                "degraded_f1": ["mean", "std"],
                "f1_drop": ["mean", "std"],
                "baseline_f1": "first",  # Should be constant
                # Note: exp0 doesn't have features_affected_count/percent columns
            })
            .reset_index()
        )
        
        # Flatten column names
        agg_data.columns = [
            "_".join(col).strip("_") if col[1] else col[0] for col in agg_data.columns
        ]
        
        return agg_data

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

        # Line width mapping: thicker for correct, thinner for permuted
        line_widths = {
            "correct": 2.5,  # Bold lines for correct labels
            "permuted": 1.5  # Thinner lines for permuted labels (null control)
        }
        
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
                
                # Use different styling for correct vs permuted
                line_color = colors[(exp_type, grid)]
                line_width = line_widths[exp_type]
                
                # Create trace name for legend (generic, not session-specific)
                trace_key = f"{exp_type}_{grid}"
                trace_name = f"{exp_type.title()} {grid.title()}"
                
                # Show in legend only if not added yet (avoid duplicates)
                show_legend = trace_key not in legend_added
                if show_legend:
                    legend_added.add(trace_key)
                
                # Add performance curve with differentiated styling
                fig.add_trace(
                    go.Scatter(
                        x=subset["n_electrodes_zeroed"],
                        y=subset["degraded_f1_mean"],
                        error_y=dict(
                            type="data",
                            array=subset["degraded_f1_std"],
                            visible=True,
                            thickness=1.5,  # Slightly thicker error bars for visibility
                            width=3,       # Wider error bar caps for visibility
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
