#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Professional Visualization Theme

Provides consistent, publication-quality styling for ECoG visualization plots.
Based on established patterns from the repository's professional visualizations.

Classes:
    ProfessionalTheme: Main theme class with colors, fonts, and layouts

Author: kag
Created: 2025-01-19
"""

from typing import Any, Dict, Optional

import plotly.graph_objects as go


class ProfessionalTheme:
    """Professional styling theme for ECoG visualizations."""

    # Professional Color Palette
    COLORS = {
        # Primary colors (based on existing repo standards)
        "primary_text": "#2C3E50",  # Dark blue-gray (established standard)
        "secondary_text": "#34495E",  # Slightly lighter
        "muted_text": "#7F8C8D",  # Light gray for labels
        # Accent colors
        "accent_blue": "#3498DB",  # Professional blue
        "accent_green": "#27AE60",  # Success green
        "accent_orange": "#E67E22",  # Warning orange
        "accent_red": "#E74C3C",  # Error red
        "accent_purple": "#9B59B6",  # Analysis purple
        # Background colors
        "paper_bg": "#FFFFFF",  # Pure white paper
        "plot_bg": "#FAFBFC",  # Very light gray plot area
        "panel_bg": "#F8F9FA",  # Light panel background
        # Grid and borders
        "grid_light": "#ECF0F1",  # Very light grid
        "grid_medium": "#BDC3C7",  # Medium grid
        "border_light": "#E1E8ED",  # Light borders
        "border_medium": "#AAB7B8",  # Medium borders
        # ECoG-specific colors
        "ecog_positive": "#3498DB",  # Blue for positive activation
        "ecog_negative": "#E74C3C",  # Red for negative activation
        "speech_active": "#27AE60",  # Green for speech periods
        "speech_inactive": "#95A5A6",  # Gray for non-speech
        # Transparent overlays
        "overlay_light": "rgba(52, 152, 219, 0.1)",  # Light blue overlay
        "overlay_medium": "rgba(52, 152, 219, 0.3)",  # Medium blue overlay
        "highlight": "rgba(241, 196, 15, 0.4)",  # Yellow highlight
    }

    # Typography Hierarchy
    FONTS = {
        "main_title": {
            "family": 'Arial, "Helvetica Neue", Helvetica, sans-serif',
            "size": 20,
            "color": COLORS["primary_text"],
            "weight": "bold",
        },
        "subplot_title": {
            "family": 'Arial, "Helvetica Neue", Helvetica, sans-serif',
            "size": 14,
            "color": COLORS["secondary_text"],
            "weight": "normal",
        },
        "axis_title": {
            "family": 'Arial, "Helvetica Neue", Helvetica, sans-serif',
            "size": 12,
            "color": COLORS["primary_text"],
            "weight": "normal",
        },
        "axis_labels": {
            "family": 'Arial, "Helvetica Neue", Helvetica, sans-serif',
            "size": 10,
            "color": COLORS["secondary_text"],
            "weight": "normal",
        },
        "legend": {
            "family": 'Arial, "Helvetica Neue", Helvetica, sans-serif',
            "size": 11,
            "color": COLORS["primary_text"],
            "weight": "normal",
        },
        "annotation": {
            "family": 'Arial, "Helvetica Neue", Helvetica, sans-serif',
            "size": 9,
            "color": COLORS["muted_text"],
            "weight": "normal",
        },
    }

    # Layout Specifications
    LAYOUT = {
        "figure_size": {"width": 1400, "height": 1000},
        "margins": {
            "t": 120,  # Top margin for title
            "b": 80,  # Bottom margin for x-axis labels
            "l": 80,  # Left margin for y-axis labels
            "r": 140,  # Right margin for colorbar and legend
        },
        "subplot_spacing": {"vertical": 0.12, "horizontal": 0.08},
        "border_width": 1,
        "grid_width": 0.5,
    }

    # ECoG-specific styling
    ECOG_STYLE = {
        "heatmap_colorscale": "RdBu_r",  # Red-Blue reversed (established standard)
        "channel_label_size": 8,
        "time_marker_style": {"dash": "dash", "width": 2, "opacity": 0.6},
        "colorbar": {
            "thickness": 20,
            "len": 0.4,
            "x": 1.02,
            "title_side": "right",
            "title_font": FONTS["axis_labels"],
        },
    }

    @classmethod
    def get_figure_layout(cls, title: str, **kwargs) -> Dict[str, Any]:
        """Get professional figure layout configuration.

        Args:
            title: Main figure title
            **kwargs: Additional layout parameters to override defaults

        Returns:
            Dictionary with layout configuration for plotly figure
        """
        layout = {
            "title": {
                "text": title,
                "font": cls.FONTS["main_title"],
                "x": 0.5,
                "xanchor": "center",
                "y": 0.95,
                "yanchor": "top",
            },
            "width": cls.LAYOUT["figure_size"]["width"],
            "height": cls.LAYOUT["figure_size"]["height"],
            "margin": cls.LAYOUT["margins"],
            "paper_bgcolor": cls.COLORS["paper_bg"],
            "plot_bgcolor": cls.COLORS["plot_bg"],
            "font": cls.FONTS["axis_labels"],
            "showlegend": True,
            "legend": {
                "x": 1.02,
                "y": 0.5,
                "xanchor": "left",
                "yanchor": "middle",
                "font": cls.FONTS["legend"],
                "bgcolor": "rgba(255, 255, 255, 0.8)",
                "bordercolor": cls.COLORS["border_light"],
                "borderwidth": 1,
            },
        }

        # Override with any custom parameters
        for key, value in kwargs.items():
            if key in layout:
                if isinstance(layout[key], dict) and isinstance(value, dict):
                    layout[key].update(value)
                else:
                    layout[key] = value
            else:
                layout[key] = value

        return layout

    @classmethod
    def get_subplot_titles(cls, titles: list) -> Dict[str, Any]:
        """Get professionally styled subplot titles.

        Args:
            titles: List of subplot title strings

        Returns:
            Dictionary with subplot title styling
        """
        return {"subplot_titles": titles, "title_font": cls.FONTS["subplot_title"]}

    @classmethod
    def get_heatmap_style(
        cls,
        show_colorbar: bool = True,
        colorbar_title: str = "Value",
        colorbar_position: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Get professional heatmap styling.

        Args:
            show_colorbar: Whether to show colorbar
            colorbar_title: Title for colorbar
            colorbar_position: Optional positioning override (e.g., {'y': 0.85, 'len': 0.3})

        Returns:
            Dictionary with heatmap styling parameters
        """
        style = {
            "colorscale": cls.ECOG_STYLE["heatmap_colorscale"],
            "showscale": show_colorbar,
            "zsmooth": False,  # Crisp pixels
            "hovertemplate": "<b>%{y}</b><br>Time: %{x:.3f}s<br>Value: %{z:.2f}<extra></extra>",
        }

        if show_colorbar:
            colorbar_config = cls.ECOG_STYLE["colorbar"].copy()
            colorbar_config["title"] = {
                "text": colorbar_title,
                "font": cls.FONTS["axis_title"],
            }

            # Apply custom positioning if provided
            if colorbar_position:
                colorbar_config.update(colorbar_position)

            style["colorbar"] = colorbar_config

        return style

    @classmethod
    def get_line_style(
        cls, color_key: str, width: int = 2, dash: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get professional line styling.

        Args:
            color_key: Color key from COLORS palette
            width: Line width
            dash: Dash pattern ('solid', 'dash', 'dot', etc.)

        Returns:
            Dictionary with line styling parameters
        """
        style = {"color": cls.COLORS[color_key], "width": width}

        if dash:
            style["dash"] = dash

        return style

    @classmethod
    def get_axis_style(cls, title: str, show_grid: bool = True) -> Dict[str, Any]:
        """Get professional axis styling.

        Args:
            title: Axis title
            show_grid: Whether to show grid lines

        Returns:
            Dictionary with axis styling parameters
        """
        style = {
            "title": {"text": title, "font": cls.FONTS["axis_title"]},
            "tickfont": cls.FONTS["axis_labels"],
            "linecolor": cls.COLORS["border_medium"],
            "linewidth": cls.LAYOUT["border_width"],
            "mirror": True,  # Show axis line on all sides
            "ticks": "outside",
            "tickcolor": cls.COLORS["border_medium"],
        }

        if show_grid:
            style.update(
                {
                    "showgrid": True,
                    "gridcolor": cls.COLORS["grid_light"],
                    "gridwidth": cls.LAYOUT["grid_width"],
                }
            )
        else:
            style["showgrid"] = False

        return style

    @classmethod
    def add_epoch_badge(
        cls, fig: go.Figure, epoch: int, x: float = 0.98, y: float = 0.98
    ) -> None:
        """Add professional epoch badge to figure.

        Args:
            fig: Plotly figure object
            epoch: Epoch number
            x: X position (figure coordinates)
            y: Y position (figure coordinates)
        """
        fig.add_annotation(
            text=f"Epoch {epoch}",
            x=x,
            y=y,
            xref="paper",
            yref="paper",
            xanchor="right",
            yanchor="top",
            font=cls.FONTS["annotation"],
            bgcolor=cls.COLORS["panel_bg"],
            bordercolor=cls.COLORS["border_light"],
            borderwidth=1,
            borderpad=4,
            showarrow=False,
        )

    @classmethod
    def add_performance_inset(
        cls, fig: go.Figure, metrics: Dict[str, float], x: float = 0.02, y: float = 0.98
    ) -> None:
        """Add performance metrics inset to figure.

        Args:
            fig: Plotly figure object
            metrics: Dictionary with performance metrics (e.g., {'F1': 0.85, 'Acc': 0.92})
            x: X position (figure coordinates)
            y: Y position (figure coordinates)
        """
        # Format metrics text
        metrics_text = " | ".join([f"{k}: {v:.3f}" for k, v in metrics.items()])

        fig.add_annotation(
            text=metrics_text,
            x=x,
            y=y,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            font=cls.FONTS["annotation"],
            bgcolor=cls.COLORS["panel_bg"],
            bordercolor=cls.COLORS["border_light"],
            borderwidth=1,
            borderpad=4,
            showarrow=False,
        )

    @classmethod
    def add_time_markers(
        cls,
        fig: go.Figure,
        time_points: list,
        labels: list,
        row: Optional[int] = None,
        col: Optional[int] = None,
    ) -> None:
        """Add professional time markers to plot.

        Args:
            fig: Plotly figure object
            time_points: List of time values to mark
            labels: List of labels for each time point
            row: Subplot row (None for all rows)
            col: Subplot column (None for all columns)
        """
        marker_style = cls.ECOG_STYLE["time_marker_style"]

        for time_val, label in zip(time_points, labels):
            fig.add_vline(
                x=time_val,
                line_dash=marker_style["dash"],
                line_width=marker_style["width"],
                line_color=cls.COLORS["border_medium"],
                opacity=marker_style["opacity"],
                row=row,
                col=col,
                annotation_text=label,
                annotation_position="top",
            )
