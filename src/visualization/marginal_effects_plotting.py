"""
Marginal Effects Plotting Utilities

Shared plotting functions for generating marginal effects visualizations.
Supports both spatial grid layouts (EXP0) and correlation matrices (EXP1).

Author: kag
Created: 2025-01-31
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import plotly.graph_objects as go
from src.visualization import ProfessionalTheme


def create_electrode_spatial_grid_comparison(
    correct_effects: Dict[int, float],
    permuted_effects: Dict[int, float], 
    title: str,
    output_path: Path
) -> None:
    """
    Create side-by-side comparison of correct vs permuted label spatial grids.
    
    Args:
        correct_effects: {electrode_id: effect_value} for correct labels
        permuted_effects: {electrode_id: effect_value} for permuted labels
        title: Plot title
        output_path: Where to save HTML file
    """
    from plotly.subplots import make_subplots
    
    # Calculate shared color range across both datasets
    all_effects = list(correct_effects.values()) + list(permuted_effects.values())
    shared_max = max(abs(effect) for effect in all_effects) if all_effects else 1e-6
    
    # Create subplot figure
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Correct Labels", "Permuted Labels"),
        horizontal_spacing=0.15,
        shared_yaxes=True
    )
    
    # Helper function to prepare data for one subplot
    def prepare_subplot_data(effects_dict):
        x_coords, y_coords, sizes, colors, hover_texts = [], [], [], [], []
        
        for electrode_id in range(1, 65):  # Electrodes 1-64
            if electrode_id in effects_dict:
                effect = effects_dict[electrode_id]
                
                # Convert to grid coordinates (add 1 for 1-based axis like Angrick et al.)
                col, row = electrode_id_to_grid_coords(electrode_id)
                
                x_coords.append(col + 1)  # 1-based x-axis
                y_coords.append(row + 1)  # 1-based y-axis
                
                # Size proportional to absolute effect (with minimum size)
                base_size = 15
                scale_factor = 500 
                sizes.append(base_size + abs(effect) * scale_factor)
                
                # Color using absolute effect value (magnitude) - like Angrick et al.
                colors.append(abs(effect))
                
                hover_texts.append(
                    f"Electrode {electrode_id}<br>"
                    f"Marginal Effect: {effect:.4f}<br>"
                    f"Grid Position: ({col + 1}, {row + 1})"
                )
            else:
                # Missing electrode - show as small gray circle with zero effect
                col, row = electrode_id_to_grid_coords(electrode_id)
                x_coords.append(col + 1)  # 1-based x-axis
                y_coords.append(row + 1)  # 1-based y-axis
                sizes.append(5)
                colors.append(0)  # Zero effect
                hover_texts.append(f"Electrode {electrode_id}<br>No data")
        
        return x_coords, y_coords, sizes, colors, hover_texts
    
    # Prepare data for both subplots
    correct_data = prepare_subplot_data(correct_effects)
    permuted_data = prepare_subplot_data(permuted_effects)
    
    # Add correct labels subplot
    fig.add_trace(
        go.Scatter(
            x=correct_data[0],
            y=correct_data[1],
            mode='markers',
            marker=dict(
                size=correct_data[2],
                color=correct_data[3],
                colorscale="Reds",
                cmin=0,
                cmax=shared_max,
                line=dict(width=1, color='lightgray'),
                opacity=0.9,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Marginal Effect Magnitude",
                        font=dict(size=10)
                    ),
                    x=1.02,
                    len=0.5,
                    thickness=12,
                    tickformat=".3f",
                    tickfont=dict(size=9)
                )
            ),
            text=correct_data[4],
            hovertemplate='%{text}<extra></extra>',
            name="Correct"
        ),
        row=1, col=1
    )
    
    # Add permuted labels subplot (no colorbar - shared with first)
    fig.add_trace(
        go.Scatter(
            x=permuted_data[0],
            y=permuted_data[1],
            mode='markers',
            marker=dict(
                size=permuted_data[2],
                color=permuted_data[3],
                colorscale="Reds",
                cmin=0,
                cmax=shared_max,
                line=dict(width=1, color='lightgray'),
                opacity=0.9,
                showscale=False  # No colorbar for second subplot
            ),
            text=permuted_data[4],
            hovertemplate='%{text}<extra></extra>',
            name="Permuted"
        ),
        row=1, col=2
    )
    
    # Update layout for both subplots
    fig.update_xaxes(
        title_text="Column (Rostral ← → Caudal)",
        title_font=dict(size=12, color="#333333"),
        range=[0.5, 8.5],  # More padding to prevent circle clipping
        dtick=1,
        tick0=1,
        showgrid=False,
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333")
    )
    
    fig.update_yaxes(
        title_text="Row (Ventral ← → Dorsal)",
        title_font=dict(size=12, color="#333333"),
        range=[0.5, 8.5],  # More padding to prevent circle clipping
        dtick=1,
        tick0=1,
        showgrid=False,
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333"),
        col=1  # Only show y-axis title on left subplot
    )
    
    # Update overall layout
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 16, "color": "#333333", "family": "Arial, sans-serif"},
            "x": 0.5,
            "xanchor": "center",
            "y": 0.95
        },
        width=900,  # Wider to accommodate two subplots
        height=450,  # Shorter since they're side by side
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=100, t=80, b=60)
    )
    
    # Save the plot
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path)
    print(f"   ✅ Saved comparison spatial grid: {output_path}")


def create_electrode_spatial_grid(
    marginal_effects: Dict[int, float], 
    title: str,
    output_path: Path
) -> None:
    """
    Create 8x8 spatial grid with proportional circles for electrode effects.
    
    Args:
        marginal_effects: {electrode_id: effect_value} for electrodes 1-64
        title: Plot title
        output_path: Where to save HTML file
    """
    # Create lists for plotting
    x_coords = []
    y_coords = []
    sizes = []
    colors = []
    hover_texts = []
    
    # Calculate color range for consistency (centered at zero)
    all_effects = [marginal_effects[eid] for eid in marginal_effects.keys()]
    abs_max = max(abs(min(all_effects)), abs(max(all_effects))) if all_effects else 1e-6
    color_range = [-abs_max, abs_max]
    
    # Process each electrode
    for electrode_id in range(1, 65):  # Electrodes 1-64
        if electrode_id in marginal_effects:
            effect = marginal_effects[electrode_id]
            
            # Convert to grid coordinates (add 1 for 1-based axis like Angrick et al.)
            col, row = electrode_id_to_grid_coords(electrode_id)
            
            x_coords.append(col + 1)  # 1-based x-axis
            y_coords.append(row + 1)  # 1-based y-axis
            
            # Size proportional to absolute effect (with minimum size)
            base_size = 15
            scale_factor = 500 
            sizes.append(base_size + abs(effect) * scale_factor)
            
            # Color using absolute effect value (magnitude) - like Angrick et al.
            colors.append(abs(effect))
            
            hover_texts.append(
                f"Electrode {electrode_id}<br>"
                f"Marginal Effect: {effect:.4f}<br>"
                f"Grid Position: ({col + 1}, {row + 1})"
            )
        else:
            # Missing electrode - show as small gray circle with zero effect
            col, row = electrode_id_to_grid_coords(electrode_id)
            x_coords.append(col + 1)  # 1-based x-axis
            y_coords.append(row + 1)  # 1-based y-axis
            sizes.append(5)
            colors.append(0)  # Zero effect
            hover_texts.append(f"Electrode {electrode_id}<br>No data")
    
    # Create the plot
    fig = go.Figure(data=go.Scatter(
        x=x_coords,
        y=y_coords,
        mode='markers',
        marker=dict(
            size=sizes,
            color=colors,
            colorscale="Reds",  # Red colorscale like Angrick et al. - positive relevance = red
            cmin=0,  # Start at zero (no negative colors)
            cmax=max(abs(color) for color in colors) if colors else 1e-6,  # Max absolute value
            line=dict(width=1, color='lightgray'),  # Light gray border like Angrick et al.
            opacity=0.9,  # Higher opacity for more vivid colors
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Marginal Effect Magnitude",
                    font=dict(size=10)
                ),
                x=1.02,
                len=0.5,  # Make colorbar half the height
                thickness=12,  # Make colorbar thinner
                tickformat=".3f",
                tickfont=dict(size=9)
            )
        ),
        text=hover_texts,
        hovertemplate='%{text}<extra></extra>',
        name="Electrodes"
    ))
    
    # Update layout - clean style like Angrick et al.
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 18, "color": "#333333", "family": "Arial, sans-serif"},
            "x": 0.5,
            "xanchor": "center",
            "y": 0.95
        },
        xaxis=dict(
            title={
                "text": "Column (Rostral ← → Caudal)",
                "font": {"size": 14, "color": "#333333"}
            },
            range=[0.5, 8.5],  # More padding to prevent circle clipping
            dtick=1,
            tick0=1,  # Start ticks at 1
            showgrid=False,  # Cleaner look without grid
            showline=True,
            linecolor="#333333",
            linewidth=1,
            tickfont={"size": 12, "color": "#333333"}
        ),
        yaxis=dict(
            title={
                "text": "Row (Ventral ← → Dorsal)",
                "font": {"size": 14, "color": "#333333"}
            }, 
            range=[0.5, 8.5],  # More padding to prevent circle clipping
            dtick=1,
            tick0=1,  # Start ticks at 1
            showgrid=False,  # Cleaner look without grid
            showline=True,
            linecolor="#333333",
            linewidth=1,
            tickfont={"size": 12, "color": "#333333"}
        ),
        width=550,  # More compact like Angrick et al.
        height=550,  # More compact like Angrick et al.
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=80, t=60, b=60)  # Less space needed for smaller colorbar
    )
    
    # Clean style - no grid lines like Angrick et al.
    
    # Save the plot
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path)
    print(f"   ✅ Saved spatial grid: {output_path}")


def create_correlation_matrix_comparison(
    correct_pairs: List[Tuple[int, int, float]],
    permuted_pairs: List[Tuple[int, int, float]], 
    title: str,
    output_path: Path
) -> None:
    """
    Create side-by-side comparison of correct vs permuted correlation matrices.
    
    Args:
        correct_pairs: [(electrode_i, electrode_j, effect_value), ...] for correct labels
        permuted_pairs: [(electrode_i, electrode_j, effect_value), ...] for permuted labels
        title: Plot title
        output_path: Where to save HTML file
    """
    from plotly.subplots import make_subplots
    
    # Calculate shared color range across both datasets
    all_effects = [effect for _, _, effect in correct_pairs + permuted_pairs]
    all_abs_effects = [abs(effect) for effect in all_effects]
    shared_max = max(all_abs_effects) if all_abs_effects else 1e-6
    
    # If permuted data has all zeros, use correct data max for shared scale
    correct_max = max(abs(effect) for _, _, effect in correct_pairs) if correct_pairs else 1e-6
    permuted_max = max(abs(effect) for _, _, effect in permuted_pairs) if permuted_pairs else 0
    
    print(f"   📊 Correct max effect: {correct_max:.6f}")
    print(f"   📊 Permuted max effect: {permuted_max:.6f}")
    print(f"   📊 Shared scale max: {shared_max:.6f}")
    
    # Use a small minimum to ensure we can see some structure even with all zeros
    shared_max = max(shared_max, 1e-6)
    
    # Helper function to create matrix from pairs
    def create_matrix_from_pairs(pairs, use_signed_values=False):
        matrix_size = 64
        importance_matrix = np.zeros((matrix_size, matrix_size))  # Use zeros, set diagonal to NaN later
        
        matrix_type = "signed" if use_signed_values else "magnitude"
        print(f"   🔍 Processing {len(pairs)} electrode pairs ({matrix_type})...")
        
        for i, j, importance in pairs:
            # EXP1 data is 1-based (1-64), so convert to 0-based matrix indices
            i_idx = i - 1  # Convert to 0-based
            j_idx = j - 1  # Convert to 0-based
            
            # Only fill off-diagonal positions (no self-correlations)
            if 0 <= i_idx < matrix_size and 0 <= j_idx < matrix_size and i_idx != j_idx:
                if use_signed_values:
                    importance_matrix[i_idx, j_idx] = importance  # Preserve sign
                    importance_matrix[j_idx, i_idx] = importance  # Preserve sign
                else:
                    importance_matrix[i_idx, j_idx] = abs(importance)  # Use magnitude like EXP0
                    importance_matrix[j_idx, i_idx] = abs(importance)
        
        # Set diagonal to NaN (no self-correlations displayed)
        np.fill_diagonal(importance_matrix, np.nan)
        
        # Debug info
        non_nan_count = np.count_nonzero(~np.isnan(importance_matrix))
        non_zero_count = np.count_nonzero(importance_matrix[~np.isnan(importance_matrix)])
        max_val = np.nanmax(importance_matrix) if np.any(~np.isnan(importance_matrix)) else 0
        min_val = np.nanmin(importance_matrix) if np.any(~np.isnan(importance_matrix)) else 0
        if use_signed_values:
            print(f"   📊 Matrix: {non_nan_count} valid elements, {non_zero_count} non-zero, range: [{min_val:.6f}, {max_val:.6f}]")
        else:
            print(f"   📊 Matrix: {non_nan_count} valid elements, {non_zero_count} non-zero, max value: {max_val:.6f}")
        
        return importance_matrix
    
    # Create matrices for both conditions
    correct_matrix = create_matrix_from_pairs(correct_pairs)
    permuted_matrix = create_matrix_from_pairs(permuted_pairs)
    
    # Create custom hover text matrices showing proper electrode pairs (following original 04-kag convention)
    def create_hover_matrix(matrix):
        hover_matrix = []
        for i in range(64):  # i = row index (0-63 = electrodes 1-64)
            row = []
            for j in range(64):  # j = column index (0-63 = electrodes 1-64)
                if i == j:
                    # Diagonal element - electrode with itself
                    electrode_id = i + 1  # Convert 0-based to 1-based for display
                    row.append(f"Electrode {electrode_id}<br>Self-correlation<br>(not included)")
                elif np.isnan(matrix[i, j]):
                    row.append("No data")
                else:
                    # matrix[i,j] = correlation between electrode (i+1) and electrode (j+1)
                    # Following the original convention: row = electrode i+1, column = electrode j+1
                    electrode_i = i + 1  # Convert to 1-based electrode ID
                    electrode_j = j + 1  # Convert to 1-based electrode ID
                    row.append(f"Electrodes {electrode_i}-{electrode_j}<br>Marginal Effect: {matrix[i, j]:.4f}")
            hover_matrix.append(row)
        return hover_matrix
    
    correct_hover = create_hover_matrix(correct_matrix)
    permuted_hover = create_hover_matrix(permuted_matrix)
    
    # Calculate excess marginal effect matrix (difference from global average)
    # Only use non-NaN values for global average calculation
    valid_effects = correct_matrix[~np.isnan(correct_matrix)]
    global_average = np.mean(valid_effects) if len(valid_effects) > 0 else 0
    
    # Create excess matrix: effect - global_average
    excess_matrix = correct_matrix - global_average
    # Keep NaN values as NaN (diagonal elements)
    excess_matrix[np.isnan(correct_matrix)] = np.nan
    
    print(f"   📊 Global average effect: {global_average:.6f}")
    
    # Create hover matrix for excess effects
    def create_excess_hover_matrix(matrix, global_avg):
        hover_matrix = []
        for i in range(64):  # i = row index (0-63 = electrodes 1-64)
            row = []
            for j in range(64):  # j = column index (0-63 = electrodes 1-64)
                if i == j:
                    # Diagonal element - electrode with itself
                    electrode_id = i + 1  # Convert 0-based to 1-based for display
                    row.append(f"Electrode {electrode_id}<br>Self-correlation<br>(not included)")
                elif np.isnan(matrix[i, j]):
                    row.append("No data")
                else:
                    # Excess effect = actual - global average
                    electrode_i = i + 1  # Convert to 1-based electrode ID
                    electrode_j = j + 1  # Convert to 1-based electrode ID
                    actual_effect = matrix[i, j] + global_avg  # Recover original effect
                    excess_effect = matrix[i, j]  # This is already excess
                    row.append(f"Electrodes {electrode_i}-{electrode_j}<br>Actual: {actual_effect:.4f}<br>Global Avg: {global_avg:.4f}<br>Excess: {excess_effect:.4f}")
            hover_matrix.append(row)
        return hover_matrix
    
    excess_hover = create_excess_hover_matrix(excess_matrix, global_average)
    
    # Create signed amplitude matrix (raw signed effects, not magnitude)
    signed_matrix = create_matrix_from_pairs(correct_pairs, use_signed_values=True)
    
    # Create hover matrix for signed effects
    def create_signed_hover_matrix(matrix):
        hover_matrix = []
        for i in range(64):  # i = row index (0-63 = electrodes 1-64)
            row = []
            for j in range(64):  # j = column index (0-63 = electrodes 1-64)
                if i == j:
                    # Diagonal element - electrode with itself
                    electrode_id = i + 1  # Convert 0-based to 1-based for display
                    row.append(f"Electrode {electrode_id}<br>Self-correlation<br>(not included)")
                elif np.isnan(matrix[i, j]):
                    row.append("No data")
                else:
                    # Signed effect (positive or negative)
                    electrode_i = i + 1  # Convert to 1-based electrode ID
                    electrode_j = j + 1  # Convert to 1-based electrode ID
                    signed_effect = matrix[i, j]  # This preserves the sign
                    row.append(f"Electrodes {electrode_i}-{electrode_j}<br>Signed Effect: {signed_effect:.4f}")
            hover_matrix.append(row)
        return hover_matrix
    
    signed_hover = create_signed_hover_matrix(signed_matrix)
    
    # Calculate color range for signed matrix (needed for circle function)
    valid_signed = signed_matrix[~np.isnan(signed_matrix)]
    if len(valid_signed) > 0:
        signed_max = max(abs(np.min(valid_signed)), abs(np.max(valid_signed)))
    else:
        signed_max = 1e-6
    
    # Calculate color range for excess matrix (needed for circle function)
    valid_excess = excess_matrix[~np.isnan(excess_matrix)]
    if len(valid_excess) > 0:
        excess_max = max(abs(np.min(valid_excess)), abs(np.max(valid_excess)))
    else:
        excess_max = 1e-6
    
    # Create subplot figure with 2x2 layout
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Signed Marginal Effect", "", "Magnitude", "Excess Marginal Effect"),
        horizontal_spacing=0.12,
        vertical_spacing=0.15,
        specs=[[{"type": "scatter"}, {"type": "xy"}],
               [{"type": "scatter"}, {"type": "scatter"}]]  # Three scatter plots + one empty
    )
    
    # Helper function to create circle scatter plot from matrix
    def create_circle_scatter(matrix, hover_data, max_magnitude, use_signed_colors=False):
        x_coords = []
        y_coords = []
        sizes = []
        colors = []
        hover_texts = []
        
        for i in range(64):
            for j in range(64):
                if not np.isnan(matrix[i, j]) and i != j:  # Skip diagonal and NaN
                    x_coords.append(j + 1)  # 1-based x (electrode index)
                    y_coords.append(i + 1)  # 1-based y (electrode index)
                    
                    # Size proportional to magnitude
                    magnitude = abs(matrix[i, j])
                    # Scale size: 0-30 pixel range based on magnitude
                    size = (magnitude / max_magnitude) * 30 if max_magnitude > 0 else 5
                    sizes.append(max(size, 2))  # Minimum size of 2
                    
                    # Color based on sign (if signed) or magnitude
                    if use_signed_colors:
                        colors.append(matrix[i, j])  # Preserve sign for color
                    else:
                        colors.append(magnitude)  # Use magnitude for color
                    
                    hover_texts.append(hover_data[i][j])
        
        return x_coords, y_coords, sizes, colors, hover_texts
    
    # Create circle data for each plot
    signed_x, signed_y, signed_sizes, signed_colors, signed_hover_text = create_circle_scatter(
        signed_matrix, signed_hover, signed_max, use_signed_colors=True
    )
    
    magnitude_x, magnitude_y, magnitude_sizes, magnitude_colors, magnitude_hover_text = create_circle_scatter(
        correct_matrix, correct_hover, shared_max, use_signed_colors=False
    )
    
    excess_x, excess_y, excess_sizes, excess_colors, excess_hover_text = create_circle_scatter(
        excess_matrix, excess_hover, excess_max, use_signed_colors=True
    )
    
    # 1. Add signed marginal effect scatter (top left)
    fig.add_trace(
        go.Scatter(
            x=signed_x,
            y=signed_y,
            mode='markers',
            marker=dict(
                size=signed_sizes,
                color=signed_colors,
                colorscale="RdBu_r",
                cmid=0,
                cmin=-signed_max,
                cmax=signed_max,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Signed Effect<br>(Raw Values)",
                        font=dict(size=10)
                    ),
                    x=0.48,  # Center position
                    y=0.775,  # Top row
                    len=0.35,
                    thickness=12,
                    tickformat=".3f",
                    tickfont=dict(size=9)
                ),
                line=dict(width=1, color='lightgray'),
                opacity=0.8
            ),
            text=signed_hover_text,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ),
        row=1, col=1
    )
    
    # Calculate color range for excess matrix (can be positive or negative)
    valid_excess = excess_matrix[~np.isnan(excess_matrix)]
    if len(valid_excess) > 0:
        excess_max = max(abs(np.min(valid_excess)), abs(np.max(valid_excess)))
    else:
        excess_max = 1e-6
    
    # Add excess marginal effect heatmap (bottom left)
    fig.add_trace(
        go.Heatmap(
            z=excess_matrix,
            colorscale="RdBu_r",  # Red-blue diverging for positive/negative
            zmid=0,  # Center at zero
            zmin=-excess_max,
            zmax=excess_max,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Excess Effect<br>(vs Global Avg)",
                    font=dict(size=10)
                ),
                x=0.6,   # To the right of the bottom left subplot
                y=0.225, # Lower position for bottom row (center of bottom half)
                len=0.35, # Match top colorbar length
                thickness=12,
                tickformat=".3f",
                tickfont=dict(size=9)
            ),
            customdata=excess_hover,
            hovertemplate="%{customdata}<extra></extra>"
        ),
        row=2, col=1
    )
    
    # Add signed marginal effect heatmap (bottom right)
    fig.add_trace(
        go.Heatmap(
            z=signed_matrix,
            colorscale="RdBu_r",  # Red-blue diverging for positive/negative
            zmid=0,  # Center at zero
            zmin=-signed_max,
            zmax=signed_max,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Signed Effect<br>(Raw Values)",
                    font=dict(size=10)
                ),
                x=1.02,  # Far right position
                y=0.225, # Lower position for bottom row
                len=0.35, # Match other colorbars
                thickness=12,
                tickformat=".3f",
                tickfont=dict(size=9)
            ),
            customdata=signed_hover,
            hovertemplate="%{customdata}<extra></extra>"
        ),
        row=2, col=2
    )
    
    # Update layout for both subplots
    fig.update_xaxes(
        title_text="Electrode Index",
        title_font=dict(size=12, color="#333333"),
        range=[-0.5, 63.5],  # Center matrix elements on integer positions
        dtick=8,
        tick0=1,  # Start ticks at 1
        showgrid=False,
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333")
    )
    
    fig.update_yaxes(
        title_text="Electrode Index",
        title_font=dict(size=12, color="#333333"),
        range=[-0.5, 63.5],  # Standard range
        dtick=8,
        tick0=1,  # Start ticks at 1
        showgrid=False,
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333"),
        col=1  # Only show y-axis title on left subplot
    )
    
    # Update overall layout for 2x2 grid
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 16, "color": "#333333", "family": "Arial, sans-serif"},
            "x": 0.5,
            "xanchor": "center",
            "y": 0.95
        },
        width=900,  # Keep width for readability
        height=800,  # Increased height for 2x2 layout
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=100, t=100, b=60)
    )
    
    # Save the plot
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path)
    print(f"   ✅ Saved comparison correlation matrix: {output_path}")


def create_correlation_matrix_circles_comparison(
    correct_pairs: List[Tuple[int, int, float]],
    permuted_pairs: List[Tuple[int, int, float]], 
    title: str,
    output_path: Path
) -> None:
    """
    Create 2x2 circle-based comparison plots with new layout:
    - Top Left: Signed Marginal Effect (circles with size=magnitude, color=sign)
    - Top Right: Empty
    - Bottom Left: Magnitude (circles with size=magnitude, color=magnitude) 
    - Bottom Right: Excess Marginal Effect (circles with size=magnitude, color=excess)
    
    Args:
        correct_pairs: [(electrode_i, electrode_j, effect_value), ...] for correct labels
        permuted_pairs: [(electrode_i, electrode_j, effect_value), ...] for permuted labels
        title: Plot title
        output_path: Where to save HTML file
    """
    from plotly.subplots import make_subplots
    
    # Helper function to create matrix from pairs (reused from heatmap version)
    def create_matrix_from_pairs(pairs, use_signed_values=False):
        matrix_size = 64
        importance_matrix = np.zeros((matrix_size, matrix_size))
        
        for i, j, importance in pairs:
            i_idx = i - 1  # Convert 1-based to 0-based
            j_idx = j - 1  # Convert 1-based to 0-based
            
            if 0 <= i_idx < matrix_size and 0 <= j_idx < matrix_size and i_idx != j_idx:
                if use_signed_values:
                    importance_matrix[i_idx, j_idx] = importance  # Preserve sign
                    importance_matrix[j_idx, i_idx] = importance  # Preserve sign
                else:
                    importance_matrix[i_idx, j_idx] = abs(importance)  # Use magnitude
                    importance_matrix[j_idx, i_idx] = abs(importance)
        
        # Set diagonal to NaN
        np.fill_diagonal(importance_matrix, np.nan)
        return importance_matrix
    
    # Create matrices
    signed_matrix = create_matrix_from_pairs(correct_pairs, use_signed_values=True)
    magnitude_matrix = create_matrix_from_pairs(correct_pairs, use_signed_values=False)
    
    # Calculate excess matrix (difference from global average)
    valid_effects = magnitude_matrix[~np.isnan(magnitude_matrix)]
    global_average = np.mean(valid_effects) if len(valid_effects) > 0 else 0
    excess_matrix = signed_matrix - global_average
    excess_matrix[np.isnan(signed_matrix)] = np.nan
    
    # Calculate color/size ranges
    valid_signed = signed_matrix[~np.isnan(signed_matrix)]
    valid_magnitude = magnitude_matrix[~np.isnan(magnitude_matrix)]
    valid_excess = excess_matrix[~np.isnan(excess_matrix)]
    
    signed_max = max(abs(np.min(valid_signed)), abs(np.max(valid_signed))) if len(valid_signed) > 0 else 1e-6
    magnitude_max = np.max(valid_magnitude) if len(valid_magnitude) > 0 else 1e-6
    excess_max = max(abs(np.min(valid_excess)), abs(np.max(valid_excess))) if len(valid_excess) > 0 else 1e-6
    
    print(f"   📊 Circle plot ranges - Signed: ±{signed_max:.4f}, Magnitude: {magnitude_max:.4f}, Excess: ±{excess_max:.4f}")
    
    # Helper function to create circle scatter data
    def create_circle_scatter(matrix, max_magnitude, use_signed_colors=False):
        x_coords = []
        y_coords = []
        sizes = []
        colors = []
        hover_texts = []
        
        for i in range(64):
            for j in range(64):
                if not np.isnan(matrix[i, j]) and i != j:  # Skip diagonal and NaN
                    x_coords.append(j + 1)  # 1-based x (electrode index)
                    y_coords.append(i + 1)  # 1-based y (electrode index)
                    
                    # Size proportional to magnitude
                    magnitude = abs(matrix[i, j])
                    # Scale size: 2-25 pixel range based on magnitude
                    size = (magnitude / max_magnitude) * 23 + 2 if max_magnitude > 0 else 5
                    sizes.append(size)
                    
                    # Color based on sign (if signed) or magnitude
                    if use_signed_colors:
                        colors.append(matrix[i, j])  # Preserve sign for color
                    else:
                        colors.append(magnitude)  # Use magnitude for color
                    
                    # Create hover text
                    electrode_i = i + 1
                    electrode_j = j + 1
                    value = matrix[i, j]
                    hover_texts.append(f"Electrodes {electrode_i}-{electrode_j}<br>Value: {value:.4f}")
        
        return x_coords, y_coords, sizes, colors, hover_texts
    
    # Create circle data for each plot
    signed_x, signed_y, signed_sizes, signed_colors, signed_hover = create_circle_scatter(
        signed_matrix, signed_max, use_signed_colors=True
    )
    
    magnitude_x, magnitude_y, magnitude_sizes, magnitude_colors, magnitude_hover = create_circle_scatter(
        magnitude_matrix, magnitude_max, use_signed_colors=False
    )
    
    excess_x, excess_y, excess_sizes, excess_colors, excess_hover = create_circle_scatter(
        excess_matrix, excess_max, use_signed_colors=True
    )
    
    # Create subplot figure with 1x2 layout
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Marginal Effect (Amplitude)", "Marginal Effect (Compared to Global Average)"),
        horizontal_spacing=0.12,
        specs=[[{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # 1. Add signed marginal effect scatter (left)
    fig.add_trace(
        go.Scatter(
            x=signed_x,
            y=signed_y,
            mode='markers',
            marker=dict(
                size=signed_sizes,
                color=signed_colors,
                colorscale="RdBu_r",
                cmid=0,
                cmin=-signed_max,
                cmax=signed_max,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Amplitude Effect",
                        font=dict(size=10)
                    ),
                    x=0.25,  # Center under left subplot
                    y=-0.25,  # Further below the plot
                    orientation="h",  # Horizontal colorbar
                    len=0.35,
                    thickness=15,
                    tickformat=".3f",
                    tickfont=dict(size=9)
                ),
                line=dict(width=0.5, color='lightgray'),
                opacity=0.8
            ),
            text=signed_hover,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ),
        row=1, col=1
    )
    
    # 2. Add excess effect scatter (right)
    fig.add_trace(
        go.Scatter(
            x=excess_x,
            y=excess_y,
            mode='markers',
            marker=dict(
                size=excess_sizes,
                color=excess_colors,
                colorscale="RdBu_r",
                cmid=0,
                cmin=-excess_max,
                cmax=excess_max,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Compared to Global Avg",
                        font=dict(size=10)
                    ),
                    x=0.75,  # Center under right subplot
                    y=-0.25,  # Further below the plot
                    orientation="h",  # Horizontal colorbar
                    len=0.35,
                    thickness=15,
                    tickformat=".3f",
                    tickfont=dict(size=9)
                ),
                line=dict(width=0.5, color='lightgray'),
                opacity=0.8
            ),
            text=excess_hover,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ),
        row=1, col=2
    )
    
    # Update layout for 1x2 subplots - make them square, no grid for correlation matrix
    fig.update_xaxes(
        title_text="Electrode Index",
        title_font=dict(size=12, color="#333333"),
        range=[-1, 66],
        dtick=8,
        tick0=1,
        showgrid=False,  # No grid for correlation matrix
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333"),
        row=1, col=1  # Left
    )
    
    fig.update_xaxes(
        title_text="Electrode Index",
        title_font=dict(size=12, color="#333333"),
        range=[-1, 66],
        dtick=8,
        tick0=1,
        showgrid=False,  # No grid for correlation matrix
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333"),
        row=1, col=2  # Right
    )
    
    fig.update_yaxes(
        title_text="Electrode Index",
        title_font=dict(size=12, color="#333333"),
        range=[-1, 66],
        dtick=8,
        tick0=1,
        showgrid=False,  # No grid for correlation matrix
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333"),
        row=1, col=1  # Left
    )
    
    fig.update_yaxes(
        title_text="Electrode Index",
        title_font=dict(size=12, color="#333333"),
        range=[-1, 66],
        dtick=8,
        tick0=1,
        showgrid=False,  # No grid for correlation matrix
        showline=True,
        linecolor="#333333",
        linewidth=1,
        tickfont=dict(size=10, color="#333333"),
        row=1, col=2  # Right
    )
    
    # Update overall layout for 1x2 square subplots
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 16, "color": "#333333", "family": "Arial, sans-serif"},
            "x": 0.5,
            "xanchor": "center",
            "y": 0.95
        },
        width=1200,  # Wider for side-by-side plots
        height=600,   # Square aspect ratio for subplots
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=60, t=100, b=150)  # Extra bottom margin for horizontal colorbars
    )
    
    # Save the plot
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path)
    print(f"   ✅ Saved circle-based correlation matrix: {output_path}")


def create_correlation_matrix_heatmap(
    electrode_pairs: List[Tuple[int, int, float]], 
    title: str,
    output_path: Path
) -> None:
    """
    Create 64x64 symmetric correlation matrix with fixed reconstruction.
    
    Args:
        electrode_pairs: [(electrode_i, electrode_j, effect_value), ...]
        title: Plot title  
        output_path: Where to save HTML file
    """
    # Create 64x64 matrix for ventral electrodes
    matrix_size = 64
    importance_matrix = np.full((matrix_size, matrix_size), np.nan)  # Use NaN for empty cells
    
    # Fill matrix from electrode pairs
    for i, j, importance in electrode_pairs:
        # EXP1 data is 0-based (0-63), so i and j are already 0-based indices
        i_idx = i
        j_idx = j
        
        # Symmetric matrix (both off-diagonal positions) - use magnitude like EXP0
        if 0 <= i_idx < matrix_size and 0 <= j_idx < matrix_size and i_idx != j_idx:
            importance_matrix[i_idx, j_idx] = abs(importance)
            importance_matrix[j_idx, i_idx] = abs(importance)
    
    # Ensure diagonal stays NaN (no self-correlations)
    np.fill_diagonal(importance_matrix, np.nan)
    
    # Calculate color range for consistency (magnitude-based like EXP0)
    abs_max = np.nanmax(importance_matrix) if np.any(~np.isnan(importance_matrix)) else 1e-6
    color_range = [0, abs_max] if abs_max > 0 else [0, 1e-6]
    
    # Create custom hover text matrix showing proper electrode pairs
    hover_matrix = []
    for i in range(64):  # i = row index (y-axis)
        row = []
        for j in range(64):  # j = column index (x-axis)
            if i == j:
                # Diagonal element - show electrode ID
                electrode_id = i + 1  # Convert to 1-based
                row.append(f"Electrode {electrode_id}<br>Self-correlation<br>(not included)")
            elif np.isnan(importance_matrix[i, j]):
                row.append("No data")
            else:
                # Convert 0-based matrix indices to 1-based electrode IDs
                # j = x-axis = first electrode, i = y-axis = second electrode
                electrode_x = j + 1  # x-axis electrode
                electrode_y = i + 1  # y-axis electrode
                row.append(f"Electrodes {electrode_x}-{electrode_y}<br>Marginal Effect: {importance_matrix[i, j]:.4f}")
        hover_matrix.append(row)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=importance_matrix,
        colorscale="Reds",  # Match EXP0 styling - red for magnitude
        zmid=0,
        zmin=color_range[0],
        zmax=color_range[1],
        showscale=True,
        colorbar=dict(
            title=dict(
                text="Marginal Effect Magnitude",
                font=dict(size=10)
            ),
            len=0.5,
            thickness=12,
            tickformat=".3f",
            tickfont=dict(size=9)
        ),
        customdata=hover_matrix,
        hovertemplate="%{customdata}<extra></extra>"
    ))
    
    # Update layout - match EXP0 styling
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 18, "color": "#333333", "family": "Arial, sans-serif"},
            "x": 0.5,
            "xanchor": "center",
            "y": 0.95
        },
        xaxis=dict(
            title={
                "text": "Electrode Index",
                "font": {"size": 14, "color": "#333333"}
            },
            range=[-0.5, 63.5],  # Center matrix elements on integer positions
            dtick=8,
            tick0=1,  # Start ticks at 1
            showgrid=False,
            showline=True,
            linecolor="#333333",
            linewidth=1,
            tickfont={"size": 12, "color": "#333333"}
        ),
        yaxis=dict(
            title={
                "text": "Electrode Index",
                "font": {"size": 14, "color": "#333333"}
            },
            range=[-0.5, 63.5],  # Standard range
            dtick=8,
            tick0=1,  # Start ticks at 1
            showgrid=False,
            showline=True,
            linecolor="#333333",
            linewidth=1,
            tickfont={"size": 12, "color": "#333333"}
        ),
        width=550,  # Match EXP0 compact size
        height=550,  # Match EXP0 compact size
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=60, r=100, t=60, b=60)
    )
    
    # Save the plot
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path)
    print(f"   ✅ Saved correlation matrix: {output_path}")


def electrode_id_to_grid_coords(electrode_id: int) -> Tuple[int, int]:
    """
    Convert electrode ID (1-64) to grid coordinates.
    
    Standard 8x8 grid layout:
    - electrode 1 → (0, 0) bottom-left
    - electrode 9 → (0, 1) 
    - electrode 64 → (7, 7) top-right
    
    Args:
        electrode_id: 1-based electrode ID (1-64)
        
    Returns:
        (col, row) coordinates for 8x8 grid
    """
    if not (1 <= electrode_id <= 64):
        raise ValueError(f"Electrode ID must be 1-64, got {electrode_id}")
    
    # Convert to 0-based index
    idx = electrode_id - 1
    
    # Calculate grid position
    col = idx % 8  # Column (0-7)
    row = idx // 8  # Row (0-7)
    
    return (col, row)
