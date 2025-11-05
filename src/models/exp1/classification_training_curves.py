"""
Training Curves Visualization for Classification Models - EXP1

Generates Plotly-based training analysis dashboards from epoch metrics CSV files.
Follows established project patterns for professional visualizations.

Author: kag
Created: 2025-01-17
Based on: src/models/exp0/classification_training_curves.py and src/visualization/professional_theme.py
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

from src.visualization.professional_theme import ProfessionalTheme


def generate_training_curves_dashboard(csv_path, output_dir=None, experiment_name=None):
    """
    Generate comprehensive training curves dashboard from epoch metrics CSV.
    
    Args:
        csv_path (str/Path): Path to epoch_metrics.csv file
        output_dir (str/Path, optional): Output directory for HTML dashboard
        experiment_name (str, optional): Experiment name for titles
        
    Returns:
        str: Path to generated HTML dashboard
    """
    # Load and validate data
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Empty CSV file: {csv_path}")
    
    # Set defaults
    if output_dir is None:
        output_dir = csv_path.parent
    else:
        output_dir = Path(output_dir)
    
    if experiment_name is None:
        experiment_name = csv_path.stem.replace('_epoch_metrics', '')
    
    # Create professional dashboard with 2x3 grid
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Loss Curves (Train vs Test)",
            "F1-Macro Learning Progression", 
            "Learning Rate Schedule",
            "Accuracy vs F1-Weighted Comparison",
            "Classification Metrics Overview",
            "Training Stability Analysis"
        ],
        vertical_spacing=ProfessionalTheme.LAYOUT["subplot_spacing"]["vertical"],
        horizontal_spacing=ProfessionalTheme.LAYOUT["subplot_spacing"]["horizontal"],
    )
    
    # Professional styling from theme
    train_style = ProfessionalTheme.get_line_style("accent_blue")
    test_style = ProfessionalTheme.get_line_style("accent_green") 
    validation_style = ProfessionalTheme.get_line_style("accent_purple")
    
    # Panel 1: Loss Curves (Primary Analysis)
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["train_loss"],
            name="Training Loss",
            line=train_style,
            hovertemplate="Epoch: %{x}<br>Train Loss: %{y:.4f}<extra></extra>",
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_loss"],
            name="Test Loss",
            line=test_style,
            hovertemplate="Epoch: %{x}<br>Test Loss: %{y:.4f}<extra></extra>",
        ),
        row=1, col=1
    )
    
    # Panel 2: F1-Macro Learning (Core Classification Metric)
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["train_f1"],
            name="Train F1-Score",
            line=train_style,
            hovertemplate="Epoch: %{x}<br>Train F1: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_f1_macro"],
            name="Test F1-Macro",
            line=test_style,
            hovertemplate="Epoch: %{x}<br>Test F1-Macro: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2
    )
    
    # Panel 3: Learning Rate Schedule
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["learning_rate"],
            name="Learning Rate",
            line=dict(color="#FF6B35", width=2),
            hovertemplate="Epoch: %{x}<br>LR: %{y:.2e}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=3
    )
    
    # Panel 4: Accuracy vs F1-Weighted Comparison
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_accuracy"],
            name="Test Accuracy",
            line=dict(color="#2E8B57", width=2),
            hovertemplate="Epoch: %{x}<br>Accuracy: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_f1_weighted"],
            name="Test F1-Weighted",
            line=dict(color="#4169E1", width=2),
            hovertemplate="Epoch: %{x}<br>F1-Weighted: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=2, col=1
    )
    
    # Panel 5: Multi-metric Classification Overview
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_precision_macro"],
            name="Precision",
            line=dict(color="#DC143C", width=2),
            hovertemplate="Epoch: %{x}<br>Precision: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_recall_macro"],
            name="Recall", 
            line=dict(color="#8A2BE2", width=2),
            hovertemplate="Epoch: %{x}<br>Recall: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(
            x=df["epoch"], y=df["test_balanced_accuracy"],
            name="Balanced Accuracy",
            line=dict(color="#FF8C00", width=2),
            hovertemplate="Epoch: %{x}<br>Bal. Acc: %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=2, col=2
    )
    
    # Panel 6: Training Stability (Loss Gradient Analysis)
    if len(df) > 1:
        train_loss_gradient = df["train_loss"].diff().abs()
        test_loss_gradient = df["test_loss"].diff().abs()
        
        fig.add_trace(
            go.Scatter(
                x=df["epoch"][1:], y=train_loss_gradient[1:],
                name="Train Loss Stability",
                line=dict(color="#556B2F", width=2),
                hovertemplate="Epoch: %{x}<br>Loss Change: %{y:.4f}<extra></extra>",
                showlegend=False,
            ),
            row=2, col=3
        )
        fig.add_trace(
            go.Scatter(
                x=df["epoch"][1:], y=test_loss_gradient[1:],
                name="Test Loss Stability",
                line=dict(color="#B22222", width=2),
                hovertemplate="Epoch: %{x}<br>Loss Change: %{y:.4f}<extra></extra>",
                showlegend=False,
            ),
            row=2, col=3
        )
    
    # Apply professional layout and styling
    title_text = f"Training Analysis Dashboard: {experiment_name} (HG-C)<br><sub>Correlation-Based Classification Learning • {len(df)} Epochs</sub>"
    layout_config = ProfessionalTheme.get_figure_layout(
        title=title_text,
        width=1400,
        height=800,
        legend={"x": 1.02, "y": 0.98}
    )
    fig.update_layout(**layout_config)
    
    # Customize axes labels
    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=2) 
    fig.update_xaxes(title_text="Epoch", row=2, col=3)
    
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="F1 Score", row=1, col=2)
    fig.update_yaxes(title_text="Learning Rate", type="log", row=1, col=3)
    fig.update_yaxes(title_text="Score", row=2, col=1)
    fig.update_yaxes(title_text="Score", row=2, col=2)
    fig.update_yaxes(title_text="Loss Change", row=2, col=3)
    
    # Generate output with compression
    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_dir / f"{experiment_name}_training_dashboard.html.gz"
    
    # Save compressed HTML dashboard
    import gzip
    
    # Generate HTML content
    html_content = fig.to_html(
        include_plotlyjs="cdn",
        config={"displayModeBar": True, "toImageButtonOptions": {"format": "png", "scale": 2}}
    )
    
    # Write compressed HTML
    with gzip.open(str(dashboard_path), 'wt', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"🎯 Generated HG-C training dashboard: {dashboard_path}")
    print(f"   📊 {len(df)} epochs of correlation-based learning curves visualized")
    
    return str(dashboard_path)


def generate_compact_learning_summary(csv_path, output_dir=None, experiment_name=None):
    """
    Generate a compact single-panel learning summary for quick analysis.
    
    Args:
        csv_path (str/Path): Path to epoch_metrics.csv file
        output_dir (str/Path, optional): Output directory for HTML file
        experiment_name (str, optional): Experiment name for titles
        
    Returns:
        str: Path to generated HTML summary
    """
    # Load data
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    
    # Set defaults
    if output_dir is None:
        output_dir = csv_path.parent
    else:
        output_dir = Path(output_dir)
    
    if experiment_name is None:
        experiment_name = csv_path.stem.replace('_epoch_metrics', '')
    
    # Create single compact figure
    fig = go.Figure()
    
    # Add key metrics
    fig.add_trace(go.Scatter(
        x=df["epoch"], y=df["test_f1_macro"],
        name="Test F1-Macro",
        line=dict(color="#1f77b4", width=3),
        hovertemplate="Epoch: %{x}<br>F1-Macro: %{y:.4f}<extra></extra>",
    ))
    
    fig.add_trace(go.Scatter(
        x=df["epoch"], y=df["test_accuracy"],
        name="Test Accuracy", 
        line=dict(color="#ff7f0e", width=3),
        hovertemplate="Epoch: %{x}<br>Accuracy: %{y:.4f}<extra></extra>",
    ))
    
    # Apply professional styling
    title_text = f"HG-C Learning Summary: {experiment_name}<br><sub>Correlation Features • Best F1: {df['test_f1_macro'].max():.3f}</sub>"
    layout_config = ProfessionalTheme.get_figure_layout(
        title=title_text,
        width=800,
        height=500,
        legend={"x": 0.02, "y": 0.98}
    )
    fig.update_layout(**layout_config)
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Score")
    
    # Generate output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{experiment_name}_learning_summary.html"
    
    fig.write_html(
        str(summary_path),
        include_plotlyjs="cdn",
        config={"displayModeBar": True, "toImageButtonOptions": {"format": "png", "scale": 2}}
    )
    
    print(f"📈 Generated HG-C learning summary: {summary_path}")
    
    return str(summary_path)
