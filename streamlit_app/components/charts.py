"""Plotting and visualization functions"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def plot_sensor_timeseries(df, sensor_cols, anomaly_col=None, height=400):
    """Plot sensor values over time with optional anomaly overlay."""
    fig = go.Figure()
    
    for sensor in sensor_cols:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[sensor],
            mode='lines', name=sensor,
            line=dict(width=1)
        ))
    
    if anomaly_col and anomaly_col in df.columns:
        anomaly_mask = df[anomaly_col] == 1
        if anomaly_mask.any():
            fig.add_vrect(
                x0=df[anomaly_mask].index.min(),
                x1=df[anomaly_mask].index.max(),
                fillcolor="red", opacity=0.2, layer="below",
                annotation_text="Anomaly Region", annotation_position="top left"
            )
    
    fig.update_layout(
        title="Sensor Time Series", height=height, hovermode='x unified',
        xaxis_title="Time", yaxis_title="Value"
    )
    return fig


def plot_scores_with_threshold(scores, threshold, y_true, timestamps, height=400):
    """Plot anomaly scores with threshold and true anomalies."""
    fig = go.Figure()
    
    # Anomaly scores
    fig.add_trace(go.Scatter(
        x=timestamps, y=scores,
        mode='lines', name='Anomaly Score',
        line=dict(color='blue', width=2)
    ))
    
    # Threshold line
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", 
                  annotation_text=f"Threshold: {threshold:.3f}")
    
    # True anomalies background
    anomaly_mask = y_true == 1
    if anomaly_mask.any():
        fig.add_vrect(
            x0=timestamps[anomaly_mask].min(),
            x1=timestamps[anomaly_mask].max(),
            fillcolor="orange", opacity=0.2, layer="below",
            annotation_text="True Anomaly", annotation_position="top left"
        )
    
    fig.update_layout(
        title="Anomaly Scores vs Threshold", height=height, hovermode='x unified',
        xaxis_title="Time", yaxis_title="Score"
    )
    return fig


def plot_metric_comparison(results_df, metric, group_by="model"):
    """Bar chart comparing metric across models or files."""
    data = results_df.groupby(group_by)[metric].mean().sort_values(ascending=False)
    
    fig = px.bar(
        x=data.index, y=data.values,
        labels={"x": group_by.title(), "y": metric.title()},
        title=f"{metric.title()} by {group_by.title()}",
        height=400
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_precision_recall(results_df, model_name):
    """Precision-Recall curve for threshold analysis."""
    model_data = results_df[results_df["model"] == model_name].sort_values("threshold_pct")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=model_data["recall"], y=model_data["precision"],
        mode='lines+markers', name='PR Curve',
        hovertext=[f"Threshold: {pct}%" for pct in model_data["threshold_pct"]]
    ))
    
    fig.update_layout(
        title=f"Precision-Recall Curve: {model_name}",
        xaxis_title="Recall", yaxis_title="Precision",
        height=400
    )
    return fig


def plot_heatmap(data, title="Heatmap"):
    """Plot correlation or metric heatmap."""
    fig = px.imshow(
        data,
        labels=dict(x="Model", y="Threshold", color="F1 Score"),
        title=title,
        color_continuous_scale="RdYlGn",
        aspect="auto",
        height=500
    )
    return fig