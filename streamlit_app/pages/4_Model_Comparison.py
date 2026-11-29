"""Model Performance Leaderboard"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.charts import plot_metric_comparison
from components.sidebar import render_sidebar, load_tech_results
from streamlit_app.config import ARTIFACTS_ROOT

st.set_page_config(page_title="Model Comparison", layout="wide")

@st.cache_data
def load_tech_results():
    return pd.read_csv(ARTIFACTS_ROOT / "results" / "technical_metrics.csv")

def main():
    st.markdown("# ⚖️ Model Comparison")
    st.markdown("Compare all models across metrics and thresholds")
    
    render_sidebar()
    
    tech_results = load_tech_results()
    
    st.markdown("---")
    
    # Metric selection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        metric = st.selectbox(
            "Select Metric",
            ["precision", "recall", "f1", "roc_auc", "pr_auc"],
            format_func=lambda x: x.upper().replace("_", "-")
        )
    
    with col2:
        threshold_pct = st.selectbox("Threshold", tech_results["threshold_pct"].unique())
    
    st.markdown("---")
    
    # Filter data
    filtered = tech_results[tech_results["threshold_pct"] == threshold_pct]
    
    # Aggregate by model
    agg_data = filtered.groupby("model")[metric].mean().sort_values(ascending=False)
    
    st.markdown(f"### {metric.upper()} by Model (Threshold: {threshold_pct}%)")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = plot_metric_comparison(filtered, metric, "model")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Rankings")
        for rank, (model, value) in enumerate(agg_data.items(), 1):
            st.write(f"**{rank}. {model}**: {value:.4f}")
    
    st.markdown("---")
    st.markdown("### Detailed Results Table")
    
    display_df = filtered[[
        "model", "file_id", "precision", "recall", "f1", "roc_auc", "pr_auc"
    ]].sort_values("f1", ascending=False)
    
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            "model": "Model",
            "file_id": "File",
            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
            "f1": st.column_config.NumberColumn("F1", format="%.3f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
        }
    )

if __name__ == "__main__":
    main()