"""Threshold Sensitivity Analysis"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.charts import plot_precision_recall
from components.sidebar import render_sidebar, load_tech_results
from streamlit_app.config import ARTIFACTS_ROOT

st.set_page_config(page_title="Threshold Analysis", layout="wide")

@st.cache_data
def load_tech_results():
    return pd.read_csv(ARTIFACTS_ROOT / "results" / "technical_metrics.csv")

def main():
    st.markdown("# 📊 Threshold Analysis")
    st.markdown("Sensitivity analysis: how threshold choice affects performance")
    
    render_sidebar()
    
    tech_results = load_tech_results()
    
    st.markdown("---")
    
    model = st.session_state.selected_model
    
    st.markdown(f"### {model.title()}")
    
    # Filter to this model
    model_data = tech_results[tech_results["model"] == model]
    
    # Aggregate across files
    threshold_summary = model_data.groupby("threshold_pct")[[
        "precision", "recall", "f1", "roc_auc", "pr_auc"
    ]].mean()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("#### Metric Trends by Threshold")
        fig = plot_precision_recall(model_data, model)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Summary Table")
        st.dataframe(
            threshold_summary.round(3),
            use_container_width=True,
            column_config={
                "precision": st.column_config.NumberColumn(format="%.3f"),
                "recall": st.column_config.NumberColumn(format="%.3f"),
                "f1": st.column_config.NumberColumn(format="%.3f"),
                "roc_auc": st.column_config.NumberColumn(format="%.3f"),
                "pr_auc": st.column_config.NumberColumn(format="%.3f"),
            }
        )
    
    st.markdown("---")
    st.markdown("#### Per-File Results")
    
    file_results = model_data[[
        "file_id", "threshold_pct", "precision", "recall", "f1"
    ]].sort_values(["threshold_pct", "f1"], ascending=[True, False])
    
    st.dataframe(file_results, use_container_width=True)

if __name__ == "__main__":
    main()