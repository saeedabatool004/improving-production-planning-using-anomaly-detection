"""Early Warning & Planning Metrics"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.sidebar import render_sidebar, load_tech_results

from streamlit_app.config import ARTIFACTS_ROOT

st.set_page_config(page_title="Early Warning Analysis", layout="wide")

@st.cache_data
def load_planning_results():
    return pd.read_csv(ARTIFACTS_ROOT / "results" / "planning_metrics.csv")

def main():
    st.markdown("# ⏱️ Early Warning Analysis")
    st.markdown("Model performance on planning metrics: early warning horizon, latency, false alarms")
    
    render_sidebar()
    
    planning_df = load_planning_results()
    
    st.markdown("---")
    
    model = st.session_state.selected_model
    model_data = planning_df[planning_df["model"] == model]
    
    if model_data.empty:
        st.error(f"No planning data for {model}")
        return
    
    # Summary stats
    col1, col2, col3 = st.columns(3)
    
    with col1:
        mean_early = model_data["early_warning_min"].mean()
        st.metric("Avg Early Warning (min)", f"{mean_early:.1f}" if not pd.isna(mean_early) else "N/A")
    
    with col2:
        mean_latency = model_data["latency_min"].mean()
        st.metric("Avg Latency (min)", f"{mean_latency:.1f}" if not pd.isna(mean_latency) else "N/A")
    
    with col3:
        mean_far = model_data["false_alarm_rate"].mean()
        st.metric("Avg False Alarm Rate", f"{mean_far:.2%}")
    
    st.markdown("---")
    st.markdown("### Per-File Results")
    
    display_df = model_data[[
        "file_id", "threshold_pct", "early_warning_min", "latency_min", "false_alarm_rate"
    ]].sort_values("file_id")
    
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            "file_id": "File",
            "threshold_pct": "Threshold %",
            "early_warning_min": st.column_config.NumberColumn("Early Warning (min)", format="%.1f"),
            "latency_min": st.column_config.NumberColumn("Latency (min)", format="%.1f"),
            "false_alarm_rate": st.column_config.NumberColumn("False Alarm Rate", format="%.2%"),
        }
    )

if __name__ == "__main__":
    main()