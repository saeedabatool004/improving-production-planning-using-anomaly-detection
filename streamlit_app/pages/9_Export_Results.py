"""Export Figures, Tables, and Summary Reports"""

import streamlit as st
import pandas as pd
from pathlib import Path
import io
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.sidebar import render_sidebar, load_tech_results

from streamlit_app.config import ARTIFACTS_ROOT

st.set_page_config(page_title="Export Results", layout="wide")

@st.cache_data
def load_tech_results():
    return pd.read_csv(ARTIFACTS_ROOT / "results" / "technical_metrics.csv")

@st.cache_data
def load_planning_results():
    return pd.read_csv(ARTIFACTS_ROOT / "results" / "planning_metrics.csv")

@st.cache_data
def load_manifest():
    return pd.read_csv(ARTIFACTS_ROOT / "manifest.csv")

def main():
    st.markdown("# 💾 Export Results")
    st.markdown("Download tables, figures, and summary reports for your dissertation")
    
    render_sidebar()
    
    st.markdown("---")
    st.markdown("## Available Exports")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Tables")
        
        tech_df = load_tech_results()
        planning_df = load_planning_results()
        manifest_df = load_manifest()
        
        # Technical metrics CSV
        csv_tech = tech_df.to_csv(index=False)
        st.download_button(
            label="📊 Download Technical Metrics (CSV)",
            data=csv_tech,
            file_name="technical_metrics.csv",
            mime="text/csv"
        )
        
        # Planning metrics CSV
        csv_plan = planning_df.to_csv(index=False)
        st.download_button(
            label="⏱️ Download Planning Metrics (CSV)",
            data=csv_plan,
            file_name="planning_metrics.csv",
            mime="text/csv"
        )
        
        # Manifest CSV
        csv_manifest = manifest_df.to_csv(index=False)
        st.download_button(
            label="📋 Download Manifest (CSV)",
            data=csv_manifest,
            file_name="manifest.csv",
            mime="text/csv"
        )
    
    with col2:
        st.markdown("### Summary Statistics")
        
        # Model comparison summary
        st.markdown("#### Model Performance Summary (F1 @ 97.5%)")
        
        summary = tech_df[tech_df["threshold_pct"] == 97.5].groupby("model")[[
            "precision", "recall", "f1", "roc_auc", "pr_auc"
        ]].mean().sort_values("f1", ascending=False)
        
        st.dataframe(summary.round(4), use_container_width=True)
        
        # Download summary
        csv_summary = summary.to_csv()
        st.download_button(
            label="📈 Download Summary (CSV)",
            data=csv_summary,
            file_name="summary_stats.csv",
            mime="text/csv"
        )
    
    st.markdown("---")
    st.markdown("## Export All Artifacts")
    
    st.info("""
    All training artifacts are saved in the `artifacts/` folder:
    - `manifest.csv` — Dataset metadata
    - `results/technical_metrics.csv` — Model performance
    - `results/planning_metrics.csv` — Planning metrics
    - `scores/` — Per-file anomaly scores for each model
    - `models/` — Trained model files
    - `scalers/` — Fitted StandardScaler
    """)
    
    if st.button("📂 Open Artifacts Folder", use_container_width=True):
        st.write("Artifacts are located at: `./artifacts/`")

if __name__ == "__main__":
    main()