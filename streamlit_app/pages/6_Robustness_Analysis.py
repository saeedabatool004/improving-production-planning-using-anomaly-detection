"""Robustness to Noise & Contamination"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.sidebar import render_sidebar, load_tech_results

from streamlit_app.config import ARTIFACTS_ROOT

st.set_page_config(page_title="Robustness Analysis", layout="wide")

@st.cache_data
def load_robustness_results():
    path = ARTIFACTS_ROOT / "results" / "robustness_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

def main():
    st.markdown("# 🛡️ Robustness Analysis")
    st.markdown("Model performance under noise and training contamination")
    
    render_sidebar()
    
    robustness_df = load_robustness_results()
    
    if robustness_df is None or robustness_df.empty:
        st.warning("⚠️ Robustness metrics not available. Run training with --robustness flag.")
        return
    
    st.markdown("---")
    
    model = st.session_state.selected_model
    model_data = robustness_df[robustness_df["model"] == model]
    
    if model_data.empty:
        st.error(f"No robustness data for {model}")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Noise Robustness")
        noise_data = model_data.get("noise_level") is not None
        if "noise_level" in model_data.columns:
            noise_df = model_data.groupby("noise_level")[["precision", "recall", "f1"]].mean()
            st.dataframe(noise_df, use_container_width=True)
        else:
            st.info("No noise robustness data")
    
    with col2:
        st.markdown("### Contamination Robustness")
        if "contamination_level" in model_data.columns:
            contam_df = model_data.groupby("contamination_level")[["precision", "recall", "f1"]].mean()
            st.dataframe(contam_df, use_container_width=True)
        else:
            st.info("No contamination robustness data")

if __name__ == "__main__":
    main()