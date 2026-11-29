"""SKAB Dashboard - Home Page"""

import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="SKAB Anomaly Detection", layout="wide", initial_sidebar_state="expanded")


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_ROOT = BASE_DIR / "artifacts"

@st.cache_data
def load_manifest():
    return pd.read_csv(ARTIFACTS_ROOT / "manifest.csv")

def main():
    st.markdown("# 🚀 SKAB Anomaly Detection System")
    st.markdown("### Portable experimental testing platform for anomaly detection models")
    
    manifest = load_manifest()
    
    st.markdown("## 📋 Project Overview")
    st.markdown("""
    This system evaluates **5 anomaly detection models** on the **SKAB dataset**:
    - **Z-Score Baseline** — Statistical baseline
    - **Isolation Forest** — Ensemble unsupervised learning
    - **One-Class SVM** — Support vector approach
    - **Autoencoder** — Feed-forward neural network
    - **LSTM Autoencoder** — Sequence-based neural network
    
    **Evaluation on 3 threshold strategies** (95th, 97.5th, 99th percentile).
    """)
    
    st.markdown("## 📊 Dataset Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Files", len(manifest))
    with col2:
        total_rows = manifest["n_rows"].sum()
        st.metric("Total Rows", f"{total_rows:,}")
    with col3:
        st.metric("Sensors", 8)
    with col4:
        rate = manifest[manifest["n_rows"] > 0]["n_anomalies"].sum() / manifest["n_rows"].sum()
        st.metric("Anomaly Rate", f"{rate:.2%}")
    
    st.markdown("### File Distribution")
    folder_stats = manifest.groupby("folder").agg({"n_rows": "sum", "file_id": "count"}).rename(columns={"file_id": "n_files"})
    st.dataframe(folder_stats, use_container_width=True)
    
    st.markdown("---")
    st.markdown("## 🧭 Quick Navigation")
    st.markdown("""
    - **📈 Dataset Analysis** — Explore sensor data
    - **🎯 Detection Results** — View model predictions
    - **⚖️ Model Comparison** — Performance leaderboard
    - **📊 Threshold Analysis** — Sensitivity analysis
    - **🛡️ Robustness Analysis** — Noise & contamination
    - **⏱️ Early Warning** — Predictive metrics
    - **🚨 Alert Centre** — Action-mapped alerts
    - **💾 Export Results** — Download data & figures
    """)

if __name__ == "__main__":
    main()