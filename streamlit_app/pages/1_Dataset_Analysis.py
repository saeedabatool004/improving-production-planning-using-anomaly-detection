"""Dataset Exploration & EDA"""

import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.charts import plot_sensor_timeseries, plot_heatmap
from components.sidebar import render_sidebar, load_manifest
from streamlit_app.config import DATA_ROOT, FEATURE_COLS

st.set_page_config(page_title="Dataset Analysis", layout="wide")

@st.cache_data
def load_skab_file(folder, file_id):
    """Load and cache SKAB CSV file."""
    if folder == "anomaly-free":
        path = DATA_ROOT / "anomaly-free" / "anomaly-free.csv"
    else:
        path = DATA_ROOT / folder / f"{file_id}.csv"
    
    df = pd.read_csv(path, sep=";")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.set_index("datetime", inplace=True)
    
    if "anomaly" not in df.columns:
        df["anomaly"] = 0
    if "changepoint" not in df.columns:
        df["changepoint"] = 0
        
    return df

def main():
    st.markdown("# 📈 Dataset Analysis")
    st.markdown("Explore sensor data, distributions, and anomaly patterns")
    
    render_sidebar()
    manifest = load_manifest()
    
    st.markdown("---")
    
    # File selector
    col1, col2 = st.columns([3, 1])
    with col1:
        selected_file = st.selectbox("Select File", [f"{r['folder']}_{r['file_id']}" for _, r in manifest.iterrows()])
    
    # Parse selection
    folder, file_id = selected_file.split("_", 1) if "_" in selected_file else ("anomaly-free", selected_file)
    df = load_skab_file(folder, file_id)
    
    # File info
    file_info = manifest[(manifest["folder"] == folder) & (manifest["file_id"] == file_id)]
    if not file_info.empty:
        st.markdown(f"### File: {selected_file}")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Rows", len(df))
        with col2:
            st.metric("Anomalies", int(file_info["n_anomalies"].values[0]))
        with col3:
            st.metric("Anomaly Rate", f"{file_info['anomaly_rate'].values[0]:.2%}")
        with col4:
            st.metric("Sensors", len(FEATURE_COLS))
    
    st.markdown("---")
    
    # Sensor selection
    selected_sensors = st.multiselect("Select Sensors to Plot", FEATURE_COLS, default=FEATURE_COLS[:3])
    
    if selected_sensors:
        # Time series plot
        st.markdown("### Time Series")
        fig = plot_sensor_timeseries(df, selected_sensors, anomaly_col="anomaly")
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistics
        st.markdown("### Sensor Statistics")
        stats = df[selected_sensors].describe()
        st.dataframe(stats, use_container_width=True)
        
        # Correlation heatmap
        st.markdown("### Correlation Matrix")
        corr = df[selected_sensors].corr()
        fig = px.imshow(corr, labels=dict(color="Correlation"), aspect="auto", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### Anomaly Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        anomaly_counts = df["anomaly"].value_counts()
        normal_count = anomaly_counts.get(0, 0)
        anomaly_count = anomaly_counts.get(1, 0)
        fig = px.pie(
            values=[normal_count, anomaly_count],
            names=["Normal", "Anomaly"],
            title="Normal vs Anomaly",
            hole=0.3
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Anomaly gaps
        anomaly_indices = df[df["anomaly"] == 1].index
        if len(anomaly_indices) > 1:
            gaps = pd.Series(anomaly_indices).diff().dt.total_seconds() / 60  # minutes
            fig = px.histogram(gaps, nbins=30, title="Gap Between Anomalies (minutes)", height=400)
            st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()