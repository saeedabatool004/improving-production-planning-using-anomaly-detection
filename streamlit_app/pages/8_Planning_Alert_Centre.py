"""Action-Mapped Alert Centre"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from components.sidebar import render_sidebar, load_manifest

from streamlit_app.config import ARTIFACTS_ROOT

st.set_page_config(page_title="Planning Alert Centre", layout="wide")

@st.cache_data
def load_scores(model, file_id):
    return pd.read_csv(ARTIFACTS_ROOT / "scores" / model / f"{file_id}.csv")

ALERT_BANDS = {
    "🟢 Green": (0.0, 0.5),
    "🟡 Yellow": (0.5, 0.7),
    "🟠 Orange": (0.7, 0.9),
    "🔴 Red": (0.9, 1.0),
}

ALERT_ACTIONS = {
    "🟢 Green": "Monitor — Continue normal operations",
    "🟡 Yellow": "Log & Watch — Monitor closely, log events",
    "🟠 Orange": "Review — Prepare for expediting or inspection",
    "🔴 Red": "Escalate — Notify planning supervisor immediately",
}

def main():
    st.markdown("# 🚨 Planning Alert Centre")
    st.markdown("Translate anomaly scores into actionable alerts with colour-coded recommendations")
    
    render_sidebar()
    manifest = load_manifest()
    
    st.markdown("---")
    
    model = st.session_state.selected_model
    file_id = st.session_state.selected_file_id
    
    # Load scores
    scores_df = load_scores(model, file_id)
    scores = scores_df["score"].values
    
    # Normalize to [0, 1]
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    
    st.markdown(f"### Model: {model} | File: {file_id}")
    
    # Show distribution
    col1, col2 = st.columns([2, 1])
    
    with col1:
        import plotly.express as px
        fig = px.histogram(scores_norm, nbins=50, title="Anomaly Score Distribution", height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Score Statistics")
        st.metric("Min", f"{scores_norm.min():.3f}")
        st.metric("Mean", f"{scores_norm.mean():.3f}")
        st.metric("Max", f"{scores_norm.max():.3f}")
    
    st.markdown("---")
    st.markdown("### Alert Band Configuration")
    
    # Allow customization of bands
    st.markdown("**Adjust the thresholds that define each alert level:**")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        yellow_threshold = st.number_input("Yellow Threshold", 0.0, 1.0, 0.5, 0.01)
    with col2:
        orange_threshold = st.number_input("Orange Threshold", 0.0, 1.0, 0.7, 0.01)
    with col3:
        red_threshold = st.number_input("Red Threshold", 0.0, 1.0, 0.9, 0.01)
    
    st.markdown("---")
    st.markdown("### Alert Levels & Actions")
    
    # Show examples at each level
    for i, (alert_name, action) in enumerate(ALERT_ACTIONS.items()):
        col_left, col_right = st.columns([1, 4])
        
        with col_left:
            st.markdown(f"#### {alert_name}")
        
        with col_right:
            st.info(f"**Action:** {action}")
    
    st.markdown("---")
    st.markdown("### Real-Time Alert Summary")
    
    # Count alerts at each level
    green = (scores_norm < yellow_threshold).sum()
    yellow = ((scores_norm >= yellow_threshold) & (scores_norm < orange_threshold)).sum()
    orange = ((scores_norm >= orange_threshold) & (scores_norm < red_threshold)).sum()
    red = (scores_norm >= red_threshold).sum()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🟢 Green", green)
    with col2:
        st.metric("🟡 Yellow", yellow)
    with col3:
        st.metric("🟠 Orange", orange)
    with col4:
        st.metric("🔴 Red", red)

if __name__ == "__main__":
    main()