"""Sidebar utilities"""

from pathlib import Path

import pandas as pd
import streamlit as st

# ============================================================================
# PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"


# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data
def load_manifest():
    return pd.read_csv(ARTIFACTS_ROOT / "manifest.csv")


@st.cache_data
def load_tech_results():
    return pd.read_csv(ARTIFACTS_ROOT / "results" / "technical_metrics.csv")


# ============================================================================
# SIDEBAR
# ============================================================================

def render_sidebar():
    """Render common sidebar controls and synchronize session state."""

    # ----------------------------------------------------------------------
    # Initialize session state
    # ----------------------------------------------------------------------
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = None

    if "selected_file_id" not in st.session_state:
        st.session_state.selected_file_id = None

    if "selected_threshold" not in st.session_state:
        st.session_state.selected_threshold = None

    st.sidebar.markdown("## ⚙️ Controls")

    manifest = load_manifest()
    tech_results = load_tech_results()

    # ----------------------------------------------------------------------
    # Model selector
    # ----------------------------------------------------------------------
    models = sorted(tech_results["model"].unique())

    if st.session_state.selected_model not in models:
        st.session_state.selected_model = models[0]

    st.session_state.selected_model = st.sidebar.selectbox(
        "Model",
        models,
        index=models.index(st.session_state.selected_model),
    )

    # ----------------------------------------------------------------------
    # File selector
    # ----------------------------------------------------------------------
    test_files = (
        manifest[manifest["folder"] != "anomaly-free"]
        .sort_values("file_id")
    )

    file_options = [
        f"{row['folder']}_{row['file_id']}"
        for _, row in test_files.iterrows()
    ]

    if file_options:
        if st.session_state.selected_file_id not in file_options:
            st.session_state.selected_file_id = file_options[0]

        st.session_state.selected_file_id = st.sidebar.selectbox(
            "Test File",
            file_options,
            index=file_options.index(st.session_state.selected_file_id),
        )

    # ----------------------------------------------------------------------
    # Threshold selector
    # ----------------------------------------------------------------------
    thresholds = sorted(tech_results["threshold_pct"].unique())

    if st.session_state.selected_threshold not in thresholds:
        # Default to 97.5 if available, otherwise first threshold
        st.session_state.selected_threshold = (
            97.5 if 97.5 in thresholds else thresholds[0]
        )

    st.session_state.selected_threshold = st.sidebar.selectbox(
        "Threshold Percentile",
        thresholds,
        index=thresholds.index(st.session_state.selected_threshold),
    )