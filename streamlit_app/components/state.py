"""Streamlit session state management"""

import streamlit as st

def init_session_state():
    """Initialize default session state."""
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "zscore"
    if "selected_file_id" not in st.session_state:
        st.session_state.selected_file_id = None
    if "selected_threshold" not in st.session_state:
        st.session_state.selected_threshold = 97.5

init_session_state()