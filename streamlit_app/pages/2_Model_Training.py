"""Train/Retrain Models"""

import streamlit as st
import subprocess
import sys
from pathlib import Path

st.set_page_config(page_title="Model Training", layout="wide")

MODEL_OPTIONS = {
    "zscore": "Z-Score Baseline",
    "isolation_forest": "Isolation Forest",
    "ocsvm": "One-Class SVM",
    "autoencoder": "Autoencoder",
    "lstm_autoencoder": "LSTM Autoencoder",
}

def main():
    st.markdown("# 🎯 Model Training")
    st.markdown("Retrain models with custom configurations")
    
    st.warning("⚠️ Training is computationally expensive. Estimated time: 5-10 minutes for all models.")
    
    st.markdown("---")
    st.markdown("## Select Models to Train")
    
    # Model selection
    cols = st.columns(len(MODEL_OPTIONS))
    selected_models = []
    
    for idx, (model_key, model_name) in enumerate(MODEL_OPTIONS.items()):
        with cols[idx]:
            if st.checkbox(model_name, value=(idx == 0)):
                selected_models.append(model_key)
    
    st.markdown("---")
    st.markdown("## Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        run_robustness = st.checkbox("Include Robustness Testing", value=False)
    
    with col2:
        st.info("Robustness testing (noise + contamination) will add 10-15 minutes.")
    
    st.markdown("---")
    
    if st.button("🚀 Start Training", use_container_width=True, type="primary"):
        if not selected_models:
            st.error("Please select at least one model.")
        else:
            st.markdown("## Training Progress")
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Build command (use the same interpreter running Streamlit, and an
                # absolute script path + explicit cwd so this works regardless of
                # the directory Streamlit was launched from)
                app_dir = Path(__file__).resolve().parent.parent
                cmd = [sys.executable, str(app_dir / "train_all.py"), "--models", ",".join(selected_models)]
                if run_robustness:
                    cmd.append("--robustness")
                
                # Run training
                process = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", cwd=str(app_dir)
                )
                
                # Stream output
                output_area = st.empty()
                output_lines = []
                
                for line in iter(process.stdout.readline, ""):
                    if line:
                        output_lines.append(line.strip())
                        output_area.code("\n".join(output_lines[-20:]))  # Show last 20 lines
                        
                        # Update progress
                        if "Training" in line:
                            progress_bar.progress(min(len(output_lines) / 100, 0.9))
                
                process.wait()
                
                if process.returncode == 0:
                    st.success("✅ Training completed successfully!")
                    progress_bar.progress(1.0)
                    st.balloons()
                else:
                    st.error(f"❌ Training failed with return code {process.returncode}")
            
            except Exception as e:
                st.error(f"Error: {e}")

if __name__ == "__main__":
    main()