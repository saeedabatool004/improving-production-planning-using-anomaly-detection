import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle
from datetime import datetime
import sys

# Reconfigure stdout/stderr to support utf-8 on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Add project root to sys.path to resolve 'streamlit_app' imports when run from inside the folder
current_dir = Path(__file__).resolve().parent
if current_dir.name == "streamlit_app":
    if str(current_dir.parent) not in sys.path:
        sys.path.insert(0, str(current_dir.parent))

else:
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))


from streamlit_app.config import (
    DATA_ROOT, ARTIFACTS_ROOT, FEATURE_COLS, WINDOW_SIZE, STRIDE,
    THRESHOLD_PERCENTILES, MODEL_PARAMS, CONTAMINATION_LEVELS, RANDOM_SEED
)
from streamlit_app.pipeline import (
    load_skab_dataset, build_manifest, fit_scaler, apply_scaler,
    create_windows, window_scores_to_timestep_scores,
    ZScoreBaseline, IsolationForestModel, OCSVMModel, AutoencoderModel, LSTMAutoencoderModel,
    compute_classification_metrics, compute_roc_auc, compute_pr_auc,
    percentile_threshold, apply_threshold,
    early_warning_horizon, detection_latency, false_alarm_rate,
    run_noise_robustness, run_contamination_robustness
)

# Model registry
MODEL_REGISTRY = {
    "zscore": ZScoreBaseline,
    "isolation_forest": IsolationForestModel,
    "ocsvm": OCSVMModel,
    "autoencoder": AutoencoderModel,
    "lstm_autoencoder": LSTMAutoencoderModel,
}


def get_train_test_split(skab_dict, manifest):
    """Train = anomaly-free.csv, Test = all other files."""
    train_df = skab_dict["anomaly-free"]["anomaly-free"]
    
    test_dict = {}
    for folder in ["other", "valve1", "valve2"]:
        if folder in skab_dict:
            for file_id, df in skab_dict[folder].items():
                test_dict[f"{folder}_{file_id}"] = df
    
    return train_df, test_dict


def prepare_model_input(X, model_name, window_size=WINDOW_SIZE, stride=STRIDE):
    """Format input for model (windowed for LSTM, flat for others)."""
    if model_name == "lstm_autoencoder":
        return create_windows(X, window_size, stride)
    else:
        return X


def main(run_robustness=False, selected_models=None):
    print("="*80)
    print("SKAB ANOMALY DETECTION - PART 1: COMPLETE TRAINING PIPELINE")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # ========================================================================
    # [1/6] LOAD DATASET
    # ========================================================================
    print("\n[1/6] Loading SKAB dataset...")
    skab_dict = load_skab_dataset(DATA_ROOT)
    print(f"  [OK] Loaded {sum(len(v) for v in skab_dict.values())} files")
    
    # ========================================================================
    # [2/6] BUILD MANIFEST
    # ========================================================================
    print("\n[2/6] Building manifest...")
    manifest = build_manifest(skab_dict)
    print(f"  [OK] {len(manifest)} files catalogued")
    print(f"\n{manifest.head(10)}\n")
    
    # ========================================================================
    # [3/6] TRAIN/TEST SPLIT
    # ========================================================================
    print("[3/6] Preparing train/test split...")
    train_df, test_dict = get_train_test_split(skab_dict, manifest)
    print(f"  [OK] Train: {len(train_df)} rows (anomaly-free.csv)")
    print(f"  [OK] Test: {len(test_dict)} files")
    
    # ========================================================================
    # [4/6] FIT SCALER
    # ========================================================================
    print("\n[4/6] Fitting StandardScaler...")
    scaler = fit_scaler(train_df, FEATURE_COLS)
    scaler_path = ARTIFACTS_ROOT / "scalers" / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  [OK] Scaler saved to {scaler_path}")
    
    X_train_scaled = apply_scaler(train_df, scaler, FEATURE_COLS)[FEATURE_COLS].values
    
    # ========================================================================
    # [5/6] TRAIN MODELS & COMPUTE SCORES
    # ========================================================================
    print("\n[5/6] Training models and computing scores...\n")
    
    models_to_train = selected_models if selected_models else list(MODEL_REGISTRY.keys())
    
    tech_results = []       # Technical metrics
    plan_results = []       # Planning metrics
    threshold_results = []  # Actual threshold value used per model x percentile
    
    for model_name in models_to_train:
        if model_name not in MODEL_REGISTRY:
            print(f"  [WARNING] Model '{model_name}' not found. Skipping.")
            continue
        
        print(f"\n  Training {model_name.upper()}...")
        ModelClass = MODEL_REGISTRY[model_name]
        model_params = MODEL_PARAMS.get(model_name, {})
        
        try:
            # Train model
            X_train_input = prepare_model_input(X_train_scaled, model_name)
            model = ModelClass(**model_params).fit(X_train_input)
            
            # Save model
            if model_name in ["autoencoder", "lstm_autoencoder"]:
                model_path = ARTIFACTS_ROOT / "models" / f"{model_name}.keras"
            else:
                model_path = ARTIFACTS_ROOT / "models" / f"{model_name}.pkl"        
            model_path.parent.mkdir(exist_ok=True)
            model.save(model_path)
            
            # Compute training scores (for threshold selection)
            train_scores = model.score(X_train_input)
            if model_name == "lstm_autoencoder":
                train_scores = window_scores_to_timestep_scores(train_scores, WINDOW_SIZE, STRIDE, len(X_train_scaled))
            
            print(f"    [OK] Model trained and saved")
            print(f"    Train scores: min={train_scores.min():.4f}, max={train_scores.max():.4f}, mean={train_scores.mean():.4f}")
            
            # Compute the actual threshold value (from TRAINING scores) once
            # per percentile, and record it so downstream consumers (e.g. the
            # Streamlit "Detection Results" page) use the exact same value
            # instead of recomputing a different quantile from test scores.
            thresholds_by_pct = {
                pct: percentile_threshold(train_scores, pct) for pct in THRESHOLD_PERCENTILES
            }
            for pct, threshold_value in thresholds_by_pct.items():
                threshold_results.append({
                    "model": model_name,
                    "threshold_pct": pct,
                    "threshold_value": threshold_value,
                })
            
            # ================================================================
            # Evaluate on each test file
            # ================================================================
            for test_id, test_df in tqdm(test_dict.items(), desc=f"  Evaluating {model_name}", leave=False):
                test_df_scaled = apply_scaler(test_df, scaler, FEATURE_COLS)
                X_test_input = prepare_model_input(test_df_scaled[FEATURE_COLS].values, model_name)
                
                # Get anomaly scores
                test_scores = model.score(X_test_input)
                if model_name == "lstm_autoencoder":
                    test_scores = window_scores_to_timestep_scores(test_scores, WINDOW_SIZE, STRIDE, len(test_df_scaled))
                
                # Save per-file scores
                scores_path = ARTIFACTS_ROOT / "scores" / model_name / f"{test_id}.csv"
                scores_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"score": test_scores}).to_csv(scores_path, index=False)
                
                # Ground truth
                y_true = test_df["anomaly"].values
                
                # ========================================================
                # Evaluate at multiple thresholds
                # ========================================================
                for pct in THRESHOLD_PERCENTILES:
                    threshold = thresholds_by_pct[pct]
                    alerts = apply_threshold(test_scores, threshold)
                    
                    # Technical metrics
                    tech_metrics = compute_classification_metrics(y_true, alerts)
                    tech_metrics.update({
                        "roc_auc": compute_roc_auc(y_true, test_scores),
                        "pr_auc": compute_pr_auc(y_true, test_scores),
                    })
                    
                    # Planning metrics
                    plan_metrics = {
                        "early_warning_min": early_warning_horizon(alerts, y_true, test_df.index),
                        "latency_min": detection_latency(alerts, y_true, test_df.index),
                        "false_alarm_rate": false_alarm_rate(alerts, y_true),
                    }
                    
                    # Store
                    tech_row = {"model": model_name, "file_id": test_id, "threshold_pct": pct, **tech_metrics}
                    plan_row = {"model": model_name, "file_id": test_id, "threshold_pct": pct, **plan_metrics}
                    
                    tech_results.append(tech_row)
                    plan_results.append(plan_row)
        
        except Exception as e:
            print(f"  [ERROR] Error: {e}")
            continue
    
    # ========================================================================
    # [6/6] SAVE RESULTS
    # ========================================================================
    print("\n[6/6] Saving results tables...\n")
    
    tech_df = pd.DataFrame(tech_results)
    plan_df = pd.DataFrame(plan_results)
    threshold_df = pd.DataFrame(threshold_results)
    
    (ARTIFACTS_ROOT / "results").mkdir(exist_ok=True)
    tech_df.to_csv(ARTIFACTS_ROOT / "results" / "technical_metrics.csv", index=False)
    plan_df.to_csv(ARTIFACTS_ROOT / "results" / "planning_metrics.csv", index=False)
    threshold_df.to_csv(ARTIFACTS_ROOT / "results" / "thresholds.csv", index=False)
    
    print(f"  [OK] Technical metrics: {len(tech_df)} rows")
    print(f"    -> {ARTIFACTS_ROOT / 'results' / 'technical_metrics.csv'}")
    print(f"  [OK] Planning metrics: {len(plan_df)} rows")
    print(f"    -> {ARTIFACTS_ROOT / 'results' / 'planning_metrics.csv'}")
    print(f"  [OK] Thresholds: {len(threshold_df)} rows")
    print(f"    -> {ARTIFACTS_ROOT / 'results' / 'thresholds.csv'}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n[OK] Models trained: {models_to_train}")
    print(f"[OK] Test files: {len(test_dict)}")
    print(f"[OK] Threshold percentiles: {THRESHOLD_PERCENTILES}")
    print(f"[OK] Total result rows: {len(tech_df) + len(plan_df)}")
    
    # Top models by F1
    print(f"\nTop-5 models by F1 score (97.5th percentile):")
    top_models = tech_df[tech_df["threshold_pct"] == 97.5].groupby("model")["f1"].mean().nlargest(5)
    for i, (model, f1) in enumerate(top_models.items(), 1):
        print(f"  {i}. {model}: F1 = {f1:.4f}")
    
    # ========================================================================
    # OPTIONAL: ROBUSTNESS
    # ========================================================================
    if run_robustness:
        print("\n" + "="*80)
        print("ROBUSTNESS TESTING (Optional)")
        print("="*80)
        
        robustness_results = []
        test_id_sample = list(test_dict.keys())[0]
        test_df_sample = test_dict[test_id_sample]
        
        for model_name in models_to_train:
            if model_name not in MODEL_REGISTRY:
                continue
            
            print(f"\n  Testing {model_name} robustness...")
            
            try:
                if model_name in ["autoencoder", "lstm_autoencoder"]:
                    model_path = ARTIFACTS_ROOT / "models" / f"{model_name}.keras"
                else:
                    model_path = ARTIFACTS_ROOT / "models" / f"{model_name}.pkl"
                ModelClass = MODEL_REGISTRY[model_name]
                model = ModelClass.load(model_path)
                
                noise_results = run_noise_robustness(model, test_df_sample, FEATURE_COLS, scaler, [0.0, 0.05, 0.1, 0.2], model_name=model_name)
                noise_results["model"] = model_name
                robustness_results.append(noise_results)
                print(f"    [OK] Noise robustness tested")
                
                # ------------------------------------------------------------
                # Contamination robustness: retrain from scratch at each
                # contamination level (needs the model class + params, not
                # just the already-trained model, since training data changes)
                # ------------------------------------------------------------
                contamination_results = run_contamination_robustness(
                    ModelClass,
                    MODEL_PARAMS.get(model_name, {}),
                    train_df,
                    test_df_sample,
                    FEATURE_COLS,
                    scaler,
                    CONTAMINATION_LEVELS,
                    model_name=model_name,
                )
                contamination_results["model"] = model_name
                robustness_results.append(contamination_results)
                print(f"    [OK] Contamination robustness tested")
            
            except Exception as e:
                print(f"    [ERROR] Error: {e}")
        
        if robustness_results:
            robustness_df = pd.concat(robustness_results, ignore_index=True)
            robustness_df.to_csv(ARTIFACTS_ROOT / "results" / "robustness_metrics.csv", index=False)
            print(f"\n  [OK] Robustness metrics saved:")
            print(f"    -> {ARTIFACTS_ROOT / 'results' / 'robustness_metrics.csv'}")
    
    print("\n" + "="*80)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print("\nArtifacts ready for Streamlit visualization:")
    print(f"  - {ARTIFACTS_ROOT / 'manifest.csv'}")
    print(f"  - {ARTIFACTS_ROOT / 'scores'}/ (per-model, per-file scores)")
    print(f"  - {ARTIFACTS_ROOT / 'results'}/ (technical & planning metrics)")
    print(f"  - {ARTIFACTS_ROOT / 'models'}/ (trained model files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SKAB Anomaly Detection - Training Pipeline")
    parser.add_argument(
        "--robustness",
        action="store_true",
        help="Run robustness testing (slow)"
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models: 'zscore,isolation_forest,ocsvm,autoencoder,lstm_autoencoder'"
    )
    
    args = parser.parse_args()
    selected_models = args.models.split(",") if args.models else None
    
    main(run_robustness=args.robustness, selected_models=selected_models)