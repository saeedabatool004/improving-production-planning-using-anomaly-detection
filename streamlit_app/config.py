from pathlib import Path

# ============================================================================
# PATHS - SET TO YOUR LOCAL DATASET LOCATION
# ============================================================================
DATA_ROOT = Path(r"C:\Users\musab\OneDrive\Documents\Mahnoor Client\Production Anamoly Detection\streamlit_app\SKAB Dataset")

ARTIFACTS_ROOT = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_ROOT.mkdir(exist_ok=True)
(ARTIFACTS_ROOT / "scalers").mkdir(exist_ok=True)
(ARTIFACTS_ROOT / "models").mkdir(exist_ok=True)
(ARTIFACTS_ROOT / "scores").mkdir(exist_ok=True)
(ARTIFACTS_ROOT / "results").mkdir(exist_ok=True)

# ============================================================================
# FEATURES - SKAB SENSOR COLUMNS
# ============================================================================
FEATURE_COLS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]

# ============================================================================
# PREPROCESSING CONFIG
# ============================================================================
WINDOW_SIZE = 30      # Sliding window for LSTM-AE (30 timesteps)
STRIDE = 1            # Window stride
RANDOM_SEED = 42

# ============================================================================
# THRESHOLD SELECTION (Unsupervised - percentiles of training scores)
# ============================================================================
THRESHOLD_PERCENTILES = [95, 97.5, 99]

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================
MODEL_PARAMS = {
    "zscore": {},
    "isolation_forest": {
        "n_estimators": 200,
        "contamination": "auto",
        "random_state": RANDOM_SEED,
    },
    "ocsvm": {
        "kernel": "rbf",
        "nu_grid": [0.01, 0.05, 0.1],
        "gamma_grid": ["scale", 0.01, 0.1],
    },
    "autoencoder": {
        "hidden_dims": [6, 4, 2, 4, 6],
        "epochs": 100,
        "batch_size": 32,
        "validation_split": 0.1,
    },
    "lstm_autoencoder": {
        "lstm_units": [32, 16],
        "epochs": 100,
        "batch_size": 32,
        "validation_split": 0.1,
    },
}

# ============================================================================
# ROBUSTNESS TESTING
# ============================================================================
NOISE_LEVELS = [0.0, 0.05, 0.1, 0.2]           # Gaussian noise std
CONTAMINATION_LEVELS = [0.0, 0.01, 0.05, 0.1]  # Training contamination %

# ============================================================================
# DEBUG & LOGGING
# ============================================================================
VERBOSE = True
