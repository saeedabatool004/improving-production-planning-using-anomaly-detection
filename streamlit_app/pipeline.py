import numpy as np
import pandas as pd
from pathlib import Path
import pickle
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

from typing import Dict, Tuple, Optional, List
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_recall_curve, roc_curve, auc, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Input, LSTM, RepeatVector, TimeDistributed
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("[WARNING] TensorFlow/Keras not available. Autoencoder models will be skipped.")

from streamlit_app.config import (
    DATA_ROOT, ARTIFACTS_ROOT, FEATURE_COLS, WINDOW_SIZE, STRIDE,
    THRESHOLD_PERCENTILES, MODEL_PARAMS, NOISE_LEVELS, CONTAMINATION_LEVELS, RANDOM_SEED
)


# ============================================================================
# PART 1: DATA LOADING & MANIFEST
# ============================================================================

def load_single_csv(filepath: Path) -> pd.DataFrame:
    """
    Load single SKAB CSV file with proper datetime index.
    Ensures consistent schema across all files.
    """
    df = pd.read_csv(filepath, sep=";")
    
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)
    
    # Ensure anomaly & changepoint columns exist
    if "anomaly" not in df.columns:
        df["anomaly"] = 0
    if "changepoint" not in df.columns:
        df["changepoint"] = 0
    
    return df


def load_skab_dataset(root: Path) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Load entire SKAB dataset:
    {'anomaly-free': {files}, 'other': {files}, 'valve1': {files}, 'valve2': {files}}
    """
    result = {}
    folders = ["anomaly-free", "other", "valve1", "valve2"]
    
    for folder_name in folders:
        folder_path = root / folder_name
        if not folder_path.exists():
            print(f"⚠️  {folder_path} not found")
            continue
        
        result[folder_name] = {}
        
        if folder_name == "anomaly-free":
            csv_file = folder_path / "anomaly-free.csv"
            if csv_file.exists():
                result[folder_name]["anomaly-free"] = load_single_csv(csv_file)
        else:
            for csv_file in sorted(folder_path.glob("*.csv")):
                file_id = csv_file.stem
                result[folder_name][file_id] = load_single_csv(csv_file)
    
    return result


def build_manifest(skab_dict: Dict) -> pd.DataFrame:
    """
    Build manifest: one row per file with metadata.
    Saved to artifacts/manifest.csv for tracking.
    """
    rows = []
    
    for folder, files_dict in skab_dict.items():
        for file_id, df in files_dict.items():
            n_rows = len(df)
            anomaly_rate = df["anomaly"].sum() / n_rows if n_rows > 0 else 0
            first_anomaly_idx = df[df["anomaly"] == 1].index[0] if (df["anomaly"] == 1).any() else None
            
            rows.append({
                "file_id": file_id,
                "folder": folder,
                "n_rows": n_rows,
                "anomaly_rate": anomaly_rate,
                "n_anomalies": int(df["anomaly"].sum()),
                "first_anomaly_time": first_anomaly_idx,
            })
    
    manifest = pd.DataFrame(rows)
    manifest.to_csv(ARTIFACTS_ROOT / "manifest.csv", index=False)
    print(f"[OK] Manifest saved: {ARTIFACTS_ROOT / 'manifest.csv'}")
    return manifest


# ============================================================================
# PART 2: PREPROCESSING
# ============================================================================

def fit_scaler(train_df: pd.DataFrame, feature_cols: List[str]) -> StandardScaler:
    """Fit StandardScaler on training data only (anomaly-free.csv)."""
    X_train = train_df[feature_cols].values
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def apply_scaler(df: pd.DataFrame, scaler: StandardScaler, feature_cols: List[str]) -> pd.DataFrame:
    """Apply fitted scaler to any dataset."""
    df_scaled = df.copy()
    X_scaled = scaler.transform(df[feature_cols].values)
    df_scaled[feature_cols] = X_scaled
    return df_scaled


def add_gaussian_noise(df: pd.DataFrame, feature_cols: List[str], sigma: float) -> pd.DataFrame:
    """Add Gaussian noise for robustness testing."""
    df_noisy = df.copy()
    noise = np.random.normal(0, sigma, df[feature_cols].shape)
    df_noisy[feature_cols] = df[feature_cols].values + noise
    return df_noisy


# ============================================================================
# PART 3: WINDOWING FOR LSTM-AE
# ============================================================================

def create_windows(array: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """
    Create sliding windows: (n_samples, features) → (n_windows, window_size, features)
    """
    n_samples, n_features = array.shape
    n_windows = (n_samples - window_size) // stride + 1
    
    windows = np.zeros((n_windows, window_size, n_features))
    for i in range(n_windows):
        windows[i] = array[i*stride : i*stride + window_size]
    
    return windows


def window_scores_to_timestep_scores(window_scores: np.ndarray, window_size: int, stride: int, n_rows: int) -> np.ndarray:
    """Map per-window anomaly scores back to per-timestep scores via averaging."""
    timestep_scores = np.zeros(n_rows)
    window_counts = np.zeros(n_rows)
    
    for i, score in enumerate(window_scores):
        start_idx = i * stride
        end_idx = start_idx + window_size
        timestep_scores[start_idx:end_idx] += score
        window_counts[start_idx:end_idx] += 1
    
    nonzero = window_counts > 0
    timestep_scores[nonzero] /= window_counts[nonzero]
    timestep_scores[~nonzero] = np.mean(window_scores)
    
    return timestep_scores


# ============================================================================
# PART 4: ANOMALY DETECTION MODELS
# ============================================================================

class ZScoreBaseline:
    """Z-score baseline: max|z| across sensors per row."""
    
    def __init__(self):
        self.means = None
        self.stds = None
    
    def fit(self, X: np.ndarray):
        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)
        return self
    
    def score(self, X: np.ndarray) -> np.ndarray:
        """Higher = more anomalous."""
        z_scores = np.abs((X - self.means) / (self.stds + 1e-8))
        return np.max(z_scores, axis=1)
    
    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump({"means": self.means, "stds": self.stds}, f)
    
    @classmethod
    def load(cls, path: Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        model = cls()
        model.means = data["means"]
        model.stds = data["stds"]
        return model


class IsolationForestModel:
    """Isolation Forest anomaly detector."""
    
    def __init__(self, n_estimators=200, contamination="auto", random_state=42):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
    
    def fit(self, X: np.ndarray):
        self.model.fit(X)
        return self
    
    def score(self, X: np.ndarray) -> np.ndarray:
        """Negate so higher = more anomalous."""
        return -self.model.score_samples(X)
    
    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
    
    @classmethod
    def load(cls, path: Path):
        with open(path, "rb") as f:
            model = pickle.load(f)
        instance = cls()
        instance.model = model
        return instance


class OCSVMModel:
    """One-Class SVM with hyperparameter tuning on held-out normal data."""
    
    def __init__(self, kernel="rbf", nu_grid=None, gamma_grid=None):
        self.kernel = kernel
        self.nu_grid = nu_grid or [0.01, 0.05, 0.1]
        self.gamma_grid = gamma_grid or ["scale", 0.01, 0.1]
        self.model = None
        self.best_params = None
    
    def fit(self, X: np.ndarray):
        n = len(X)
        split_idx = int(0.9 * n)
        X_train = X[:split_idx]
        X_val = X[split_idx:]
        
        best_score = -np.inf
        
        for nu in self.nu_grid:
            for gamma in self.gamma_grid:
                model = OneClassSVM(kernel=self.kernel, nu=nu, gamma=gamma)
                model.fit(X_train)
                score = model.decision_function(X_val).mean()
                
                if score > best_score:
                    best_score = score
                    self.best_params = {"nu": nu, "gamma": gamma}
                    self.model = model
        
        # Refit on full data
        self.model = OneClassSVM(kernel=self.kernel, **self.best_params)
        self.model.fit(X)
        return self
    
    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.decision_function(X)
    
    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "best_params": self.best_params}, f)
    
    @classmethod
    def load(cls, path: Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        instance = cls()
        instance.model = data["model"]
        instance.best_params = data["best_params"]
        return instance


class AutoencoderModel:
    """Feed-forward Autoencoder."""
    
    def __init__(self, hidden_dims=None, epochs=100, batch_size=32, validation_split=0.1, verbose=0):
        if not KERAS_AVAILABLE:
            raise ImportError("TensorFlow/Keras required")
        self.hidden_dims = hidden_dims or [6, 4, 2, 4, 6]
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.verbose = verbose
        self.model = None
    
    def fit(self, X: np.ndarray):
        n_features = X.shape[1]
        
        layers = [Input(shape=(n_features,))]
        for h_dim in self.hidden_dims[:-1]:
            layers.append(Dense(h_dim, activation="relu"))
        layers.append(Dense(self.hidden_dims[-1], activation="relu"))
        layers.append(Dense(n_features, activation="linear"))
        
        self.model = Sequential(layers)
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
        
        early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        self.model.fit(
            X, X,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            callbacks=[early_stop],
            verbose=self.verbose
        )
        return self
    
    def score(self, X: np.ndarray) -> np.ndarray:
        X_pred = self.model.predict(X, verbose=0)
        return np.mean((X - X_pred) ** 2, axis=1)
    
    def save(self, path: Path):
        self.model.save(str(path))
    
    @classmethod
    def load(cls, path: Path):
        from tensorflow.keras.models import load_model
        instance = cls()
        instance.model = load_model(str(path))
        return instance


class LSTMAutoencoderModel:
    """LSTM Autoencoder for sequence anomaly detection."""
    
    def __init__(self, lstm_units=None, epochs=100, batch_size=32, validation_split=0.1, verbose=0):
        if not KERAS_AVAILABLE:
            raise ImportError("TensorFlow/Keras required")
        self.lstm_units = lstm_units or [32, 16]
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.verbose = verbose
        self.model = None
    
    def fit(self, X_windows: np.ndarray):
        """X_windows: (n_windows, window_size, n_features)"""
        window_size, n_features = X_windows.shape[1], X_windows.shape[2]
        
        model = Sequential([
            Input(shape=(window_size, n_features)),
            LSTM(self.lstm_units[0], activation="relu", return_sequences=True),
            LSTM(self.lstm_units[1], activation="relu"),
            RepeatVector(window_size),
            LSTM(self.lstm_units[1], activation="relu", return_sequences=True),
            LSTM(self.lstm_units[0], activation="relu", return_sequences=True),
            TimeDistributed(Dense(n_features)),
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
        
        early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        model.fit(
            X_windows, X_windows,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            callbacks=[early_stop],
            verbose=self.verbose
        )
        
        self.model = model
        return self
    
    def score(self, X_windows: np.ndarray) -> np.ndarray:
        X_pred = self.model.predict(X_windows, verbose=0)
        return np.mean((X_windows - X_pred) ** 2, axis=(1, 2))
    
    def save(self, path: Path):
        self.model.save(str(path))
    
    @classmethod
    def load(cls, path: Path):
        from tensorflow.keras.models import load_model
        instance = cls()
        instance.model = load_model(str(path))
        return instance


# ============================================================================
# PART 5: EVALUATION METRICS
# ============================================================================

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Precision, recall, F1."""
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC from scores."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return auc(fpr, tpr)


def compute_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Precision-Recall AUC."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, scores)
    return auc(recall_vals, precision_vals)


# ============================================================================
# PART 6: THRESHOLD SELECTION
# ============================================================================

def percentile_threshold(train_scores: np.ndarray, percentile: float) -> float:
    """Unsupervised threshold at given percentile of training scores."""
    return np.percentile(train_scores, percentile)


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Binarize: score >= threshold → 1, else 0."""
    return (scores >= threshold).astype(int)


# ============================================================================
# PART 7: PLANNING METRICS
# ============================================================================

def early_warning_horizon(alerts: np.ndarray, y_true: np.ndarray, timestamps) -> Optional[float]:
    """Minutes of warning: alert_time - anomaly_time. Positive = early warning."""
    if (y_true == 1).sum() == 0:
        return None
    
    true_start_idx = np.where(y_true == 1)[0][0]
    alert_indices = np.where(alerts == 1)[0]
    
    if len(alert_indices) == 0:
        return None
    
    alert_start_idx = alert_indices[0]
    time_diff = (timestamps[alert_start_idx] - timestamps[true_start_idx]).total_seconds() / 60
    return time_diff


def detection_latency(alerts: np.ndarray, y_true: np.ndarray, timestamps) -> Optional[float]:
    """Latency in minutes from anomaly start to first alert."""
    if (y_true == 1).sum() == 0:
        return None
    
    true_start_idx = np.where(y_true == 1)[0][0]
    alert_indices = np.where(alerts == 1)[0]
    
    if len(alert_indices) == 0:
        return None
    
    for idx in alert_indices:
        if idx >= true_start_idx:
            return (timestamps[idx] - timestamps[true_start_idx]).total_seconds() / 60
    
    return None


def false_alarm_rate(alerts: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of alerts during normal periods."""
    normal_mask = (y_true == 0)
    if normal_mask.sum() == 0:
        return 0.0
    false_alarms = (alerts[normal_mask] == 1).sum()
    return false_alarms / normal_mask.sum()


# ============================================================================
# PART 8: ROBUSTNESS TESTING
# ============================================================================

def run_noise_robustness(
    model,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
    noise_levels: List[float],
    model_name: Optional[str] = None,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> pd.DataFrame:
    """Test model robustness to Gaussian noise."""
    results = []
    
    for noise in noise_levels:
        df_noisy = add_gaussian_noise(test_df, feature_cols, sigma=noise)
        X_noisy = scaler.transform(df_noisy[feature_cols].values)
        
        if model_name == "lstm_autoencoder":
            X_input = create_windows(X_noisy, window_size, stride)
            raw_scores = model.score(X_input)
            scores = window_scores_to_timestep_scores(raw_scores, window_size, stride, len(X_noisy))
        else:
            scores = model.score(X_noisy)
        
        threshold = percentile_threshold(scores, 97.5)
        alerts = apply_threshold(scores, threshold)
        metrics = compute_classification_metrics(test_df["anomaly"].values, alerts)
        metrics["noise_level"] = noise
        results.append(metrics)
    
    return pd.DataFrame(results)


def run_contamination_robustness(
    model_class,
    model_params: Dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
    contamination_levels: List[float],
    model_name: Optional[str] = None,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    threshold_pct: float = 97.5,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:

    results = []

    X_train_clean = scaler.transform(train_df[feature_cols].values)
    X_test = scaler.transform(test_df[feature_cols].values)
    y_test = test_df["anomaly"].values

    anomalous_rows = test_df[test_df["anomaly"] == 1]

    for contamination in contamination_levels:
        # ------------------------------------------------------------------
        # Build contaminated training set
        # ------------------------------------------------------------------
        if contamination == 0.0 or anomalous_rows.empty:
            X_train_contam = X_train_clean
        else:
            n_contam = int(len(X_train_clean) * contamination)
            n_contam = min(n_contam, len(anomalous_rows))

            if n_contam > 0:
                sampled = anomalous_rows.sample(n=n_contam, random_state=random_state)
                X_contam_rows = scaler.transform(sampled[feature_cols].values)
                X_train_contam = np.vstack([X_train_clean, X_contam_rows])
            else:
                X_train_contam = X_train_clean

        # ------------------------------------------------------------------
        # Retrain a fresh model on the (possibly contaminated) training set
        # ------------------------------------------------------------------
        model = model_class(**model_params)

        if model_name == "lstm_autoencoder":
            X_train_input = create_windows(X_train_contam, window_size, stride)
        else:
            X_train_input = X_train_contam

        model.fit(X_train_input)

        train_scores = model.score(X_train_input)
        if model_name == "lstm_autoencoder":
            train_scores = window_scores_to_timestep_scores(
                train_scores, window_size, stride, len(X_train_contam)
            )

        threshold = percentile_threshold(train_scores, threshold_pct)

        # ------------------------------------------------------------------
        # Evaluate on the (clean) test file
        # ------------------------------------------------------------------
        if model_name == "lstm_autoencoder":
            X_test_input = create_windows(X_test, window_size, stride)
            test_scores = model.score(X_test_input)
            test_scores = window_scores_to_timestep_scores(
                test_scores, window_size, stride, len(X_test)
            )
        else:
            test_scores = model.score(X_test)

        alerts = apply_threshold(test_scores, threshold)
        metrics = compute_classification_metrics(y_test, alerts)
        metrics["contamination_level"] = contamination
        results.append(metrics)

    return pd.DataFrame(results)