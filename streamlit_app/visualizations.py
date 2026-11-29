from pathlib import Path
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

# ----------------------------------------------------------------------
# Path setup — identical logic to the original script so this file can be
# placed either inside streamlit_app/ or next to it.
# ----------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

if PROJECT_DIR.name == "streamlit_app":
    sys.path.insert(0, str(PROJECT_DIR.parent))
else:
    sys.path.insert(0, str(PROJECT_DIR))

from streamlit_app.config import ARTIFACTS_ROOT, FEATURE_COLS, NOISE_LEVELS  # noqa: E402
from streamlit_app.pipeline import (  # noqa: E402
    load_skab_dataset,
    apply_scaler,
    add_gaussian_noise,
)

DATA_DIR = PROJECT_DIR / "SKAB Dataset"

OUTPUT_DIR = ARTIFACTS_ROOT / "visualisations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROBUST_DIR = OUTPUT_DIR / "robustness"
ROBUST_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_NAMES = {
    "zscore": "Z-score",
    "isolation_forest": "Isolation Forest",
    "ocsvm": "OC-SVM",
    "autoencoder": "Autoencoder",
    "lstm_autoencoder": "LSTM Autoencoder",
}

# A consistent colour per model keeps every chart in the dissertation
# visually linked to the same legend.
MODEL_COLORS = {
    "zscore": "#4C72B0",
    "isolation_forest": "#DD8452",
    "ocsvm": "#55A868",
    "autoencoder": "#C44E52",
    "lstm_autoencoder": "#8172B2",
}

# Dissertation-friendly default style: bigger fonts, light grid, no top/right spines.
plt.rcParams.update(
    {
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


# ============================================================================
# PART 1 — DATA QUALITY (unchanged from the original evidence script)
# ============================================================================

def save_data_quality_summary(skab_dict: dict) -> pd.DataFrame:
    """Check missing cells, duplicate rows and duplicate timestamps in every file."""
    rows = []
    for folder, files in skab_dict.items():
        for file_id, df in files.items():
            check_df = df.reset_index()
            rows.append(
                {
                    "folder": folder,
                    "file_id": file_id,
                    "rows": len(df),
                    "missing_cells": int(check_df.isna().sum().sum()),
                    "duplicate_rows": int(check_df.duplicated().sum()),
                    "duplicate_timestamps": int(df.index.duplicated().sum()),
                }
            )

    quality = pd.DataFrame(rows)
    quality.to_csv(OUTPUT_DIR / "data_quality_summary.csv", index=False)

    totals = quality[["rows", "missing_cells", "duplicate_rows", "duplicate_timestamps"]].sum()
    print("\nData quality summary")
    print(totals.to_string())
    return quality


# ============================================================================
# PART 2 — SCALING EVIDENCE (unchanged, kept for the methodology chapter)
# ============================================================================

def save_scaling_evidence(train_df: pd.DataFrame, scaler) -> pd.DataFrame:
    """Save mean/std checks and before/after histograms for StandardScaler."""
    scaled_df = apply_scaler(train_df, scaler, FEATURE_COLS)

    scaling_check = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "raw_mean": train_df[FEATURE_COLS].mean().values,
            "raw_std": train_df[FEATURE_COLS].std(ddof=0).values,
            "scaled_mean": scaled_df[FEATURE_COLS].mean().values,
            "scaled_std": scaled_df[FEATURE_COLS].std(ddof=0).values,
        }
    )
    scaling_check.to_csv(OUTPUT_DIR / "scaling_check.csv", index=False)

    for feature in ["Voltage", "Temperature", "Current"]:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

        axes[0].hist(train_df[feature], bins=30, edgecolor="white", color="#4C72B0")
        axes[0].set_title(f"{feature}: before StandardScaler")
        axes[0].set_xlabel(feature)
        axes[0].set_ylabel("Frequency")

        axes[1].hist(scaled_df[feature], bins=30, edgecolor="white", color="#DD8452")
        axes[1].set_title(f"{feature}: after StandardScaler")
        axes[1].set_xlabel("Standardised value")
        axes[1].set_ylabel("Frequency")

        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{feature.lower()}_scaling_before_after.png")
        plt.close(fig)

    print("Scaling evidence saved.")
    return scaling_check


# ============================================================================
# PART 3 — MODEL COMPARISON @ 97.5% THRESHOLD
# ============================================================================

def save_model_comparison() -> pd.DataFrame:
    """Model comparison charts/tables at the 97.5th percentile threshold."""
    metrics_path = ARTIFACTS_ROOT / "results" / "technical_metrics.csv"
    metrics = pd.read_csv(metrics_path)

    comparison = (
        metrics[metrics["threshold_pct"] == 97.5]
        .groupby("model")[["precision", "recall", "f1", "roc_auc", "pr_auc"]]
        .mean()
        .reset_index()
    )
    comparison["display_name"] = comparison["model"].map(DISPLAY_NAMES)
    comparison = comparison.sort_values("pr_auc", ascending=False)
    comparison.to_csv(OUTPUT_DIR / "model_results_97_5.csv", index=False)

    # Single-metric bar charts (F1, PR-AUC) — kept from the original script.
    for metric, title in [
        ("f1", "Mean F1-score at 97.5% threshold"),
        ("pr_auc", "Mean PR-AUC by model"),
        ("roc_auc", "Mean ROC-AUC by model"),
    ]:
        ordered = comparison.sort_values(metric, ascending=False)
        colors = [MODEL_COLORS[m] for m in ordered["model"]]
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        bars = ax.bar(ordered["display_name"], ordered[metric], color=colors)
        ax.set_ylim(0, 1)
        ax.set_ylabel(metric.upper().replace("_", "-"))
        ax.set_title(title)
        ax.set_xticklabels(ordered["display_name"], rotation=20, ha="right")
        for bar, value in zip(bars, ordered[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"model_{metric}_97_5.png")
        plt.close(fig)

    # NEW: combined precision / recall / F1 grouped bar chart — one figure
    # that gives the full picture rather than three separate ones.
    ordered = comparison.sort_values("f1", ascending=False)
    metric_cols = ["precision", "recall", "f1"]
    x = np.arange(len(ordered))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5))
    for i, metric in enumerate(metric_cols):
        ax.bar(x + (i - 1) * width, ordered[metric], width, label=metric.capitalize())
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["display_name"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 by model (97.5% threshold)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_precision_recall_f1_97_5.png")
    plt.close(fig)

    print("Model comparison charts saved.")
    return comparison


# ============================================================================
# PART 4 — CONFUSION MATRICES @ 97.5% (unchanged)
# ============================================================================

def save_confusion_matrices(skab_dict: dict) -> pd.DataFrame:
    """Aggregate actual vs predicted values across all test files at 97.5%."""
    threshold_df = pd.read_csv(ARTIFACTS_ROOT / "results" / "thresholds.csv")
    summary_rows = []

    for model in threshold_df["model"].unique():
        threshold = float(
            threshold_df.loc[
                (threshold_df["model"] == model) & (threshold_df["threshold_pct"] == 97.5),
                "threshold_value",
            ].iloc[0]
        )

        y_all, pred_all = [], []

        for folder in ["other", "valve1", "valve2"]:
            for file_id, df in skab_dict.get(folder, {}).items():
                test_id = f"{folder}_{file_id}"
                score_path = ARTIFACTS_ROOT / "scores" / model / f"{test_id}.csv"
                if not score_path.exists():
                    continue
                scores = pd.read_csv(score_path)["score"].to_numpy()
                y_true = df["anomaly"].to_numpy()

                n = min(len(scores), len(y_true))
                y_all.append(y_true[:n])
                pred_all.append((scores[:n] >= threshold).astype(int))

        y_true = np.concatenate(y_all)
        y_pred = np.concatenate(pred_all)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        summary_rows.append(
            {
                "model": model,
                "threshold_pct": 97.5,
                "threshold_value": threshold,
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "normal_false_positive_rate": fp / (tn + fp),
                "anomaly_recall": tp / (tp + fn),
            }
        )

        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{DISPLAY_NAMES[model]} confusion matrix\n97.5% threshold, all test files")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Predicted normal", "Predicted anomaly"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual normal", "Actual anomaly"])
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{cm[row, col]:,}", ha="center", va="center", fontsize=13)
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"confusion_{model}_97_5.png")
        plt.close(fig)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "confusion_summary_97_5.csv", index=False)
    print("Confusion matrices saved.")
    return summary


# ============================================================================
# PART 5 — ROBUSTNESS: METRIC-DEGRADATION TRENDS  (NEW)
# ============================================================================

def save_robustness_trend_charts() -> pd.DataFrame:
    """
    Line charts showing how precision / recall / F1 change as the stress
    condition (noise or training contamination) increases. One line per
    model, so degradation can be compared directly across models.
    """
    robust_path = ARTIFACTS_ROOT / "results" / "robustness_metrics.csv"
    robustness = pd.read_csv(robust_path)

    for stress_col, title_word, filename_word in [
        ("noise_level", "Gaussian noise level", "noise"),
        ("contamination_level", "training contamination level", "contamination"),
    ]:
        subset = robustness[robustness[stress_col].notna()].copy()
        subset = subset.sort_values(stress_col)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
        for ax, metric in zip(axes, ["precision", "recall", "f1"]):
            for model, group in subset.groupby("model"):
                ax.plot(
                    group[stress_col],
                    group[metric],
                    marker="o",
                    label=DISPLAY_NAMES[model],
                    color=MODEL_COLORS[model],
                )
            ax.set_title(metric.capitalize())
            ax.set_xlabel(title_word.capitalize())
            ax.set_ylim(0, 1.05)
        axes[0].set_ylabel("Score")
        axes[-1].legend(loc="upper right", fontsize=8)
        fig.suptitle(f"Model robustness to {title_word}", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(ROBUST_DIR / f"robustness_trend_{filename_word}.png")
        plt.close(fig)

    print("Robustness trend charts saved.")
    return robustness


# ============================================================================
# PART 6 — ROBUSTNESS: BEFORE vs AFTER BAR CHARTS  (NEW)
# ============================================================================

def save_robustness_before_after(robustness: pd.DataFrame) -> pd.DataFrame:
    """
    Direct "clean data" vs "worst-case stress" comparison for every model.
    This is the clearest single figure for showing how much performance is
    lost once noise / contamination is introduced.
    """
    before_after_rows = []

    for stress_col, worst_value, filename_word, title_word in [
        ("noise_level", subset_max := None, "noise", "Gaussian noise"),
        ("contamination_level", None, "contamination", "training contamination"),
    ]:
        subset = robustness[robustness[stress_col].notna()].copy()
        worst_value = subset[stress_col].max()

        rows = []
        for model, group in subset.groupby("model"):
            group = group.sort_values(stress_col)
            baseline = group[group[stress_col] == 0.0].iloc[0]
            worst = group[group[stress_col] == worst_value].iloc[0]
            rows.append(
                {
                    "model": model,
                    "display_name": DISPLAY_NAMES[model],
                    "precision_before": baseline["precision"],
                    "precision_after": worst["precision"],
                    "recall_before": baseline["recall"],
                    "recall_after": worst["recall"],
                    "f1_before": baseline["f1"],
                    "f1_after": worst["f1"],
                    "f1_drop": baseline["f1"] - worst["f1"],
                }
            )
        result = pd.DataFrame(rows).sort_values("f1_drop", ascending=False)
        result.to_csv(ROBUST_DIR / f"before_after_{filename_word}.csv", index=False)
        before_after_rows.append(result.assign(stress_type=filename_word))

        # Grouped bar chart: before vs after F1 per model.
        x = np.arange(len(result))
        width = 0.35
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - width / 2, result["f1_before"], width, label="Clean data (no stress)", color="#4C72B0")
        ax.bar(x + width / 2, result["f1_after"], width, label=f"Worst-case {title_word} ({worst_value})", color="#C44E52")
        ax.set_xticks(x)
        ax.set_xticklabels(result["display_name"], rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("F1-score")
        ax.set_title(f"F1-score before vs after {title_word}")
        for i, (b, a) in enumerate(zip(result["f1_before"], result["f1_after"])):
            ax.text(i - width / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
            ax.text(i + width / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROBUST_DIR / f"before_after_f1_{filename_word}.png")
        plt.close(fig)

    combined = pd.concat(before_after_rows, ignore_index=True)
    combined.to_csv(ROBUST_DIR / "before_after_combined.csv", index=False)
    print("Robustness before/after bar charts saved.")
    return combined


# ============================================================================
# PART 7 — ROBUSTNESS: RAW SENSOR-DATA EVIDENCE  (NEW)
# ============================================================================

def save_noise_signal_example(
    skab_dict: dict,
    folder: str = "valve1",
    file_id: str = "0",
    sensors=("Temperature", "Voltage"),
    random_seed: int = 42,
) -> None:
    
    np.random.seed(random_seed)
    df = skab_dict[folder][file_id]

    rmse_rows = []

    for sensor in sensors:
        fig, axes = plt.subplots(len(NOISE_LEVELS), 1, figsize=(11, 2.3 * len(NOISE_LEVELS)), sharex=True)

        for ax, noise in zip(axes, NOISE_LEVELS):
            noisy_df = add_gaussian_noise(df, FEATURE_COLS, sigma=noise)

            ax.plot(df.index, df[sensor], color="#4C72B0", linewidth=1.1, label="Normal (clean) signal")
            if noise > 0:
                ax.plot(
                    noisy_df.index,
                    noisy_df[sensor],
                    color="#C44E52",
                    linewidth=0.9,
                    alpha=0.75,
                    label=f"After noise injection (\u03c3={noise})",
                )
            else:
                ax.plot([], [], color="#C44E52", label="After noise injection (\u03c3=0, i.e. unchanged)")

            rmse = float(np.sqrt(np.mean((noisy_df[sensor].values - df[sensor].values) ** 2)))
            rmse_rows.append({"folder": folder, "file_id": file_id, "sensor": sensor, "noise_level": noise, "rmse": rmse})

            ax.set_ylabel(sensor)
            ax.set_title(f"\u03c3 = {noise}   (RMSE vs clean signal: {rmse:.4f})", fontsize=10, loc="left")
            if ax is axes[0]:
                ax.legend(loc="upper right", fontsize=8)

        axes[-1].set_xlabel("Timestamp")
        fig.suptitle(
            f"Effect of Gaussian noise injection on {sensor}\n({folder}/{file_id}.csv, used in robustness testing)",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(ROBUST_DIR / f"signal_before_after_noise_{sensor.lower()}.png")
        plt.close(fig)

    rmse_df = pd.DataFrame(rmse_rows)
    rmse_df.to_csv(ROBUST_DIR / "signal_noise_rmse.csv", index=False)
    print("Raw sensor-signal before/after noise evidence saved.")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Run all evidence checks and save every figure/table used in the dissertation."""

    skab_dict = load_skab_dataset(DATA_DIR)

    # --- Data quality & preprocessing evidence ---
    save_data_quality_summary(skab_dict)

    train_df = skab_dict["anomaly-free"]["anomaly-free"]
    with open(ARTIFACTS_ROOT / "scalers" / "scaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    save_scaling_evidence(train_df, scaler)

    # --- Model performance evidence ---
    save_model_comparison()
    save_confusion_matrices(skab_dict)

    # --- Robustness evidence (metrics + raw data) ---
    robustness_path = ARTIFACTS_ROOT / "results" / "robustness_metrics.csv"
    if robustness_path.exists():
        robustness = save_robustness_trend_charts()
        save_robustness_before_after(robustness)
        save_noise_signal_example(skab_dict, folder="valve1", file_id="0")
    else:
        print("Robustness results have not yet been generated. Keep them as planned work.")

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print(f"Robustness-specific outputs saved to: {ROBUST_DIR}")


if __name__ == "__main__":
    main()