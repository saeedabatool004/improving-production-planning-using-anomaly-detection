# Improving Production Planning Using Anomaly Detection

MSc dissertation project · University of Strathclyde
Saeeda Batool · Dissertation dated August 2026

I developed this project for my MSc dissertation at the University of Strathclyde. It looks at how anomaly detection on industrial sensor data could help production planners spot abnormal equipment behaviour early enough to decide when to investigate it.

I compared four machine-learning models with a statistical Z-score baseline using the Skoltech Anomaly Benchmark (SKAB), and brought the experiments together in a Streamlit dashboard. This repository contains the application, the dataset used in the experiments, the saved results, and my [dissertation](docs/dissertation.pdf).

It is a research prototype, not a production system.

## What the project includes

- A shared pipeline for loading sensor data, fitting a scaler, training models, calculating anomaly scores, and evaluating alerts.
- Five approaches: Z-score, Isolation Forest, One-Class SVM (OC-SVM), a feed-forward Autoencoder, and an LSTM Autoencoder.
- Comparisons at three alert thresholds, plus experiments on sensor noise, contaminated training data, and alert timing.
- A Streamlit dashboard with nine pages: Dataset Analysis, Model Training, Detection Results, Model Comparison, Threshold Analysis, Robustness Analysis, Early Warning Analysis, Planning Alert Centre, and Export Results.
- Saved models, a fitted scaler, per-file scores, result tables, and 18 figures.

All models are trained only on the anomaly-free recording. The anomaly labels are used only to evaluate the results, never for training.

## Research approach

The dissertation follows a Design Science Research approach. The main comparison works like this:

1. Load the eight sensor features from the SKAB CSV files.
2. Fit a `StandardScaler` on the anomaly-free training file.
3. Train each model on the scaled training data. The LSTM Autoencoder uses windows of 30 observations with a stride of 1.
4. Set thresholds at the 95th, 97.5th and 99th percentiles of each model's training scores. The 97.5th percentile is the main operating threshold.
5. Score the 34 labelled evaluation files and calculate Precision, Recall, F1-score, ROC-AUC, PR-AUC, and planning-related measures such as early warning horizon, detection latency and false alarm rate.

The dissertation reports five experiments: model comparison, threshold sensitivity, robustness to contaminated training data, robustness to Gaussian sensor noise, and early warning capability.

Main settings (all in `streamlit_app/config.py`):

- Autoencoder: 6-4-2-4-6 layout. LSTM Autoencoder: two LSTM layers (32 and 16 units). Both train for up to 100 epochs with batch size 32.
- Isolation Forest: 200 trees. OC-SVM: RBF kernel with a small grid search over `nu` and `gamma`.
- Random seed: 42.

## Dataset

The project uses the Skoltech Anomaly Benchmark (SKAB), collected from an industrial water pump testbed at the Skolkovo Institute of Science and Technology. The copy in this repository has 35 CSV files and 46,860 observations, in four folders: `anomaly-free`, `other`, `valve1` and `valve2`.

| Use | Files | Observations |
|---|---|---|
| Anomaly-free training data | 1 | 9,401 |
| Labelled evaluation data | 34 | 37,459 |
| Total | 35 | 46,860 |

The eight sensor inputs are Accelerometer1RMS, Accelerometer2RMS, Current, Pressure, Temperature, Thermocouple, Voltage and Volume Flow RateRMS. The [manifest](streamlit_app/artifacts/manifest.csv) lists every file with its observation count.

Original source: https://github.com/waico/SKAB
Citation: I. D. Katser and V. O. Kozitsin, "Skoltech Anomaly Benchmark (SKAB)", Kaggle, 2020, doi:10.34740/KAGGLE/DSV/1693952

The dataset belongs to its original authors and keeps its own license (see [License](#https://github.com/waico/SKAB/blob/master/LICENSE) and also see [Third Party Notices](streamlit_app/skab_dataset/NOTICE.md).

## Experimental results

The table summarises [technical_metrics.csv](streamlit_app/artifacts/results/technical_metrics.csv). Precision, Recall and F1 use the 97.5th-percentile threshold. Each figure is an unweighted mean across the 34 evaluation files, rounded to four decimal places. ROC-AUC and PR-AUC are calculated from the scores and do not depend on the chosen threshold.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Z-score | 0.3731 | 0.9289 | 0.5092 | 0.7838 | 0.7327 |
| Isolation Forest | 0.3677 | 0.8867 | 0.5022 | 0.5041 | 0.3672 |
| One-Class SVM | 0.3636 | 0.9629 | 0.5219 | 0.5225 | 0.6216 |
| Autoencoder | 0.3703 | 0.9448 | 0.5182 | 0.7652 | 0.6622 |
| LSTM Autoencoder | 0.3731 | 0.9261 | 0.5143 | 0.5692 | 0.4393 |

What the dissertation concludes:

- No single model was best on every criterion.
- OC-SVM had the highest Recall and F1-score, but also the most false alarms.
- The Autoencoder gave the most balanced result across detection, robustness and planning needs.
- The LSTM Autoencoder added only limited benefit for its extra complexity on this dataset.
- The simple Z-score baseline stayed competitive.
- Most models flagged abnormal behaviour roughly ten minutes before the labelled anomaly period.
- Precision stayed low for every model (about 0.36 to 0.38), so false positives remain a real problem.

Note: the table above comes from the saved results in this repository. A few values, most noticeably for the LSTM Autoencoder, differ from the numbers printed in the dissertation's Table 3. The dissertation is the reference for the reported analysis and conclusions.

## Limitations

- **Benchmark scope:** SKAB is a controlled pump testbed and may not reflect a full manufacturing line.
- **Learning approaches:** only unsupervised methods were studied.
- **False positives:** substantial false-positive rates remain, so thresholds need more tuning before industrial use.
- **Operational validation:** the planning evaluation used benchmark data, not live operational decisions. Validation with industry practitioners and real-time production environments is still needed.

## Future work

- Validate on larger and more varied industrial datasets, including real production-line data.
- Connect to Industrial Internet of Things (IIoT) data streams for continuous monitoring.
- Investigate adaptive thresholds that respond to changing operating conditions.
- Compare with semi-supervised, self-supervised, transformer-based and other temporal approaches.
- Explore links with digital twins and predictive maintenance systems.

## Repository layout

```
.
├── README.md
├── .gitignore
├── docs/
│   └── Improving_Production_Planning_Using_Anomaly_Detection_Dissertation.docx
└── streamlit_app/
    ├── Home.py                 # Dashboard entry point
    ├── pages/                  # Nine dashboard pages
    ├── components/             # Shared charts, sidebar and state helpers
    ├── config.py               # Paths, feature names, experiment settings
    ├── pipeline.py             # Preprocessing, models, scoring, evaluation
    ├── train_all.py            # Training and evaluation command-line tool
    ├── visualizations.py       # Standalone dissertation plots
    ├── requirements.txt
    ├── how to run.md           # Original run notes
    ├── .streamlit/config.toml
    ├── SKAB Dataset/           # SKAB data in its original folder layout
    └── artifacts/              # Saved models, scaler, scores, tables, figures
```

## Getting started

```bash
# 1. Create and activate an environment (example using Conda)
conda create -n streamlit_env python=3.10
conda activate streamlit_env

# 2. Install dependencies
cd streamlit_app
pip install -r requirements.txt

# 3. Launch the dashboard
python -m streamlit run Home.py
```

Run everything from inside `streamlit_app`, because the dataset path is relative. The included `artifacts` folder means the dashboard works without retraining.

### Training and plotting

Training writes its output to `artifacts`, so work on a copy if you want to keep the included results.

```bash
python train_all.py                      # train and evaluate all five models
python train_all.py --models zscore      # train selected models (comma-separated)
python train_all.py --robustness         # include the robustness experiments (slow)
python visualizations.py                 # generate the standalone figures
```

Model names accepted by `--models`: `zscore`, `isolation_forest`, `ocsvm`, `autoencoder`, `lstm_autoencoder`. You can also train from the Model Training page in the dashboard.

### A note on saved models

Some files in `artifacts/models/` and `artifacts/scalers/` are Python pickle files (`.pkl`). Only load pickle files from sources you trust, or retrain the models with `train_all.py`.

## Licence and rights

Different parts of this repository have different rights:

| Part | Rights |
|---|---|
| Source code (`streamlit_app/*.py`, `components/`, `pages/`) | Copyright © 2026 Saeeda Batool. All rights reserved. |
| SKAB dataset (`streamlit_app/SKAB Dataset/`) | GPL-3.0, owned by the original SKAB authors. See the `LICENSE` and `NOTICE.md` files in that folder. |
| Dissertation (`docs/`) | Copyright © 2026 Saeeda Batool. All rights reserved. |

**Source code:** © 2026 Saeeda Batool. All rights reserved. The code is publicly viewable for review and learning, but no licence for reuse, modification or redistribution is granted. Please contact me for permission.

**Dissertation:** © 2026 Saeeda Batool. All rights reserved. The dissertation is publicly viewable, but no licence for reuse or redistribution is granted. Short extracts may be quoted with proper citation, as is normal academic practice. Please contact me for any other permission.

Public availability on GitHub is not the same as a reuse licence. The SKAB data and any other third-party material remain the property of their original owners, and I claim no ownership of them. The saved models, scores and results in `artifacts/` were produced from the SKAB data.

## Citation

Batool, Saeeda. (2026). *Improving Production Planning Using Anomaly Detection*. MSc dissertation, University of Strathclyde.

```bibtex
@mastersthesis{batool2026anomalydetection,
  author = {Batool, Saeeda},
  title  = {Improving Production Planning Using Anomaly Detection},
  school = {University of Strathclyde},
  year   = {2026},
  month  = aug,
  type   = {MSc dissertation}
}
```

The SKAB dataset should be cited as Katser, I. D. and Kozitsin, V. O. (2020), *Skoltech Anomaly Benchmark (SKAB)*, Kaggle, doi:10.34740/KAGGLE/DSV/1693952.

## Acknowledgements

Thanks to my dissertation supervisor and the academic staff at the University of Strathclyde, and to Iurii Katser and Vyacheslav Kozitsin for making SKAB publicly available.

## Contact

Saeeda Batool
saeeda.batool004@gmail.com
