# Log Anomaly Detection Thesis Starter

This repository contains a modular starter pipeline for end-to-end anomaly detection on large-scale server logs.

## What is already implemented in IDE

- Raw log parsing into structured event templates and event IDs
- Sequential window construction and train/test split creation
- Baseline detectors:
  - Rule-based threshold
  - Statistical z-score detector
  - Isolation Forest
- Primary AI models:
  - Autoencoder (reconstruction-error based)
  - LSTM next-event predictor (prediction-error based)
- Evaluation outputs:
  - Precision, recall, F1, false positive rate
  - Training and inference time
- Scalability benchmark script for increasing log volume
- Plot generation for model/baseline comparisons

## Quick start

### 1) Create virtual environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Place raw logs

Put raw log files under `dataset/raw`.

### 3) Run the pipeline

```powershell
python -m src.parsing.parse_logs --raw_dir dataset/raw --out_csv data/parsed/parsed_logs.csv
python -m src.preprocessing.dataset_builder --parsed_csv data/parsed/parsed_logs.csv --out_dir data/splits --window_size 20 --stride 5
python -m src.baselines.run_baselines --train_csv data/splits/train_windows.csv --test_csv data/splits/test_windows.csv --out_json experiments/runs/baselines_metrics.json
python -m src.models.train --model autoencoder --train_csv data/splits/train_windows.csv --test_csv data/splits/test_windows.csv --out_json experiments/runs/model_training.json
python -m src.evaluation.scalability --test_csv data/splits/test_windows.csv --out_csv experiments/runs/scalability.csv --sizes 1000 5000 10000
python -m src.visualization.plots --baselines_json experiments/runs/baselines_metrics.json --model_json experiments/runs/model_training.json --scalability_csv experiments/runs/scalability.csv --out_dir experiments/figures
```

### 4) Optional: apply HDFS block labels before windowing

If you have the HDFS anomaly label file, merge it after parsing and before dataset building:

```powershell
python -m src.parsing.apply_hdfs_labels --parsed_csv data/parsed/parsed_logs.csv --hdfs_labels dataset/raw/anomaly_label.csv --out_csv data/parsed/parsed_logs_labeled.csv
python -m src.preprocessing.dataset_builder --parsed_csv data/parsed/parsed_logs_labeled.csv --out_dir data/splits --processed_dir data/processed --window_size 20 --stride 5
```

### 5) One-command full run (CPU-friendly defaults)

```powershell
python -m src.pipeline.run_all --raw_dir dataset/raw --model autoencoder --epochs 5 --batch_size 32 --sizes 1000 5000 10000
```

If a file named `dataset/raw/anomaly_label.csv` exists, the pipeline will use it automatically.

With an explicit HDFS label file:

```powershell
python -m src.pipeline.run_all --raw_dir dataset/raw --hdfs_labels dataset/raw/anomaly_label.csv --model autoencoder --epochs 5 --batch_size 32
```

The pipeline writes a comparison report to `experiments/reports/experiment_report.md`.

A detailed methods/results/analysis file is available at `experiments/reports/thesis_methods_results_analysis.md`.

If you want to regenerate just the report from existing outputs:

```powershell
python -m src.reporting.generate_report --baselines_json experiments/runs/baselines_metrics.json --model_json experiments/runs/model_training.json --train_csv data/splits/train_windows.csv --test_csv data/splits/test_windows.csv --scalability_csv experiments/runs/scalability.csv --out_md experiments/reports/experiment_report.md
```