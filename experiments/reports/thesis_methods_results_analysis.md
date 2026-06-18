# Thesis Documentation: Methods, Results, and Analysis

## 1. Research Context and Goal

Large-scale distributed systems generate high-volume logs that contain both routine operational events and rare failure signatures. Manual analysis is slow and error-prone. This project implements an end-to-end anomaly detection pipeline that transforms raw logs into structured event sequences, trains anomaly detectors, compares baseline and AI methods, and evaluates performance under CPU-only constraints.

The primary research goal is to evaluate whether AI sequence/reconstruction-based methods provide better anomaly detection quality than lightweight baselines, while maintaining acceptable runtime for practical operation.

## 2. Project Objectives

1. Parse heterogeneous raw logs into stable event templates.
2. Convert logs into model-ready windowed representations.
3. Train and evaluate an AI anomaly detector.
4. Compare against classical baselines.
5. Measure precision, recall, F1, false positive rate (FPR), and runtime.
6. Evaluate basic scalability behavior.
7. Produce reproducible artifacts and thesis-ready summaries.

## 3. Data and Labeling Strategy

### 3.1 Data Sources

The implemented pipeline supports HDFS and BGL log styles from public sources and uses local raw files under dataset/raw.

### 3.2 Labeling

The current pipeline uses two labeling paths:

1. BGL heuristic labeling during parsing:
   - Lines starting with '-' are treated as normal.
   - Other leading tokens are treated as anomalous.
2. HDFS label merge:
   - Block-level labels are read from anomaly_label.csv.
   - BlockId values are extracted from parsed HDFS lines.
   - Labels are merged into parsed logs using BlockId mapping.

This labeling supports supervised evaluation while keeping preprocessing modular.

### 3.3 Train/Test Split (Current Run)

From the latest generated report:

- Train rows: 92,647
- Test rows: 23,162
- Train label distribution: 92,410 normal, 237 anomaly
- Test label distribution: 23,103 normal, 59 anomaly

The class imbalance is severe, which strongly affects precision/FPR behavior.

## 4. Methodology

## 4.1 Parsing and Structuring

Raw lines are normalized into event templates and hashed into EventId values. For HDFS-compatible lines, BlockId is extracted with a pattern match and persisted for later label mapping.

## 4.2 Sequence Construction

EventIds are transformed into fixed-size sliding windows.

- Window size: 20
- Stride: 5

A window label is set as anomalous if any event in the window is anomalous.

## 4.3 Feature Engineering

Two feature views are used depending on method:

1. Bag-of-events vectors (for autoencoder and Isolation Forest)
2. Integer event sequences (for LSTM next-event prediction)

An UNK token is included to handle unseen events safely in test-time transforms.

## 4.4 Compared Methods

### 4.4.1 Rule-Based Baseline

A window is marked anomalous when unique-event count crosses a threshold.

### 4.4.2 Statistical Baseline

Uses z-score style deviation on normalized unique-event characteristics.

### 4.4.3 Isolation Forest

Classical unsupervised anomaly detection over bag-of-events features.

### 4.4.4 Autoencoder (Primary AI Model in Current Run)

A feed-forward autoencoder learns reconstruction of mostly normal patterns.

- Anomaly score: reconstruction error
- Decision threshold: empirical high quantile of errors

### 4.4.5 LSTM (Implemented, not primary in latest run)

Next-event sequence model where anomaly score comes from prediction loss.

## 4.5 Evaluation Metrics

The following metrics are computed for each method:

1. Precision
2. Recall
3. F1 score
4. False Positive Rate (FPR)
5. Training time (seconds)
6. Inference time (seconds)

## 4.6 Scalability Test

A basic scalability benchmark measures inference time as the number of windows increases.

Current recorded points:

- 500 windows: 0.0006637 sec
- 1000 windows: 0.0009869 sec

## 5. Quantitative Results (Current Artifacts)

| Method | Precision | Recall | F1 | FPR | Train Time (s) | Inference Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-based | 0.2436 | 0.3220 | 0.2774 | 0.0026 | 0.0000 | 0.0298 |
| Statistical | 0.3562 | 0.8814 | 0.5073 | 0.0041 | 0.0000 | 0.0265 |
| Isolation Forest | 0.0534 | 1.0000 | 0.1014 | 0.0453 | 2.2359 | 0.4215 |
| Autoencoder | 0.0422 | 1.0000 | 0.0810 | 0.0579 | 47.9042 | 0.4666 |

## 6. Comparative Analysis

## 6.1 Best Method by Metric

1. Best F1: Statistical baseline
2. Best precision: Statistical baseline
3. Lowest FPR: Rule-based baseline
4. Highest recall: Isolation Forest and Autoencoder
5. Fastest inference: Statistical baseline

## 6.2 Interpretation

### Statistical baseline as strongest tradeoff

The statistical method delivers the best F1 and best precision while maintaining high recall and low runtime, making it the strongest overall option in the current CPU-only configuration.

### Rule-based as conservative detector

The rule-based method has very low FPR and moderate precision but misses many anomalies (lower recall). This is useful when false alarms are expensive.

### Isolation Forest and autoencoder as sensitivity-heavy detectors

Both methods hit recall of 1.0 but with much lower precision and higher FPR. They catch nearly all anomalies but generate many false positives. In this run, the autoencoder is also the most expensive to train.

## 6.3 Why the AI model underperformed on precision/F1

Likely contributors in current setup:

1. Severe class imbalance (very few positives).
2. Threshold calibration based on score quantile without validation optimization.
3. Lightweight architecture and default hyperparameters tuned for stability, not final performance.
4. Parser simplification relative to richer Drain3-like structure.

## 7. Validity, Risks, and Limitations

1. Label quality dependency:
   - HDFS results depend on correctness and coverage of BlockId label mapping.
2. Heuristic BGL labeling:
   - Useful for experimentation, but not equivalent to official ground-truth procedures.
3. Domain drift:
   - Event distributions can change across systems and time.
4. Single-environment timing:
   - Runtime values are from a CPU-only laptop environment.
5. Limited scalability points:
   - Current benchmark includes only two sample sizes.

## 8. Improvement Plan

1. Add parser ablation study:
   - Compare current parser vs Drain3 on the same data split.
2. Add threshold tuning protocol:
   - Optimize threshold on validation split for F1 or precision-recall target.
3. Expand model ablations:
   - Compare autoencoder vs LSTM under matched resource budgets.
4. Improve imbalance handling:
   - Calibrated thresholding, cost-sensitive objective, or sampling strategy.
5. Expand scalability protocol:
   - Add at least 5 to 7 volume points and include memory usage.
6. Add repeated runs:
   - Report mean and standard deviation across seeds.

## 9. Reproducibility and Artifacts

Main generated artifacts:

1. Parsed logs:
   - data/parsed/parsed_logs.csv
   - data/parsed/parsed_logs_labeled.csv
2. Splits and processed tensors:
   - data/splits/train_windows.csv
   - data/splits/test_windows.csv
   - data/processed/x_train_bow.npy
   - data/processed/x_test_bow.npy
   - data/processed/y_train.npy
   - data/processed/y_test.npy
3. Metrics and scalability outputs:
   - experiments/runs/baselines_metrics.json
   - experiments/runs/model_training.json
   - experiments/runs/scalability.csv
4. Figures and summaries:
   - experiments/figures/*
   - experiments/reports/experiment_report.md

## 10. Conclusion

The implemented pipeline successfully delivers an end-to-end anomaly detection workflow with modular design, reproducible outputs, and comparative evaluation. In the current CPU-only run, classical statistical detection outperforms the tested autoencoder on F1 and precision, while AI and Isolation Forest variants provide maximal sensitivity at the cost of false positives. This provides a strong empirical foundation for a thesis narrative centered on tradeoffs between detection quality, alert burden, and computational cost.
