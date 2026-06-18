# Log Anomaly Detection Experiment Report

## Dataset Summary
- Train rows: 92647
- Test rows: 23162
- Label column: label
- Train label distribution:
```text
label
0    92410
1      237
```
- Test label distribution:
```text
label
0    23103
1       59
```

## Methods Compared
- Rule-based threshold detector
- Statistical z-score detector
- Isolation Forest baseline
- Primary AI model: autoencoder

## Metric Comparison

| Method | Precision | Recall | F1 | False Positive Rate | Train Time (sec) | Inference Time (sec) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rule_based | 0.2436 | 0.3220 | 0.2774 | 0.0026 | 0.0000 | 0.0326 |
| statistical | 0.3562 | 0.8814 | 0.5073 | 0.0041 | 0.0000 | 0.0229 |
| isolation_forest | 0.0534 | 1.0000 | 0.1014 | 0.0453 | 2.4151 | 0.4222 |
| autoencoder | 0.0430 | 1.0000 | 0.0824 | 0.0569 | 156.8832 | 0.6461 |

## Comparison Summary
- Best F1: statistical
- Best precision: statistical
- Lowest false positive rate: rule_based
- Fastest inference: statistical

## Scalability
Scalability was measured on 3 sample sizes. Largest run: 10000 windows, inference time 0.011446 sec.

## Practical Interpretation
- On this CPU-only run, the autoencoder achieves very high recall but at the cost of many false positives. The statistical baseline is the strongest overall tradeoff in this current artifact set because it keeps recall high while remaining fast.
- Isolation Forest reaches perfect recall here but has a noticeably higher false positive rate, so it is useful as a sensitivity-heavy baseline rather than a production default.
- The current pipeline is suitable for thesis experiments, but final claims should be repeated after fixing the exact HDFS/Drain3 parsing configuration you want to use for the final comparison.
