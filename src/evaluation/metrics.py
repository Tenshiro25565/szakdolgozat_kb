from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix


@dataclass
class EvalResult:
    precision: float
    recall: float
    f1: float
    false_positive_rate: float


def compute_classification_metrics(y_true, y_pred) -> EvalResult:
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return EvalResult(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        false_positive_rate=float(fpr),
    )
