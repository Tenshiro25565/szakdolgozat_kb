from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from src.preprocessing.encoding import EventVocabulary
from src.evaluation.metrics import compute_classification_metrics
from src.utils.io import write_json, ensure_dir

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "PyTorch is required for src.models.train. Install CPU build with: "
        "pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc


def _parse_windows(series: pd.Series) -> list[list[str]]:
    return [str(x).split() for x in series.tolist()]


def train_autoencoder(
    train_windows: list[list[str]],
    test_windows: list[list[str]],
    y_true: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
) -> dict:
    from src.models.autoencoder_detector import EventAutoEncoder

    vocab = EventVocabulary().fit(train_windows)
    x_train = vocab.transform_bow(train_windows)
    x_test = vocab.transform_bow(test_windows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EventAutoEncoder(input_dim=x_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()
    train_time = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        xt = torch.tensor(x_test, dtype=torch.float32, device=device)
        recon = model(xt)
        errors = ((recon - xt) ** 2).mean(dim=1).cpu().numpy()
        infer_time = time.perf_counter() - t0

    threshold = float(np.quantile(errors, 0.95))
    y_pred = (errors >= threshold).astype(int)
    metrics = compute_classification_metrics(y_true, y_pred)

    return {
        "model_type": "autoencoder",
        "threshold": threshold,
        "train_time_sec": train_time,
        "inference_time_sec": infer_time,
        "mean_error": float(np.mean(errors)),
        "vocab_size": int(x_train.shape[1]),
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "false_positive_rate": metrics.false_positive_rate,
    }


def train_lstm(
    train_windows: list[list[str]],
    test_windows: list[list[str]],
    y_true: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
) -> dict:
    from src.models.lstm_detector import LSTMNextEventPredictor

    vocab = EventVocabulary().fit(train_windows)
    x_train = vocab.transform_sequences(train_windows)
    x_test = vocab.transform_sequences(test_windows)

    if x_train.shape[1] < 2:
        raise ValueError("Need window_size >= 2 for LSTM next-event prediction")

    x_in = x_train[:, :-1]
    y_out = x_train[:, 1:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMNextEventPredictor(vocab_size=len(vocab.idx_to_event)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.tensor(x_in, dtype=torch.long), torch.tensor(y_out, dtype=torch.long))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss.backward()
            opt.step()
    train_time = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        xt = torch.tensor(x_test[:, :-1], dtype=torch.long, device=device)
        yt = torch.tensor(x_test[:, 1:], dtype=torch.long, device=device)
        logits = model(xt)
        per_step = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            yt.reshape(-1),
            reduction="none",
        ).reshape(xt.shape[0], xt.shape[1])
        errors = per_step.mean(dim=1).cpu().numpy()
        infer_time = time.perf_counter() - t0

    threshold = float(np.quantile(errors, 0.95))
    y_pred = (errors >= threshold).astype(int)
    metrics = compute_classification_metrics(y_true, y_pred)

    return {
        "model_type": "lstm",
        "threshold": threshold,
        "train_time_sec": train_time,
        "inference_time_sec": infer_time,
        "mean_error": float(np.mean(errors)),
        "vocab_size": int(len(vocab.idx_to_event)),
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "false_positive_rate": metrics.false_positive_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI anomaly model and compute default threshold")
    parser.add_argument("--model", choices=["autoencoder", "lstm"], default="autoencoder")
    parser.add_argument("--train_csv", type=Path, default=Path("data/splits/train_windows.csv"))
    parser.add_argument("--test_csv", type=Path, default=Path("data/splits/test_windows.csv"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out_json", type=Path, default=Path("experiments/runs/model_training.json"))
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    train_windows = _parse_windows(train_df["window"])
    test_windows = _parse_windows(test_df["window"])
    y_true = test_df["label"].astype(int).to_numpy()

    if args.model == "autoencoder":
        output = train_autoencoder(train_windows, test_windows, y_true, args.epochs, args.batch_size, args.lr)
    else:
        output = train_lstm(train_windows, test_windows, y_true, args.epochs, args.batch_size, args.lr)

    ensure_dir(args.out_json.parent)
    write_json(output, args.out_json)
    print(f"Saved model training summary to {args.out_json}")


if __name__ == "__main__":
    main()
