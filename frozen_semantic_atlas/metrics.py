import io
import time
from typing import Iterable

import numpy as np
import torch


def compute_auroc(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:
        raise ImportError("scikit-learn is required for AUROC") from exc
    return float(roc_auc_score(y_true, y_score))


def compute_f1(y_true: Iterable[int], y_score: Iterable[float], threshold: float = 0.5) -> float:
    try:
        from sklearn.metrics import f1_score
    except ImportError as exc:
        raise ImportError("scikit-learn is required for F1") from exc
    y_true_arr = np.array(list(y_true))
    y_pred = (np.array(list(y_score)) >= threshold).astype(int)
    return float(f1_score(y_true_arr, y_pred))


def measure_latency_ms(
    model: torch.nn.Module, input_tensor: torch.Tensor, warmup: int = 10, runs: int = 100
) -> float:
    device = torch.device("cpu")
    model = model.to(device)
    input_tensor = input_tensor.to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(input_tensor)
        end = time.perf_counter()
    avg_ms = (end - start) * 1000.0 / max(1, runs)
    return float(avg_ms)


def model_size_mb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size_bytes = buffer.tell()
    return float(size_bytes) / (1024.0 * 1024.0)


def report_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    threshold: float = 0.5,
    warmup: int = 10,
    runs: int = 100,
) -> dict:
    return {
        "auroc": compute_auroc(y_true, y_score),
        "f1": compute_f1(y_true, y_score, threshold=threshold),
        "latency_ms": measure_latency_ms(model, sample_input, warmup=warmup, runs=runs),
        "model_size_mb": model_size_mb(model),
    }
