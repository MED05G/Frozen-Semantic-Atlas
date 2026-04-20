from __future__ import annotations

import bisect
import gc
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .metrics import measure_latency_ms, model_size_mb
from .model import GatedTinyCNN


SCHEMA_VERSION = "frozen-semantic-atlas-exp-v1"
DEFAULT_THRESHOLD_RANGE = np.linspace(0.0, 1.0, 201)
RESULTS_DIR = Path("results")
ABLATIONS_DIR = RESULTS_DIR / "ablations"
LEGACY_DIR = Path("legacy")
LEGACY_RESULTS_DIR = LEGACY_DIR / "results"
CANONICAL_TRAIN_METRICS_PATH = RESULTS_DIR / "train_metrics.json"
CANONICAL_TRAIN_HISTORY_PATH = RESULTS_DIR / "train_history.json"
CANONICAL_EVAL_RESULTS_PATH = RESULTS_DIR / "eval_results.json"
LEGACY_EVAL_RESULTS_PATH = LEGACY_RESULTS_DIR / "eval_results.json"
CANONICAL_ABLATION_RESULTS_PATH = ABLATIONS_DIR / "table7_results.json"
LEGACY_ABLATION_RESULTS_PATH = RESULTS_DIR / "ablation_complete.json"
VALID_GATE_MODES = ("none", "se", "entropy", "entropy_se")


class TensorArtifactDataset(Dataset):
    def __init__(
        self,
        x: Optional[torch.Tensor] = None,
        x_chunks: Optional[List[torch.Tensor]] = None,
        y: Optional[torch.Tensor] = None,
        start: int = 0,
        end: Optional[int] = None,
    ) -> None:
        self.x = x
        self.x_chunks = x_chunks or []
        self.y = y
        self.start = start
        self.end = end if end is not None else self._infer_total_length()
        if self.end < self.start:
            raise ValueError("Dataset slice end must be >= start.")
        if self.x is None and not self.x_chunks:
            raise ValueError("TensorArtifactDataset requires either x or x_chunks.")
        self._offsets = [0]
        if self.x_chunks:
            for chunk in self.x_chunks:
                self._offsets.append(self._offsets[-1] + int(chunk.shape[0]))

    def _infer_total_length(self) -> int:
        if self.x is not None:
            return int(self.x.shape[0])
        return int(sum(chunk.shape[0] for chunk in self.x_chunks))

    def __len__(self) -> int:
        return self.end - self.start

    def _get_x(self, absolute_index: int) -> torch.Tensor:
        if self.x is not None:
            return self.x[absolute_index]
        chunk_idx = bisect.bisect_right(self._offsets, absolute_index) - 1
        local_idx = absolute_index - self._offsets[chunk_idx]
        return self.x_chunks[chunk_idx][local_idx]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        absolute_index = self.start + index
        x_item = self._get_x(absolute_index).float()
        if self.y is None:
            raise ValueError("Dataset has no labels.")
        y_item = self.y[absolute_index]
        if y_item.ndim == 0:
            y_item = y_item.view(1)
        return x_item, y_item.float()


def load_dataset_payload(path: Path, mmap: bool = False) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", mmap=mmap, weights_only=False)


def load_dataset(path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    payload = load_dataset_payload(path, mmap=False)
    if "x" in payload:
        x = payload["x"]
    elif "x_chunks" in payload:
        x = torch.cat(payload["x_chunks"], dim=0)
    else:
        raise KeyError(f"No x data in {path}")
    y = payload.get("y")
    if y is None:
        raise KeyError(f"No y labels in {path}")
    if y.ndim == 1:
        y = y.view(-1, 1)
    return x.float(), y.float()


def payload_num_samples(payload: Dict[str, Any]) -> int:
    if "x" in payload:
        return int(payload["x"].shape[0])
    if "x_chunks" in payload:
        return int(sum(chunk.shape[0] for chunk in payload["x_chunks"]))
    raise KeyError("Payload does not contain x or x_chunks.")


def payload_labels(payload: Dict[str, Any], start: int = 0, end: Optional[int] = None) -> torch.Tensor:
    y = payload.get("y")
    if y is None:
        raise KeyError("Payload does not contain y labels.")
    if y.ndim == 1:
        y = y.view(-1, 1)
    end = len(y) if end is None else end
    return y[start:end].float()


def payload_to_dataset(
    payload: Dict[str, Any],
    start: int = 0,
    end: Optional[int] = None,
) -> TensorArtifactDataset:
    x = payload.get("x")
    x_chunks = payload.get("x_chunks")
    y = payload.get("y")
    if y is not None and y.ndim == 1:
        y = y.view(-1, 1)
    return TensorArtifactDataset(x=x, x_chunks=x_chunks, y=y, start=start, end=end)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def first_existing_path(*paths: Path) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def enable_legacy_numpy_pickle_compat() -> None:
    """Alias legacy numpy pickle module paths used by older artifacts."""
    import numpy.core.numeric as numeric

    sys.modules.setdefault("numpy._core.numeric", numeric)


def load_pickle_compat(path: Path) -> Any:
    enable_legacy_numpy_pickle_compat()
    with path.open("rb") as handle:
        return pickle.load(handle)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(choice: str) -> torch.device:
    if choice == "cuda":
        return torch.device("cuda")
    if choice == "mps":
        return torch.device("mps")
    if choice == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_artifact_device(default: str = "cpu") -> torch.device:
    choice = os.getenv("FSA_ARTIFACT_DEVICE") or os.getenv("HIDS_ARTIFACT_DEVICE", default)
    choice = choice.strip().lower()
    if choice not in {"auto", "cpu", "cuda", "mps"}:
        choice = default
    return pick_device(choice)


def get_artifact_batch_size(default: int = 128) -> int:
    raw = os.getenv("FSA_ARTIFACT_BATCH_SIZE") or os.getenv("HIDS_ARTIFACT_BATCH_SIZE")
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def resolve_gate_mode(
    gate_mode: Optional[str] = None,
    no_gate: Optional[bool] = None,
    default: str = "entropy_se",
) -> str:
    if gate_mode is not None:
        if gate_mode not in VALID_GATE_MODES:
            raise ValueError(f"Unsupported gate mode: {gate_mode}")
        return gate_mode
    if no_gate is not None:
        return "none" if bool(no_gate) else default
    if default not in VALID_GATE_MODES:
        raise ValueError(f"Unsupported default gate mode: {default}")
    return default


def chronological_train_val_split(
    x: torch.Tensor,
    y: torch.Tensor,
    val_ratio: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0 < val_ratio < 1:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    n = x.shape[0]
    split_idx = max(1, min(n - 1, int(n * (1 - val_ratio))))
    return x[:split_idx], y[:split_idx], x[split_idx:], y[split_idx:]


def build_channel_mask(
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if mode == "all":
        return None
    mask = torch.zeros(3, device=device, dtype=dtype)
    if mode == "structure":
        mask[0] = 1
    elif mode == "rhythm":
        mask[1] = 1
    elif mode == "meaning":
        mask[2] = 1
    else:
        raise ValueError(f"Unsupported channel mode: {mode}")
    return mask.view(1, 3, 1, 1)


def apply_channel_mask(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x
    return x * mask


def apply_modality_dropout(x: torch.Tensor, p: float = 0.3) -> torch.Tensor:
    if p <= 0:
        return x
    if torch.rand(1, device=x.device).item() >= p:
        return x
    channel = int(torch.randint(0, x.shape[1], (1,), device=x.device).item())
    dropped = x.clone()
    dropped[:, channel, :, :] = 0
    return dropped


def compute_pos_weight(y_train: torch.Tensor, cap: float = 5.0) -> float:
    pos = y_train.sum().item()
    neg = float(y_train.numel() - pos)
    return float(min(cap, (neg / max(1.0, pos)) ** 0.5))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_probs >= threshold).astype(int)
    metrics = {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true.size else 0.0,
    }
    if len(np.unique(y_true)) > 1:
        metrics["auroc"] = float(roc_auc_score(y_true, y_probs))
        metrics["auprc"] = float(average_precision_score(y_true, y_probs))
    else:
        metrics["auroc"] = 0.0
        metrics["auprc"] = 0.0
    return metrics


def find_best_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    metric: str = "f1",
    thresholds: Iterable[float] = DEFAULT_THRESHOLD_RANGE,
) -> Tuple[float, float]:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in thresholds:
        metrics = compute_binary_metrics(y_true, y_probs, float(threshold))
        if metric not in metrics:
            raise ValueError(f"Unsupported threshold metric: {metric}")
        score = metrics[metric]
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, float(best_score)


def get_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    channel_mask: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true_list = []
    y_probs_list = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            x_batch = apply_channel_mask(x_batch, channel_mask)
            logits = model(x_batch)
            probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            y_probs_list.append(probs)
            y_true_list.append(y_batch.squeeze(1).cpu().numpy())
    y_true = np.concatenate(y_true_list) if y_true_list else np.array([])
    y_probs = np.concatenate(y_probs_list) if y_probs_list else np.array([])
    return y_true, y_probs


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    channel_mask: Optional[torch.Tensor],
    threshold: float,
) -> Dict[str, float]:
    y_true, y_probs = get_predictions(model, loader, device, channel_mask)
    return compute_binary_metrics(y_true, y_probs, threshold)


def infer_entropy_source_from_state_dict(state_dict: Dict[str, Any], fallback: str = "input") -> str:
    if any(key.startswith("pre_gate.") for key in state_dict):
        return "preconv"
    return fallback


def infer_gate_mode_from_state_dict(state_dict: Dict[str, Any], fallback: str = "entropy_se") -> str:
    if any(key.startswith("channel_gate.fc1") or key.startswith("channel_gate.fc2") for key in state_dict):
        return fallback
    return "none" if fallback == "none" else fallback


def load_model(
    model_path: Path,
    device: torch.device,
    gate_mode: Optional[str] = None,
    use_channel_gate: Optional[bool] = None,
    entropy_source: str = "input",
    entropy_threshold: Optional[float] = None,
    hard_gate: bool = False,
    min_gate: float = 0.0,
) -> GatedTinyCNN:
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    fallback_gate_mode = resolve_gate_mode(gate_mode=gate_mode, no_gate=(False if use_channel_gate is None else not use_channel_gate))
    resolved_gate_mode = infer_gate_mode_from_state_dict(state_dict, fallback=fallback_gate_mode)
    resolved_entropy_source = infer_entropy_source_from_state_dict(state_dict, fallback=entropy_source)
    model = GatedTinyCNN(
        gate_mode=resolved_gate_mode,
        entropy_source=resolved_entropy_source,
        entropy_threshold=entropy_threshold,
        hard_gate=hard_gate,
        min_gate=min_gate,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def collect_gate_weights(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    channel_mask: Optional[torch.Tensor],
) -> Dict[str, List[float]]:
    model.eval()
    normal_gates: List[np.ndarray] = []
    anomaly_gates: List[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            x_batch = apply_channel_mask(x_batch, channel_mask)
            _ = model(x_batch)
            gate = getattr(model, "get_channel_weights", lambda: None)()
            if gate is None:
                continue
            gate_np = gate.view(-1, 3).cpu().numpy()
            labels = y_batch.squeeze(1).cpu().numpy()
            for idx, label in enumerate(labels):
                if label == 0:
                    normal_gates.append(gate_np[idx].copy())
                else:
                    anomaly_gates.append(gate_np[idx].copy())
    result: Dict[str, List[float]] = {}
    if normal_gates:
        normal_arr = np.array(normal_gates)
        result["normal_mean"] = normal_arr.mean(axis=0).tolist()
        result["normal_std"] = normal_arr.std(axis=0).tolist()
    if anomaly_gates:
        anomaly_arr = np.array(anomaly_gates)
        result["anomaly_mean"] = anomaly_arr.mean(axis=0).tolist()
        result["anomaly_std"] = anomaly_arr.std(axis=0).tolist()
    return result


def compute_deployment_metrics(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    warmup: int = 10,
    runs: int = 100,
) -> Dict[str, float]:
    latency_ms = measure_latency_ms(model, sample_input, warmup=warmup, runs=runs)
    throughput = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    return {
        "latency_ms": float(latency_ms),
        "throughput_per_sec": float(throughput),
        "model_size_mb": float(model_size_mb(model)),
        "parameters": int(sum(param.numel() for param in model.parameters())),
    }


def summarize_dataset(y: torch.Tensor) -> Dict[str, int]:
    y_flat = y.squeeze().cpu().numpy()
    return {
        "samples": int(len(y_flat)),
        "normal": int((y_flat == 0).sum()),
        "anomaly": int((y_flat == 1).sum()),
    }


def build_experiment_report(
    run_name: str,
    config: Dict[str, Any],
    dataset: Dict[str, Any],
    validation: Dict[str, Any],
    test: Dict[str, Any],
    artifacts: Dict[str, Any],
    test_oracle: Optional[Dict[str, Any]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    deployment: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "config": config,
        "dataset": dataset,
        "validation": validation,
        "test": test,
        "artifacts": artifacts,
    }
    if test_oracle is not None:
        report["test_oracle"] = test_oracle
    if diagnostics is not None:
        report["diagnostics"] = diagnostics
    if deployment is not None:
        report["deployment"] = deployment
    return report


def validate_experiment_report(report: Dict[str, Any]) -> None:
    required = ["schema_version", "run_name", "config", "dataset", "validation", "test", "artifacts"]
    missing = [key for key in required if key not in report]
    if missing:
        raise ValueError(f"Missing report keys: {missing}")


def load_report(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_operating_threshold(
    threshold_override: Optional[float],
    metrics_payload: Optional[Dict[str, Any]],
    default: float = 0.5,
) -> Tuple[float, str]:
    if threshold_override is not None:
        return float(threshold_override), "cli_override"
    if metrics_payload and "validation" in metrics_payload:
        validation = metrics_payload["validation"]
        if "best_threshold" in validation:
            return float(validation["best_threshold"]), "validation_metrics"
    return float(default), "default_0.5"


def benchmark_cpu_model(
    model_path: Path,
    sample_input: torch.Tensor,
    gate_mode: Optional[str],
    use_channel_gate: Optional[bool],
    entropy_source: str,
    entropy_threshold: Optional[float],
    hard_gate: bool,
    min_gate: float,
) -> Dict[str, float]:
    cpu_model = load_model(
        model_path=model_path,
        device=torch.device("cpu"),
        gate_mode=gate_mode,
        use_channel_gate=use_channel_gate,
        entropy_source=entropy_source,
        entropy_threshold=entropy_threshold,
        hard_gate=hard_gate,
        min_gate=min_gate,
    )
    return compute_deployment_metrics(cpu_model, sample_input.cpu())


def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
