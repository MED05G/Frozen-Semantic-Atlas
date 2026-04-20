#!/usr/bin/env python3
"""Generate artifact-backed thesis evaluation figures.

This script intentionally avoids hard-coded external leaderboard numbers.
It only visualizes artifacts generated inside this repository.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from frozen_semantic_atlas.experiment import (
    CANONICAL_ABLATION_RESULTS_PATH,
    CANONICAL_EVAL_RESULTS_PATH,
    CANONICAL_TRAIN_METRICS_PATH,
    LEGACY_EVAL_RESULTS_PATH,
    build_channel_mask,
    collect_gate_weights,
    first_existing_path,
    get_artifact_batch_size,
    load_dataset,
    load_dataset_payload,
    load_model,
    payload_to_dataset,
    pick_artifact_device,
    release_memory,
)


FIGURES_DIR = Path("Figures")
FIGURES_DIR.mkdir(exist_ok=True)
RECONCILED_RESULTS_PATH = Path("results/reconciled_eval_tau090.json")
GATE_STATS_PATH = Path("results/gate_stats.json")
CURRENT_HDFS_ABLATION_PATH = Path("results/ablations/table7_results.json")
SOTA_RESULTS_PATH = Path("results/improvements/sota_comparison.json")
ARTIFACT_BATCH_SIZE = get_artifact_batch_size(128)


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_eval_report() -> Dict:
    if RECONCILED_RESULTS_PATH.exists():
        return read_json(RECONCILED_RESULTS_PATH)
    eval_path = first_existing_path(CANONICAL_EVAL_RESULTS_PATH, LEGACY_EVAL_RESULTS_PATH) or CANONICAL_EVAL_RESULTS_PATH
    return read_json(eval_path)


def eval_test_metrics(report: Dict) -> Dict:
    if "operational_threshold" in report:
        merged = dict(report.get("operational_threshold", {}))
        merged.update(report.get("threshold_independent", {}))
        return merged
    return report.get("test", {})


def eval_efficiency_metrics(report: Dict) -> Dict:
    if "efficiency" in report:
        return report.get("efficiency", {})
    return report.get("deployment", {})


def parse_approx_number(raw) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip().replace(",", "")
    for prefix in ("~", ">", "<"):
        text = text.replace(prefix, "")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    return float(match.group(1))


def parse_param_count(raw) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip().replace(",", "").replace("+", "")
    for prefix in ("~", ">", "<"):
        text = text.replace(prefix, "")
    multiplier = 1.0
    if text.endswith("K"):
        multiplier = 1e3
        text = text[:-1]
    elif text.endswith("M"):
        multiplier = 1e6
        text = text[:-1]
    elif text.endswith("B"):
        multiplier = 1e9
        text = text[:-1]
    try:
        return float(text) * multiplier
    except ValueError:
        return None


def save(name: str) -> None:
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {name}")


def gate_label_correlation() -> None:
    if GATE_STATS_PATH.exists():
        payload = read_json(GATE_STATS_PATH)
        channels = payload.get("channels", [])
        if not channels:
            print("Skipping gate_label_correlation: gate_stats.json has no channel entries.")
            return
        normal_mean = np.array([channel["mean_normal"] for channel in channels], dtype=float)
        anomaly_mean = np.array([channel["mean_anomaly"] for channel in channels], dtype=float)
        normal_std = np.array([channel.get("std_normal", 0.0) for channel in channels], dtype=float)
        anomaly_std = np.array([channel.get("std_anomaly", 0.0) for channel in channels], dtype=float)
    else:
        metrics_path = CANONICAL_TRAIN_METRICS_PATH
        model_path = Path("best_model.pth")
        data_path = Path("hdfs_test.pt")
        if not model_path.exists() or not data_path.exists():
            print("Skipping gate_label_correlation: model, data, or gate stats missing.")
            return

        metrics = read_json(metrics_path) if metrics_path.exists() else {"config": {}}
        config = metrics.get("config", {})
        device = pick_artifact_device("cpu")
        model = load_model(
            model_path=model_path,
            device=device,
            gate_mode=config.get("gate_mode"),
            use_channel_gate=None,
            entropy_source=config.get("entropy_source", "input"),
            entropy_threshold=config.get("entropy_threshold"),
            hard_gate=bool(config.get("hard_gate", False)),
            min_gate=float(config.get("min_gate", 0.0)),
        )
        if bool(config.get("no_gate", False)):
            print("Skipping gate_label_correlation: gate disabled in canonical model.")
            return

        payload = load_dataset_payload(data_path, mmap=True)
        dataset = payload_to_dataset(payload)
        loader = torch.utils.data.DataLoader(dataset, batch_size=ARTIFACT_BATCH_SIZE, shuffle=False)
        channel_mask = build_channel_mask(config.get("channel_mask", "all"), device=device, dtype=torch.float32)
        stats = collect_gate_weights(model, loader, device, channel_mask)
        if not stats:
            print("Skipping gate_label_correlation: no gate statistics collected.")
            return

        del loader, dataset, payload, model
        release_memory()

        normal_mean = np.array(stats["normal_mean"])
        anomaly_mean = np.array(stats["anomaly_mean"])
        normal_std = np.array(stats["normal_std"])
        anomaly_std = np.array(stats["anomaly_std"])

    labels = ["Structure", "Rhythm", "Meaning"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, normal_mean, width, yerr=normal_std, label="Normal", color="#4c78a8")
    ax.bar(x + width / 2, anomaly_mean, width, yerr=anomaly_std, label="Anomaly", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Gate weight")
    ax.set_title("Gate Weights by Class (Artifact-Backed)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    save("gate_label_correlation")


def protocol_aligned_table() -> None:
    baseline_mlp_path = Path("results/baseline_mlp.json")
    baseline_knn_path = Path("results/baseline_knn.json")
    ablations_path = CURRENT_HDFS_ABLATION_PATH if CURRENT_HDFS_ABLATION_PATH.exists() else CANONICAL_ABLATION_RESULTS_PATH
    eval_report = resolve_eval_report()
    test = eval_test_metrics(eval_report)
    efficiency = eval_efficiency_metrics(eval_report)
    rows: List[List[str]] = [
        [
            "No-Gate CNN",
            f"{test.get('auroc', 0):.3f}",
            f"{test.get('auprc', 0):.3f}",
            f"{test.get('f1', 0):.3f}",
            f"{test.get('precision', 0):.3f}",
            f"{test.get('recall', 0):.3f}",
            f"{efficiency.get('latency_ms', 0):.3f} ms",
        ]
    ]
    if baseline_mlp_path.exists():
        mlp = read_json(baseline_mlp_path)
        rows.append([
            "MLP baseline",
            f"{mlp['auroc']:.3f}",
            f"{mlp.get('auprc', 0):.3f}",
            f"{mlp['f1']:.3f}",
            f"{mlp['precision']:.3f}",
            f"{mlp['recall']:.3f}",
            f"{mlp['latency_ms_per_sample']:.3f} ms",
        ])
    if baseline_knn_path.exists():
        knn = read_json(baseline_knn_path)
        rows.append([
            "kNN baseline",
            f"{knn['auroc']:.3f}",
            f"{knn.get('auprc', 0):.3f}",
            f"{knn['f1']:.3f}",
            f"{knn['precision']:.3f}",
            f"{knn['recall']:.3f}",
            f"{knn['latency_ms_per_sample']:.3f} ms",
        ])
    if ablations_path.exists():
        ablations = read_json(ablations_path)
        for row in ablations.get("table_rows", []):
            if row["name"] in {"fusion_baseline", "fusion_no_gate", "meaning_only"}:
                rows.append([
                    row["name"].replace("_", " "),
                    f"{row.get('auroc', row.get('auroc_mean', 0)):.3f}",
                    f"{row.get('auprc', row.get('auprc_mean', 0)):.3f}",
                    f"{row.get('f1', row.get('f1_mean', 0)):.3f}",
                    f"{row.get('precision', row.get('precision_mean', 0)):.3f}",
                    f"{row.get('recall', row.get('recall_mean', 0)):.3f}",
                    "artifact",
                ])

    fig, ax = plt.subplots(figsize=(10, 0.8 + 0.45 * len(rows)))
    ax.axis("off")
    headers = ["Method", "AUROC", "AUPRC", "F1", "Prec", "Rec", "Latency"]
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title("Protocol-Aligned Internal Comparison", fontsize=13, fontweight="bold", pad=16)
    save("sota_comparison_table")


def internal_efficiency_frontier() -> None:
    if not SOTA_RESULTS_PATH.exists():
        print(f"Skipping internal_efficiency_frontier: {SOTA_RESULTS_PATH} missing.")
        return

    eval_report = resolve_eval_report()
    test = eval_test_metrics(eval_report)
    efficiency = eval_efficiency_metrics(eval_report)
    model = eval_report.get("model", {})
    methods = read_json(SOTA_RESULTS_PATH).get("methods", [])
    points = []
    for entry in methods:
        name = entry.get("method", "Unknown")
        latency = parse_approx_number(entry.get("latency_approx"))
        f1 = entry.get("f1")
        params = parse_param_count(entry.get("params_approx"))
        protocol = str(entry.get("protocol", ""))
        color = "#4c78a8"
        if "chronological" in protocol.lower():
            color = "#f58518"
        if "ours" in name.lower():
            latency = float(efficiency.get("latency_ms", latency or 0.0))
            f1 = float(test.get("f1", f1 or 0.0))
            params = float(model.get("trainable_parameters", params or 0.0))
            color = "#2ca02c"
        if latency is None or f1 is None:
            continue
        marker_size = 90 if params is None else max(90, min(340, 18 * np.log10(max(params, 10.0))))
        points.append((name, float(latency), float(f1), marker_size, color))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for name, latency, f1, marker_size, color in points:
        ax.scatter(latency, f1, s=marker_size, c=color, edgecolors="black", alpha=0.85)
        ax.annotate(name, (latency, f1), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Latency (ms/sample, log scale)")
    ax.set_ylabel("F1 Score")
    ax.set_title("Efficiency Frontier (Qualitative Literature Context)")
    ax.grid(True, alpha=0.3)
    save("efficiency_frontier")


def main() -> None:
    print("Generating artifact-backed thesis evaluation figures...")
    gate_label_correlation()
    protocol_aligned_table()
    internal_efficiency_frontier()


if __name__ == "__main__":
    main()
