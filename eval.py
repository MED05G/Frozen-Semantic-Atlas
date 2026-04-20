from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from frozen_semantic_atlas.experiment import (
    CANONICAL_EVAL_RESULTS_PATH,
    CANONICAL_TRAIN_METRICS_PATH,
    benchmark_cpu_model,
    build_channel_mask,
    build_experiment_report,
    collect_gate_weights,
    compute_binary_metrics,
    find_best_threshold,
    get_predictions,
    load_dataset_payload,
    load_model,
    load_pickle_compat,
    load_report,
    pick_device,
    payload_labels,
    payload_to_dataset,
    resolve_gate_mode,
    resolve_operating_threshold,
    save_json,
    summarize_dataset,
    timestamp,
    validate_experiment_report,
)
from frozen_semantic_atlas.xai import GradCAM, hot_pixels, map_pixels_to_templates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen Semantic Atlas evaluation with validation-frozen thresholding."
    )
    parser.add_argument("--model-path", default="best_model.pth")
    parser.add_argument("--test-path", default="hdfs_test.pt")
    parser.add_argument("--train-path", default="hdfs_train.pt")
    parser.add_argument("--atlas-path", default="frozen_atlas.pkl")
    parser.add_argument("--metrics-path", default=str(CANONICAL_TRAIN_METRICS_PATH))
    parser.add_argument("--results-path", default=str(CANONICAL_EVAL_RESULTS_PATH))
    parser.add_argument("--threshold", type=float, default=None, help="Explicit threshold override.")
    parser.add_argument("--channel-mask", choices=["all", "structure", "rhythm", "meaning"], default="all")
    parser.add_argument("--gate-mode", choices=["none", "se", "entropy", "entropy_se"], default=None)
    parser.add_argument("--entropy-source", choices=["input", "preconv"], default="input")
    parser.add_argument("--entropy-threshold", type=float, default=None)
    parser.add_argument("--hard-gate", action="store_true")
    parser.add_argument("--min-gate", type=float, default=0.0)
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--gradcam-samples", type=int, default=3)
    return parser.parse_args()


def load_optional_report(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return load_report(path)


def resolve_model_config(args: argparse.Namespace, metrics_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    config = metrics_payload.get("config", {}) if metrics_payload else {}
    gate_mode = resolve_gate_mode(
        gate_mode=args.gate_mode or config.get("gate_mode"),
        no_gate=(args.no_gate or bool(config.get("no_gate", False))),
    )
    return {
        "channel_mask": args.channel_mask if args.channel_mask != "all" else config.get("channel_mask", "all"),
        "gate_mode": gate_mode,
        "no_gate": gate_mode == "none",
        "entropy_source": config.get("entropy_source", args.entropy_source),
        "entropy_threshold": config.get("entropy_threshold", args.entropy_threshold),
        "hard_gate": args.hard_gate or bool(config.get("hard_gate", False)),
        "min_gate": config.get("min_gate", args.min_gate),
    }


def build_gradcam_summary(
    model: torch.nn.Module,
    x_test: Any,
    y_true: np.ndarray,
    preds: np.ndarray,
    atlas_path: Path,
    limit: int,
    device: torch.device,
) -> Dict[str, Any]:
    if limit <= 0 or not atlas_path.exists():
        return {}
    try:
        atlas = load_pickle_compat(atlas_path)
    except Exception as exc:
        return {"error": f"atlas_load_failed: {exc}"}

    tp_indices = np.where((y_true == 1) & (preds == 1))[0][:limit]
    if tp_indices.size == 0:
        return {"samples": [], "note": "No true positives available for Grad-CAM."}

    gradcam = GradCAM(model, model.block3)
    summaries: List[Dict[str, Any]] = []
    for sample_idx in tp_indices.tolist():
        sample = x_test[sample_idx][0].unsqueeze(0).to(device)
        heatmap = gradcam(sample)[0].cpu().numpy()
        threshold = float(np.quantile(heatmap, 0.9))
        pixels = hot_pixels(heatmap, threshold=threshold, top_k=10)
        templates = map_pixels_to_templates(pixels, atlas)[:5]
        summaries.append(
            {
                "sample_index": sample_idx,
                "heatmap_threshold": threshold,
                "top_templates": [template_id for template_id, _ in templates],
            }
        )
    return {"samples": summaries}


def main() -> None:
    args = parse_args()

    model_path = Path(args.model_path)
    test_path = Path(args.test_path)
    train_path = Path(args.train_path)
    atlas_path = Path(args.atlas_path)
    metrics_path = Path(args.metrics_path)
    results_path = Path(args.results_path)

    if not model_path.exists() or not test_path.exists():
        raise FileNotFoundError("Model or test tensor missing. Run training and preprocessing first.")

    metrics_payload = load_optional_report(metrics_path)
    model_config = resolve_model_config(args, metrics_payload)
    device = pick_device(args.device)
    model = load_model(
        model_path=model_path,
        device=device,
        gate_mode=model_config["gate_mode"],
        use_channel_gate=None,
        entropy_source=model_config["entropy_source"],
        entropy_threshold=model_config["entropy_threshold"],
        hard_gate=model_config["hard_gate"],
        min_gate=model_config["min_gate"],
    )
    channel_mask = build_channel_mask(model_config["channel_mask"], device=device, dtype=torch.float32)

    test_payload = load_dataset_payload(test_path, mmap=True)
    test_ds = payload_to_dataset(test_payload)
    y_test = payload_labels(test_payload)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    y_test_true, y_test_probs = get_predictions(model, test_loader, device, channel_mask)

    operating_threshold, threshold_source = resolve_operating_threshold(args.threshold, metrics_payload)
    test_metrics = compute_binary_metrics(y_test_true, y_test_probs, threshold=operating_threshold)
    test_metrics["accuracy"] = float(accuracy_score(y_test_true, (y_test_probs >= operating_threshold).astype(int)))
    test_metrics["threshold_source"] = threshold_source

    oracle_threshold, oracle_f1 = find_best_threshold(y_test_true, y_test_probs, metric="f1")
    test_oracle = compute_binary_metrics(y_test_true, y_test_probs, threshold=oracle_threshold)
    test_oracle["accuracy"] = float(accuracy_score(y_test_true, (y_test_probs >= oracle_threshold).astype(int)))
    test_oracle["selection_note"] = "Supplementary analysis only; threshold selected on test labels."
    test_oracle["best_f1"] = oracle_f1

    confusion = confusion_matrix(y_test_true, (y_test_probs >= operating_threshold).astype(int))
    report_text = classification_report(
        y_test_true,
        (y_test_probs >= operating_threshold).astype(int),
        digits=4,
        zero_division=0,
        target_names=["Normal", "Anomaly"],
    )

    dataset_summary = {"test": summarize_dataset(y_test)}
    if train_path.exists():
        y_train = payload_labels(load_dataset_payload(train_path, mmap=True))
        dataset_summary["train"] = summarize_dataset(y_train)

    validation_summary: Dict[str, Any]
    if metrics_payload and "validation" in metrics_payload:
        validation_summary = dict(metrics_payload["validation"])
    else:
        validation_summary = {
            "selection_metric": "external",
            "best_threshold": operating_threshold,
            "note": "No training report found; evaluation defaulted to CLI/default threshold.",
        }

    gate_analysis = {}
    if model_config["gate_mode"] != "none":
        gate_analysis = collect_gate_weights(model, test_loader, device, channel_mask)

    deployment = benchmark_cpu_model(
        model_path=model_path,
        sample_input=test_ds[0][0].unsqueeze(0),
        gate_mode=model_config["gate_mode"],
        use_channel_gate=None,
        entropy_source=model_config["entropy_source"],
        entropy_threshold=model_config["entropy_threshold"],
        hard_gate=model_config["hard_gate"],
        min_gate=model_config["min_gate"],
    )

    gradcam = build_gradcam_summary(
        model=model,
        x_test=test_ds,
        y_true=y_test_true,
        preds=(y_test_probs >= operating_threshold).astype(int),
        atlas_path=atlas_path,
        limit=args.gradcam_samples,
        device=device,
    )

    report = build_experiment_report(
        run_name=metrics_payload.get("run_name", model_path.stem) if metrics_payload else model_path.stem,
        config={
            "created_at": timestamp(),
            "model_path": str(model_path),
            "test_path": str(test_path),
            "metrics_path": str(metrics_path) if metrics_payload else "",
            "device": str(device),
            **model_config,
        },
        dataset=dataset_summary,
        validation=validation_summary,
        test=test_metrics,
        artifacts={
            "model_path": str(model_path),
            "metrics_path": str(metrics_path) if metrics_payload else "",
            "results_path": str(results_path),
        },
        test_oracle=test_oracle,
        diagnostics={
            "confusion_matrix": {
                "true_negatives": int(confusion[0, 0]),
                "false_positives": int(confusion[0, 1]),
                "false_negatives": int(confusion[1, 0]),
                "true_positives": int(confusion[1, 1]),
            },
            "classification_report": report_text,
            "gate_analysis": gate_analysis,
            "gradcam": gradcam,
        },
        deployment=deployment,
    )
    validate_experiment_report(report)
    save_json(results_path, report)

    print(f"Saved evaluation report to {results_path}")
    print(
        f"Operating threshold {operating_threshold:.2f} ({threshold_source}) | "
        f"F1={test_metrics['f1']:.4f} | Precision={test_metrics['precision']:.4f} | "
        f"Recall={test_metrics['recall']:.4f}"
    )
    print(
        f"Supplemental test oracle tau={oracle_threshold:.2f} | "
        f"F1={test_oracle['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
