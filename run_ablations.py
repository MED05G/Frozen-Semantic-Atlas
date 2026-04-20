from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run canonical Table 7 ablations from a manifest.")
    parser.add_argument("--manifest", default="experiments/ablation_manifest.json")
    parser.add_argument("--train-path", default="hdfs_train.pt")
    parser.add_argument("--test-path", default="hdfs_test.pt")
    parser.add_argument("--results-dir", default="results/ablations")
    parser.add_argument(
        "--dataset-tag",
        default="hdfs",
        help="Short dataset tag used in summary metadata and optional compatibility output naming.",
    )
    parser.add_argument("--quick", action="store_true", help="Run 3 epochs instead of 20.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument(
        "--compat-out",
        default="-",
        help="Optional compatibility JSON output. Use '-' to disable.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing metrics JSON files in results-dir when present.",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", [])
    if not experiments:
        raise ValueError(f"No experiments found in {path}")
    return experiments


def run_experiment(
    experiment: Dict[str, Any],
    seed: int,
    args: argparse.Namespace,
    results_dir: Path,
) -> Dict[str, Any]:
    run_name = f"{experiment['name']}_seed{seed}"
    model_out = results_dir / f"{run_name}.pth"
    metrics_out = results_dir / f"{run_name}.json"
    history_out = results_dir / f"{run_name}_history.json"
    epochs = args.epochs if args.epochs is not None else (3 if args.quick else 20)
    if args.resume and metrics_out.exists():
        print(f"Reusing {run_name}")
        return json.loads(metrics_out.read_text(encoding="utf-8"))
    cmd = [
        sys.executable,
        "train.py",
        "--train-path",
        args.train_path,
        "--test-path",
        args.test_path,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--patience",
        str(args.patience),
        "--val-ratio",
        str(args.val_ratio),
        "--seed",
        str(seed),
        "--channel-mask",
        experiment["channel_mask"],
        "--modality-dropout",
        str(experiment["modality_dropout"]),
        "--model-out",
        str(model_out),
        "--metrics-out",
        str(metrics_out),
        "--history-out",
        str(history_out),
        "--run-name",
        run_name,
        "--device",
        args.device,
    ]
    gate_mode = experiment.get("gate_mode")
    if gate_mode:
        cmd.extend(["--gate-mode", gate_mode])
    elif experiment.get("no_gate", False):
        cmd.append("--no-gate")
    print(f"Running {run_name}")
    subprocess.run(cmd, check=True)
    return json.loads(metrics_out.read_text(encoding="utf-8"))


def estimate_accuracy(row: Dict[str, Any]) -> float:
    test = row["test"]
    if "accuracy" in test:
        return float(test["accuracy"])
    dataset_test = row.get("dataset", {}).get("test", {})
    anomalies = int(dataset_test.get("anomaly", 0))
    normals = int(dataset_test.get("normal", 0))
    total = anomalies + normals
    if total == 0:
        return 0.0
    precision = float(test.get("precision", 0.0))
    recall = float(test.get("recall", 0.0))
    tp = recall * anomalies
    fn = anomalies - tp
    fp = 0.0 if precision <= 0 else tp * max(0.0, (1.0 / max(precision, 1e-12)) - 1.0)
    tn = max(0.0, normals - fp)
    return float((tp + tn) / total)


def summarize_group(name: str, rows: List[Dict[str, Any]], experiment: Dict[str, Any]) -> Dict[str, Any]:
    tests = [row["test"] for row in rows]
    metrics = ["auroc", "auprc", "f1", "precision", "recall", "threshold"]
    summary_stats = {}
    for key in metrics:
        values = [test[key] for test in tests]
        summary_stats[f"{key}_mean"] = mean(values)
        summary_stats[f"{key}_std"] = pstdev(values) if len(values) > 1 else 0.0
    accuracy_values = [estimate_accuracy(row) for row in rows]
    summary_stats["accuracy_mean"] = mean(accuracy_values)
    summary_stats["accuracy_std"] = pstdev(accuracy_values) if len(accuracy_values) > 1 else 0.0
    gate_mode = experiment.get("gate_mode")
    if gate_mode is None:
        gate_mode = "none" if experiment.get("no_gate", False) else "entropy_se"
    return {
        "name": name,
        "description": experiment.get("description", ""),
        "gate_mode": gate_mode,
        "gate": gate_mode != "none",
        "moddrop": float(experiment.get("modality_dropout", 0.0)) > 0,
        "num_runs": len(rows),
        **summary_stats,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "description",
                "gate_mode",
                "gate",
                "moddrop",
                "num_runs",
                "auroc_mean",
                "auroc_std",
                "auprc_mean",
                "auprc_std",
                "f1_mean",
                "f1_std",
                "precision_mean",
                "precision_std",
                "recall_mean",
                "recall_std",
                "accuracy_mean",
                "accuracy_std",
                "threshold_mean",
                "threshold_std",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    experiments = load_manifest(manifest_path)

    experiment_meta = {item["name"]: item for item in experiments}
    all_runs: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for seed in args.seeds:
        for experiment in experiments:
            payload = run_experiment(experiment, seed, args, results_dir)
            payload["seed"] = seed
            payload["experiment"] = experiment["name"]
            all_runs.append(payload)
            grouped[experiment["name"]].append(payload)

    table_rows = [
        summarize_group(name, rows, experiment_meta[name])
        for name, rows in grouped.items()
    ]
    table_rows.sort(key=lambda row: row["auroc_mean"], reverse=True)

    summary = {
        "schema_version": "frozen-semantic-atlas-ablation-v1",
        "generated_at": datetime.now().isoformat(),
        "dataset_tag": args.dataset_tag,
        "manifest_path": str(manifest_path),
        "train_path": args.train_path,
        "test_path": args.test_path,
        "seeds": args.seeds,
        "experiments": all_runs,
        "table_rows": table_rows,
    }

    json_path = results_dir / "table7_results.json"
    compat_path = None if args.compat_out == "-" else Path(args.compat_out)
    csv_path = results_dir / "table7_results.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if compat_path is not None:
        compat_path.parent.mkdir(parents=True, exist_ok=True)
        compat_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(csv_path, table_rows)

    print("\nTable 7 summary")
    for row in table_rows:
        print(
            f"{row['name']:<20} AUROC={row['auroc_mean']:.4f}±{row['auroc_std']:.4f} "
            f"AUPRC={row['auprc_mean']:.4f}±{row['auprc_std']:.4f} "
            f"F1={row['f1_mean']:.4f}±{row['f1_std']:.4f} "
            f"P={row['precision_mean']:.4f}±{row['precision_std']:.4f} "
            f"R={row['recall_mean']:.4f}±{row['recall_std']:.4f}"
        )
    print(f"Saved JSON to {json_path}")
    if compat_path is not None:
        print(f"Saved compatibility JSON to {compat_path}")
    print(f"Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()
