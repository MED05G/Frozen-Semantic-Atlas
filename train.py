from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from frozen_semantic_atlas.experiment import (
    CANONICAL_TRAIN_HISTORY_PATH,
    CANONICAL_TRAIN_METRICS_PATH,
    apply_channel_mask,
    apply_modality_dropout,
    benchmark_cpu_model,
    build_channel_mask,
    build_experiment_report,
    collect_gate_weights,
    compute_binary_metrics,
    compute_pos_weight,
    find_best_threshold,
    get_predictions,
    load_dataset_payload,
    pick_device,
    payload_labels,
    payload_num_samples,
    payload_to_dataset,
    resolve_gate_mode,
    save_json,
    seed_everything,
    summarize_dataset,
    timestamp,
    validate_experiment_report,
)
from frozen_semantic_atlas.model import GatedTinyCNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen Semantic Atlas trainer with strict val-first protocol."
    )
    parser.add_argument("--train-path", default="hdfs_train.pt")
    parser.add_argument("--test-path", default="hdfs_test.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--modality-dropout", type=float, default=0.3)
    parser.add_argument(
        "--channel-mask",
        choices=["all", "structure", "rhythm", "meaning"],
        default="all",
    )
    parser.add_argument("--gate-mode", choices=["none", "se", "entropy", "entropy_se"], default=None)
    parser.add_argument("--no-gate", action="store_true", help="Disable entropy gate.")
    parser.add_argument("--entropy-source", choices=["input", "preconv"], default="input")
    parser.add_argument("--entropy-threshold", type=float, default=None)
    parser.add_argument("--hard-gate", action="store_true")
    parser.add_argument("--min-gate", type=float, default=0.0)
    parser.add_argument("--model-out", default="best_model.pth")
    parser.add_argument("--metrics-out", default=str(CANONICAL_TRAIN_METRICS_PATH))
    parser.add_argument("--history-out", default=str(CANONICAL_TRAIN_HISTORY_PATH))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def build_model(args: argparse.Namespace, device: torch.device) -> GatedTinyCNN:
    gate_mode = resolve_gate_mode(args.gate_mode, args.no_gate)
    return GatedTinyCNN(
        gate_mode=gate_mode,
        entropy_source=args.entropy_source,
        entropy_threshold=args.entropy_threshold,
        hard_gate=args.hard_gate,
        min_gate=args.min_gate,
    ).to(device)


def maybe_cap_dataset(
    max_samples: Optional[int],
    total_samples: int,
) -> int:
    if max_samples is None or total_samples <= max_samples:
        return total_samples
    return max_samples


def train_with_validation(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    channel_mask: Optional[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    epochs: int,
    patience: int,
    modality_dropout: float,
) -> Tuple[Dict[str, float], Dict[str, List[float]], Dict[str, torch.Tensor]]:
    best_summary = {
        "best_epoch": 0,
        "best_threshold": 0.5,
        "best_auprc": 0.0,
        "best_f1": 0.0,
    }
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_f1": [],
        "val_precision": [],
        "val_recall": [],
        "val_auroc": [],
        "val_auprc": [],
        "val_threshold": [],
    }

    epochs_no_improve = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            x_batch = apply_channel_mask(x_batch, channel_mask)
            x_batch = apply_modality_dropout(x_batch, p=modality_dropout)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        y_val_true, y_val_probs = get_predictions(model, val_loader, device, channel_mask)
        val_threshold, _ = find_best_threshold(y_val_true, y_val_probs, metric="f1")
        val_metrics = compute_binary_metrics(y_val_true, y_val_probs, threshold=val_threshold)

        history["epoch"].append(epoch)
        history["train_loss"].append(running_loss / max(1, len(train_loader)))
        history["val_f1"].append(val_metrics["f1"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_auroc"].append(val_metrics["auroc"])
        history["val_auprc"].append(val_metrics["auprc"])
        history["val_threshold"].append(val_threshold)

        improved = val_metrics["auprc"] > best_summary["best_auprc"]
        if improved:
            best_summary = {
                "best_epoch": epoch,
                "best_threshold": val_threshold,
                "best_auprc": val_metrics["auprc"],
                "best_f1": val_metrics["f1"],
            }
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"loss={history['train_loss'][-1]:.4f} | "
            f"val_auprc={val_metrics['auprc']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"tau={val_threshold:.2f}"
            f"{' | saved' if improved else ''}"
        )
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}: validation AUPRC plateaued for {patience} epochs.")
            break

    return best_summary, history, best_state


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    train_path = Path(args.train_path)
    test_path = Path(args.test_path)
    model_out = Path(args.model_out)
    metrics_out = Path(args.metrics_out)
    history_out = Path(args.history_out)

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Training/test tensors not found. Run preprocessing first.")

    train_payload = load_dataset_payload(train_path, mmap=True)
    test_payload = load_dataset_payload(test_path, mmap=True)
    train_total = maybe_cap_dataset(args.max_train_samples, payload_num_samples(train_payload))
    test_total = maybe_cap_dataset(args.max_test_samples, payload_num_samples(test_payload))
    split_idx = max(1, min(train_total - 1, int(train_total * (1 - args.val_ratio))))

    y_train = payload_labels(train_payload, 0, split_idx)
    y_val = payload_labels(train_payload, split_idx, train_total)
    y_test = payload_labels(test_payload, 0, test_total)

    train_ds = payload_to_dataset(train_payload, 0, split_idx)
    val_ds = payload_to_dataset(train_payload, split_idx, train_total)
    test_ds = payload_to_dataset(test_payload, 0, test_total)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = pick_device(args.device)
    gate_mode = resolve_gate_mode(args.gate_mode, args.no_gate)
    model = build_model(args, device)
    channel_mask = build_channel_mask(args.channel_mask, device=device, dtype=torch.float32)

    pos_weight_val = compute_pos_weight(y_train)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"Device: {device}")
    print(
        f"Splits | train={len(train_ds):,} val={len(val_ds):,} test={len(test_ds):,} "
        f"| pos_weight={pos_weight_val:.2f}"
    )

    best_summary, history, best_state = train_with_validation(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        channel_mask=channel_mask,
        optimizer=optimizer,
        criterion=criterion,
        epochs=args.epochs,
        patience=args.patience,
        modality_dropout=args.modality_dropout,
    )

    model.load_state_dict(best_state)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_out)

    y_test_true, y_test_probs = get_predictions(model, test_loader, device, channel_mask)
    test_metrics = compute_binary_metrics(
        y_test_true,
        y_test_probs,
        threshold=best_summary["best_threshold"],
    )
    oracle_threshold, oracle_f1 = find_best_threshold(y_test_true, y_test_probs, metric="f1")
    test_oracle = compute_binary_metrics(y_test_true, y_test_probs, threshold=oracle_threshold)
    test_oracle["selection_note"] = "Supplementary analysis only; not a reportable operating point."
    test_oracle["best_f1"] = oracle_f1

    gate_analysis = {}
    if gate_mode != "none":
        gate_analysis = collect_gate_weights(model, test_loader, device, channel_mask)

    deployment = benchmark_cpu_model(
        model_path=model_out,
        sample_input=test_ds[0][0].unsqueeze(0),
        gate_mode=gate_mode,
        use_channel_gate=None,
        entropy_source=args.entropy_source,
        entropy_threshold=args.entropy_threshold,
        hard_gate=args.hard_gate,
        min_gate=args.min_gate,
    )

    run_name = args.run_name or model_out.stem
    dataset_summary = {
        "train": summarize_dataset(y_train),
        "validation": summarize_dataset(y_val),
        "test": summarize_dataset(y_test),
    }
    validation_summary = {
        "selection_metric": "auprc",
        "best_epoch": int(best_summary["best_epoch"]),
        "best_threshold": float(best_summary["best_threshold"]),
        "best_auprc": float(best_summary["best_auprc"]),
        "best_f1": float(best_summary["best_f1"]),
    }
    config = {
        "created_at": timestamp(),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "channel_mask": args.channel_mask,
        "gate_mode": gate_mode,
        "no_gate": gate_mode == "none",
        "entropy_source": args.entropy_source,
        "entropy_threshold": args.entropy_threshold,
        "hard_gate": args.hard_gate,
        "min_gate": args.min_gate,
        "modality_dropout": args.modality_dropout,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "device": str(device),
        "pos_weight": pos_weight_val,
    }
    artifacts = {
        "model_path": str(model_out),
        "metrics_path": str(metrics_out),
        "history_path": str(history_out),
    }
    diagnostics = {
        "gate_analysis": gate_analysis,
    }
    report = build_experiment_report(
        run_name=run_name,
        config=config,
        dataset=dataset_summary,
        validation=validation_summary,
        test=test_metrics,
        artifacts=artifacts,
        test_oracle=test_oracle,
        diagnostics=diagnostics,
        deployment=deployment,
    )
    validate_experiment_report(report)

    save_json(metrics_out, report)
    save_json(history_out, history)

    print(
        f"Saved model to {model_out} | "
        f"val_tau={best_summary['best_threshold']:.2f} | "
        f"test_f1={test_metrics['f1']:.4f} | "
        f"test_auprc={test_metrics['auprc']:.4f}"
    )


if __name__ == "__main__":
    main()
