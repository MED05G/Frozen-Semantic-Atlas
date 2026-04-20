#!/usr/bin/env python3
"""Artifact-backed explainability protocol using shared loaders and canonical reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from frozen_semantic_atlas.experiment import (
    CANONICAL_EVAL_RESULTS_PATH,
    CANONICAL_TRAIN_METRICS_PATH,
    LEGACY_EVAL_RESULTS_PATH,
    apply_channel_mask,
    build_channel_mask,
    first_existing_path,
    get_artifact_batch_size,
    get_predictions,
    load_dataset_payload,
    load_model,
    load_pickle_compat,
    payload_to_dataset,
    pick_artifact_device,
    release_memory,
)
from frozen_semantic_atlas.xai import GradCAM, hot_pixels

FIGURES_DIR = Path("Figures")
RESULTS_PATH = Path("results/explainability_results.json")
ATLAS_PATH = Path("frozen_atlas.pkl")
TEST_PATH = Path("hdfs_test.pt")
RECONCILED_RESULTS_PATH = Path("results/reconciled_eval_tau090.json")
EXPANDED_EXPLAINABILITY_PATHS = [
    Path("results/improvements/expanded_explainability.json"),
    Path("results/expanded_explainability.json"),
]
K_VALUES = [3, 5, 10]
RELEVANT_KEYWORDS = ["error", "fail", "exception", "denied", "invalid", "timeout", "refused"]
ARTIFACT_BATCH_SIZE = get_artifact_batch_size(128)


def read_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_coord_lookup(template_text_coords: Dict[str, Tuple[int, int]]) -> Dict[Tuple[int, int], List[str]]:
    coord_lookup: Dict[Tuple[int, int], List[str]] = {}
    for template_text, coord in template_text_coords.items():
        coord_lookup.setdefault((int(coord[0]), int(coord[1])), []).append(template_text)
    return coord_lookup


def lookup_templates_at_coords(
    coords: Iterable[Tuple[int, int]],
    coord_lookup: Dict[Tuple[int, int], List[str]],
    search_radius: int = 2,
    max_hits: int | None = None,
) -> List[Dict[str, object]]:
    found: List[Dict[str, object]] = []
    seen: set[tuple[int, str]] = set()
    for y, x in coords:
        for dy in range(-search_radius, search_radius + 1):
            for dx in range(-search_radius, search_radius + 1):
                key = (int(x + dx), int(y + dy))
                for template_text in coord_lookup.get(key, []):
                    marker = (hash(template_text), template_text)
                    if marker in seen:
                        continue
                    seen.add(marker)
                    found.append(
                        {
                            "coord": (int(x), int(y)),
                            "matched_coord": key,
                            "template": template_text[:120],
                        }
                    )
                    if max_hits is not None and len(found) >= max_hits:
                        return found
    return found


def compute_gradcam_heatmap(
    gradcam: GradCAM,
    sample: torch.Tensor,
    channel_mask: torch.Tensor | None,
) -> np.ndarray:
    masked = apply_channel_mask(sample, channel_mask)
    heatmap = gradcam(masked)
    resized = F.interpolate(heatmap.unsqueeze(1), size=(64, 64), mode="bilinear", align_corners=False)
    return resized[0, 0].detach().cpu().numpy()


def precision_from_templates(found_templates: List[Dict[str, object]], k: int) -> float:
    relevant = 0
    for entry in found_templates:
        template = str(entry["template"]).lower()
        if any(keyword in template for keyword in RELEVANT_KEYWORDS):
            relevant += 1
    return relevant / max(1, k)


def first_relevant_template(y: int, x: int, coord_lookup: Dict[Tuple[int, int], List[str]]) -> Dict[str, object] | None:
    nearby_templates = lookup_templates_at_coords([(y, x)], coord_lookup, max_hits=None)
    for entry in nearby_templates:
        template = str(entry["template"]).lower()
        if any(keyword in template for keyword in RELEVANT_KEYWORDS):
            return entry
    return nearby_templates[0] if nearby_templates else None


def save_precision_plot(avg_precisions: Dict[int, float], n_samples: int, threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        [f"k={k}" for k in K_VALUES],
        [avg_precisions[k] for k in K_VALUES],
        color=["#3498DB", "#2ECC71", "#E74C3C"],
        alpha=0.8,
    )
    ax.set_ylabel("Precision@k")
    ax.set_xlabel("Top-k Pixels")
    ax.set_title(
        f"Grad-CAM Explainability: Precision@k\n({n_samples} true positives at tau={threshold:.2f})",
        fontweight="bold",
    )
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.2f}", xy=(bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "gradcam_precision_at_k.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIGURES_DIR / "gradcam_precision_at_k.pdf", bbox_inches="tight")
    plt.close()


def resolve_main_metrics_path() -> Path:
    if RECONCILED_RESULTS_PATH.exists():
        return RECONCILED_RESULTS_PATH
    metrics_path = first_existing_path(CANONICAL_EVAL_RESULTS_PATH, LEGACY_EVAL_RESULTS_PATH)
    return metrics_path or CANONICAL_EVAL_RESULTS_PATH


def resolve_main_model_path(train_metrics: Dict) -> Path:
    metrics_payload = read_json(RECONCILED_RESULTS_PATH)
    candidates = []
    model_path = metrics_payload.get("model", {}).get("path")
    if model_path:
        candidates.append(Path(model_path))
    candidates.extend(
        [
            Path("results/best_model_no_gate.pth"),
            Path(train_metrics.get("artifacts", {}).get("model_path", "best_model.pth")),
            Path("best_model.pth"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path("best_model.pth")


def load_target_settings() -> Dict[str, float | int]:
    for path in EXPANDED_EXPLAINABILITY_PATHS:
        payload = read_json(path)
        if payload:
            return {
                "threshold": float(payload.get("threshold", 0.23)),
                "n_samples": int(payload.get("n_samples", payload.get("num_samples_analyzed", 200))),
                "reference_path": str(path),
            }
    return {
        "threshold": 0.5,
        "n_samples": 50,
        "reference_path": "",
    }


def save_visual_example(
    input_grid: np.ndarray,
    heatmap: np.ndarray,
    probability: float,
    top_coords: List[Tuple[int, int]],
    found_templates: List[Dict[str, object]],
) -> None:
    fig = plt.figure(figsize=(15, 5))

    ax1 = fig.add_subplot(131)
    ax1.imshow(input_grid)
    ax1.set_title("Input Grid (RGB)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("X (Semantic Position)")
    ax1.set_ylabel("Y (Time)")
    ax1.axis("off")

    ax2 = fig.add_subplot(132)
    ax2.imshow(input_grid)
    ax2.imshow(heatmap, cmap="jet", alpha=0.5)
    for idx, (y, x) in enumerate(top_coords[:3]):
        ax2.plot(x, y, "w*", markersize=15, markeredgecolor="black")
        ax2.annotate(f"{idx + 1}", (x + 2, y), color="white", fontsize=10, fontweight="bold")
    ax2.set_title(f"Grad-CAM Overlay\n(Anomaly Score: {probability:.2f})", fontsize=12, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(133)
    ax3.axis("off")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    text = "DETECTED EVIDENCE:\n" + "=" * 40 + "\n\n"
    for idx, template in enumerate(found_templates[:3]):
        text += f"#{idx + 1} @ {template['coord']}:\n"
        text += f"   \"{template['template']}\"\n\n"
    if not found_templates:
        text += "(No templates found at hot pixels)\n"
    ax3.text(
        0.05,
        0.95,
        text,
        transform=ax3.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )
    ax3.set_title("Evidence Callout", fontsize=12, fontweight="bold")

    plt.suptitle("Visual Explainability: Grad-CAM Evidence Localization", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "visual_evidence.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIGURES_DIR / "visual_evidence.pdf", bbox_inches="tight")
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    print("=" * 60)
    print("EXPLAINABILITY PROTOCOL")
    print("=" * 60)

    metrics_path = resolve_main_metrics_path()
    metrics_payload = read_json(metrics_path)
    train_metrics = read_json(CANONICAL_TRAIN_METRICS_PATH)
    config = train_metrics.get("config", {})
    target_settings = load_target_settings()

    device = pick_artifact_device("cpu")
    model_path = resolve_main_model_path(train_metrics)
    model = load_model(
        model_path=model_path,
        device=device,
        gate_mode="none" if "no_gate" in model_path.name else config.get("gate_mode"),
        use_channel_gate=None,
        entropy_source=config.get("entropy_source", "input"),
        entropy_threshold=config.get("entropy_threshold"),
        hard_gate=bool(config.get("hard_gate", False)),
        min_gate=float(config.get("min_gate", 0.0)),
    )
    channel_mask = build_channel_mask(config.get("channel_mask", "all"), device=device, dtype=torch.float32)

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Missing test tensor: {TEST_PATH}")
    test_payload = load_dataset_payload(TEST_PATH, mmap=True)
    test_ds = payload_to_dataset(test_payload)
    test_loader = DataLoader(test_ds, batch_size=ARTIFACT_BATCH_SIZE, shuffle=False)
    y_true, probs = get_predictions(model, test_loader, device, channel_mask)

    if not ATLAS_PATH.exists():
        raise FileNotFoundError(f"Missing atlas: {ATLAS_PATH}")
    atlas = load_pickle_compat(ATLAS_PATH)
    coord_lookup = build_coord_lookup(atlas.template_text_coords)

    print("\n[1/2] Computing Precision@k for Grad-CAM...")
    operating_threshold = float(target_settings["threshold"])
    if not operating_threshold and "test" in metrics_payload:
        operating_threshold = float(metrics_payload.get("test", {}).get("threshold", train_metrics.get("validation", {}).get("best_threshold", 0.5)))
    predictions = (probs >= operating_threshold).astype(int)
    true_positives = np.where((predictions == 1) & (y_true == 1))[0]
    print(f"  Loaded {len(atlas.template_text_coords)} templates")
    print(f"  Found {len(true_positives)} true positives at tau={operating_threshold:.2f}")
    if len(true_positives) == 0:
        raise RuntimeError("No true positives found for the current operating threshold.")

    rng = np.random.default_rng(42)
    sample_tps = rng.choice(true_positives, size=min(int(target_settings["n_samples"]), len(true_positives)), replace=False)

    gradcam = GradCAM(model, model.block3)
    precision_at_k = {k: [] for k in K_VALUES}
    sample_details: List[Dict[str, object]] = []
    for sample_idx in sample_tps.tolist():
        sample = test_ds[sample_idx][0].unsqueeze(0).to(device)
        heatmap = compute_gradcam_heatmap(gradcam, sample, channel_mask)
        pixels = hot_pixels(heatmap, threshold=float(np.quantile(heatmap, 0.9)), top_k=max(K_VALUES))
        coords = [(y, x) for y, x, _ in pixels]
        detail = {"sample_index": sample_idx, "top_pixels": coords[:10], "per_k": {}}
        for k in K_VALUES:
            matched_templates: List[Dict[str, object]] = []
            for y, x in coords[:k]:
                match = first_relevant_template(int(y), int(x), coord_lookup)
                if match is not None:
                    matched_templates.append(match)
            precision = precision_from_templates(matched_templates, k)
            precision_at_k[k].append(precision)
            detail["per_k"][str(k)] = {
                "precision": precision,
                "templates": matched_templates[:k],
            }
        sample_details.append(detail)

    avg_precisions = {k: float(np.mean(precision_at_k[k])) for k in K_VALUES}
    print("\n  Precision@k Results:")
    for k in K_VALUES:
        print(f"  Precision@{k}: {avg_precisions[k]:.3f}")
    save_precision_plot(avg_precisions, len(sample_tps), operating_threshold)
    print("  ✓ Saved: Figures/gradcam_precision_at_k.png")

    print("\n[2/2] Generating Visual Evidence Figure...")
    visual_idx = int(sample_tps[0])
    visual_sample = test_ds[visual_idx][0].unsqueeze(0).to(device)
    visual_heatmap = compute_gradcam_heatmap(gradcam, visual_sample, channel_mask)
    visual_pixels = hot_pixels(visual_heatmap, threshold=float(np.quantile(visual_heatmap, 0.9)), top_k=5)
    visual_coords = [(y, x) for y, x, _ in visual_pixels]
    visual_templates = lookup_templates_at_coords(visual_coords, coord_lookup, max_hits=5)
    input_grid = np.clip(visual_sample[0].detach().cpu().permute(1, 2, 0).numpy(), 0, 1)
    save_visual_example(input_grid, visual_heatmap, float(probs[visual_idx]), visual_coords, visual_templates)
    print("  ✓ Saved: Figures/visual_evidence.png")

    gradcam.remove_hooks()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    explainability_results = {
        "artifact_version": "explainability-v2",
        "metrics_path": str(metrics_path),
        "train_metrics_path": str(CANONICAL_TRAIN_METRICS_PATH),
        "model_path": str(model_path),
        "test_path": str(TEST_PATH),
        "atlas_path": str(ATLAS_PATH),
        "device": str(device),
        "reference_explainability_path": str(target_settings["reference_path"]),
        "operating_threshold": operating_threshold,
        "relevance_rule": "keyword_heuristic",
        "relevant_keywords": RELEVANT_KEYWORDS,
        "precision_at_k": {str(k): avg_precisions[k] for k in K_VALUES},
        "num_samples_analyzed": len(sample_tps),
        "true_positives_total": int(len(true_positives)),
        "sample_indices": sample_tps.tolist(),
        "visual_example": {
            "sample_index": visual_idx,
            "probability": float(probs[visual_idx]),
            "top_pixels": visual_coords,
            "templates": visual_templates,
        },
        "samples": sample_details,
    }
    RESULTS_PATH.write_text(json.dumps(explainability_results, indent=2), encoding="utf-8")

    del gradcam, test_loader, test_ds, test_payload, model, atlas, probs, y_true
    release_memory()

    print("\n" + "=" * 60)
    print("EXPLAINABILITY PROTOCOL COMPLETE")
    print("=" * 60)
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
