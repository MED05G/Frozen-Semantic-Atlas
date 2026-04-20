"""
Generate ALL figures for the Semantic Atlas research paper.
Run this script after training and having the necessary files:
- frozen_atlas.pkl
- best_model.pth
- hdfs_train.pt
- hdfs_test.pt

Output: Figures/ folder with PNG and PDF for each figure.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from frozen_semantic_atlas.experiment import (
    CANONICAL_ABLATION_RESULTS_PATH,
    LEGACY_ABLATION_RESULTS_PATH,
    first_existing_path,
    get_artifact_batch_size,
    load_dataset_payload,
    load_model,
    load_pickle_compat,
    payload_labels,
    payload_to_dataset,
    pick_artifact_device,
    release_memory,
)

warnings.filterwarnings("ignore")

# Set style for publication-quality figures
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

FIGURES_DIR = Path("Figures")
FIGURES_DIR.mkdir(exist_ok=True)
RECONCILED_RESULTS_PATH = Path("results/reconciled_eval_tau090.json")
CURRENT_HDFS_ABLATION_PATH = Path("results/ablations/table7_results.json")
ARTIFACT_BATCH_SIZE = get_artifact_batch_size(128)


def read_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def load_operating_threshold(default: float = 0.5):
    payload = read_json(RECONCILED_RESULTS_PATH)
    if payload:
        tau = payload.get("operational_threshold", {}).get("tau")
        if tau is not None:
            return float(tau)
    return default


def resolve_primary_model_path(default: str = "best_model.pth") -> Path:
    payload = read_json(RECONCILED_RESULTS_PATH)
    candidates = []
    model_path = payload.get("model", {}).get("path")
    if model_path:
        candidates.append(Path(model_path))
    candidates.extend(
        [
            Path("results/best_model_no_gate.pth"),
            Path(default),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path(default)


def load_dataset(path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load dataset from .pt file."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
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


def load_model_for_eval(model_path: Path, device: torch.device) -> "GatedTinyCNN":
    """Load the current thesis model, handling no-gate checkpoints automatically."""
    return load_model(
        model_path=model_path,
        device=device,
        gate_mode="none" if "no_gate" in model_path.name else None,
    )


def save_figure(name: str):
    """Save current figure to both PNG and PDF."""
    plt.savefig(FIGURES_DIR / f"{name}.png")
    plt.savefig(FIGURES_DIR / f"{name}.pdf")
    plt.close()
    print(f"✓ Saved: {name}")


def figure_device() -> torch.device:
    return pick_artifact_device("cpu")


def load_dataset_view(path: Path):
    payload = load_dataset_payload(path, mmap=True)
    dataset = payload_to_dataset(payload)
    labels = payload_labels(payload)
    return payload, dataset, labels


# =============================================================================
# FIGURE 1: System Architecture / Pipeline Overview
# =============================================================================
def fig01_system_architecture():
    """Create a visual representation of the system pipeline."""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")
    
    # Define boxes with positions
    boxes = [
        (0.3, 1.5, 2.0, 1.2, "Raw Logs\n(Text)", "#E8F4FD"),
        (2.8, 1.5, 2.0, 1.2, "Drain\nParser", "#FFF3CD"),
        (5.3, 1.5, 2.0, 1.2, "Semantic\nAtlas", "#D4EDDA"),
        (7.8, 1.5, 2.2, 1.2, "Rasterizer\n(3×64×64)", "#F8D7DA"),
        (10.5, 1.5, 2.0, 1.2, "GatedCNN\nClassifier", "#E2D5F1"),
    ]
    
    for x, y, w, h, text, color in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05",
            facecolor=color, edgecolor="black", linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", 
                fontsize=11, fontweight="bold")
    
    # Arrows between boxes
    arrow_style = dict(arrowstyle="-|>", color="black", lw=2)
    arrow_positions = [(2.3, 2.1), (4.8, 2.1), (7.3, 2.1), (10.0, 2.1)]
    for x_start in [2.3, 4.8, 7.3, 10.0]:
        ax.annotate("", xy=(x_start + 0.4, 2.1), xytext=(x_start, 2.1), 
                   arrowprops=arrow_style)
    
    # Output label
    ax.text(13.3, 2.1, "Normal/\nAnomaly", ha="center", va="center", 
            fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="#90EE90", edgecolor="green", linewidth=2))
    ax.annotate("", xy=(13.0, 2.1), xytext=(12.5, 2.1), arrowprops=arrow_style)
    
    # Labels below
    labels = [
        (1.3, 0.8, "Input"),
        (3.8, 0.8, "Template\nExtraction"),
        (6.3, 0.8, "2D\nProjection"),
        (8.9, 0.8, "Image\nEncoding"),
        (11.5, 0.8, "Classification"),
    ]
    for x, y, text in labels:
        ax.text(x, y, text, ha="center", va="top", fontsize=9, style="italic", color="gray")
    
    ax.set_title("Semantic Atlas Pipeline: End-to-End Log Anomaly Detection", 
                 fontsize=14, fontweight="bold", pad=20)
    
    plt.tight_layout()
    save_figure("fig01_system_architecture")


# =============================================================================
# FIGURE 2: Semantic Atlas 2D Visualization
# =============================================================================
def fig02_semantic_atlas_visualization():
    """Visualize the semantic atlas with template positions."""
    atlas_path = Path("frozen_atlas.pkl")
    if not atlas_path.exists():
        print("✗ Skipping fig02: frozen_atlas.pkl not found")
        return
    
    atlas = load_pickle_compat(atlas_path)
    
    if not hasattr(atlas, "template_coords") or not atlas.template_coords:
        print("✗ Skipping fig02: Atlas has no template coordinates")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Get coordinates
    coords = list(atlas.template_coords.values())
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    grid_size = atlas.config.grid_size
    pad = atlas.config.unk_ring_thickness
    
    # Left: Scatter plot
    ax = axes[0]
    scatter = ax.scatter(xs, ys, c=range(len(xs)), cmap="viridis", 
                         s=80, alpha=0.7, edgecolors="white", linewidth=0.5)
    
    # Draw boundary regions
    inner_rect = mpatches.Rectangle(
        (pad, pad), grid_size - 2*pad, grid_size - 2*pad,
        fill=False, edgecolor="red", linestyle="--", linewidth=2, 
        label="Known Template Region"
    )
    ax.add_patch(inner_rect)
    
    ax.set_xlim(-1, grid_size)
    ax.set_ylim(-1, grid_size)
    ax.set_xlabel("X Coordinate (Semantic Dimension 1)", fontweight="bold")
    ax.set_ylabel("Y Coordinate (Semantic Dimension 2)", fontweight="bold")
    ax.set_title(f"Semantic Atlas: {len(coords)} Templates\nMapped to 2D Grid", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label="Template Index")
    
    # Right: Density heatmap
    ax = axes[1]
    heatmap, xedges, yedges = np.histogram2d(xs, ys, bins=32, 
                                              range=[[0, grid_size], [0, grid_size]])
    
    # Apply Gaussian smoothing
    try:
        from scipy.ndimage import gaussian_filter
        heatmap = gaussian_filter(heatmap.T, sigma=1.5)
    except ImportError:
        heatmap = heatmap.T
    
    im = ax.imshow(heatmap, extent=[0, grid_size, 0, grid_size], 
                   origin="lower", cmap="YlOrRd", aspect="equal")
    ax.set_xlabel("X Coordinate", fontweight="bold")
    ax.set_ylabel("Y Coordinate", fontweight="bold")
    ax.set_title("Template Density Heatmap\n(Clustering of Similar Templates)", fontweight="bold")
    plt.colorbar(im, ax=ax, label="Template Density")
    
    plt.tight_layout()
    save_figure("fig02_semantic_atlas_2d")


# =============================================================================
# FIGURE 3: Three-Channel Rasterization Example
# =============================================================================
def fig03_three_channel_rasterization():
    """Show the 3-channel rasterization for normal vs anomaly."""
    train_path = Path("hdfs_train.pt")
    if not train_path.exists():
        print("✗ Skipping fig03: hdfs_train.pt not found")
        return
    
    x_train, y_train = load_dataset(train_path)
    
    normal_idx = (y_train.squeeze() == 0).nonzero(as_tuple=True)[0]
    anomaly_idx = (y_train.squeeze() == 1).nonzero(as_tuple=True)[0]
    
    if len(normal_idx) == 0 or len(anomaly_idx) == 0:
        print("✗ Skipping fig03: Need both normal and anomaly samples")
        return
    
    # Find samples with visible patterns (non-zero)
    normal_sample = None
    for idx in normal_idx[:100]:
        s = x_train[idx].numpy()
        if s.sum() > 0.5:
            normal_sample = s
            break
    if normal_sample is None:
        normal_sample = x_train[normal_idx[0]].numpy()
    
    anomaly_sample = None
    for idx in anomaly_idx[:100]:
        s = x_train[idx].numpy()
        if s.sum() > 0.5:
            anomaly_sample = s
            break
    if anomaly_sample is None:
        anomaly_sample = x_train[anomaly_idx[0]].numpy()
    
    channel_names = ["Structure\n(Transition Paths)", 
                     "Rhythm\n(STFT Spectrogram)", 
                     "Meaning\n(Semantic Density)"]
    cmaps = ["Reds", "Greens", "Blues"]
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    for row, (sample, label) in enumerate([(normal_sample, "NORMAL"), 
                                            (anomaly_sample, "ANOMALY")]):
        for col in range(3):
            ax = axes[row, col]
            im = ax.imshow(sample[col], cmap=cmaps[col], vmin=0, vmax=1)
            if row == 0:
                ax.set_title(channel_names[col], fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(label, fontsize=12, fontweight="bold", color="green" if row == 0 else "red")
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Combined RGB
        ax = axes[row, 3]
        rgb = np.stack([sample[0], sample[1], sample[2]], axis=-1)
        rgb = np.clip(rgb, 0, 1)
        ax.imshow(rgb)
        if row == 0:
            ax.set_title("Combined RGB", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.suptitle("Three-Channel Rasterization: Normal vs Anomaly Comparison", 
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure("fig03_three_channel_rasterization")


# =============================================================================
# FIGURE 4: CNN Architecture Diagram
# =============================================================================
def fig04_cnn_architecture():
    """Create a visual diagram of the GatedTinyCNN architecture."""
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)
    ax.axis("off")
    
    # Layer definitions: (x, name, size_label, color, height_scale)
    layers = [
        (0.5, "Input", "3×64×64", "#E8F4FD", 2.5),
        (2.3, "SE\nGate", "3×64×64", "#FFF3CD", 2.2),
        (4.1, "Conv\nBlock 1", "16×32×32", "#D4EDDA", 2.0),
        (6.2, "Conv\nBlock 2", "32×16×16", "#D4EDDA", 1.6),
        (8.3, "Conv\nBlock 3", "64×16×16", "#D4EDDA", 1.3),
        (10.4, "GAP", "64×1×1", "#F8D7DA", 0.8),
        (12.0, "FC", "64→1", "#E2D5F1", 0.6),
        (13.6, "σ", "Prob", "#FFE4B5", 0.5),
    ]
    
    base_y = 3
    prev_x = None
    prev_right = None
    
    for x, name, size, color, h in layers:
        w = 1.3
        y = base_y - h/2
        
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.03",
            facecolor=color, edgecolor="black", linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, name, ha="center", va="center", 
                fontsize=9, fontweight="bold")
        ax.text(x + w/2, y - 0.3, size, ha="center", va="top", 
                fontsize=8, color="gray")
        
        if prev_right is not None:
            ax.annotate("", xy=(x, base_y), xytext=(prev_right, base_y),
                       arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
        prev_right = x + w
    
    # Conv Block detail
    detail_y = 0.8
    ax.text(6.2, detail_y, "Conv Block = Conv2d(3×3, pad=1) → BatchNorm2d → ReLU → MaxPool2d(2×2)", 
            fontsize=10, style="italic", ha="center",
            bbox=dict(boxstyle="round", facecolor="#f0f0f0", edgecolor="gray"))
    
    # SE Block detail
    ax.text(2.9, 5.2, "Squeeze-and-Excitation:\nChannel Attention Gating", 
            fontsize=9, ha="center", style="italic",
            bbox=dict(boxstyle="round", facecolor="#FFF3CD", edgecolor="orange"))
    
    ax.set_title("GatedTinyCNN Architecture", fontsize=14, fontweight="bold", y=1.02)
    
    plt.tight_layout()
    save_figure("fig04_cnn_architecture")


# =============================================================================
# FIGURE 5: Confusion Matrix
# =============================================================================
def fig05_confusion_matrix():
    """Generate confusion matrix from model predictions."""
    test_path = Path("hdfs_test.pt")
    model_path = resolve_primary_model_path()

    if not test_path.exists() or not model_path.exists():
        print(f"✗ Skipping fig05: Missing files (test={test_path.exists()} model={model_path.exists()})")
        return
    
    from sklearn.metrics import confusion_matrix
    
    payload, test_ds, y_test = load_dataset_view(test_path)
    device = figure_device()
    
    model = load_model_for_eval(model_path, device)

    # Disable in-place ReLU to avoid Grad-CAM backward hook errors
    for module in model.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False
    
    loader = DataLoader(test_ds, batch_size=ARTIFACT_BATCH_SIZE, shuffle=False)
    
    threshold = load_operating_threshold(0.5)

    y_true, y_pred = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            logits = model(x_batch).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= threshold).astype(int)
            y_pred.extend(preds.tolist())
            y_true.extend(y_batch.squeeze(1).long().cpu().numpy().tolist())
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", 
                   color=color, fontsize=16, fontweight="bold")
    
    # Labels
    labels = ["Normal\n(Negative)", "Anomaly\n(Positive)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted Label", fontweight="bold", fontsize=12)
    ax.set_ylabel("True Label", fontweight="bold", fontsize=12)
    ax.set_title("Confusion Matrix", fontweight="bold", fontsize=14)
    
    # Add quadrant labels
    quadrant_labels = ["TN", "FP", "FN", "TP"]
    positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for (x, y), label in zip(positions, quadrant_labels):
        ax.text(x, y + 0.35, label, ha="center", va="center", 
               fontsize=10, color="gray", style="italic")
    
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    save_figure("fig05_confusion_matrix")
    del payload, test_ds, y_test, loader, model, cm, y_true, y_pred
    release_memory()


# =============================================================================
# FIGURE 6: ROC Curve
# =============================================================================
def fig06_roc_curve():
    """Generate ROC curve."""
    test_path = Path("hdfs_test.pt")
    model_path = resolve_primary_model_path()
    
    if not test_path.exists() or not model_path.exists():
        print("✗ Skipping fig06: Missing files")
        return
    
    from sklearn.metrics import roc_curve, auc
    
    payload, test_ds, y_test = load_dataset_view(test_path)
    device = figure_device()
    
    model = load_model_for_eval(model_path, device)
    
    loader = DataLoader(test_ds, batch_size=ARTIFACT_BATCH_SIZE, shuffle=False)
    
    y_true, probs_list = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            logits = model(x_batch).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.extend(probs.tolist())
            y_true.extend(y_batch.squeeze(1).long().cpu().numpy().tolist())
    
    fpr, tpr, thresholds = roc_curve(y_true, probs_list)
    roc_auc = auc(fpr, tpr)
    
    # Operational threshold (if available)
    op_th = load_operating_threshold(None)
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    ax.plot(fpr, tpr, color="darkorange", lw=2.5, 
            label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", 
            label="Random Classifier (AUC = 0.5)")
    ax.fill_between(fpr, tpr, alpha=0.3, color="darkorange")
    
    # Mark operational point if available, else mark Youden's J
    if op_th is not None:
        idx = int(np.argmin(np.abs(thresholds - op_th)))
        ax.scatter([fpr[idx]], [tpr[idx]], color="red", s=100,
                   zorder=5, label=f"Operational (τ={op_th:.2f})")
    else:
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]
        ax.scatter([fpr[optimal_idx]], [tpr[optimal_idx]], color="red", s=100,
                   zorder=5, label=f"Optimal (θ={optimal_threshold:.2f})")
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (FPR)", fontweight="bold", fontsize=12)
    ax.set_ylabel("True Positive Rate (TPR)", fontweight="bold", fontsize=12)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontweight="bold", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    
    plt.tight_layout()
    save_figure("fig06_roc_curve")
    del payload, test_ds, y_test, loader, model, y_true, probs_list, fpr, tpr, thresholds
    release_memory()


# =============================================================================
# FIGURE 7: Precision-Recall Curve
# =============================================================================
def fig07_precision_recall_curve():
    """Generate Precision-Recall curve."""
    test_path = Path("hdfs_test.pt")
    model_path = resolve_primary_model_path()
    
    if not test_path.exists() or not model_path.exists():
        print("✗ Skipping fig07: Missing files")
        return
    
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    payload, test_ds, y_test = load_dataset_view(test_path)
    device = figure_device()
    
    model = load_model_for_eval(model_path, device)
    
    loader = DataLoader(test_ds, batch_size=ARTIFACT_BATCH_SIZE, shuffle=False)
    
    y_true, probs_list = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            logits = model(x_batch).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.extend(probs.tolist())
            y_true.extend(y_batch.squeeze(1).long().cpu().numpy().tolist())
    
    precision, recall, thresholds = precision_recall_curve(y_true, probs_list)
    ap = average_precision_score(y_true, probs_list)
    
    # Operational threshold (if available)
    op_th = load_operating_threshold(None)

    # Find F1-optimal point for reference
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores[:-1])  # Exclude last point
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    ax.plot(recall, precision, color="green", lw=2.5, 
            label=f"PR Curve (AP = {ap:.4f})")
    ax.fill_between(recall, precision, alpha=0.3, color="green")
    
    # Mark operational threshold if available
    if op_th is not None:
        from sklearn.metrics import precision_score, recall_score
        preds_op = (np.array(probs_list) >= op_th).astype(int)
        prec_op = precision_score(y_true, preds_op, zero_division=0)
        rec_op = recall_score(y_true, preds_op, zero_division=0)
        ax.scatter([rec_op], [prec_op], color="red", s=100,
                  zorder=5, label=f"Operational (τ={op_th:.2f})")
    else:
        ax.scatter([recall[optimal_idx]], [precision[optimal_idx]], color="red", s=100, 
                  zorder=5, label=f"F1-Optimal (F1={f1_scores[optimal_idx]:.3f})")
    
    # Baseline (random classifier)
    baseline = np.mean(y_true)
    ax.axhline(y=baseline, color="navy", linestyle="--", lw=2, 
              label=f"Random Classifier ({baseline:.3f})")
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontweight="bold", fontsize=12)
    ax.set_ylabel("Precision (PPV)", fontweight="bold", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontweight="bold", fontsize=14)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure("fig07_precision_recall_curve")
    del payload, test_ds, y_test, loader, model, y_true, probs_list, precision, recall, thresholds
    release_memory()


# =============================================================================
# FIGURE 8: Grad-CAM Visualization
# =============================================================================
def fig08_gradcam_visualization():
    """Generate Grad-CAM heatmaps for explainability."""
    test_path = Path("hdfs_test.pt")
    model_path = Path("best_model.pth")
    
    if not test_path.exists() or not model_path.exists():
        print("✗ Skipping fig08: Missing files")
        return
    
    from frozen_semantic_atlas.model import GatedTinyCNN
    from frozen_semantic_atlas.xai import GradCAM
    
    x_test, y_test = load_dataset(test_path)
    device = figure_device()
    
    model = GatedTinyCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # Get target layer (use conv to avoid in-place/bn hook issues)
    target_layer = model.block3[0]
    gradcam = GradCAM(model, target_layer)
    
    # Find high-confidence anomaly samples
    anomaly_idx = (y_test.squeeze() == 1).nonzero(as_tuple=True)[0]
    if len(anomaly_idx) < 3:
        print("✗ Skipping fig08: Not enough anomaly samples")
        return
    
    # Select samples with highest prediction confidence
    selected_indices = []
    with torch.no_grad():
        for idx in anomaly_idx[:50]:
            sample = x_test[idx:idx+1].to(device)
            prob = torch.sigmoid(model(sample)).item()
            if prob > 0.7:
                selected_indices.append((idx.item(), prob))
    
    selected_indices.sort(key=lambda x: x[1], reverse=True)
    selected_indices = [idx for idx, _ in selected_indices[:3]]
    
    if len(selected_indices) < 3:
        selected_indices = anomaly_idx[:3].tolist()
    
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    
    for row, idx in enumerate(selected_indices):
        sample = x_test[idx:idx+1].to(device)
        sample.requires_grad_(True)
        
        # Get prediction
        with torch.no_grad():
            prob = torch.sigmoid(model(sample)).item()
        
        # Get Grad-CAM
        sample.requires_grad_(True)
        heatmap = gradcam(sample).cpu().numpy()[0]
        
        # Resize heatmap to 64x64
        try:
            from scipy.ndimage import zoom
            if heatmap.shape != (64, 64):
                heatmap = zoom(heatmap, (64 / heatmap.shape[0], 64 / heatmap.shape[1]), order=1)
        except ImportError:
            pass
        
        sample_np = sample.detach().cpu().numpy()[0]
        
        # RGB input
        rgb = np.stack([sample_np[0], sample_np[1], sample_np[2]], axis=-1)
        rgb = np.clip(rgb, 0, 1)
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title("Input (RGB)" if row == 0 else "")
        axes[row, 0].set_ylabel(f"Sample {row+1}\n(p={prob:.2f})", fontweight="bold")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        
        # Heatmap
        im = axes[row, 1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
        axes[row, 1].set_title("Grad-CAM Heatmap" if row == 0 else "")
        axes[row, 1].set_xticks([])
        axes[row, 1].set_yticks([])
        
        # Overlay
        axes[row, 2].imshow(rgb)
        axes[row, 2].imshow(heatmap, cmap="jet", alpha=0.5)
        axes[row, 2].set_title("Overlay" if row == 0 else "")
        axes[row, 2].set_xticks([])
        axes[row, 2].set_yticks([])
        
        # Hot regions
        hot_regions = (heatmap > 0.5).astype(float)
        axes[row, 3].imshow(hot_regions, cmap="Reds")
        axes[row, 3].set_title("Hot Regions (>0.5)" if row == 0 else "")
        axes[row, 3].set_xticks([])
        axes[row, 3].set_yticks([])
    
    gradcam.remove_hooks()
    
    plt.suptitle("Grad-CAM Explainability: Anomaly Detection Evidence", 
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure("fig08_gradcam_explainability")


# =============================================================================
# FIGURE 9: Channel Importance (Ablation Study)
# =============================================================================
def fig09_channel_importance():
    """Analyze channel contribution via ablation study."""
    ablation_path = first_existing_path(CURRENT_HDFS_ABLATION_PATH, CANONICAL_ABLATION_RESULTS_PATH, LEGACY_ABLATION_RESULTS_PATH)
    if ablation_path is None:
        print("✗ Skipping fig09: no ablation artifact found")
        return

    import json

    data = json.loads(ablation_path.read_text())
    if isinstance(data, dict):
        rows = data.get("table_rows", [])
    else:
        rows = data
    by_name = {item["name"]: item for item in rows}

    baseline = (
        by_name.get("fusion_no_gate")
        or by_name.get("fusion_gate_moddrop")
        or by_name.get("fusion_baseline")
        or by_name.get("Full Model (Gate)")
    )
    structure = by_name.get("structure_only") or by_name.get("Structure Only")
    rhythm = by_name.get("rhythm_only") or by_name.get("Rhythm Only")
    meaning = by_name.get("meaning_only") or by_name.get("Meaning Only")

    if baseline is None or structure is None or rhythm is None or meaning is None:
        print("✗ Skipping fig09: Missing required ablation entries")
        return

    channel_names = ["Structure (R)", "Rhythm (G)", "Meaning (B)"]
    ablated = [structure, rhythm, meaning]
    baseline_f1 = baseline.get("f1", baseline.get("f1_mean", 0.0))
    ablated_f1 = [ab.get("f1", ab.get("f1_mean", 0.0)) for ab in ablated]

    # Calculate importance (drop in F1) relative to the fusion baseline.
    importance = [baseline_f1 - value for value in ablated_f1]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#E74C3C", "#27AE60", "#3498DB"]
    
    # Left: F1 comparison
    ax = axes[0]
    x = np.arange(4)
    values = [baseline_f1] + ablated_f1
    labels = ["Fusion\n(All Channels)"] + [f"{name}\nOnly" for name in channel_names]
    bar_colors = ["gray"] + colors
    
    bars = ax.bar(x, values, color=bar_colors, edgecolor="black", linewidth=1.5)
    ax.axhline(y=baseline_f1, color="black", linestyle="--", alpha=0.5, lw=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("F1 Score", fontweight="bold", fontsize=12)
    ax.set_title("Single-Channel Ablation Study: F1 Score Comparison", fontweight="bold")
    ax.set_ylim(0, 1.05)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
               f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    
    # Right: Importance ranking
    ax = axes[1]
    bars = ax.barh(channel_names, importance, color=colors, edgecolor="black", linewidth=1.5)
    ax.set_xlabel("F1 Score Drop (Importance)", fontweight="bold", fontsize=12)
    ax.set_title("Relative Importance vs Fusion\n(Higher drop = more critical)", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    
    for bar, val in zip(bars, importance):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2, 
               f"{val:.4f}", ha="left", va="center", fontsize=10, fontweight="bold")
    
    plt.tight_layout()
    save_figure("fig09_channel_importance_ablation")


# =============================================================================
# FIGURE 10: Dataset Class Distribution
# =============================================================================
def fig10_class_distribution():
    """Show class distribution with pie and bar charts."""
    train_path = Path("hdfs_train.pt")
    test_path = Path("hdfs_test.pt")
    
    if not train_path.exists() or not test_path.exists():
        print("✗ Skipping fig10: Missing dataset files")
        return
    
    train_payload = load_dataset_payload(train_path, mmap=True)
    test_payload = load_dataset_payload(test_path, mmap=True)
    y_train = payload_labels(train_payload)
    y_test = payload_labels(test_payload)
    
    train_normal = (y_train.squeeze() == 0).sum().item()
    train_anomaly = (y_train.squeeze() == 1).sum().item()
    test_normal = (y_test.squeeze() == 0).sum().item()
    test_anomaly = (y_test.squeeze() == 1).sum().item()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#3498DB", "#E74C3C"]
    
    # Training pie
    ax = axes[0]
    sizes = [train_normal, train_anomaly]
    labels = [f"Normal\n({train_normal:,})", f"Anomaly\n({train_anomaly:,})"]
    explode = (0, 0.05)
    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, colors=colors,
                                       autopct="%1.1f%%", shadow=True, startangle=90,
                                       textprops={"fontsize": 10, "fontweight": "bold"})
    ax.set_title(f"Training Set\n(n={sum(sizes):,})", fontweight="bold", fontsize=12)
    
    # Test pie
    ax = axes[1]
    sizes = [test_normal, test_anomaly]
    labels = [f"Normal\n({test_normal:,})", f"Anomaly\n({test_anomaly:,})"]
    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, colors=colors,
                                       autopct="%1.1f%%", shadow=True, startangle=90,
                                       textprops={"fontsize": 10, "fontweight": "bold"})
    ax.set_title(f"Test Set\n(n={sum(sizes):,})", fontweight="bold", fontsize=12)
    
    # Bar comparison
    ax = axes[2]
    x = np.arange(2)
    width = 0.35
    bars1 = ax.bar(x - width/2, [train_normal, train_anomaly], width, 
                   label="Train", color=colors, alpha=0.7, edgecolor="black")
    bars2 = ax.bar(x + width/2, [test_normal, test_anomaly], width, 
                   label="Test", color=colors, alpha=1.0, edgecolor="black", hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(["Normal", "Anomaly"], fontsize=11)
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title("Train vs Test Distribution", fontweight="bold", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.suptitle("HDFS Dataset: Class Distribution Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure("fig10_class_distribution")
    del train_payload, test_payload, y_train, y_test
    release_memory()


# =============================================================================
# FIGURE 11: Channel Mean Patterns
# =============================================================================
def fig11_channel_mean_patterns():
    """Show mean activation patterns for normal vs anomaly."""
    train_path = Path("hdfs_train.pt")
    
    if not train_path.exists():
        print("✗ Skipping fig11: Missing hdfs_train.pt")
        return
    
    x_train, y_train = load_dataset(train_path)
    
    normal_mask = y_train.squeeze() == 0
    anomaly_mask = y_train.squeeze() == 1
    
    normal_mean = x_train[normal_mask].mean(dim=0).numpy()
    anomaly_mean = x_train[anomaly_mask].mean(dim=0).numpy()
    diff = anomaly_mean - normal_mean
    
    channel_names = ["Structure", "Rhythm", "Meaning"]
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    for row, ch_name in enumerate(channel_names):
        # Normal mean
        im1 = axes[row, 0].imshow(normal_mean[row], cmap="viridis", vmin=0)
        axes[row, 0].set_title("Normal Mean" if row == 0 else "")
        axes[row, 0].set_ylabel(ch_name, fontweight="bold", fontsize=12)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        plt.colorbar(im1, ax=axes[row, 0], fraction=0.046, pad=0.04)
        
        # Anomaly mean
        im2 = axes[row, 1].imshow(anomaly_mean[row], cmap="viridis", vmin=0)
        axes[row, 1].set_title("Anomaly Mean" if row == 0 else "")
        axes[row, 1].set_xticks([])
        axes[row, 1].set_yticks([])
        plt.colorbar(im2, ax=axes[row, 1], fraction=0.046, pad=0.04)
        
        # Difference
        vmax = max(abs(diff[row].min()), abs(diff[row].max()))
        im3 = axes[row, 2].imshow(diff[row], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[row, 2].set_title("Difference (A - N)" if row == 0 else "")
        axes[row, 2].set_xticks([])
        axes[row, 2].set_yticks([])
        plt.colorbar(im3, ax=axes[row, 2], fraction=0.046, pad=0.04)
        
        # Absolute difference
        im4 = axes[row, 3].imshow(np.abs(diff[row]), cmap="hot")
        axes[row, 3].set_title("|Difference|" if row == 0 else "")
        axes[row, 3].set_xticks([])
        axes[row, 3].set_yticks([])
        plt.colorbar(im4, ax=axes[row, 3], fraction=0.046, pad=0.04)
    
    plt.suptitle("Channel-wise Mean Activation Patterns: Normal vs Anomaly", 
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_figure("fig11_channel_mean_patterns")


# =============================================================================
# FIGURE 12: Log Parsing Process
# =============================================================================
def fig12_log_parsing_process():
    """Illustrate the Drain log parsing algorithm."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    
    # Title
    ax.text(7, 7.5, "Drain Log Parsing: Template Extraction", 
            fontsize=14, fontweight="bold", ha="center")
    
    # Raw logs
    raw_logs = [
        "2024-01-01 10:00:01 User 192.168.1.1 logged in successfully",
        "2024-01-01 10:00:02 User 10.0.0.5 logged in successfully",
        "2024-01-01 10:00:03 Connection from 172.16.0.1 timeout after 30s",
        "2024-01-01 10:00:04 Connection from 192.168.1.100 timeout after 45s",
        "2024-01-01 10:00:05 File /data/file1.txt accessed by user admin",
    ]
    
    templates = [
        "User <*> logged in successfully",
        "User <*> logged in successfully",
        "Connection from <*> timeout after <*>",
        "Connection from <*> timeout after <*>",
        "File <*> accessed by user <*>",
    ]
    
    template_ids = ["T00001", "T00001", "T00002", "T00002", "T00003"]
    
    # Draw raw logs section
    ax.text(0.5, 6.5, "Raw Log Messages", fontweight="bold", fontsize=11)
    for i, log in enumerate(raw_logs):
        y = 5.8 - i * 0.7
        ax.text(0.5, y, log, fontsize=8, family="monospace",
               bbox=dict(boxstyle="round", facecolor="#E8F4FD", edgecolor="gray", alpha=0.8))
    
    # Arrow
    ax.annotate("", xy=(8.5, 4), xytext=(7.5, 4),
               arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax.text(8, 4.3, "Drain\nParser", fontsize=10, ha="center", fontweight="bold",
           bbox=dict(boxstyle="round", facecolor="#FFF3CD", edgecolor="orange"))
    
    # Templates section
    ax.text(9.5, 6.5, "Extracted Templates", fontweight="bold", fontsize=11)
    unique_templates = list(dict.fromkeys(zip(template_ids, templates)))
    
    colors = {"T00001": "#90EE90", "T00002": "#FFB6C1", "T00003": "#87CEEB"}
    for i, (tid, template) in enumerate(unique_templates):
        y = 5.8 - i * 1.2
        ax.text(9.5, y, f"{tid}: {template}", fontsize=9, family="monospace",
               bbox=dict(boxstyle="round", facecolor=colors[tid], edgecolor="gray"))
    
    # Key insight box
    ax.text(7, 0.8, 
            "Key: Variables (IPs, numbers, paths) replaced with <*> wildcards\n"
            "→ Similar logs grouped into same template → Semantic meaning preserved",
            fontsize=10, ha="center", style="italic",
            bbox=dict(boxstyle="round", facecolor="#f0f0f0", edgecolor="gray"))
    
    plt.tight_layout()
    save_figure("fig12_log_parsing_process")


# =============================================================================
# FIGURE 13: Rasterization Process Diagram
# =============================================================================
def fig13_rasterization_process():
    """Detailed diagram of the 3-channel rasterization."""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.3)
    
    np.random.seed(42)
    grid_size = 64
    
    # Top row: Process explanation
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(0.5, 0.7, "Rasterization: Converting Log Windows to Multi-Channel Images",
                  fontsize=14, fontweight="bold", ha="center", transform=ax_title.transAxes)
    ax_title.text(0.5, 0.3, 
                  "Input: Time window of log events with templates and timestamps\n"
                  "Output: 3×64×64 tensor encoding Structure, Rhythm, and Meaning",
                  fontsize=11, ha="center", transform=ax_title.transAxes,
                  bbox=dict(boxstyle="round", facecolor="#f0f0f0", edgecolor="gray"))
    
    # Structure channel explanation
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.axis("off")
    ax1.text(0.5, 0.8, "STRUCTURE (Red)", fontsize=11, fontweight="bold", 
             ha="center", transform=ax1.transAxes, color="#E74C3C")
    ax1.text(0.5, 0.4, 
             "Bresenham lines between\nconsecutive template\npositions on atlas\n\n"
             "→ Captures sequential\ntransition patterns",
             fontsize=9, ha="center", transform=ax1.transAxes)
    
    # Structure visualization
    ax1v = fig.add_subplot(gs[2, 0])
    structure = np.zeros((grid_size, grid_size))
    for _ in range(15):
        x1, y1 = np.random.randint(10, 54, 2)
        x2, y2 = np.random.randint(10, 54, 2)
        for t in np.linspace(0, 1, 40):
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            structure[max(0, min(63, y)), max(0, min(63, x))] += 0.3
    structure = np.clip(structure / structure.max(), 0, 1)
    ax1v.imshow(structure, cmap="Reds")
    ax1v.set_title("Structure Channel", fontweight="bold")
    ax1v.set_xticks([])
    ax1v.set_yticks([])
    
    # Rhythm channel explanation
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.axis("off")
    ax2.text(0.5, 0.8, "RHYTHM (Green)", fontsize=11, fontweight="bold", 
             ha="center", transform=ax2.transAxes, color="#27AE60")
    ax2.text(0.5, 0.4, 
             "STFT of event count\ntime series\n\n"
             "→ Captures temporal\nfrequency patterns\n(burstiness, periodicity)",
             fontsize=9, ha="center", transform=ax2.transAxes)
    
    # Rhythm visualization
    ax2v = fig.add_subplot(gs[2, 1])
    rhythm = np.random.rand(grid_size, grid_size) * 0.2
    for i in range(6):
        freq = np.random.randint(5, 50)
        rhythm[freq:freq+3, :] += np.random.rand() * 0.6
    rhythm = np.clip(rhythm / rhythm.max(), 0, 1)
    ax2v.imshow(rhythm, cmap="Greens")
    ax2v.set_title("Rhythm Channel", fontweight="bold")
    ax2v.set_xticks([])
    ax2v.set_yticks([])
    
    # Meaning channel explanation
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.axis("off")
    ax3.text(0.5, 0.8, "MEANING (Blue)", fontsize=11, fontweight="bold", 
             ha="center", transform=ax3.transAxes, color="#3498DB")
    ax3.text(0.5, 0.4, 
             "Gaussian kernels at\neach template's atlas\nposition\n\n"
             "→ Captures semantic\ndensity/clustering",
             fontsize=9, ha="center", transform=ax3.transAxes)
    
    # Meaning visualization
    ax3v = fig.add_subplot(gs[2, 2])
    meaning = np.zeros((grid_size, grid_size))
    for _ in range(20):
        cx, cy = np.random.randint(10, 54, 2)
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                if 0 <= cx+dx < 64 and 0 <= cy+dy < 64:
                    meaning[cy+dy, cx+dx] += np.exp(-(dx**2 + dy**2) / 12)
    meaning = meaning / meaning.max()
    ax3v.imshow(meaning, cmap="Blues")
    ax3v.set_title("Meaning Channel", fontweight="bold")
    ax3v.set_xticks([])
    ax3v.set_yticks([])
    
    # Combined RGB
    ax4 = fig.add_subplot(gs[1, 3])
    ax4.axis("off")
    ax4.text(0.5, 0.8, "COMBINED", fontsize=11, fontweight="bold", 
             ha="center", transform=ax4.transAxes)
    ax4.text(0.5, 0.4, 
             "Stack as RGB image\n\nR = Structure\nG = Rhythm\nB = Meaning\n\n"
             "→ Input to CNN",
             fontsize=9, ha="center", transform=ax4.transAxes)
    
    ax4v = fig.add_subplot(gs[2, 3])
    rgb = np.stack([structure, rhythm, meaning], axis=-1)
    ax4v.imshow(rgb)
    ax4v.set_title("Combined (3×64×64)", fontweight="bold")
    ax4v.set_xticks([])
    ax4v.set_yticks([])
    
    plt.tight_layout()
    save_figure("fig13_rasterization_process")


# =============================================================================
# FIGURE 14: Sample Gallery
# =============================================================================
def fig14_sample_gallery():
    """Gallery comparing multiple normal and anomaly samples."""
    train_path = Path("hdfs_train.pt")
    
    if not train_path.exists():
        print("✗ Skipping fig14: Missing hdfs_train.pt")
        return
    
    x_train, y_train = load_dataset(train_path)
    
    normal_idx = (y_train.squeeze() == 0).nonzero(as_tuple=True)[0]
    anomaly_idx = (y_train.squeeze() == 1).nonzero(as_tuple=True)[0]
    
    n_samples = min(6, len(normal_idx), len(anomaly_idx))
    
    fig, axes = plt.subplots(2, n_samples, figsize=(3*n_samples, 6))
    
    for col in range(n_samples):
        # Normal
        sample = x_train[normal_idx[col]].numpy()
        rgb = np.stack([sample[0], sample[1], sample[2]], axis=-1)
        rgb = np.clip(rgb, 0, 1)
        axes[0, col].imshow(rgb)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        if col == 0:
            axes[0, col].set_ylabel("Normal", fontweight="bold", fontsize=12, color="green")
        
        # Anomaly
        sample = x_train[anomaly_idx[col]].numpy()
        rgb = np.stack([sample[0], sample[1], sample[2]], axis=-1)
        rgb = np.clip(rgb, 0, 1)
        axes[1, col].imshow(rgb)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        if col == 0:
            axes[1, col].set_ylabel("Anomaly", fontweight="bold", fontsize=12, color="red")
    
    plt.suptitle("Sample Gallery: Visual Comparison of Normal vs Anomaly Patterns", 
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure("fig14_sample_gallery")


# =============================================================================
# FIGURE 15: SE Gate Attention Analysis
# =============================================================================
def fig15_se_gate_analysis():
    """Visualize SE gate attention patterns."""
    test_path = Path("hdfs_test.pt")
    model_path = Path("best_model.pth")
    
    if not test_path.exists() or not model_path.exists():
        print("✗ Skipping fig15: Missing files")
        return
    
    from frozen_semantic_atlas.model import GatedTinyCNN
    
    x_test, y_test = load_dataset(test_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = GatedTinyCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # Hook to capture SE gate outputs
    se_weights_list = []
    
    def hook_fn(module, input, output):
        se_weights_list.append(torch.sigmoid(output).detach().cpu())
    
    hook = model.channel_gate.fc2.register_forward_hook(hook_fn)
    
    # Collect SE weights for samples
    normal_idx = (y_test.squeeze() == 0).nonzero(as_tuple=True)[0][:100]
    anomaly_idx = (y_test.squeeze() == 1).nonzero(as_tuple=True)[0][:100]
    
    normal_weights = []
    anomaly_weights = []
    
    with torch.no_grad():
        for idx in normal_idx:
            se_weights_list.clear()
            _ = model(x_test[idx:idx+1].to(device))
            if se_weights_list:
                normal_weights.append(se_weights_list[-1].squeeze().numpy())
        
        for idx in anomaly_idx:
            se_weights_list.clear()
            _ = model(x_test[idx:idx+1].to(device))
            if se_weights_list:
                anomaly_weights.append(se_weights_list[-1].squeeze().numpy())
    
    hook.remove()
    
    if not normal_weights or not anomaly_weights:
        print("✗ Skipping fig15: Could not capture SE weights")
        return
    
    normal_weights = np.array(normal_weights)
    anomaly_weights = np.array(anomaly_weights)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    channels = ["Structure\n(R)", "Rhythm\n(G)", "Meaning\n(B)"]
    x = np.arange(3)
    width = 0.35
    
    # Left: Bar chart comparison
    ax = axes[0]
    normal_mean = normal_weights.mean(axis=0)
    normal_std = normal_weights.std(axis=0)
    anomaly_mean = anomaly_weights.mean(axis=0)
    anomaly_std = anomaly_weights.std(axis=0)
    
    bars1 = ax.bar(x - width/2, normal_mean, width, yerr=normal_std, 
                   label="Normal", color="#3498DB", capsize=5, alpha=0.8, edgecolor="black")
    bars2 = ax.bar(x + width/2, anomaly_mean, width, yerr=anomaly_std, 
                   label="Anomaly", color="#E74C3C", capsize=5, alpha=0.8, edgecolor="black")
    
    ax.set_ylabel("SE Gate Weight", fontweight="bold", fontsize=12)
    ax.set_xlabel("Channel", fontweight="bold", fontsize=12)
    ax.set_title("Channel Attention: Normal vs Anomaly", fontweight="bold", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(channels)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    
    # Right: Box plot
    ax = axes[1]
    data = [normal_weights[:, i] for i in range(3)] + [anomaly_weights[:, i] for i in range(3)]
    positions = [1, 2, 3, 5, 6, 7]
    colors_bp = ["#3498DB"]*3 + ["#E74C3C"]*3
    
    bp = ax.boxplot(data, positions=positions, patch_artist=True, widths=0.6)
    for patch, color in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xticks([2, 6])
    ax.set_xticklabels(["Normal", "Anomaly"], fontsize=11)
    ax.set_ylabel("SE Gate Weight", fontweight="bold", fontsize=12)
    ax.set_title("Channel Attention Distribution", fontweight="bold", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#E74C3C", label="Structure"),
                       Patch(facecolor="#27AE60", label="Rhythm"),
                       Patch(facecolor="#3498DB", label="Meaning")]
    ax.legend(handles=legend_elements, loc="upper right")
    
    plt.suptitle("Squeeze-and-Excitation Gate Analysis: Dynamic Channel Weighting", 
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure("fig15_se_gate_analysis")


# =============================================================================
# FIGURE 16: Method Comparison (Conceptual)
# =============================================================================
def fig16_method_comparison():
    """Conceptual comparison with other methods."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis("off")
    
    # Title
    ax.text(0.5, 0.95, "Semantic Atlas vs Traditional Approaches", 
            fontsize=14, fontweight="bold", ha="center", transform=ax.transAxes)
    
    # Methods comparison table
    methods = [
        ("Traditional\nRule-Based", "Manual rules\nPattern matching", "Low", "High", "None", "#FFB6C1"),
        ("DeepLog\n(LSTM)", "Sequence of\ntemplate IDs", "Medium", "Medium", "Limited", "#FFDAB9"),
        ("LogAnomaly\n(Semantic)", "Template\nembeddings", "Medium", "Medium", "Limited", "#FFDAB9"),
        ("Semantic Atlas\n(Ours)", "3-channel image:\nStructure+Rhythm+Meaning", "High", "Low", "Grad-CAM", "#90EE90"),
    ]
    
    # Draw comparison boxes
    y_positions = [0.75, 0.55, 0.35, 0.15]
    
    for i, (method, encoding, accuracy, complexity, explain, color) in enumerate(methods):
        y = y_positions[i]
        
        # Method name
        ax.text(0.08, y, method, fontsize=10, fontweight="bold", ha="left", va="center",
               transform=ax.transAxes,
               bbox=dict(boxstyle="round", facecolor=color, edgecolor="gray"))
        
        # Encoding
        ax.text(0.30, y, encoding, fontsize=9, ha="center", va="center",
               transform=ax.transAxes)
        
        # Accuracy
        ax.text(0.52, y, accuracy, fontsize=10, ha="center", va="center",
               transform=ax.transAxes, fontweight="bold",
               color="green" if accuracy == "High" else "orange" if accuracy == "Medium" else "red")
        
        # Complexity
        ax.text(0.68, y, complexity, fontsize=10, ha="center", va="center",
               transform=ax.transAxes, fontweight="bold",
               color="green" if complexity == "Low" else "orange" if complexity == "Medium" else "red")
        
        # Explainability
        ax.text(0.85, y, explain, fontsize=10, ha="center", va="center",
               transform=ax.transAxes, fontweight="bold",
               color="green" if explain == "Grad-CAM" else "gray")
    
    # Headers
    headers = [("Method", 0.08), ("Encoding", 0.30), ("Accuracy", 0.52), 
               ("Complexity", 0.68), ("Explainability", 0.85)]
    for header, x in headers:
        ax.text(x, 0.88, header, fontsize=11, fontweight="bold", ha="center", 
               transform=ax.transAxes,
               bbox=dict(boxstyle="round", facecolor="#D4EDDA", edgecolor="black"))
    
    # Key advantages box
    ax.text(0.5, 0.02, 
            "Key Advantages of Semantic Atlas: Multi-modal encoding | Visual interpretability | CNN efficiency | Template-to-pixel mapping",
            fontsize=10, ha="center", transform=ax.transAxes, style="italic",
            bbox=dict(boxstyle="round", facecolor="#f0f0f0", edgecolor="gray"))
    
    plt.tight_layout()
    save_figure("fig16_method_comparison")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("  Generating Figures for Semantic Atlas Research Paper")
    print("=" * 70)
    print(f"Output directory: {FIGURES_DIR.absolute()}")
    print()
    
    # Generate all figures
    figures = [
        ("01", "System Architecture", fig01_system_architecture),
        ("02", "Semantic Atlas 2D", fig02_semantic_atlas_visualization),
        ("03", "Three-Channel Rasterization", fig03_three_channel_rasterization),
        ("04", "CNN Architecture", fig04_cnn_architecture),
        ("05", "Confusion Matrix", fig05_confusion_matrix),
        ("06", "ROC Curve", fig06_roc_curve),
        ("07", "Precision-Recall Curve", fig07_precision_recall_curve),
        ("08", "Grad-CAM Explainability", fig08_gradcam_visualization),
        ("09", "Channel Importance (Ablation)", fig09_channel_importance),
        ("10", "Class Distribution", fig10_class_distribution),
        ("11", "Channel Mean Patterns", fig11_channel_mean_patterns),
        ("12", "Log Parsing Process", fig12_log_parsing_process),
        ("13", "Rasterization Process", fig13_rasterization_process),
        ("14", "Sample Gallery", fig14_sample_gallery),
        ("15", "SE Gate Analysis", fig15_se_gate_analysis),
        ("16", "Method Comparison", fig16_method_comparison),
    ]
    
    for num, name, func in figures:
        print(f"[{num}] Generating: {name}...")
        try:
            func()
            release_memory()
        except Exception as e:
            print(f"✗ Error in fig{num}: {e}")
            release_memory()
    
    print()
    print("=" * 70)
    print("  Figure generation complete!")
    print(f"  Check the '{FIGURES_DIR}' folder for PNG and PDF outputs.")
    print("=" * 70)


if __name__ == "__main__":
    main()
