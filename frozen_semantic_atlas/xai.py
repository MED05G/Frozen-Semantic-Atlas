from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .semantic_atlas import SemanticAtlas


class GradCAM:
    """Grad-CAM for CNNs using a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_, __, output):
            self.activations = output

        def backward_hook(_, grad_input, grad_output):
            self.gradients = grad_output[0]

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __call__(self, inputs: torch.Tensor, target_index: Optional[int] = None) -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(inputs)
        if outputs.ndim == 1:
            scores = outputs
        elif outputs.shape[1] == 1:
            scores = outputs[:, 0]
        elif target_index is None:
            scores = outputs.max(dim=1).values
        else:
            scores = outputs[:, target_index]
        scores.sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = torch.relu(cam)
        cam_min = cam.flatten(1).min(dim=1).values.view(-1, 1, 1)
        cam_max = cam.flatten(1).max(dim=1).values.view(-1, 1, 1)
        normalized = (cam - cam_min) / (cam_max - cam_min + 1e-6)
        return normalized.detach()


def hot_pixels(heatmap: np.ndarray, threshold: float = 0.5, top_k: Optional[int] = None) -> List[Tuple[int, int, float]]:
    if heatmap.ndim != 2:
        raise ValueError("Heatmap must be 2D")
    coords = []
    ys, xs = np.where(heatmap >= threshold)
    for y, x in zip(ys.tolist(), xs.tolist()):
        coords.append((y, x, float(heatmap[y, x])))
    coords.sort(key=lambda item: item[2], reverse=True)
    if top_k is not None:
        coords = coords[:top_k]
    return coords


def map_pixels_to_templates(
    pixels: Iterable[Tuple[int, int, float]], atlas: SemanticAtlas
) -> List[Tuple[str, float]]:
    if not atlas.template_coords:
        return []
    template_ids = list(atlas.template_coords.keys())
    coords = np.array([atlas.template_coords[tid] for tid in template_ids], dtype=np.float32)
    scores: Dict[str, float] = {}
    for y, x, score in pixels:
        dists = np.linalg.norm(coords - np.array([x, y], dtype=np.float32), axis=1)
        nearest_idx = int(np.argmin(dists))
        template_id = template_ids[nearest_idx]
        scores[template_id] = scores.get(template_id, 0.0) + score
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return ranked


def map_pixels_to_time_bins(
    pixels: Iterable[Tuple[int, int, float]],
    time_bins: Optional[np.ndarray],
    freq_bins: Optional[np.ndarray],
    grid_size: int = 64,
) -> List[Tuple[int, int, float]]:
    if time_bins is None or freq_bins is None:
        return []
    time_len = max(1, len(time_bins))
    freq_len = max(1, len(freq_bins))
    mapped = []
    for y, x, score in pixels:
        time_idx = int(round(x / max(1, grid_size - 1) * (time_len - 1)))
        freq_idx = int(round(y / max(1, grid_size - 1) * (freq_len - 1)))
        mapped.append((time_idx, freq_idx, score))
    return mapped


def evidence_from_heatmap(
    heatmap: np.ndarray,
    atlas: SemanticAtlas,
    time_bins: Optional[np.ndarray] = None,
    freq_bins: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    top_k: Optional[int] = None,
) -> Dict[str, List[Tuple]]:
    pixels = hot_pixels(heatmap, threshold=threshold, top_k=top_k)
    template_hits = map_pixels_to_templates(pixels, atlas)
    rhythm_hits = map_pixels_to_time_bins(pixels, time_bins, freq_bins, grid_size=heatmap.shape[0])
    return {
        "templates": template_hits,
        "time_freq_bins": rhythm_hits,
    }
