"""Entropy-Gated CNN Architecture for Log Anomaly Detection.

This module implements the **Entropy-Gated Mechanism** - a key novel contribution
that allows the model to dynamically weight the importance of each information
channel (Structure, Rhythm, Meaning) based on their relevance to the current input.

Architecture Overview:
--------------------
    Input: 3×H×W Grid
           ↓
    ┌──────────────────────────────────────────────────────────┐
    │  SQUEEZE-AND-EXCITATION GATE (ChannelSE)                 │
    │  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
    │  GAP → FC → ReLU → FC → Sigmoid → Channel Weights        │
    │                                                          │
    │  Learns to emphasize informative channels:               │
    │  - Normal: Rhythm channel may be most informative        │
    │  - Attack: Structure disruptions become prominent        │
    └──────────────────────────────────────────────────────────┘
           ↓
    ┌──────────────────────────────────────────────────────────┐
    │  CONVOLUTIONAL BACKBONE                                  │
    │  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
    │  Block1: Conv(3→16) → BN → ReLU → MaxPool               │
    │  Block2: Conv(16→32) → BN → ReLU → MaxPool              │
    │  Block3: Conv(32→64) → BN → ReLU                        │
    └──────────────────────────────────────────────────────────┘
           ↓
    ┌──────────────────────────────────────────────────────────┐
    │  CLASSIFICATION HEAD                                     │
    │  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
    │  Global Average Pooling → Linear(64→1) → Logit          │
    └──────────────────────────────────────────────────────────┘

Key Design Choices:
------------------
1. **Squeeze-and-Excitation**: Enables dynamic channel weighting
2. **Small Network**: Only ~25K parameters for efficiency
3. **BatchNorm**: Stabilizes training with small batches
4. **Global Average Pooling**: Reduces overfitting vs flatten
5. **Modality Dropout**: Regularization for channel robustness

Example:
-------
    >>> model = GatedTinyCNN(use_channel_gate=True)
    >>> x = torch.randn(8, 3, 64, 64)  # Batch of 8 grids
    >>> logits = model(x)  # Shape: (8, 1)
    >>> probs = torch.sigmoid(logits)
"""

from typing import Optional, Dict, Any

import torch
from torch import nn
from torch.nn import functional as F


class ChannelSE(nn.Module):
    """Entropy-Gated Squeeze-and-Excitation block for channel attention.
    
    Extends the SE mechanism (Hu et al., 2018) with **Shannon Entropy gating**
    to implement uncertainty-aware channel weighting. This addresses the
    **Modality Collapse** problem where CNNs ignore low-signal channels.
    
    The entropy-gated mechanism works by:
    1. **Squeeze**: Global average pooling captures channel statistics
    2. **Entropy**: Compute Shannon entropy of each channel's spatial distribution
    3. **Excitation**: FC layers learn channel interdependencies
    4. **Entropy Modulation**: Down-weight high-entropy (uncertain) channels
    5. **Scale**: Final gates modulate channel activations
    
    Mathematical Formulation:
        H(c) = -Σ p(i,j) * log(p(i,j))  # Shannon entropy per channel
        where p(i,j) = x[c,i,j] / Σx[c,:,:]  # Spatial probability
        
        gate = sigmoid(FC(pooled)) * (1 - H_normalized)
        
    This ensures channels with concentrated, informative activations
    (low entropy) are emphasized over diffuse, noisy channels (high entropy).
    
    Attributes:
        channels: Number of input channels (default: 3)
        reduction: Reduction ratio for bottleneck (default: 4)
        entropy_weight: How much entropy affects gating (default: 0.5)
        
    Example:
        >>> se = ChannelSE(channels=3, reduction=4, entropy_weight=0.5)
        >>> x = torch.randn(8, 3, 64, 64)
        >>> out = se(x)  # Same shape, entropy-weighted
        
    References:
        - Hu et al. (2018): Squeeze-and-Excitation Networks
        - Zhang et al. (2025): Uncertainty-based Feature Selection
    """

    def __init__(
        self,
        channels: int = 3,
        reduction: int = 4,
        entropy_weight: float = 0.5,
        entropy_threshold: Optional[float] = None,
        hard_gate: bool = False,
        min_gate: float = 0.0,
    ) -> None:
        """Initialize the Entropy-Gated SE block.
        
        Args:
            channels: Number of input/output channels
            reduction: Reduction ratio for the bottleneck layer.
                Hidden dimension = max(1, channels // reduction)
            entropy_weight: Weight for entropy modulation in [0, 1].
                0 = pure SE (no entropy), 1 = fully entropy-driven.
                Default: 0.5 (balanced)
        """
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.entropy_weight = entropy_weight
        self.entropy_threshold = entropy_threshold
        self.hard_gate = hard_gate
        self.min_gate = min_gate
        self._last_gate: Optional[torch.Tensor] = None  # For analysis
        self._last_entropy: Optional[torch.Tensor] = None  # For analysis

    def _compute_spatial_entropy(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Shannon entropy of spatial distribution per channel.
        
        Treats each channel as a 2D probability distribution and computes
        its entropy. Low entropy = concentrated activations (informative).
        High entropy = diffuse activations (uncertain/noisy).
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Entropy tensor of shape (B, C), normalized to [0, 1]
        """
        batch, channels, h, w = x.shape
        
        # Flatten spatial dimensions: (B, C, H*W)
        x_flat = x.view(batch, channels, -1)
        
        # Ensure non-negative (entropy requires probabilities)
        x_flat = x_flat - x_flat.min(dim=2, keepdim=True)[0] + 1e-8
        
        # Normalize to probability distribution per channel
        p = x_flat / (x_flat.sum(dim=2, keepdim=True) + 1e-8)  # (B, C, H*W)
        
        # Shannon entropy: H = -Σ p * log(p)
        log_p = torch.log(p + 1e-8)
        entropy = -torch.sum(p * log_p, dim=2)  # (B, C)
        
        # Normalize by max possible entropy (uniform distribution)
        max_entropy = torch.log(torch.tensor(h * w, dtype=x.dtype, device=x.device))
        entropy_normalized = entropy / (max_entropy + 1e-8)
        
        return entropy_normalized  # (B, C) in [0, 1]

    def forward(self, x: torch.Tensor, entropy_source: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply entropy-gated channel attention.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Channel-weighted tensor of same shape
        """
        batch, channels, _, _ = x.shape
        
        # Squeeze: Global average pooling
        pooled = x.mean(dim=(2, 3))  # (B, C)
        
        # Compute Shannon entropy per channel (optionally on alternate source)
        entropy_input = entropy_source if entropy_source is not None else x
        entropy = self._compute_spatial_entropy(entropy_input)  # (B, C) in [0, 1]
        
        # Excitation: FC bottleneck with learned attention
        learned_gate = torch.sigmoid(self.fc2(F.relu(self.fc1(pooled))))  # (B, C)
        
        # Entropy modulation: down-weight high-entropy (uncertain) channels
        # confidence = 1 - entropy (low entropy = high confidence)
        confidence = 1.0 - entropy
        
        # Combine learned attention with entropy-based confidence
        # gate = learned * (1 - w) + learned * confidence * w
        #      = learned * (1 - w + w * confidence)
        #      = learned * (1 - w * entropy)
        gate = learned_gate * (1.0 - self.entropy_weight * entropy)

        if self.hard_gate and self.entropy_threshold is not None:
            mask = (entropy > self.entropy_threshold)  # bool (B, C)
            # Ensure at least one channel remains active per sample
            all_masked = mask.all(dim=1)
            if all_masked.any():
                keep_idx = entropy[all_masked].argmin(dim=1)
                mask[all_masked, keep_idx] = False
            mask_f = mask.float()
            gate = gate * (1.0 - mask_f) + self.min_gate * mask_f
        
        gate = gate.view(batch, channels, 1, 1)
        
        # Store for analysis
        self._last_gate = gate.detach()
        self._last_entropy = entropy.detach()
        
        # Scale: Element-wise multiplication
        return x * gate
    
    def get_last_gate(self) -> Optional[torch.Tensor]:
        """Get the last computed gate values for analysis.
        
        Returns:
            Gate tensor of shape (B, C, 1, 1) or None if not computed
        """
        return self._last_gate
    
    def get_last_entropy(self) -> Optional[torch.Tensor]:
        """Get the last computed entropy values for analysis.
        
        Useful for understanding which channels have concentrated
        (low entropy) vs diffuse (high entropy) activations.
        
        Returns:
            Entropy tensor of shape (B, C) in [0, 1], or None if not computed.
            Lower values indicate more informative channels.
        """
        return self._last_entropy


class SEGate(nn.Module):
    """Standard squeeze-and-excitation gate without entropy modulation."""

    def __init__(self, channels: int = 3, reduction: int = 4, min_gate: float = 0.0) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.min_gate = min_gate
        self._last_gate: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        pooled = x.mean(dim=(2, 3))
        gate = torch.sigmoid(self.fc2(F.relu(self.fc1(pooled))))
        if self.min_gate > 0:
            gate = gate.clamp(min=self.min_gate)
        gate = gate.view(batch, channels, 1, 1)
        self._last_gate = gate.detach()
        return x * gate

    def get_last_gate(self) -> Optional[torch.Tensor]:
        return self._last_gate

    def get_last_entropy(self) -> Optional[torch.Tensor]:
        return None


class PureEntropyGate(nn.Module):
    """Parameter-free entropy gate based on spatial Shannon entropy."""

    def __init__(
        self,
        entropy_threshold: Optional[float] = None,
        hard_gate: bool = False,
        min_gate: float = 0.0,
    ) -> None:
        super().__init__()
        self.entropy_threshold = entropy_threshold
        self.hard_gate = hard_gate
        self.min_gate = min_gate
        self._last_gate: Optional[torch.Tensor] = None
        self._last_entropy: Optional[torch.Tensor] = None

    @staticmethod
    def _compute_spatial_entropy(x: torch.Tensor) -> torch.Tensor:
        batch, channels, h, w = x.shape
        x_flat = x.view(batch, channels, -1)
        x_flat = x_flat - x_flat.min(dim=2, keepdim=True)[0] + 1e-8
        p = x_flat / (x_flat.sum(dim=2, keepdim=True) + 1e-8)
        log_p = torch.log(p + 1e-8)
        entropy = -torch.sum(p * log_p, dim=2)
        max_entropy = torch.log(torch.tensor(h * w, dtype=x.dtype, device=x.device))
        return entropy / (max_entropy + 1e-8)

    def forward(self, x: torch.Tensor, entropy_source: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        entropy_input = entropy_source if entropy_source is not None else x
        entropy = self._compute_spatial_entropy(entropy_input)
        gate = 1.0 - entropy
        if self.min_gate > 0:
            gate = gate.clamp(min=self.min_gate)
        if self.hard_gate and self.entropy_threshold is not None:
            mask = entropy > self.entropy_threshold
            all_masked = mask.all(dim=1)
            if all_masked.any():
                keep_idx = entropy[all_masked].argmin(dim=1)
                mask[all_masked, keep_idx] = False
            mask_f = mask.float()
            gate = gate * (1.0 - mask_f) + self.min_gate * mask_f
        gate = gate.view(batch, channels, 1, 1)
        self._last_gate = gate.detach()
        self._last_entropy = entropy.detach()
        return x * gate

    def get_last_gate(self) -> Optional[torch.Tensor]:
        return self._last_gate

    def get_last_entropy(self) -> Optional[torch.Tensor]:
        return self._last_entropy


class ModalityDropout(nn.Module):
    """Randomly zero out one modality channel during training.
    
    A regularization technique that forces the model to not rely
    too heavily on any single channel. During training, with probability
    `p`, one randomly selected channel is zeroed out entirely.
    
    This improves robustness when:
    - One channel is corrupted or missing
    - The model is overfitting to spurious channel patterns
    - Cross-channel generalization is desired
    
    Note:
        Only active during training (model.train()).
        In eval mode, all channels are preserved.
        
    Attributes:
        p: Dropout probability (default: 0.2)
        
    Example:
        >>> dropout = ModalityDropout(p=0.3)
        >>> x = torch.randn(8, 3, 64, 64)
        >>> # During training: randomly zeros one channel per sample
        >>> # During eval: passes through unchanged
    """

    def __init__(self, p: float = 0.2) -> None:
        """Initialize modality dropout.
        
        Args:
            p: Probability of dropping a channel for each sample.
                Set to 0 to disable. Default: 0.2
        """
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError(f"p must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply modality dropout.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Tensor with some channels potentially zeroed (training only)
        """
        if not self.training or self.p <= 0:
            return x
            
        batch, channels, _, _ = x.shape
        
        # Vectorized decision making for efficiency
        should_drop = torch.rand(batch, device=x.device) < self.p
        if not should_drop.any():
            return x

        mask = torch.ones((batch, channels), device=x.device, dtype=x.dtype)
        
        # Select random channel to drop for each batch element
        drop_indices = torch.randint(0, channels, (batch,), device=x.device)
        
        # Apply drop only where should_drop is True
        batch_indices = torch.arange(batch, device=x.device)[should_drop]
        channel_indices = drop_indices[should_drop]
        
        mask[batch_indices, channel_indices] = 0.0
        
        return x * mask.view(batch, channels, 1, 1)
    
    def extra_repr(self) -> str:
        """String representation for print(model)."""
        return f"p={self.p}"


class TinyGatedCNN(nn.Module):
    """Tiny CNN with channel gating and modality dropout.
    
    A lightweight CNN architecture combining:
    - Modality dropout for channel-level regularization
    - Squeeze-and-Excitation for channel attention
    - 3-block convolutional backbone
    - Global average pooling head
    
    This variant includes modality dropout, making it suitable for
    training when channel-level augmentation is desired.
    
    Total Parameters: ~25K (efficient for edge deployment)
    
    Architecture:
        ModalityDropout → ChannelSE → Conv Blocks → GAP → Linear
    
    Attributes:
        num_outputs: Number of output neurons (default: 1 for binary)
        modality_dropout_p: Dropout probability (default: 0.2)
        use_channel_gate: Whether to use SE attention (default: True)
        last_features: Last conv features for Grad-CAM (set in forward)
        
    Example:
        >>> model = TinyGatedCNN(num_outputs=1, modality_dropout_p=0.3)
        >>> x = torch.randn(8, 3, 64, 64)
        >>> logits = model(x)  # (8, 1)
    """

    def __init__(
        self,
        num_outputs: int = 1,
        modality_dropout_p: float = 0.2,
        use_channel_gate: bool = True,
    ) -> None:
        """Initialize the model.
        
        Args:
            num_outputs: Number of output neurons (1 for binary classification)
            modality_dropout_p: Probability of dropping a channel during training
            use_channel_gate: Whether to apply Squeeze-and-Excitation attention
        """
        super().__init__()
        
        # Channel-level processing
        self.modality_dropout = ModalityDropout(p=modality_dropout_p)
        self.channel_gate = (
            ChannelSE(channels=3, reduction=4) 
            if use_channel_gate 
            else nn.Identity()
        )
        
        # Convolutional backbone
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        # Classification head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, num_outputs)
        
        # For Grad-CAM explainability
        self.last_features: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Logits tensor of shape (B, num_outputs)
        """
        x = self.modality_dropout(x)
        x = self.channel_gate(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Store for Grad-CAM
        self.last_features = x
        
        x = self.gap(x).flatten(1)
        return self.head(x)
    
    def get_feature_maps(self) -> Optional[torch.Tensor]:
        """Get last convolutional feature maps for visualization.
        
        Returns:
            Feature tensor of shape (B, 64, H', W') or None
        """
        return self.last_features


class GatedTinyCNN(nn.Module):
    """Lightweight Gated CNN for Log Anomaly Detection.
    
    The primary model architecture combining Squeeze-and-Excitation
    channel gating with a compact 3-block CNN. Designed for:
    
    - **Efficiency**: ~25K parameters, suitable for edge deployment
    - **Interpretability**: Stores features for Grad-CAM visualization
    - **Channel Attention**: SE block learns channel importance
    
    Architecture Details:
        - Input: 3×64×64 (Structure, Rhythm, Meaning channels)
        - ChannelSE: Dynamic channel weighting (3 → 1 → 3)
        - Block1: Conv 3→16, BN, ReLU, MaxPool → 32×32
        - Block2: Conv 16→32, BN, ReLU, MaxPool → 16×16  
        - Block3: Conv 32→64, BN, ReLU → 16×16
        - GAP: Global Average Pooling → 64
        - Head: Linear 64→1 (logit)
    
    Receptive Field: Covers full 64×64 input through pooling
    
    Attributes:
        use_channel_gate: Whether SE attention is active
        last_features: Last conv features for Grad-CAM (set during forward)
        
    Example:
        >>> model = GatedTinyCNN(use_channel_gate=True)
        >>> model.eval()
        >>> x = torch.randn(1, 3, 64, 64)
        >>> logit = model(x)
        >>> prob = torch.sigmoid(logit)
        >>> print(f"Anomaly probability: {prob.item():.3f}")
    """

    def __init__(
        self,
        gate_mode: str = "entropy_se",
        use_channel_gate: Optional[bool] = None,
        entropy_source: str = "input",
        entropy_threshold: Optional[float] = None,
        hard_gate: bool = False,
        min_gate: float = 0.0,
    ) -> None:
        """Initialize the model.
        
        Args:
            gate_mode: Channel gate variant in {"none", "se", "entropy", "entropy_se"}.
            use_channel_gate: Legacy compatibility flag. If provided, overrides
                gate_mode to "entropy_se" or "none".
            entropy_source: Where to compute entropy ("input" or "preconv").
            entropy_threshold: Optional hard-gate threshold on entropy.
            hard_gate: If True, suppress channels above entropy_threshold.
        """
        super().__init__()
        if use_channel_gate is not None:
            gate_mode = "entropy_se" if use_channel_gate else "none"
        if gate_mode not in {"none", "se", "entropy", "entropy_se"}:
            raise ValueError(f"Unsupported gate mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.use_channel_gate = gate_mode != "none"
        self.entropy_source = entropy_source
        
        # Channel attention (entropy-gated mechanism)
        if gate_mode == "none":
            self.channel_gate = nn.Identity()
        elif gate_mode == "se":
            self.channel_gate = SEGate(channels=3, reduction=4, min_gate=min_gate)
        elif gate_mode == "entropy":
            self.channel_gate = PureEntropyGate(
                entropy_threshold=entropy_threshold,
                hard_gate=hard_gate,
                min_gate=min_gate,
            )
        else:
            self.channel_gate = ChannelSE(
                channels=3,
                reduction=4,
                entropy_threshold=entropy_threshold,
                hard_gate=hard_gate,
                min_gate=min_gate,
            )

        # Optional shallow pre-gate conv to compute entropy on learned features
        self.pre_gate = None
        if self.use_channel_gate and gate_mode in {"entropy", "entropy_se"} and entropy_source == "preconv":
            self.pre_gate = nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3, bias=False)
        
        # Convolutional backbone
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        # Classification head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, 1)
        
        # For Grad-CAM explainability
        self.last_features: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
                Channel order: [Structure, Rhythm, Meaning]
            
        Returns:
            Logits tensor of shape (B, 1)
            Apply sigmoid for probabilities.
        """
        # Channel attention
        if self.gate_mode in {"entropy", "entropy_se"}:
            entropy_input = x
            if self.pre_gate is not None:
                entropy_input = self.pre_gate(x)
            x = self.channel_gate(x, entropy_source=entropy_input)
        elif self.use_channel_gate:
            x = self.channel_gate(x)
        else:
            x = self.channel_gate(x)
        
        # Convolutional backbone
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Store for Grad-CAM visualization
        self.last_features = x
        
        # Classification
        x = self.gap(x).flatten(1)
        return self.head(x)
    
    def get_feature_maps(self) -> Optional[torch.Tensor]:
        """Get last convolutional feature maps for Grad-CAM.
        
        Returns:
            Feature tensor of shape (B, 64, 16, 16) or None if
            forward() hasn't been called.
        """
        return self.last_features
    
    def get_channel_weights(self) -> Optional[torch.Tensor]:
        """Get the SE gate weights for channel importance analysis.
        
        Returns:
            Gate tensor of shape (B, 3, 1, 1) showing learned channel
            importance, or None if not using channel gate.
        """
        if hasattr(self.channel_gate, "get_last_gate"):
            return self.channel_gate.get_last_gate()
        return None
    
    def count_parameters(self) -> Dict[str, int]:
        """Count model parameters by component.
        
        Returns:
            Dictionary with parameter counts per component
        """
        counts = {
            "channel_gate": sum(p.numel() for p in self.channel_gate.parameters()),
            "block1": sum(p.numel() for p in self.block1.parameters()),
            "block2": sum(p.numel() for p in self.block2.parameters()),
            "block3": sum(p.numel() for p in self.block3.parameters()),
            "head": sum(p.numel() for p in self.head.parameters()),
        }
        counts["total"] = sum(counts.values())
        return counts
