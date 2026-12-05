"""Ablatable CPU-efficient feature-fusion family with explicit modality masks."""
from __future__ import annotations

import torch
from torch import nn

MODEL_NAMES = ("image_only", "clinical_only", "concat", "missing_concat", "gated", "proposed")


class FusionNet(nn.Module):
    """Trainable synthetic-feature fusion network (not a diagnostic device).

    Modes:
      image_only, clinical_only: unimodal baselines;
      concat: conventional complete-case concatenation;
      missing_concat: masked concatenation + explicit availability bits;
      gated: masked softmax adaptive weighting, no training-time dropout;
      proposed: gating with random-modality dropout during training.
    """

    def __init__(self, image_dim: int, clinical_dim: int, hidden: int, mode: str) -> None:
        super().__init__()
        if mode not in MODEL_NAMES:
            raise ValueError(f"Unknown model mode: {mode}")
        if min(image_dim, clinical_dim, hidden) <= 0:
            raise ValueError("All network dimensions must be positive")
        self.mode = mode
        self.image_proj = nn.Sequential(nn.Linear(image_dim, hidden), nn.ReLU())
        self.clinical_proj = nn.Sequential(nn.Linear(clinical_dim, hidden), nn.ReLU())
        if mode in ("gated", "proposed"):
            self.image_gate = nn.Linear(hidden + 2, 1)
            self.clinical_gate = nn.Linear(hidden + 2, 1)
            input_dim = hidden + 2
        elif mode in ("missing_concat",):
            input_dim = 2 * hidden + 2
        elif mode in ("image_only", "clinical_only"):
            input_dim = hidden
        else:
            input_dim = 2 * hidden
        self.head = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, image: torch.Tensor, clinical: torch.Tensor,
                image_mask: torch.Tensor, clinical_mask: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return case logits and [image, clinical] gate weights, if gated.

        Missing features are annihilated by masks *after* projected layer
        biases. Completely missing cases are excluded by caller's valid mask.
        """
        if image.ndim != 2 or clinical.ndim != 2 or image.shape[0] != clinical.shape[0]:
            raise ValueError("Feature tensors must be aligned 2D batches")
        im = image_mask.float().reshape(-1, 1)
        cm = clinical_mask.float().reshape(-1, 1)
        if im.shape[0] != image.shape[0] or cm.shape[0] != image.shape[0]:
            raise ValueError("Feature masks must align with batch size")
        ih = self.image_proj(image) * im
        ch = self.clinical_proj(clinical) * cm
        weights = torch.zeros((image.shape[0], 2), dtype=image.dtype, device=image.device)
        if self.mode == "image_only":
            combined = ih
        elif self.mode == "clinical_only":
            combined = ch
        elif self.mode == "concat":
            combined = torch.cat((ih, ch), dim=1)
        elif self.mode == "missing_concat":
            combined = torch.cat((ih, ch, im, cm), dim=1)
        else:
            availability = torch.cat((im, cm), dim=1)
            scores = torch.cat((self.image_gate(torch.cat((ih, availability), dim=1)),
                                self.clinical_gate(torch.cat((ch, availability), dim=1))), dim=1)
            masked_scores = scores.masked_fill(availability == 0, -1e9)
            weights = torch.softmax(masked_scores, dim=1) * availability
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
            fused = weights[:, 0:1] * ih + weights[:, 1:2] * ch
            combined = torch.cat((fused, availability), dim=1)
        return self.head(combined).reshape(-1), weights
