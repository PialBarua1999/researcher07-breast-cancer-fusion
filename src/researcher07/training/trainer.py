"""Fully deterministic CPU-first training, checkpoint selection and prediction."""
from __future__ import annotations

import copy
import random
import numpy as np
import torch
from torch import nn
from researcher07.contracts.schema import FusionDataset
from researcher07.models.fusion import FusionNet
from researcher07.config import ExperimentConfig


def set_seed(seed: int, threads: int = 2) -> None:
    """Seed local RNGs; avoid promising bitwise reproducibility across platforms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def eligible(data: FusionDataset, mode: str) -> np.ndarray:
    """Compute a model-specific availability mask, never fabricated predictions."""
    im = data.image_mask.astype(bool)
    cm = data.clinical_mask.astype(bool)
    if mode == "image_only":
        return im
    if mode == "clinical_only":
        return cm
    if mode == "concat":
        return im & cm
    if mode in ("missing_concat", "gated", "proposed"):
        return im | cm
    raise ValueError(f"Unsupported feature model: {mode}")


def to_tensors(data: FusionDataset) -> tuple[torch.Tensor, ...]:
    """Convert already validated and normalized feature data to CPU tensors."""
    return (torch.from_numpy(data.image_features.astype("float32")),
            torch.from_numpy(data.clinical_features.astype("float32")),
            torch.from_numpy(data.image_mask.astype("float32")),
            torch.from_numpy(data.clinical_mask.astype("float32")),
            torch.from_numpy(data.labels.astype("float32")))


def modality_dropout(im: torch.Tensor, cm: torch.Tensor, rate: float,
                     generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly remove available modalities but preserve >=1 original modality.

    If both are present, independently sample masking; prevent removal of both.
    The mechanism never turns a genuinely absent modality into a present one.
    """
    if not 0 <= rate < 1:
        raise ValueError("modality dropout rate must be in [0,1)")
    omi = im.clone()
    omc = cm.clone()
    draw_i = torch.rand(im.shape, generator=generator)
    draw_c = torch.rand(cm.shape, generator=generator)
    im = im * (draw_i >= rate).float()
    cm = cm * (draw_c >= rate).float()
    lost_all = (im + cm == 0) & (omi + omc > 0)
    im[lost_all] = omi[lost_all]
    cm[lost_all] = omc[lost_all]
    return im, cm


def fit_model(model: FusionNet, train: FusionDataset, val: FusionDataset,
              config: ExperimentConfig, seed: int) -> dict[str, float | int]:
    """Train only on available labeled cases, select checkpoint on validation."""
    train.validate()
    val.validate()
    train_idx = np.where(eligible(train, model.mode) & (train.labels >= 0))[0]
    val_idx = np.where(eligible(val, model.mode) & (val.labels >= 0))[0]
    if len(train_idx) < 4 or len(val_idx) < 2:
        raise ValueError(f"Insufficient eligible training/validation samples for {model.mode}")
    tr = to_tensors(train)
    va = to_tensors(val)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    generator = torch.Generator().manual_seed(seed)
    bad_epochs = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(train_idx), generator=generator)
        for start in range(0, len(train_idx), config.batch_size):
            ids = torch.as_tensor(train_idx[order[start:start + config.batch_size]], dtype=torch.long)
            im, cm = tr[2][ids], tr[3][ids]
            if model.mode in ("missing_concat", "proposed"):
                im, cm = modality_dropout(im, cm, config.modality_dropout_rate, generator)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(tr[0][ids], tr[1][ids], im, cm)
            loss = loss_fn(logits, tr[4][ids])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss for {model.mode}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            ids = torch.as_tensor(val_idx, dtype=torch.long)
            output, _ = model(va[0][ids], va[1][ids], va[2][ids], va[3][ids])
            val_loss = float(loss_fn(output, va[4][ids]).item())
        if val_loss < best - 1e-5:
            best, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_epoch": best_epoch, "val_loss": best,
            "train_eligible": len(train_idx), "val_eligible": len(val_idx)}


def predict_model(model: FusionNet, data: FusionDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict only eligible cases, returning NaN for abstentions."""
    data.validate()
    valid = eligible(data, model.mode)
    probabilities = np.full(len(valid), np.nan, dtype=float)
    gates = np.zeros((len(valid), 2), dtype=float)
    if not valid.any():
        return probabilities, valid, gates
    model.eval()
    tensors = to_tensors(data)
    idx = torch.as_tensor(np.flatnonzero(valid), dtype=torch.long)
    with torch.no_grad():
        logits, weights = model(tensors[0][idx], tensors[1][idx],
                                tensors[2][idx], tensors[3][idx])
        probabilities[valid] = torch.sigmoid(logits).numpy()
        gates[valid] = weights.numpy()
    return probabilities, valid, gates
