"""Loss functions for supervised decision training and proper scoring evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _validate_valid_options(logits: Tensor, valid_options: Tensor) -> Tensor:
    if logits.shape != valid_options.shape:
        raise ValueError(
            f"logits shape {tuple(logits.shape)} must match valid_options shape "
            f"{tuple(valid_options.shape)}"
        )
    mask = valid_options.to(dtype=torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("Every row in valid_options must contain at least one valid option.")
    return mask


def _validate_batch_inputs(
    logits: Tensor, labels: Tensor, valid_options: Tensor
) -> tuple[Tensor, Tensor]:
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits of shape (batch, max_options), got {logits.ndim}D.")
    mask = _validate_valid_options(logits, valid_options)
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Expected 1D labels of shape ({logits.shape[0]},), got {tuple(labels.shape)}."
        )
    target_idx = labels.to(dtype=torch.long)
    if bool((target_idx < 0).any()) or bool((target_idx >= logits.shape[-1]).any()):
        raise ValueError("labels contain out-of-range option indices.")
    chosen_valid = mask.gather(dim=-1, index=target_idx.unsqueeze(-1)).squeeze(-1)
    if not bool(chosen_valid.all()):
        raise ValueError("labels point to masked (invalid) options.")
    return mask, target_idx


def masked_softmax(logits: Tensor, valid_options: Tensor) -> Tensor:
    """Compute softmax over valid options, setting invalid option probabilities to 0."""
    mask = _validate_valid_options(logits, valid_options)
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(masked_logits, dim=-1)
    return probs.masked_fill(~mask, 0.0)


def masked_log_softmax(logits: Tensor, valid_options: Tensor) -> Tensor:
    """Compute log-softmax over valid options, setting invalid entries to -inf."""
    mask = _validate_valid_options(logits, valid_options)
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    return torch.log_softmax(masked_logits, dim=-1)


def sft_cross_entropy_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
) -> Tensor:
    """Standard negative log-likelihood (cross-entropy) loss over valid options."""
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)
    log_probs = masked_log_softmax(logits, mask)
    target_log_probs = log_probs.gather(dim=-1, index=target_idx.unsqueeze(-1)).squeeze(-1)
    return -target_log_probs.mean()


def brier_score_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
) -> Tensor:
    """Exact multiclass Brier score loss: mean_i sum_j (p_{i,j} - y_{i,j})^2."""
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)
    probs = masked_softmax(logits, mask)
    one_hot = F.one_hot(target_idx, num_classes=logits.shape[-1]).to(dtype=probs.dtype)
    sq_err = (probs - one_hot).pow(2) * mask.to(dtype=probs.dtype)
    return sq_err.sum(dim=-1).mean()
