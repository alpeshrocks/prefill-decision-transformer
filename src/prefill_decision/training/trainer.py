"""Unified supervised training and post-hoc temperature scaling loop.

Decoupled from concrete model and dataset implementations via ``typing.Protocol``
interfaces (``DecisionModelProtocol`` and ``BatchProtocol``).
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import Tensor

from prefill_decision.training.calibration import (
    CalibrationMetrics,
    apply_temperature,
    compute_calibration_metrics,
    fit_temperature_scaling,
)
from prefill_decision.training.losses import masked_softmax, sft_cross_entropy_loss

TrainMethod = Literal[
    "prefill_sft",
    "naive_concat_sft",
    "sft",
    "temp_scaled",
]


class BatchProtocol(Protocol):
    """Structural interface matching ``CollatedDecisionBatch`` tensor fields."""

    @property
    def state_ids(self) -> Tensor: ...

    @property
    def state_mask(self) -> Tensor: ...

    @property
    def query_ids(self) -> Tensor: ...

    @property
    def query_mask(self) -> Tensor: ...

    @property
    def option_ids(self) -> Tensor: ...

    @property
    def option_mask(self) -> Tensor: ...

    @property
    def valid_options(self) -> Tensor: ...

    @property
    def query_type_ids(self) -> Tensor: ...

    @property
    def labels(self) -> Tensor: ...

    @property
    def true_probs(self) -> Tensor: ...


class DecisionModelProtocol(Protocol):
    """Structural interface for prefill-only decision models compatible with the trainer."""

    def forward(
        self,
        state_ids: Tensor,
        state_mask: Tensor,
        query_ids: Tensor,
        query_mask: Tensor,
        option_ids: Tensor,
        option_mask: Tensor,
        valid_options: Tensor,
        query_type_ids: Tensor,
    ) -> Tensor: ...

    def __call__(
        self,
        state_ids: Tensor,
        state_mask: Tensor,
        query_ids: Tensor,
        query_mask: Tensor,
        option_ids: Tensor,
        option_mask: Tensor,
        valid_options: Tensor,
        query_type_ids: Tensor,
    ) -> Tensor: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...

    def eval(self) -> Any: ...

    def to(self, *args: Any, **kwargs: Any) -> Any: ...


class TrainConfig(BaseModel):
    """Hyperparameters and runtime settings for a single decision-model training run."""

    method: TrainMethod = "prefill_sft"
    seed: int = 42
    epochs: int = 24
    warmup_epochs: int = Field(default=2, ge=0)
    batch_size: int = 48
    lr: float = 3e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    num_threads: int = 4
    device: str = "cpu"


class TrainRunResult(BaseModel):
    """Structured summary of a completed training or calibration run."""

    method: TrainMethod
    seed: int
    epochs_run: int
    best_val_brier: float
    best_val_ece: float
    best_val_accuracy: float
    temperature: float
    train_seconds: float
    load_avg_1m: float
    history: list[dict[str, float]]
    checkpoint_path: str | None = None


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_load_avg_1m() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return 0.0


def _forward_batch(
    model: DecisionModelProtocol,
    batch: BatchProtocol,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    state_ids = batch.state_ids.to(device)
    state_mask = batch.state_mask.to(device)
    query_ids = batch.query_ids.to(device)
    query_mask = batch.query_mask.to(device)
    option_ids = batch.option_ids.to(device)
    option_mask = batch.option_mask.to(device)
    valid_options = batch.valid_options.to(device)
    query_type_ids = batch.query_type_ids.to(device)
    labels = batch.labels.to(device)
    true_probs = batch.true_probs.to(device)

    logits = model(
        state_ids,
        state_mask,
        query_ids,
        query_mask,
        option_ids,
        option_mask,
        valid_options,
        query_type_ids,
    )
    return logits, labels, valid_options, true_probs


def _pad_last_dim(tensor: Tensor, target_dim: int, value: float | bool) -> Tensor:
    pad_len = target_dim - tensor.shape[-1]
    if pad_len <= 0:
        return tensor
    return F.pad(tensor, (0, pad_len), value=value)


def evaluate_model_logits(
    model: DecisionModelProtocol,
    loader: Iterable[BatchProtocol],
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run inference over ``loader`` and return concatenated CPU tensors.

    Returns ``(logits, labels, valid_options, true_probs)`` with dynamic padding
    reconciled across batches if option arity varies by batch.
    """
    torch_device = torch.device(device)
    model.eval()

    logits_chunks: list[Tensor] = []
    labels_chunks: list[Tensor] = []
    valid_chunks: list[Tensor] = []
    true_prob_chunks: list[Tensor] = []

    with torch.no_grad():
        for batch in loader:
            logits, labels, valid_options, true_probs = _forward_batch(model, batch, torch_device)
            logits_chunks.append(logits.detach().to("cpu"))
            labels_chunks.append(labels.detach().to("cpu", dtype=torch.long))
            valid_chunks.append(valid_options.detach().to("cpu", dtype=torch.bool))
            true_prob_chunks.append(true_probs.detach().to("cpu", dtype=torch.float32))

    if not logits_chunks:
        raise ValueError("Evaluation loader yielded zero batches.")

    max_options = max(chunk.shape[-1] for chunk in logits_chunks)
    logits_all = torch.cat(
        [_pad_last_dim(c, max_options, 0.0) for c in logits_chunks],
        dim=0,
    )
    labels_all = torch.cat(labels_chunks, dim=0)
    valid_all = torch.cat(
        [_pad_last_dim(c, max_options, False) for c in valid_chunks],
        dim=0,
    )
    true_probs_all = torch.cat(
        [_pad_last_dim(c, max_options, 0.0) for c in true_prob_chunks],
        dim=0,
    )
    return logits_all, labels_all, valid_all, true_probs_all


def _metrics_from_logits(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
    true_probs: Tensor,
    *,
    temperature: float = 1.0,
) -> CalibrationMetrics:
    scaled = apply_temperature(logits, temperature) if temperature != 1.0 else logits
    probs_tensor = masked_softmax(scaled, valid_options)

    probs_list: list[list[float]] = []
    remapped_labels: list[int] = []
    true_probs_list: list[list[float]] = []
    has_valid_true_probs = true_probs.shape == logits.shape

    for i in range(logits.shape[0]):
        valid_mask = valid_options[i].to(dtype=torch.bool).tolist()
        valid_indices = [idx for idx, flag in enumerate(valid_mask) if flag]
        row_probs = [float(probs_tensor[i, idx].item()) for idx in valid_indices]
        probs_list.append(row_probs)

        orig_label = int(labels[i].item())
        remapped_labels.append(valid_indices.index(orig_label))

        if has_valid_true_probs:
            tp_row = [float(true_probs[i, idx].item()) for idx in valid_indices]
            if sum(tp_row) <= 0.99:
                has_valid_true_probs = False
            else:
                true_probs_list.append(tp_row)

    return compute_calibration_metrics(
        probs_list,
        remapped_labels,
        true_probs=true_probs_list if has_valid_true_probs else None,
    )


def _append_log_row(log_path: Path | None, row: Mapping[str, Any]) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(row), sort_keys=True) + "\n")


def _save_checkpoint(
    checkpoint_path: Path | None,
    state_dict: Mapping[str, Any],
    config: TrainConfig,
    temperature: float,
) -> str | None:
    if checkpoint_path is None:
        return None
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": state_dict,
        "config": config.model_dump(),
        "temperature": float(temperature),
    }
    torch.save(payload, checkpoint_path)
    return str(checkpoint_path)


def _clone_state_dict(model: DecisionModelProtocol) -> dict[str, Any]:
    return {
        k: v.detach().cpu().clone() if isinstance(v, Tensor) else copy.deepcopy(v)
        for k, v in model.state_dict().items()
    }


def train_decision_model(
    model: DecisionModelProtocol,
    train_loader: Iterable[BatchProtocol],
    val_loader: Iterable[BatchProtocol],
    config: TrainConfig,
    *,
    checkpoint_path: str | Path | None = None,
    log_path: str | Path | None = None,
) -> TrainRunResult:
    """Train or temperature-scale a decision model according to ``config.method``.

    Modes:
      - ``prefill_sft`` / ``naive_concat_sft`` / ``sft``: AdamW with linear warmup and
        cosine annealing minimizing ``sft_cross_entropy_loss``, selecting the lowest
        validation NLL checkpoint.
      - ``temp_scaled``: fits scalar temperature scaling on ``val_loader`` without
        mutating ``model`` weights.
    """
    _set_deterministic_seed(config.seed)
    torch.set_num_threads(max(1, config.num_threads))

    device = torch.device(config.device)
    model.to(device)

    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else None
    jsonl_path = Path(log_path) if log_path is not None else None
    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    if config.method == "temp_scaled":
        val_logits, val_labels, val_valid, val_true_probs = evaluate_model_logits(
            model, val_loader, device
        )
        temperature = fit_temperature_scaling(val_logits, val_labels, val_valid)
        val_metrics = _metrics_from_logits(
            val_logits,
            val_labels,
            val_valid,
            val_true_probs,
            temperature=temperature,
        )
        hist_row = {
            "epoch": 0.0,
            "train_loss": 0.0,
            "val_accuracy": val_metrics.accuracy,
            "val_ece": val_metrics.ece,
            "val_brier": val_metrics.brier_score,
            "val_nll": val_metrics.nll,
            "val_aurc": val_metrics.aurc,
            "temperature": temperature,
        }
        history.append(hist_row)
        _append_log_row(jsonl_path, {"method": config.method, "seed": config.seed, **hist_row})
        saved_ckpt = _save_checkpoint(ckpt_path, _clone_state_dict(model), config, temperature)
        return TrainRunResult(
            method=config.method,
            seed=config.seed,
            epochs_run=0,
            best_val_brier=val_metrics.brier_score,
            best_val_ece=val_metrics.ece,
            best_val_accuracy=val_metrics.accuracy,
            temperature=temperature,
            train_seconds=time.perf_counter() - start_time,
            load_avg_1m=_get_load_avg_1m(),
            history=history,
            checkpoint_path=saved_ckpt,
        )

    total_epochs = config.epochs
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler: torch.optim.lr_scheduler.LRScheduler
    if total_epochs > 2 and config.warmup_epochs > 0:
        warmup_iters = min(config.warmup_epochs, total_epochs - 1)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.2,
            total_iters=warmup_iters,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_epochs - warmup_iters),
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_iters],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_epochs),
        )

    best_state: dict[str, Any] | None = None
    best_metrics: CalibrationMetrics | None = None
    best_val_nll = float("inf")

    for epoch in range(1, total_epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, labels, valid_options, _ = _forward_batch(model, batch, device)
            loss = sft_cross_entropy_loss(logits, labels, valid_options)
            torch.autograd.backward(loss)
            if config.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            optimizer.step()

            running_loss += float(loss.detach().item())
            n_batches += 1

        if n_batches == 0:
            raise ValueError("Training loader yielded zero batches.")
        scheduler.step()
        avg_train_loss = running_loss / n_batches

        val_logits, val_labels, val_valid, val_true_probs = evaluate_model_logits(
            model, val_loader, device
        )
        val_metrics = _metrics_from_logits(
            val_logits,
            val_labels,
            val_valid,
            val_true_probs,
            temperature=1.0,
        )

        hist_row = {
            "epoch": float(epoch),
            "train_loss": avg_train_loss,
            "val_accuracy": val_metrics.accuracy,
            "val_ece": val_metrics.ece,
            "val_brier": val_metrics.brier_score,
            "val_nll": val_metrics.nll,
            "val_aurc": val_metrics.aurc,
        }
        history.append(hist_row)
        _append_log_row(jsonl_path, {"method": config.method, "seed": config.seed, **hist_row})

        if val_metrics.nll < best_val_nll or best_state is None:
            best_val_nll = val_metrics.nll
            best_state = _clone_state_dict(model)
            best_metrics = val_metrics

    if best_state is None or best_metrics is None:
        val_logits, val_labels, val_valid, val_true_probs = evaluate_model_logits(
            model, val_loader, device
        )
        best_metrics = _metrics_from_logits(
            val_logits, val_labels, val_valid, val_true_probs, temperature=1.0
        )
        best_state = _clone_state_dict(model)
    else:
        model.load_state_dict(best_state)
        model.to(device)

    saved_ckpt = _save_checkpoint(ckpt_path, best_state, config, temperature=1.0)
    return TrainRunResult(
        method=config.method,
        seed=config.seed,
        epochs_run=total_epochs,
        best_val_brier=best_metrics.brier_score,
        best_val_ece=best_metrics.ece,
        best_val_accuracy=best_metrics.accuracy,
        temperature=1.0,
        train_seconds=time.perf_counter() - start_time,
        load_avg_1m=_get_load_avg_1m(),
        history=history,
        checkpoint_path=saved_ckpt,
    )
