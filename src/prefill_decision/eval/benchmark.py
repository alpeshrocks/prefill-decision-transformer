"""Evaluation benchmark harness, bootstrap CIs, baselines, and permutation stress test."""

from __future__ import annotations

import functools
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader

from prefill_decision.baselines.bow_baseline import BowDecisionBaseline
from prefill_decision.data.dataset import DecisionDataset, collate_decision_batch
from prefill_decision.data.generator import flatten_bundles, permute_choice_example
from prefill_decision.schemas import BundledState, ChoiceQuery, DecisionExample, SplitName
from prefill_decision.tokenizer import DecisionTokenizer
from prefill_decision.training.calibration import (
    CalibrationMetrics,
    apply_temperature,
    bootstrap_ci,
    compute_calibration_metrics,
)
from prefill_decision.training.losses import masked_softmax

DEFAULT_EVAL_SPLITS: tuple[SplitName, ...] = ("test_id", "test_ambiguous", "test_ood")


class SplitEvalRecord(BaseModel):
    """Evaluation summary with bootstrap 95% confidence intervals for one (method, seed, split)."""

    method: str
    seed: int
    split: SplitName
    metrics: CalibrationMetrics
    accuracy_ci: tuple[float, float, float]
    brier_ci: tuple[float, float, float]
    ece_ci: tuple[float, float, float]
    temperature: float = 1.0
    params: int = 0
    by_primitive: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_regime: dict[str, dict[str, float]] = Field(default_factory=dict)
    reliability_bins: list[dict[str, float | int]] = Field(default_factory=list)


class PermutationStressRecord(BaseModel):
    """Summary of option-order permutation sensitivity on variable-arity ChoiceQuery examples."""

    method: str
    seed: int
    n_examples: int
    n_permutations_per_example: int
    order_flip_rate: float
    max_prob_drift: float
    mean_prob_drift: float


def _normalize_prob_row(row: Sequence[float]) -> np.ndarray:
    arr = np.clip(np.asarray(row, dtype=np.float64), 0.0, 1.0)
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Probability row must have positive sum.")
    out: np.ndarray = arr / total
    return out


def _bootstrap_ece_ci(
    confs: np.ndarray,
    correct: np.ndarray,
    *,
    point_ece: float,
    n_bins: int = 15,
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute a nonparametric paired bootstrap CI for equal-width binned ECE.

    Uses the exact identity ``(count_b / N) * |acc_b - conf_b| = |sum_corr_b - sum_conf_b| / N``
    for each bin ``b`` so every replicate matches ``compute_calibration_metrics`` exactly.
    """
    n = int(confs.shape[0])
    if n == 0:
        raise ValueError("confs must be non-empty.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.zeros(n, dtype=np.int64)
    for b in range(n_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        bin_ids[mask] = b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    sampled_bins = bin_ids[idx]
    sampled_confs = confs[idx]
    sampled_correct = correct[idx]

    ece_boot = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_bins):
        in_bin = sampled_bins == b
        sum_conf = np.where(in_bin, sampled_confs, 0.0).sum(axis=1)
        sum_corr = np.where(in_bin, sampled_correct, 0.0).sum(axis=1)
        ece_boot += np.abs(sum_corr - sum_conf) / float(n)

    low = float(np.quantile(ece_boot, alpha / 2.0))
    high = float(np.quantile(ece_boot, 1.0 - alpha / 2.0))
    return float(point_ece), low, high


def _compute_group_breakdowns(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    examples: Sequence[DecisionExample],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Compute per-primitive and per-regime calibration breakdowns for present groups."""
    if not (len(probs) == len(labels) == len(examples)):
        raise ValueError(
            "probs, labels, and examples must have equal length "
            f"(got {len(probs)}, {len(labels)}, {len(examples)})."
        )

    prim_indices: dict[str, list[int]] = {}
    regime_indices: dict[str, list[int]] = {}
    for idx, ex in enumerate(examples):
        prim_indices.setdefault(ex.query.query_type, []).append(idx)
        regime_indices.setdefault(ex.regime, []).append(idx)

    def _summarize(indices: list[int]) -> dict[str, float]:
        group_probs = [probs[i] for i in indices]
        group_labels = [labels[i] for i in indices]
        m = compute_calibration_metrics(group_probs, group_labels)
        return {
            "n": float(len(indices)),
            "accuracy": m.accuracy,
            "brier_score": m.brier_score,
            "ece": m.ece,
            "nll": m.nll,
        }

    by_primitive: dict[str, dict[str, float]] = {}
    for prim in ("noul", "choice", "score"):
        if prim in prim_indices:
            by_primitive[prim] = _summarize(prim_indices[prim])

    by_regime: dict[str, dict[str, float]] = {}
    for regime in ("clean", "compositional", "ambiguous", "ood"):
        if regime in regime_indices:
            by_regime[regime] = _summarize(regime_indices[regime])

    return by_primitive, by_regime


def _compute_reliability_bins(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute equal-width reliability diagram bins over ``[0, 1]``."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if len(probs) != len(labels):
        raise ValueError(
            f"probs and labels must have equal length (got {len(probs)}, {len(labels)})."
        )

    n = len(probs)
    confs = np.empty(n, dtype=np.float64)
    correct = np.empty(n, dtype=np.float64)
    for i, (row, y) in enumerate(zip(probs, labels, strict=True)):
        arr = _normalize_prob_row(row)
        pred = int(np.argmax(arr))
        confs[i] = float(arr[pred])
        correct[i] = 1.0 if pred == y else 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            mean_conf = 0.0
            accuracy = 0.0
        else:
            mean_conf = float(np.mean(confs[mask]))
            accuracy = float(np.mean(correct[mask]))
        bins.append(
            {
                "bin_idx": b,
                "count": cnt,
                "mean_conf": mean_conf,
                "accuracy": accuracy,
            }
        )
    return bins


def _build_split_eval_record(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    true_probs: Sequence[Sequence[float]],
    *,
    method: str,
    seed: int,
    split: SplitName,
    examples: Sequence[DecisionExample] | None = None,
    temperature: float = 1.0,
    params: int = 0,
    n_bins: int = 15,
    n_boot: int = 400,
) -> SplitEvalRecord:
    metrics = compute_calibration_metrics(
        probs,
        labels,
        true_probs=true_probs,
        n_bins=n_bins,
    )

    n = len(probs)
    confs = np.empty(n, dtype=np.float64)
    correct_vals: list[float] = []
    brier_vals: list[float] = []

    for i, (row, y) in enumerate(zip(probs, labels, strict=True)):
        arr = _normalize_prob_row(row)
        pred = int(np.argmax(arr))
        confs[i] = float(arr[pred])
        correct_vals.append(1.0 if pred == y else 0.0)
        one_hot = np.zeros_like(arr)
        one_hot[y] = 1.0
        brier_vals.append(float(np.sum((arr - one_hot) ** 2)))

    split_offset = sum(ord(ch) for ch in split)
    boot_seed = int(seed) * 1009 + split_offset

    accuracy_ci = bootstrap_ci(correct_vals, n_boot=n_boot, alpha=0.05, seed=boot_seed)
    brier_ci = bootstrap_ci(brier_vals, n_boot=n_boot, alpha=0.05, seed=boot_seed + 1)
    ece_ci = _bootstrap_ece_ci(
        confs,
        np.asarray(correct_vals, dtype=np.float64),
        point_ece=metrics.ece,
        n_bins=n_bins,
        n_boot=n_boot,
        alpha=0.05,
        seed=boot_seed + 2,
    )

    by_primitive: dict[str, dict[str, float]] = {}
    by_regime: dict[str, dict[str, float]] = {}
    if examples is not None:
        by_primitive, by_regime = _compute_group_breakdowns(probs, labels, examples)
    reliability_bins = _compute_reliability_bins(probs, labels, n_bins=10)

    return SplitEvalRecord(
        method=method,
        seed=seed,
        split=split,
        metrics=metrics,
        accuracy_ci=accuracy_ci,
        brier_ci=brier_ci,
        ece_ci=ece_ci,
        temperature=float(temperature),
        params=int(params),
        by_primitive=by_primitive,
        by_regime=by_regime,
        reliability_bins=reliability_bins,
    )


def predict_model_probs(
    model: nn.Module,
    tokenizer: DecisionTokenizer,
    examples: Sequence[DecisionExample],
    *,
    temperature: float = 1.0,
    batch_size: int = 64,
    device: str = "cpu",
) -> list[list[float]]:
    """Run batched forward passes and return normalized variable-arity probabilities."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {temperature}")
    if not examples:
        return []

    dataset = DecisionDataset(examples, tokenizer, pre_encode=True)
    collate_fn = functools.partial(collate_decision_batch, pad_id=tokenizer.pad_id)
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=False,
        collate_fn=collate_fn,
    )

    torch_device = torch.device(device)
    was_training = model.training
    model.to(torch_device)
    model.eval()

    probs_all: list[list[float]] = []
    try:
        with torch.no_grad():
            for batch in loader:
                batch_dev = batch.to(torch_device)
                logits: torch.Tensor = model(
                    batch_dev.state_ids,
                    batch_dev.state_mask,
                    batch_dev.query_ids,
                    batch_dev.query_mask,
                    batch_dev.option_ids,
                    batch_dev.option_mask,
                    batch_dev.valid_options,
                    batch_dev.query_type_ids,
                )
                scaled = apply_temperature(logits, temperature) if temperature != 1.0 else logits
                probs_tensor = masked_softmax(scaled, batch_dev.valid_options).detach().cpu()
                valid_cpu = batch_dev.valid_options.detach().cpu().to(dtype=torch.bool)

                for i in range(probs_tensor.shape[0]):
                    valid_flags = valid_cpu[i].tolist()
                    row = [
                        float(probs_tensor[i, j].item())
                        for j, is_valid in enumerate(valid_flags)
                        if is_valid
                    ]
                    probs_all.append(row)
    finally:
        if was_training:
            model.train()

    return probs_all


_predict_model_probs = predict_model_probs


def evaluate_model_on_splits(
    model: nn.Module,
    tokenizer: DecisionTokenizer,
    splits: dict[SplitName, list[BundledState]],
    *,
    method: str,
    seed: int,
    temperature: float = 1.0,
    batch_size: int = 64,
    device: str = "cpu",
    eval_splits: Sequence[SplitName] = DEFAULT_EVAL_SPLITS,
) -> list[SplitEvalRecord]:
    """Evaluate a PyTorch decision model across splits with calibration metrics and 95% CIs."""
    n_params = sum(p.numel() for p in model.parameters())
    records: list[SplitEvalRecord] = []

    for split in eval_splits:
        bundles = splits.get(split)
        if not bundles:
            continue
        examples = flatten_bundles(bundles)
        if not examples:
            continue

        probs = predict_model_probs(
            model,
            tokenizer,
            examples,
            temperature=temperature,
            batch_size=batch_size,
            device=device,
        )
        labels = [ex.label for ex in examples]
        true_probs = [list(ex.true_probs) for ex in examples]
        records.append(
            _build_split_eval_record(
                probs,
                labels,
                true_probs,
                method=method,
                seed=seed,
                split=split,
                examples=examples,
                temperature=temperature,
                params=n_params,
            )
        )

    return records


def evaluate_bow_on_splits(
    splits: dict[SplitName, list[BundledState]],
    *,
    seed: int = 42,
    eval_splits: Sequence[SplitName] = DEFAULT_EVAL_SPLITS,
) -> list[SplitEvalRecord]:
    """Fit ``BowDecisionBaseline`` on ``splits['train']`` and evaluate on ``eval_splits``."""
    train_bundles = splits.get("train")
    if not train_bundles:
        raise ValueError("splits must contain a non-empty 'train' split for BowDecisionBaseline.")
    train_examples = flatten_bundles(train_bundles)
    if not train_examples:
        raise ValueError("splits['train'] contains zero DecisionExamples.")

    baseline = BowDecisionBaseline(seed=seed)
    baseline.fit(train_examples)

    records: list[SplitEvalRecord] = []
    for split in eval_splits:
        bundles = splits.get(split)
        if not bundles:
            continue
        examples = flatten_bundles(bundles)
        if not examples:
            continue
        probs = baseline.predict_proba(examples)
        labels = [ex.label for ex in examples]
        true_probs = [list(ex.true_probs) for ex in examples]
        records.append(
            _build_split_eval_record(
                probs,
                labels,
                true_probs,
                method="bow_tfidf",
                seed=seed,
                split=split,
                examples=examples,
                temperature=1.0,
                params=0,
            )
        )
    return records


def evaluate_bayes_oracle_on_splits(
    splits: dict[SplitName, list[BundledState]],
    *,
    eval_splits: Sequence[SplitName] = DEFAULT_EVAL_SPLITS,
) -> list[SplitEvalRecord]:
    """Evaluate each example's exact ``true_probs`` as the Bayes-optimal theoretical ceiling."""
    records: list[SplitEvalRecord] = []
    for split in eval_splits:
        bundles = splits.get(split)
        if not bundles:
            continue
        examples = flatten_bundles(bundles)
        if not examples:
            continue
        true_probs = [list(ex.true_probs) for ex in examples]
        labels = [ex.label for ex in examples]
        records.append(
            _build_split_eval_record(
                true_probs,
                labels,
                true_probs,
                method="bayes_oracle",
                seed=0,
                split=split,
                examples=examples,
                temperature=1.0,
                params=0,
            )
        )
    return records


def _sample_non_identity_permutation(n: int, rng: random.Random) -> list[int]:
    """Sample a deterministic non-identity permutation of ``0..n-1`` for ``n >= 2``."""
    identity = list(range(n))
    perm = list(identity)
    rng.shuffle(perm)
    if perm == identity:
        # Rotate by 1 to guarantee a non-identity ordering even for small arities.
        perm = perm[1:] + perm[:1]
    return perm


def evaluate_option_permutation_stress(
    model: nn.Module,
    tokenizer: DecisionTokenizer,
    examples: Sequence[DecisionExample],
    *,
    method: str,
    seed: int = 42,
    max_examples: int = 120,
    n_shuffles: int = 5,
    temperature: float = 1.0,
    device: str = "cpu",
) -> PermutationStressRecord:
    """Stress-test option-order invariance on ``ChoiceQuery`` examples under random shuffles."""
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles}")
    if max_examples < 1:
        raise ValueError(f"max_examples must be >= 1, got {max_examples}")

    choice_examples = [ex for ex in examples if isinstance(ex.query, ChoiceQuery)][:max_examples]
    if not choice_examples:
        return PermutationStressRecord(
            method=method,
            seed=seed,
            n_examples=0,
            n_permutations_per_example=n_shuffles,
            order_flip_rate=0.0,
            max_prob_drift=0.0,
            mean_prob_drift=0.0,
        )

    rng = random.Random(seed)
    all_eval_examples: list[DecisionExample] = []
    permutations_per_example: list[list[list[int]]] = []

    for ex in choice_examples:
        assert isinstance(ex.query, ChoiceQuery)
        all_eval_examples.append(ex)
        n_opts = len(ex.query.options)
        ex_perms: list[list[int]] = []
        for _ in range(n_shuffles):
            perm = _sample_non_identity_permutation(n_opts, rng)
            ex_perms.append(perm)
            all_eval_examples.append(permute_choice_example(ex, permutation=perm))
        permutations_per_example.append(ex_perms)

    all_probs = predict_model_probs(
        model,
        tokenizer,
        all_eval_examples,
        temperature=temperature,
        batch_size=64,
        device=device,
    )

    stride = 1 + n_shuffles
    flips = 0
    total_trials = 0
    shuffle_drifts: list[float] = []
    max_drift = 0.0

    for idx, ex_perms in enumerate(permutations_per_example):
        offset = idx * stride
        base_probs = np.asarray(all_probs[offset], dtype=np.float64)
        base_pred = int(np.argmax(base_probs))
        n_opts = int(base_probs.shape[0])

        for s_idx, perm in enumerate(ex_perms):
            perm_probs = np.asarray(all_probs[offset + 1 + s_idx], dtype=np.float64)
            perm_pred_raw = int(np.argmax(perm_probs))
            perm_pred_canonical = perm[perm_pred_raw]

            unpermuted = np.empty(n_opts, dtype=np.float64)
            for k, orig_idx in enumerate(perm):
                unpermuted[orig_idx] = perm_probs[k]

            drift = float(np.max(np.abs(unpermuted - base_probs)))
            shuffle_drifts.append(drift)
            if drift > max_drift:
                max_drift = drift
            if perm_pred_canonical != base_pred:
                flips += 1
            total_trials += 1

    order_flip_rate = float(flips / total_trials) if total_trials > 0 else 0.0
    mean_prob_drift = float(np.mean(shuffle_drifts)) if shuffle_drifts else 0.0

    return PermutationStressRecord(
        method=method,
        seed=seed,
        n_examples=len(choice_examples),
        n_permutations_per_example=n_shuffles,
        order_flip_rate=order_flip_rate,
        max_prob_drift=max_drift,
        mean_prob_drift=mean_prob_drift,
    )


def append_jsonl(path: Path, records: Sequence[BaseModel | dict[str, Any]]) -> None:
    """Append Pydantic models or dicts as newline-delimited JSON objects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            payload = rec.model_dump(mode="json") if isinstance(rec, BaseModel) else dict(rec)
            fh.write(json.dumps(payload, sort_keys=True) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load newline-delimited JSON objects from ``path``; returns ``[]`` if missing."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows
