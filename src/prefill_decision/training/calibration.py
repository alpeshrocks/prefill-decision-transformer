"""Calibration metrics, temperature scaling, bootstrap CIs, and selective prediction analysis.

Supports variable-arity decision distributions (2-way Noul, K-way Choice,
and ordinal Score queries) with exact proper scoring metrics, Bayes-gap
diagnostics, System-2 escalation routing statistics, and selective risk-coverage
curves (AURC).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import BaseModel
from scipy.optimize import minimize_scalar
from torch import Tensor

from prefill_decision.training.losses import sft_cross_entropy_loss

_EPS = 1e-12


class CalibrationMetrics(BaseModel):
    """Comprehensive calibration, accuracy, Bayes-gap, and selective-routing metrics."""

    n_samples: int
    accuracy: float
    ece: float
    mce: float
    brier_score: float
    nll: float
    aurc: float
    mean_confidence: float
    overconfidence_gap: float
    excess_brier_vs_bayes: float | None = None
    kl_to_bayes: float | None = None
    escalation_rate: float
    auto_accuracy: float
    escalated_error_capture: float


def _validate_probs_and_labels(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> tuple[list[np.ndarray], np.ndarray]:
    n = len(probs)
    if n == 0:
        raise ValueError("probs must be non-empty.")
    if len(labels) != n:
        raise ValueError(f"probs length ({n}) must match labels length ({len(labels)}).")

    prob_arrays: list[np.ndarray] = []
    label_arr = np.empty(n, dtype=np.int64)
    for i, (row, label) in enumerate(zip(probs, labels, strict=True)):
        arr = np.asarray(row, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] < 2:
            raise ValueError(f"Example {i} must have at least 2 option probabilities.")
        if bool(np.any(arr < -1e-6)) or bool(np.any(arr > 1.0 + 1e-6)):
            raise ValueError(f"Example {i} contains probabilities outside [0, 1].")
        arr = np.clip(arr, 0.0, 1.0)
        total = float(arr.sum())
        if total <= 0.0:
            raise ValueError(f"Example {i} probabilities sum to zero.")
        arr = arr / total
        if label < 0 or label >= arr.shape[0]:
            raise ValueError(
                f"Example {i} label {label} is out of range for {arr.shape[0]} options."
            )
        prob_arrays.append(arr)
        label_arr[i] = int(label)

    return prob_arrays, label_arr


def _selective_risk_profile(
    prob_arrays: list[np.ndarray],
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return confidence-sorted (descending) confidences and tie-averaged prefix risks."""
    n = len(prob_arrays)
    confs = np.empty(n, dtype=np.float64)
    errors = np.empty(n, dtype=np.float64)
    for i, arr in enumerate(prob_arrays):
        pred = int(np.argmax(arr))
        confs[i] = float(arr[pred])
        errors[i] = 0.0 if pred == int(labels[i]) else 1.0

    order = np.argsort(-confs, kind="mergesort")
    sorted_confs = confs[order]
    sorted_errors = errors[order]

    # Average errors within exact confidence ties so AURC is permutation-invariant.
    tie_avg_errors = sorted_errors.copy()
    if n > 1:
        change_points = np.flatnonzero(np.diff(sorted_confs) != 0.0) + 1
        starts = np.concatenate((np.array([0], dtype=np.int64), change_points))
        ends = np.concatenate((change_points, np.array([n], dtype=np.int64)))
        for start, end in zip(starts, ends, strict=True):
            if end - start > 1:
                tie_avg_errors[start:end] = float(np.mean(sorted_errors[start:end]))

    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = np.cumsum(tie_avg_errors) / ranks
    return sorted_confs, risks


def compute_aurc(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> float:
    """Compute the exact Area Under the Risk-Coverage curve (AURC).

    Lower AURC indicates better selective prediction (higher-confidence examples
    are more accurate). Equal to overall error rate when confidence is uninformative.
    """
    prob_arrays, label_arr = _validate_probs_and_labels(probs, labels)
    _, risks = _selective_risk_profile(prob_arrays, label_arr)
    return float(np.mean(risks))


def selective_risk_coverage_curve(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    n_points: int = 20,
) -> list[dict[str, float]]:
    """Compute a selective risk-coverage curve sampled at up to ``n_points`` coverages.

    Each returned dictionary contains ``coverage``, ``risk``, ``accuracy``, and
    ``threshold`` (minimum confidence among accepted predictions at that coverage).
    """
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    prob_arrays, label_arr = _validate_probs_and_labels(probs, labels)
    sorted_confs, risks = _selective_risk_profile(prob_arrays, label_arr)
    n = len(prob_arrays)

    if n <= n_points:
        k_vals = np.arange(1, n + 1, dtype=np.int64)
    else:
        target_covs = np.linspace(1.0 / n_points, 1.0, num=n_points)
        k_vals = np.unique(np.clip(np.rint(target_covs * n).astype(np.int64), 1, n))

    curve: list[dict[str, float]] = []
    for k in k_vals:
        idx = int(k) - 1
        risk = float(risks[idx])
        curve.append(
            {
                "coverage": float(k / n),
                "risk": risk,
                "accuracy": float(1.0 - risk),
                "threshold": float(sorted_confs[idx]),
            }
        )
    return curve


def compute_calibration_metrics(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    true_probs: Sequence[Sequence[float]] | None = None,
    n_bins: int = 15,
    escalate_band: tuple[float, float] = (0.30, 0.70),
) -> CalibrationMetrics:
    """Compute accuracy, ECE/MCE, Brier, NLL, AURC, Bayes gaps, and escalation metrics.

    System-2 escalation triggers whenever ``confidence < escalate_band[1]``. For binary
    Noul decisions where ``confidence = max(p, 1 - p) >= 0.5``, this is equivalent to
    escalating whenever ``p_yes`` lies inside ``(1 - escalate_band[1], escalate_band[1])``
    (e.g. ``(0.30, 0.70)``), and generalizes cleanly to arbitrary K-way Choice/Score
    queries.

    When all examples are escalated (zero auto-handled decisions), ``auto_accuracy`` is
    reported as ``1.0`` (zero automatic errors). When total errors equal zero,
    ``escalated_error_capture`` is reported as ``1.0`` (no uncaptured errors).
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if not (0.0 <= escalate_band[0] <= escalate_band[1] <= 1.0):
        raise ValueError(f"escalate_band must satisfy 0 <= low <= high <= 1, got {escalate_band}")

    prob_arrays, label_arr = _validate_probs_and_labels(probs, labels)
    n = len(prob_arrays)

    confs = np.empty(n, dtype=np.float64)
    correct = np.empty(n, dtype=np.float64)
    brier_vals = np.empty(n, dtype=np.float64)
    nll_vals = np.empty(n, dtype=np.float64)

    for i, arr in enumerate(prob_arrays):
        y = int(label_arr[i])
        pred = int(np.argmax(arr))
        confs[i] = float(arr[pred])
        correct[i] = 1.0 if pred == y else 0.0

        one_hot = np.zeros_like(arr)
        one_hot[y] = 1.0
        brier_vals[i] = float(np.sum((arr - one_hot) ** 2))
        nll_vals[i] = -math.log(max(float(arr[y]), _EPS))

    accuracy = float(np.mean(correct))
    mean_confidence = float(np.mean(confs))
    overconfidence_gap = mean_confidence - accuracy
    brier_score = float(np.mean(brier_vals))
    nll = float(np.mean(nll_vals))

    # Equal-width binned ECE and MCE on [0, 1]
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        in_bin = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            bin_acc = float(np.mean(correct[in_bin]))
            bin_conf = float(np.mean(confs[in_bin]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / n) * gap
            if gap > mce:
                mce = gap

    _, risks = _selective_risk_profile(prob_arrays, label_arr)
    aurc = float(np.mean(risks))

    # Optional exact Bayes-optimal reference gaps
    excess_brier_vs_bayes: float | None = None
    kl_to_bayes: float | None = None
    if true_probs is not None:
        if len(true_probs) != n:
            raise ValueError(
                f"true_probs length ({len(true_probs)}) must match probs length ({n})."
            )
        excess_brier_acc = 0.0
        kl_acc = 0.0
        for i, (pred_arr, true_row) in enumerate(zip(prob_arrays, true_probs, strict=True)):
            true_arr = np.asarray(true_row, dtype=np.float64)
            if true_arr.shape != pred_arr.shape:
                raise ValueError(
                    f"Example {i} true_probs shape {true_arr.shape} does not match "
                    f"probs shape {pred_arr.shape}."
                )
            true_arr = np.clip(true_arr, 0.0, 1.0)
            true_sum = float(true_arr.sum())
            if true_sum <= 0.0:
                raise ValueError(f"Example {i} true_probs sum to zero.")
            true_arr = true_arr / true_sum

            excess_brier_acc += float(np.sum((pred_arr - true_arr) ** 2))
            pos = true_arr > 0.0
            kl_acc += float(
                np.sum(
                    true_arr[pos]
                    * (
                        np.log(np.maximum(true_arr[pos], _EPS))
                        - np.log(np.maximum(pred_arr[pos], _EPS))
                    )
                )
            )
        excess_brier_vs_bayes = excess_brier_acc / n
        kl_to_bayes = max(0.0, kl_acc / n)

    # System-2 escalation routing statistics
    escalate_threshold = float(escalate_band[1])
    escalated = confs < escalate_threshold
    n_escalated = int(np.sum(escalated))
    escalation_rate = float(n_escalated / n)

    auto_mask = ~escalated
    n_auto = int(np.sum(auto_mask))
    auto_accuracy = float(np.mean(correct[auto_mask])) if n_auto > 0 else 1.0

    errors = correct == 0.0
    n_errors = int(np.sum(errors))
    escalated_error_capture = float(np.sum(errors & escalated) / n_errors) if n_errors > 0 else 1.0

    return CalibrationMetrics(
        n_samples=n,
        accuracy=accuracy,
        ece=float(ece),
        mce=float(mce),
        brier_score=brier_score,
        nll=nll,
        aurc=aurc,
        mean_confidence=mean_confidence,
        overconfidence_gap=overconfidence_gap,
        excess_brier_vs_bayes=excess_brier_vs_bayes,
        kl_to_bayes=kl_to_bayes,
        escalation_rate=escalation_rate,
        auto_accuracy=auto_accuracy,
        escalated_error_capture=escalated_error_capture,
    )


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute a nonparametric percentile bootstrap confidence interval for the mean.

    Returns ``(point_mean, ci_low, ci_high)``.
    """
    if len(values) == 0:
        raise ValueError("values must be non-empty.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")

    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.shape[0], size=(n_boot, arr.shape[0]))
    boot_means = arr[idx].mean(axis=1)

    mean_val = float(np.mean(arr))
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, low, high


def apply_temperature(logits: Tensor, temperature: float) -> Tensor:
    """Scale logits by ``1 / temperature`` for post-hoc temperature calibration."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {temperature}")
    return logits / float(temperature)


def fit_temperature_scaling(
    val_logits: Tensor,
    val_labels: Tensor,
    val_valid_options: Tensor,
) -> float:
    """Fit optimal scalar temperature T in [0.1, 10.0] minimizing validation NLL."""
    logits_cpu = val_logits.detach().to(device="cpu", dtype=torch.float64)
    labels_cpu = val_labels.detach().to(device="cpu", dtype=torch.long)
    valid_cpu = val_valid_options.detach().to(device="cpu", dtype=torch.bool)

    with torch.no_grad():

        def objective(temp: float) -> float:
            scaled = logits_cpu / temp
            return float(sft_cross_entropy_loss(scaled, labels_cpu, valid_cpu).item())

        result = minimize_scalar(
            objective,
            bounds=(0.1, 10.0),
            method="bounded",
            options={"xatol": 1e-4},
        )
        best_temp = float(result.x)
        best_nll = float(result.fun)

        # Guard against rare local edge anomalies by checking T=1.0 and bounds.
        for candidate in (0.1, 1.0, 10.0):
            cand_nll = objective(candidate)
            if cand_nll < best_nll:
                best_nll = cand_nll
                best_temp = candidate

    return best_temp
