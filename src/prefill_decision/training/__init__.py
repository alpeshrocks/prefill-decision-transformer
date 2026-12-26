"""Supervised training losses, calibration metrics, temperature scaling, and trainer."""

from prefill_decision.training.calibration import (
    CalibrationMetrics,
    apply_temperature,
    bootstrap_ci,
    compute_aurc,
    compute_calibration_metrics,
    fit_temperature_scaling,
    selective_risk_coverage_curve,
)
from prefill_decision.training.losses import (
    brier_score_loss,
    masked_log_softmax,
    masked_softmax,
    sft_cross_entropy_loss,
)
from prefill_decision.training.trainer import (
    BatchProtocol,
    DecisionModelProtocol,
    TrainConfig,
    TrainMethod,
    TrainRunResult,
    evaluate_model_logits,
    train_decision_model,
)

__all__ = [
    "BatchProtocol",
    "CalibrationMetrics",
    "DecisionModelProtocol",
    "TrainConfig",
    "TrainMethod",
    "TrainRunResult",
    "apply_temperature",
    "bootstrap_ci",
    "brier_score_loss",
    "compute_aurc",
    "compute_calibration_metrics",
    "evaluate_model_logits",
    "fit_temperature_scaling",
    "masked_log_softmax",
    "masked_softmax",
    "selective_risk_coverage_curve",
    "sft_cross_entropy_loss",
    "train_decision_model",
]
