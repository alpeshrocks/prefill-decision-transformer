"""Baseline decision models (TF-IDF logistic regression and autoregressive Ollama)."""

from prefill_decision.baselines.bow_baseline import BowDecisionBaseline
from prefill_decision.baselines.ollama_eval import (
    OllamaEvalSummary,
    OllamaExampleResult,
    evaluate_ollama_autoregressive,
    evaluate_ollama_permutation_stress,
)

__all__ = [
    "BowDecisionBaseline",
    "OllamaEvalSummary",
    "OllamaExampleResult",
    "evaluate_ollama_autoregressive",
    "evaluate_ollama_permutation_stress",
]
