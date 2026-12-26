"""Evaluation benchmark harness, stress tests, and Markdown report generation."""

from prefill_decision.eval.benchmark import (
    DEFAULT_EVAL_SPLITS,
    PermutationStressRecord,
    SplitEvalRecord,
    append_jsonl,
    evaluate_bayes_oracle_on_splits,
    evaluate_bow_on_splits,
    evaluate_model_on_splits,
    evaluate_option_permutation_stress,
    load_jsonl,
    predict_model_probs,
)
from prefill_decision.eval.report import (
    RESULTS_END_MARKER,
    RESULTS_START_MARKER,
    aggregate_eval_rows,
    build_reports,
    load_all_results,
    render_results_markdown,
    update_readme_tables,
)

__all__ = [
    "DEFAULT_EVAL_SPLITS",
    "RESULTS_END_MARKER",
    "RESULTS_START_MARKER",
    "PermutationStressRecord",
    "SplitEvalRecord",
    "aggregate_eval_rows",
    "append_jsonl",
    "build_reports",
    "evaluate_bayes_oracle_on_splits",
    "evaluate_bow_on_splits",
    "evaluate_model_on_splits",
    "evaluate_option_permutation_stress",
    "load_all_results",
    "load_jsonl",
    "predict_model_probs",
    "render_results_markdown",
    "update_readme_tables",
]
