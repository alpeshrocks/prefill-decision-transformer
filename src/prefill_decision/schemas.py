"""Typed decision primitives and result schemas."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

QueryType = Literal["noul", "choice", "score"]
SplitName = Literal["train", "val", "test_id", "test_ambiguous", "test_ood"]
RegimeName = Literal["clean", "compositional", "ambiguous", "ood"]

DEFAULT_SCORE_RUBRIC: list[str] = [
    "0.00: critical_failure_or_policy_breach",
    "0.25: weak_or_high_risk",
    "0.50: partial_or_uncertain",
    "0.75: solid_minor_caveats",
    "1.00: optimal_verified",
]


class NoulQuery(BaseModel):
    """Binary yes/no decision primitive returning calibrated [p_no, p_yes]."""

    query_id: str
    query_type: Literal["noul"] = "noul"
    prompt: str
    domain: str = "general"

    def option_texts(self) -> list[str]:
        return ["no", "yes"]


class ChoiceQuery(BaseModel):
    """Variable-arity categorical selection primitive with permutation invariance."""

    query_id: str
    query_type: Literal["choice"] = "choice"
    prompt: str
    options: list[str] = Field(min_length=2, max_length=8)
    domain: str = "general"

    def option_texts(self) -> list[str]:
        return list(self.options)


class ScoreQuery(BaseModel):
    """Ordinal rubric scoring primitive returning level probabilities and expected score."""

    query_id: str
    query_type: Literal["score"] = "score"
    prompt: str
    rubric_levels: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SCORE_RUBRIC),
        min_length=2,
        max_length=7,
    )
    domain: str = "general"

    def option_texts(self) -> list[str]:
        return list(self.rubric_levels)


DecisionQuery = Annotated[
    NoulQuery | ChoiceQuery | ScoreQuery,
    Field(discriminator="query_type"),
]


class DecisionExample(BaseModel):
    """Single labeled decision example with Bayes-optimal ground-truth distribution."""

    example_id: str
    state_id: str
    split: SplitName
    regime: RegimeName
    state_text: str
    query: DecisionQuery
    label: int = Field(ge=0)
    true_probs: list[float]
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("true_probs")
    @classmethod
    def _validate_probs(cls, v: list[float]) -> list[float]:
        if len(v) < 2:
            raise ValueError("true_probs must contain at least 2 outcomes")
        if any(p < 0.0 or p > 1.0 for p in v):
            raise ValueError("probabilities must lie in [0, 1]")
        total = sum(v)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"true_probs must sum to 1.0, got {total:.6f}")
        return v

    @property
    def num_options(self) -> int:
        return len(self.query.option_texts())


class BundledState(BaseModel):
    """One shared application or agent state evaluated against K typed queries in parallel."""

    state_id: str
    split: SplitName
    regime: RegimeName
    state_text: str
    examples: list[DecisionExample] = Field(min_length=1)


class DecisionOutput(BaseModel):
    """Structured probabilistic output for a single typed query."""

    query_id: str
    query_type: QueryType
    probs: list[float]
    predicted_index: int
    predicted_label: str
    confidence: float
    entropy: float
    expected_score: float | None = None
    escalate_to_system2: bool = False


class BatchDecisionResult(BaseModel):
    """Output of a single prefill-only parallel decision pass over one state."""

    state_id: str
    decisions: list[DecisionOutput]
    prefill_tokens: int
    query_tokens: int
    decode_tokens: int = 0
    elapsed_ms: float
