"""Autoregressive Ollama baseline evaluation via /api/generate with structured JSON parsing."""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, Field

from prefill_decision.data.generator import permute_choice_example
from prefill_decision.schemas import ChoiceQuery, DecisionExample, QueryType, RegimeName
from prefill_decision.training.calibration import compute_calibration_metrics

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class OllamaExampleResult(BaseModel):
    """Per-example structured result from autoregressive Ollama evaluation."""

    example_id: str
    query_type: QueryType
    regime: RegimeName
    label: int
    true_probs: list[float]
    predicted_index: int
    probs: list[float]
    confidence: float
    parse_failed: bool
    decode_tokens: int
    prompt_tokens: int
    latency_ms: float
    raw_response: str


class OllamaEvalSummary(BaseModel):
    """Aggregate evaluation metrics and per-example rows for an Ollama baseline run."""

    model: str
    base_url: str
    num_examples: int
    accuracy: float
    parse_failures: int
    parse_failure_rate: float
    total_decode_tokens: int
    mean_decode_tokens: float
    mean_prompt_tokens: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    ece: float | None = None
    brier_score: float | None = None
    nll: float | None = None
    split_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    permutation_flip_rate: float | None = None
    permutation_n: int = 0
    rows: list[OllamaExampleResult] = Field(default_factory=list)


def _build_ollama_prompt(example: DecisionExample) -> str:
    options = example.query.option_texts()
    numbered = "\n".join(f"  {idx}: {opt}" for idx, opt in enumerate(options))
    return (
        "You are a calibrated decision engine. Evaluate the operational state and question, "
        "then select exactly one option index and your calibrated confidence in [0.0, 1.0].\n"
        f"STATE:\n{example.state_text}\n\n"
        f"QUERY ({example.query.query_type}):\n{example.query.prompt}\n\n"
        f"OPTIONS:\n{numbered}\n\n"
        "Respond with a JSON object ONLY using this exact schema:\n"
        '{"selected_index": <int>, "confidence": <float between 0 and 1>}'
    )


def _probs_from_choice_and_confidence(
    selected_index: int,
    confidence: float,
    num_options: int,
) -> list[float]:
    min_conf = 1.0 / num_options
    clipped = min(max(confidence, min_conf), 0.999)
    residual = (1.0 - clipped) / max(num_options - 1, 1)
    probs = [residual for _ in range(num_options)]
    probs[selected_index] = clipped
    total = sum(probs)
    return [p / total for p in probs]


def _parse_ollama_response(
    raw_text: str,
    options: Sequence[str],
) -> tuple[int, list[float], float, bool]:
    """Parse JSON decision output into (predicted_index, probs, confidence, parse_failed)."""
    num_options = len(options)
    uniform = [1.0 / num_options for _ in range(num_options)]

    payload: dict[str, Any] | None = None
    stripped = raw_text.strip()
    if stripped:
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, dict):
                payload = decoded
        except json.JSONDecodeError:
            match = _JSON_BLOCK_RE.search(stripped)
            if match is not None:
                try:
                    decoded = json.loads(match.group(0))
                    if isinstance(decoded, dict):
                        payload = decoded
                except json.JSONDecodeError:
                    payload = None

    if payload is None:
        return 0, uniform, 1.0 / num_options, True

    # Extract selected_index (or match string option name).
    raw_idx = payload.get("selected_index", payload.get("option_index", payload.get("choice")))
    selected_index: int | None = None
    if isinstance(raw_idx, bool):
        selected_index = None
    elif isinstance(raw_idx, int) and 0 <= raw_idx < num_options:
        selected_index = raw_idx
    elif isinstance(raw_idx, str):
        candidate = raw_idx.strip()
        if candidate.isdigit():
            parsed_int = int(candidate)
            if 0 <= parsed_int < num_options:
                selected_index = parsed_int
        else:
            lowered = [opt.lower() for opt in options]
            if candidate.lower() in lowered:
                selected_index = lowered.index(candidate.lower())

    # Optional explicit probability vector.
    raw_probs = payload.get("probabilities")
    if (
        isinstance(raw_probs, list)
        and len(raw_probs) == num_options
        and all(
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(float(x))
            and float(x) >= 0.0
            for x in raw_probs
        )
    ):
        floats = [float(x) for x in raw_probs]
        total = sum(floats)
        if total > 0.0:
            probs = [x / total for x in floats]
            pred_idx = selected_index if selected_index is not None else int(np.argmax(probs))
            return pred_idx, probs, float(probs[pred_idx]), False

    if selected_index is None:
        return 0, uniform, 1.0 / num_options, True

    raw_conf = payload.get("confidence", 0.75)
    if (
        isinstance(raw_conf, (int, float))
        and not isinstance(raw_conf, bool)
        and math.isfinite(float(raw_conf))
    ):
        conf = float(raw_conf)
        if conf > 1.0 and conf <= 100.0:
            conf = conf / 100.0
        conf = min(max(conf, 0.0), 1.0)
    else:
        conf = 0.75

    probs = _probs_from_choice_and_confidence(selected_index, conf, num_options)
    return selected_index, probs, float(probs[selected_index]), False


def _post_ollama_generate(
    http_client: httpx.Client,
    endpoint: str,
    normalized_base: str,
    *,
    example: DecisionExample,
    model: str,
    timeout: float,
) -> OllamaExampleResult:
    prompt = _build_ollama_prompt(example)
    body = {
        "model": model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 128,
        },
    }
    t0 = time.perf_counter()
    try:
        response = http_client.post(endpoint, json=body)
        response.raise_for_status()
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Ollama server is unreachable at {normalized_base}. "
            "Start Ollama locally (e.g., `ollama serve`) before running this evaluation."
        ) from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError(
            f"Ollama request to {endpoint} timed out after {timeout:.1f}s for model {model!r}."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Ollama returned HTTP {exc.response.status_code} at {endpoint} "
            f"for model {model!r}: {exc.response.text}"
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"HTTP error while contacting Ollama at {endpoint}: {exc}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    try:
        resp_data = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"Ollama returned non-JSON response payload from {endpoint}: {response.text[:200]}"
        ) from exc

    raw_text = str(resp_data.get("response", ""))
    decode_tokens = int(resp_data.get("eval_count", 0) or 0)
    prompt_tokens = int(resp_data.get("prompt_eval_count", 0) or 0)

    pred_idx, probs, conf, parse_failed = _parse_ollama_response(
        raw_text, example.query.option_texts()
    )
    return OllamaExampleResult(
        example_id=example.example_id,
        query_type=example.query.query_type,
        regime=example.regime,
        label=example.label,
        true_probs=list(example.true_probs),
        predicted_index=pred_idx,
        probs=probs,
        confidence=conf,
        parse_failed=parse_failed,
        decode_tokens=decode_tokens,
        prompt_tokens=prompt_tokens,
        latency_ms=elapsed_ms,
        raw_response=raw_text,
    )


def evaluate_ollama_autoregressive(
    examples: Sequence[DecisionExample],
    model: str = "llama3.2:latest",
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 30.0,
    *,
    client: httpx.Client | None = None,
) -> OllamaEvalSummary:
    """Evaluate DecisionExamples against a local Ollama server via /api/generate.

    Raises RuntimeError with a clear diagnostic message if the Ollama server is unreachable
    or returns an HTTP error.
    """
    normalized_base = base_url.rstrip("/")
    rows: list[OllamaExampleResult] = []
    owns_client = client is None
    http_client = client if client is not None else httpx.Client(timeout=timeout)

    try:
        endpoint = f"{normalized_base}/api/generate"
        for ex in examples:
            rows.append(
                _post_ollama_generate(
                    http_client,
                    endpoint,
                    normalized_base,
                    example=ex,
                    model=model,
                    timeout=timeout,
                )
            )
    finally:
        if owns_client:
            http_client.close()

    num_examples = len(rows)
    if num_examples == 0:
        return OllamaEvalSummary(
            model=model,
            base_url=normalized_base,
            num_examples=0,
            accuracy=0.0,
            parse_failures=0,
            parse_failure_rate=0.0,
            total_decode_tokens=0,
            mean_decode_tokens=0.0,
            mean_prompt_tokens=0.0,
            mean_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            ece=None,
            brier_score=None,
            nll=None,
            rows=[],
        )

    correct = sum(1 for r in rows if r.predicted_index == r.label)
    parse_failures = sum(1 for r in rows if r.parse_failed)
    total_decode = sum(r.decode_tokens for r in rows)
    total_prompt = sum(r.prompt_tokens for r in rows)
    latencies = np.array([r.latency_ms for r in rows], dtype=np.float64)

    cal = compute_calibration_metrics(
        [r.probs for r in rows],
        [r.label for r in rows],
        true_probs=[r.true_probs for r in rows],
    )

    return OllamaEvalSummary(
        model=model,
        base_url=normalized_base,
        num_examples=num_examples,
        accuracy=correct / num_examples,
        parse_failures=parse_failures,
        parse_failure_rate=parse_failures / num_examples,
        total_decode_tokens=total_decode,
        mean_decode_tokens=total_decode / num_examples,
        mean_prompt_tokens=total_prompt / num_examples,
        mean_latency_ms=float(np.mean(latencies)),
        p50_latency_ms=float(np.percentile(latencies, 50)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        ece=cal.ece,
        brier_score=cal.brier_score,
        nll=cal.nll,
        rows=rows,
    )


def _sample_non_identity_permutation(n: int, rng: random.Random) -> list[int]:
    identity = list(range(n))
    perm = list(identity)
    rng.shuffle(perm)
    if perm == identity and n > 1:
        perm = perm[1:] + perm[:1]
    return perm


def evaluate_ollama_permutation_stress(
    examples: Sequence[DecisionExample],
    model: str = "llama3.2:latest",
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 30.0,
    *,
    max_examples: int = 12,
    seed: int = 42,
    client: httpx.Client | None = None,
) -> tuple[float, int]:
    """Measure option-order flip rate for an Ollama model on ``ChoiceQuery`` examples.

    Evaluates each selected example once in canonical option order and once with
    deterministically permuted options, mapping the permuted prediction back to its
    canonical option index. Returns ``(flip_rate, n_evaluated)``.
    """
    choice_examples = [ex for ex in examples if isinstance(ex.query, ChoiceQuery)]
    if not choice_examples or max_examples <= 0:
        return 0.0, 0

    rng = random.Random(seed)
    rng.shuffle(choice_examples)
    selected = choice_examples[:max_examples]

    normalized_base = base_url.rstrip("/")
    endpoint = f"{normalized_base}/api/generate"
    owns_client = client is None
    http_client = client if client is not None else httpx.Client(timeout=timeout)

    flips = 0
    try:
        for ex in selected:
            assert isinstance(ex.query, ChoiceQuery)
            n_opts = len(ex.query.options)
            perm = _sample_non_identity_permutation(n_opts, rng)
            permuted_ex = permute_choice_example(ex, permutation=perm)

            base_res = _post_ollama_generate(
                http_client,
                endpoint,
                normalized_base,
                example=ex,
                model=model,
                timeout=timeout,
            )
            perm_res = _post_ollama_generate(
                http_client,
                endpoint,
                normalized_base,
                example=permuted_ex,
                model=model,
                timeout=timeout,
            )
            canonical_perm_pred = perm[perm_res.predicted_index]
            if canonical_perm_pred != base_res.predicted_index:
                flips += 1
    finally:
        if owns_client:
            http_client.close()

    n_evaluated = len(selected)
    return flips / n_evaluated, n_evaluated
