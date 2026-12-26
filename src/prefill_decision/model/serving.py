"""Prefill-only parallel decision serving engine and throughput benchmark."""

from __future__ import annotations

import math
import os
import re
import statistics
import time
from collections.abc import Sequence

import torch
from torch import Tensor

from prefill_decision.model.architecture import QUERY_TYPE_TO_ID, PrefillDecisionTransformer
from prefill_decision.schemas import (
    BatchDecisionResult,
    BundledState,
    DecisionExample,
    DecisionOutput,
    DecisionQuery,
)
from prefill_decision.tokenizer import DecisionTokenizer

_LEADING_FLOAT_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")


def _rubric_level_values(labels: Sequence[str]) -> list[float]:
    """Extract numeric rubric values in [0, 1] from labels, or use a uniform grid."""
    n = len(labels)
    if n <= 1:
        return [1.0] * n
    parsed: list[float] = []
    for label in labels:
        match = _LEADING_FLOAT_RE.match(label)
        if match is None:
            parsed = []
            break
        val = float(match.group(1))
        if val < 0.0 or val > 1.0:
            parsed = []
            break
        parsed.append(val)
    if len(parsed) == n:
        return parsed
    return [i / (n - 1) for i in range(n)]


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _resize_bundle(bundle: BundledState, k: int) -> BundledState:
    """Create a ``BundledState`` containing exactly ``k`` queries (slicing or cycling)."""
    n_orig = len(bundle.examples)
    if n_orig >= k:
        return bundle.model_copy(update={"examples": list(bundle.examples[:k])})
    tiled: list[DecisionExample] = []
    for idx in range(k):
        src = bundle.examples[idx % n_orig]
        if idx < n_orig:
            tiled.append(src)
        else:
            q_copy = src.query.model_copy(update={"query_id": f"{src.query.query_id}__rep{idx}"})
            tiled.append(
                src.model_copy(
                    update={
                        "example_id": f"{src.example_id}__rep{idx}",
                        "query": q_copy,
                    }
                )
            )
    return bundle.model_copy(update={"examples": tiled})


class PrefillServingEngine:
    """Prefill-only System-1 decision serving engine with temperature calibration."""

    def __init__(
        self,
        model: PrefillDecisionTransformer,
        tokenizer: DecisionTokenizer,
        *,
        temperature: float = 1.0,
        device: torch.device | str | None = None,
        max_state_tokens: int = 256,
        max_query_tokens: int = 64,
        max_option_tokens: int = 48,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = float(temperature)
        self.max_state_tokens = max_state_tokens
        self.max_query_tokens = max_query_tokens
        self.max_option_tokens = max_option_tokens
        if device is None:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")
        else:
            self.device = torch.device(device)
            self.model.to(self.device)

    def _encode_state(self, state_text: str) -> list[int]:
        return self.tokenizer.encode(
            state_text, max_length=self.max_state_tokens, add_special="<state>"
        )

    def _encode_query(self, query: DecisionQuery) -> list[int]:
        return self.tokenizer.encode(
            query.prompt,
            max_length=self.max_query_tokens,
            add_special=f"<{query.query_type}>",
        )

    def _encode_options(self, query: DecisionQuery) -> list[list[int]]:
        return [
            self.tokenizer.encode(opt, max_length=self.max_option_tokens, add_special="<opt>")
            for opt in query.option_texts()
        ]

    def _run_sequential(
        self,
        state_ids_1d: Tensor,
        query_tensors: list[Tensor],
        option_tensors_list: list[list[Tensor]],
        qtype_ids: list[int],
    ) -> list[Tensor]:
        pad_id = self.model.config.pad_id
        state_ids = state_ids_1d.unsqueeze(0)  # [1, S]
        state_mask = state_ids.ne(pad_id)
        if not bool(state_mask.any().item()):
            state_mask = torch.ones_like(state_ids, dtype=torch.bool)

        outputs: list[Tensor] = []
        for q_toks, opts, qtype in zip(query_tensors, option_tensors_list, qtype_ids, strict=True):
            q_ids = q_toks.unsqueeze(0)
            q_mask = q_ids.ne(pad_id)

            n_opts = len(opts)
            o_max = max((int(o.numel()) for o in opts), default=1)
            o_max = max(o_max, 1)

            opt_ids = torch.full((1, n_opts, o_max), pad_id, dtype=torch.long, device=self.device)
            opt_mask = torch.zeros((1, n_opts, o_max), dtype=torch.bool, device=self.device)
            valid_opts = torch.ones((1, n_opts), dtype=torch.bool, device=self.device)
            for j, o_toks in enumerate(opts):
                o_len = int(o_toks.numel())
                if o_len > 0:
                    opt_ids[0, j, :o_len] = o_toks
                    opt_mask[0, j, :o_len] = o_toks.ne(pad_id)

            qtype_t = torch.tensor([qtype], dtype=torch.long, device=self.device)
            logits = self.model(
                state_ids=state_ids,
                state_mask=state_mask,
                query_ids=q_ids,
                query_mask=q_mask,
                option_ids=opt_ids,
                option_mask=opt_mask,
                valid_options=valid_opts,
                query_type_ids=qtype_t,
            )
            outputs.append(logits[0])
        return outputs

    def decide_bundle(
        self,
        bundle: BundledState,
        *,
        escalate_band: tuple[float, float] = (0.30, 0.70),
        parallel: bool = True,
    ) -> BatchDecisionResult:
        """Evaluate all ``K`` typed queries in ``bundle`` with zero autoregressive decode steps."""
        low_band, high_band = escalate_band
        if not (0.0 <= low_band <= high_band <= 1.0):
            raise ValueError(
                f"escalate_band must satisfy 0 <= low <= high <= 1, got {escalate_band}"
            )

        state_token_ids = self._encode_state(bundle.state_text)
        query_token_ids_list: list[list[int]] = []
        option_token_ids_list: list[list[list[int]]] = []
        qtype_ids: list[int] = []

        query_tokens = 0
        for ex in bundle.examples:
            q_ids = self._encode_query(ex.query)
            opts_ids = self._encode_options(ex.query)
            query_token_ids_list.append(q_ids)
            option_token_ids_list.append(opts_ids)
            qtype_ids.append(QUERY_TYPE_TO_ID[ex.query.query_type])
            query_tokens += len(q_ids) + sum(len(o) for o in opts_ids)

        state_tensor = torch.tensor(state_token_ids, dtype=torch.long, device=self.device)
        query_tensors = [
            torch.tensor(q_ids, dtype=torch.long, device=self.device)
            for q_ids in query_token_ids_list
        ]
        option_tensors_list = [
            [torch.tensor(o_ids, dtype=torch.long, device=self.device) for o_ids in opts_ids]
            for opts_ids in option_token_ids_list
        ]

        was_training = self.model.training
        self.model.eval()
        try:
            _synchronize_device(self.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                if parallel:
                    logits_list = self.model.forward_parallel_queries(
                        state_ids_1d=state_tensor,
                        query_ids_list=query_tensors,
                        option_ids_list=option_tensors_list,
                        query_type_ids=qtype_ids,
                    )
                else:
                    logits_list = self._run_sequential(
                        state_ids_1d=state_tensor,
                        query_tensors=query_tensors,
                        option_tensors_list=option_tensors_list,
                        qtype_ids=qtype_ids,
                    )
            _synchronize_device(self.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            if was_training:
                self.model.train()

        decisions: list[DecisionOutput] = []
        for ex, logits in zip(bundle.examples, logits_list, strict=True):
            probs_t = torch.softmax(logits.float() / self.temperature, dim=-1)
            probs = [float(p) for p in probs_t.tolist()]
            pred_idx = int(torch.argmax(probs_t).item())
            option_texts = ex.query.option_texts()
            pred_label = option_texts[pred_idx]
            confidence = float(probs[pred_idx])
            entropy = float(max(0.0, -sum(p * math.log(max(p, 1e-12)) for p in probs)))

            expected_score: float | None = None
            if ex.query.query_type == "score":
                values = _rubric_level_values(option_texts)
                expected_score = float(sum(p * v for p, v in zip(probs, values, strict=True)))

            if ex.query.query_type == "noul" and len(probs) == 2:
                escalate = low_band <= probs[1] <= high_band
            else:
                escalate = confidence <= high_band

            decisions.append(
                DecisionOutput(
                    query_id=ex.query.query_id,
                    query_type=ex.query.query_type,
                    probs=probs,
                    predicted_index=pred_idx,
                    predicted_label=pred_label,
                    confidence=confidence,
                    entropy=entropy,
                    expected_score=expected_score,
                    escalate_to_system2=escalate,
                )
            )

        prefill_tokens = (
            len(state_token_ids) if parallel else len(state_token_ids) * len(bundle.examples)
        )
        return BatchDecisionResult(
            state_id=bundle.state_id,
            decisions=decisions,
            prefill_tokens=prefill_tokens,
            query_tokens=query_tokens,
            decode_tokens=0,
            elapsed_ms=elapsed_ms,
        )

    def benchmark_parallel_vs_sequential(
        self,
        bundles: list[BundledState],
        ks: Sequence[int] = (1, 2, 4, 8, 16),
        repeat: int = 3,
    ) -> list[dict[str, float | int | str]]:
        """Benchmark prefill-once parallel inference against sequential ``K``-pass execution."""
        if not bundles:
            raise ValueError("bundles must be non-empty")
        if repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {repeat}")

        # Warm up kernels once before timed measurements.
        warmup_bundle = _resize_bundle(bundles[0], max(1, min(ks)))
        self.decide_bundle(warmup_bundle, parallel=True)
        self.decide_bundle(warmup_bundle, parallel=False)

        rows: list[dict[str, float | int | str]] = []
        for k in ks:
            if k < 1:
                raise ValueError(f"Each k in ks must be >= 1, got {k}")
            resized = [_resize_bundle(b, k) for b in bundles]

            par_times: list[float] = []
            seq_times: list[float] = []
            prefill_par = 0
            prefill_seq = 0
            query_toks = 0
            decode_toks = 0

            for rep in range(repeat):
                par_ms = 0.0
                seq_ms = 0.0
                for b in resized:
                    res_par = self.decide_bundle(b, parallel=True)
                    par_ms += res_par.elapsed_ms
                    if rep == 0:
                        prefill_par += res_par.prefill_tokens
                        query_toks += res_par.query_tokens
                        decode_toks += res_par.decode_tokens

                    res_seq = self.decide_bundle(b, parallel=False)
                    seq_ms += res_seq.elapsed_ms
                    if rep == 0:
                        prefill_seq += res_seq.prefill_tokens
                        decode_toks += res_seq.decode_tokens

                par_times.append(par_ms)
                seq_times.append(seq_ms)

            med_par_ms = float(statistics.median(par_times))
            med_seq_ms = float(statistics.median(seq_times))
            speedup = med_seq_ms / max(med_par_ms, 1e-9)
            load_avg_1m = float(os.getloadavg()[0])

            rows.append(
                {
                    "mode": "parallel_vs_sequential",
                    "k": int(k),
                    "num_bundles": len(resized),
                    "repeat": int(repeat),
                    "prefill_tokens_parallel": int(prefill_par),
                    "prefill_tokens_sequential": int(prefill_seq),
                    "query_tokens": int(query_toks),
                    "total_forward_token_ops_parallel": int(prefill_par + query_toks),
                    "total_forward_token_ops_sequential": int(prefill_seq + query_toks),
                    "decode_tokens": int(decode_toks),
                    "median_parallel_ms": med_par_ms,
                    "median_sequential_ms": med_seq_ms,
                    "speedup_ratio": float(speedup),
                    "load_avg_1m": load_avg_1m,
                }
            )
        return rows
