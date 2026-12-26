"""Mathematical invariance, parallel equivalence, baseline order-sensitivity, and serving tests."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from prefill_decision.model import (
    QUERY_TYPE_TO_ID,
    NaiveConcatDecisionModel,
    PrefillDecisionConfig,
    PrefillDecisionTransformer,
    PrefillServingEngine,
)
from prefill_decision.schemas import (
    BundledState,
    ChoiceQuery,
    DecisionExample,
    NoulQuery,
    ScoreQuery,
)
from prefill_decision.tokenizer import DecisionTokenizer

torch.set_num_threads(4)


def _make_config(vocab_size: int = 256) -> PrefillDecisionConfig:
    return PrefillDecisionConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_state_layers=2,
        n_branch_layers=2,
        n_set_layers=1,
        ffn_mult=3,
        dropout=0.1,
        max_seq_len=256,
        pad_id=0,
    )


def _make_random_batch(
    *,
    seed: int,
    batch_size: int,
    n_valid_options: int,
    n_max_options: int | None = None,
    state_len: int = 24,
    query_len: int = 10,
    opt_len: int = 8,
    vocab_size: int = 256,
    query_type_id: int = 1,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_max = n_max_options if n_max_options is not None else n_valid_options

    state_ids = torch.randint(11, vocab_size, (batch_size, state_len), generator=g)
    state_mask = torch.ones((batch_size, state_len), dtype=torch.bool)
    # Introduce realistic right-padding in the second batch item when batch_size > 1.
    if batch_size > 1:
        state_ids[1, -4:] = 0
        state_mask[1, -4:] = False

    query_ids = torch.randint(11, vocab_size, (batch_size, query_len), generator=g)
    query_mask = torch.ones((batch_size, query_len), dtype=torch.bool)
    if batch_size > 1:
        query_ids[1, -2:] = 0
        query_mask[1, -2:] = False

    option_ids = torch.zeros((batch_size, n_max, opt_len), dtype=torch.long)
    option_mask = torch.zeros((batch_size, n_max, opt_len), dtype=torch.bool)
    valid_options = torch.zeros((batch_size, n_max), dtype=torch.bool)

    for b in range(batch_size):
        for j in range(n_valid_options):
            valid_options[b, j] = True
            # Vary option token lengths to verify padding masks are strictly equivariant.
            tok_len = max(2, opt_len - ((b + j) % 4))
            option_ids[b, j, :tok_len] = torch.randint(11, vocab_size, (tok_len,), generator=g)
            option_mask[b, j, :tok_len] = True

    query_type_ids = torch.full((batch_size,), query_type_id, dtype=torch.long)
    return {
        "state_ids": state_ids,
        "state_mask": state_mask,
        "query_ids": query_ids,
        "query_mask": query_mask,
        "option_ids": option_ids,
        "option_mask": option_mask,
        "valid_options": valid_options,
        "query_type_ids": query_type_ids,
    }


@pytest.mark.parametrize("n_options", [3, 4, 5])
def test_prefill_exact_permutation_equivariance(n_options: int) -> None:
    """Permuting options produces identical permuted probabilities (< 1e-5) for N=3, 4, 5."""
    torch.manual_seed(42 + n_options)
    cfg = _make_config()
    model = PrefillDecisionTransformer(cfg)
    model.eval()

    qtype = QUERY_TYPE_TO_ID["score"] if n_options == 5 else QUERY_TYPE_TO_ID["choice"]
    batch = _make_random_batch(
        seed=100 + n_options,
        batch_size=2,
        n_valid_options=n_options,
        n_max_options=n_options + 1,  # Include an invalid padded option slot as well.
        query_type_id=qtype,
    )

    with torch.inference_mode():
        base_logits = model(**batch)
        base_probs = torch.softmax(base_logits, dim=-1)

    # Check several distinct permutations of the valid option indices (plus moving invalid slots).
    all_valid_perms = list(itertools.permutations(range(n_options)))
    selected_perms = [
        [*list(reversed(range(n_options))), n_options],
        [*list(range(1, n_options)), 0, n_options],
        [*list(all_valid_perms[len(all_valid_perms) // 2]), n_options],
        # Also test interleaving the invalid slot into the middle.
        [n_options, *list(reversed(range(n_options)))],
    ]

    for perm in selected_perms:
        perm_idx = torch.tensor(perm, dtype=torch.long)
        perm_batch = {
            **batch,
            "option_ids": batch["option_ids"][:, perm_idx, :],
            "option_mask": batch["option_mask"][:, perm_idx, :],
            "valid_options": batch["valid_options"][:, perm_idx],
        }
        with torch.inference_mode():
            perm_logits = model(**perm_batch)
            perm_probs = torch.softmax(perm_logits, dim=-1)

        expected_probs = base_probs[:, perm_idx]
        max_prob_diff = float((perm_probs - expected_probs).abs().max().item())
        assert max_prob_diff < 1e-5, (
            f"Permutation equivariance violated for N={n_options}, perm={perm}: "
            f"max_prob_diff={max_prob_diff:.3e}"
        )

        # Also check raw logits on valid positions.
        valid_mask = perm_batch["valid_options"]
        expected_logits = base_logits[:, perm_idx]
        max_logit_diff = float(
            (perm_logits[valid_mask] - expected_logits[valid_mask]).abs().max().item()
        )
        assert max_logit_diff < 1e-5, (
            f"Logit equivariance violated for N={n_options}, perm={perm}: "
            f"max_logit_diff={max_logit_diff:.3e}"
        )


def test_forward_parallel_queries_matches_sequential_forward() -> None:
    """Prefill-once ``forward_parallel_queries`` matches K sequential ``forward`` calls (< 1e-5)."""
    torch.manual_seed(77)
    cfg = _make_config()
    model = PrefillDecisionTransformer(cfg)
    model.eval()

    g = torch.Generator().manual_seed(2025)
    state_1d = torch.randint(11, cfg.vocab_size, (37,), generator=g)

    # Heterogeneous queries: different query lengths, option counts, option lengths, and types.
    query_specs: list[tuple[int, int, list[int]]] = [
        (QUERY_TYPE_TO_ID["noul"], 6, [2, 2]),
        (QUERY_TYPE_TO_ID["choice"], 14, [4, 7, 5]),
        (QUERY_TYPE_TO_ID["choice"], 9, [3, 6, 4, 8]),
        (QUERY_TYPE_TO_ID["score"], 11, [5, 5, 6, 4, 7]),
        (QUERY_TYPE_TO_ID["noul"], 18, [3, 4]),
    ]

    query_ids_list: list[torch.Tensor] = []
    option_ids_list: list[list[torch.Tensor]] = []
    query_type_ids: list[int] = []
    for qtype, q_len, opt_lens in query_specs:
        query_type_ids.append(qtype)
        query_ids_list.append(torch.randint(11, cfg.vocab_size, (q_len,), generator=g))
        option_ids_list.append(
            [torch.randint(11, cfg.vocab_size, (olen,), generator=g) for olen in opt_lens]
        )

    with torch.inference_mode():
        parallel_logits = model.forward_parallel_queries(
            state_ids_1d=state_1d,
            query_ids_list=query_ids_list,
            option_ids_list=option_ids_list,
            query_type_ids=query_type_ids,
        )

        assert len(parallel_logits) == len(query_specs)

        state_ids = state_1d.unsqueeze(0)
        state_mask = torch.ones_like(state_ids, dtype=torch.bool)
        for k, (q_toks, opts, qtype) in enumerate(
            zip(query_ids_list, option_ids_list, query_type_ids, strict=True)
        ):
            q_ids = q_toks.unsqueeze(0)
            q_mask = torch.ones_like(q_ids, dtype=torch.bool)
            n_opts = len(opts)
            o_max = max(int(o.numel()) for o in opts)
            opt_ids = torch.zeros((1, n_opts, o_max), dtype=torch.long)
            opt_mask = torch.zeros((1, n_opts, o_max), dtype=torch.bool)
            valid_opts = torch.ones((1, n_opts), dtype=torch.bool)
            for j, o_toks in enumerate(opts):
                opt_ids[0, j, : o_toks.numel()] = o_toks
                opt_mask[0, j, : o_toks.numel()] = True

            seq_logits = model(
                state_ids=state_ids,
                state_mask=state_mask,
                query_ids=q_ids,
                query_mask=q_mask,
                option_ids=opt_ids,
                option_mask=opt_mask,
                valid_options=valid_opts,
                query_type_ids=torch.tensor([qtype], dtype=torch.long),
            )[0]

            assert parallel_logits[k].shape == seq_logits.shape
            max_diff = float((parallel_logits[k] - seq_logits).abs().max().item())
            assert max_diff < 1e-5, f"Query {k} parallel vs sequential mismatch: {max_diff:.3e}"


def test_naive_concat_baseline_valid_and_order_sensitive() -> None:
    """NaiveConcatDecisionModel has valid shapes/masks, matched params, and order sensitivity."""
    torch.manual_seed(123)
    cfg = _make_config()
    prefill_model = PrefillDecisionTransformer(cfg)
    naive = NaiveConcatDecisionModel(cfg)
    naive.eval()

    # Verify parameter counts are closely matched (< 5% relative difference).
    p_prefill = prefill_model.count_parameters()
    p_naive = naive.count_parameters()
    rel_diff = abs(p_prefill - p_naive) / max(p_prefill, p_naive)
    assert rel_diff < 0.05, f"Expected parameter-matched models: {p_prefill} vs {p_naive}"

    batch = _make_random_batch(
        seed=999,
        batch_size=2,
        n_valid_options=4,
        n_max_options=5,
        query_type_id=QUERY_TYPE_TO_ID["choice"],
    )

    with torch.inference_mode():
        logits = naive(**batch)

    assert logits.shape == (2, 5)
    valid = batch["valid_options"]
    assert torch.isfinite(logits[valid]).all()
    assert torch.allclose(logits[~valid], torch.tensor(-1e9))

    # Permute the 4 valid options and verify NaiveConcat exhibits non-zero order sensitivity.
    perm_idx = torch.tensor([3, 1, 0, 2, 4], dtype=torch.long)
    perm_batch = {
        **batch,
        "option_ids": batch["option_ids"][:, perm_idx, :],
        "option_mask": batch["option_mask"][:, perm_idx, :],
        "valid_options": batch["valid_options"][:, perm_idx],
    }

    with torch.inference_mode():
        perm_logits = naive(**perm_batch)
        base_probs = torch.softmax(logits, dim=-1)[:, perm_idx]
        perm_probs = torch.softmax(perm_logits, dim=-1)

    max_diff = float((perm_probs - base_probs).abs().max().item())
    assert max_diff > 1e-4, (
        f"Expected NaiveConcatDecisionModel to be order-sensitive (> 1e-4), got {max_diff:.3e}"
    )


def _make_sample_bundle() -> BundledState:
    state_text = (
        "service=payments_api region=us_east latency_p99_ms=840 error_rate=0.072 "
        "deploy_version=v4.12 rollback_ready=true queue_depth=1420"
    )
    noul_q = NoulQuery(
        query_id="q_noul_1",
        prompt="Should we trigger automated rollback immediately?",
        domain="incident_triage",
    )
    choice_q = ChoiceQuery(
        query_id="q_choice_1",
        prompt="Select the safest primary mitigation action.",
        options=[
            "rollback_v4_11",
            "scale_replicas_2x",
            "enable_circuit_breaker",
            "wait_and_monitor",
        ],
        domain="incident_triage",
    )
    score_q = ScoreQuery(
        query_id="q_score_1",
        prompt="Rate overall release health on the rubric.",
        domain="incident_triage",
    )
    examples = [
        DecisionExample(
            example_id="ex_1",
            state_id="state_001",
            split="test_id",
            regime="clean",
            state_text=state_text,
            query=noul_q,
            label=1,
            true_probs=[0.1, 0.9],
        ),
        DecisionExample(
            example_id="ex_2",
            state_id="state_001",
            split="test_id",
            regime="clean",
            state_text=state_text,
            query=choice_q,
            label=0,
            true_probs=[0.7, 0.1, 0.15, 0.05],
        ),
        DecisionExample(
            example_id="ex_3",
            state_id="state_001",
            split="test_id",
            regime="clean",
            state_text=state_text,
            query=score_q,
            label=1,
            true_probs=[0.2, 0.5, 0.2, 0.05, 0.05],
        ),
    ]
    return BundledState(
        state_id="state_001",
        split="test_id",
        regime="clean",
        state_text=state_text,
        examples=examples,
    )


def test_serving_engine_parallel_vs_sequential_and_benchmark() -> None:
    """Serving engine returns decode_tokens=0, valid probs, and parallel/sequential parity."""
    bundle = _make_sample_bundle()
    corpus = [bundle.state_text]
    for ex in bundle.examples:
        corpus.append(ex.query.prompt)
        corpus.extend(ex.query.option_texts())

    tokenizer = DecisionTokenizer.fit(corpus, max_vocab_size=512)
    torch.manual_seed(314)
    cfg = _make_config(vocab_size=tokenizer.vocab_size)
    model = PrefillDecisionTransformer(cfg)
    engine = PrefillServingEngine(model, tokenizer, temperature=1.15)

    res_par = engine.decide_bundle(bundle, escalate_band=(0.30, 0.70), parallel=True)
    res_seq = engine.decide_bundle(bundle, escalate_band=(0.30, 0.70), parallel=False)

    assert res_par.decode_tokens == 0
    assert res_seq.decode_tokens == 0
    assert res_par.state_id == bundle.state_id
    assert len(res_par.decisions) == len(bundle.examples)
    assert len(res_seq.decisions) == len(bundle.examples)

    # Parallel mode prefills the shared state ONCE vs K times sequentially.
    assert res_seq.prefill_tokens == res_par.prefill_tokens * len(bundle.examples)
    assert res_par.query_tokens == res_seq.query_tokens
    assert res_par.elapsed_ms >= 0.0
    assert res_seq.elapsed_ms >= 0.0

    for d_par, d_seq in zip(res_par.decisions, res_seq.decisions, strict=True):
        assert d_par.query_id == d_seq.query_id
        assert d_par.query_type == d_seq.query_type
        assert abs(sum(d_par.probs) - 1.0) < 1e-5
        assert abs(sum(d_seq.probs) - 1.0) < 1e-5
        assert d_par.predicted_index == d_seq.predicted_index
        assert d_par.predicted_label == d_seq.predicted_label
        assert d_par.escalate_to_system2 == d_seq.escalate_to_system2
        assert d_par.entropy >= 0.0
        assert abs(d_par.confidence - max(d_par.probs)) < 1e-6

        max_prob_diff = max(abs(a - b) for a, b in zip(d_par.probs, d_seq.probs, strict=True))
        assert max_prob_diff < 1e-5

        if d_par.query_type == "score":
            assert d_par.expected_score is not None
            assert d_seq.expected_score is not None
            assert 0.0 <= d_par.expected_score <= 1.0
            assert abs(d_par.expected_score - d_seq.expected_score) < 1e-5
        else:
            assert d_par.expected_score is None
            assert d_seq.expected_score is None

    # Smoke-test benchmark_parallel_vs_sequential across K=(1, 2, 4).
    bench_rows = engine.benchmark_parallel_vs_sequential([bundle], ks=(1, 2, 4), repeat=2)
    assert len(bench_rows) == 3
    for row in bench_rows:
        assert row["decode_tokens"] == 0
        assert isinstance(row["load_avg_1m"], float)
        assert math.isfinite(row["load_avg_1m"])
        k_val = int(row["k"])
        if k_val > 1:
            assert int(row["prefill_tokens_parallel"]) < int(row["prefill_tokens_sequential"])
            assert int(row["total_forward_token_ops_parallel"]) < int(
                row["total_forward_token_ops_sequential"]
            )


def test_gradients_finite_with_padded_options() -> None:
    """Both models backpropagate cleanly with padded invalid option slots."""
    torch.manual_seed(55)
    cfg = _make_config()
    batch = _make_random_batch(
        seed=88,
        batch_size=3,
        n_valid_options=3,
        n_max_options=5,
        query_type_id=QUERY_TYPE_TO_ID["choice"],
    )
    targets = torch.tensor([0, 2, 1], dtype=torch.long)

    for model in (PrefillDecisionTransformer(cfg), NaiveConcatDecisionModel(cfg)):
        model.train()
        logits = model(**batch)
        loss = torch.nn.functional.cross_entropy(logits, targets)
        grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
        present_grads = [g for g in grads if g is not None]
        assert len(present_grads) > 0
        assert all(torch.isfinite(g).all() for g in present_grads)
