"""Unit tests for schemas, synthetic decision generator, dataset collation, and baselines."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import pytest
import torch

from prefill_decision.baselines import (
    BowDecisionBaseline,
    OllamaEvalSummary,
    evaluate_ollama_autoregressive,
)
from prefill_decision.data import (
    QUERY_TYPE_TO_ID,
    DatasetConfig,
    DecisionDataset,
    collate_decision_batch,
    encode_example,
    flatten_bundles,
    generate_splits,
    load_splits,
    permute_choice_example,
    save_splits,
)
from prefill_decision.schemas import ChoiceQuery, DecisionExample, NoulQuery, ScoreQuery
from prefill_decision.tokenizer import DecisionTokenizer

torch.set_num_threads(4)


def _shannon_entropy(probs: list[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def _small_config(seed: int = 123) -> DatasetConfig:
    return DatasetConfig(
        seed=seed,
        n_train_states=90,
        n_val_states=30,
        n_test_id_states=36,
        n_test_ambiguous_states=36,
        n_test_ood_states=24,
        queries_per_state=3,
    )


def test_split_determinism_and_roundtrip(tmp_path: Path) -> None:
    cfg = _small_config(seed=77)
    splits_a = generate_splits(cfg)
    splits_b = generate_splits(cfg)
    splits_c = generate_splits(_small_config(seed=99))

    assert list(splits_a.keys()) == ["train", "val", "test_id", "test_ambiguous", "test_ood"]
    for split_name in splits_a:
        assert [b.model_dump() for b in splits_a[split_name]] == [
            b.model_dump() for b in splits_b[split_name]
        ]

    # Different seed yields different generated state texts / labels.
    assert [b.state_text for b in splits_a["train"]] != [b.state_text for b in splits_c["train"]]

    # Save and reload round-trip.
    save_splits(splits_a, tmp_path / "splits")
    reloaded = load_splits(tmp_path / "splits")
    assert set(reloaded.keys()) == set(splits_a.keys())
    for split_name in splits_a:
        assert [b.model_dump() for b in reloaded[split_name]] == [
            b.model_dump() for b in splits_a[split_name]
        ]


def test_no_state_id_leakage_and_domain_separation() -> None:
    splits = generate_splits(_small_config(seed=42))
    seen_state_ids: set[str] = set()
    id_domains: set[str] = set()
    ood_domains: set[str] = set()

    for split_name, bundles in splits.items():
        split_ids = {b.state_id for b in bundles}
        assert len(split_ids) == len(bundles), f"Duplicate state_id within {split_name}"
        assert seen_state_ids.isdisjoint(split_ids), f"Leakage across split {split_name}"
        seen_state_ids.update(split_ids)

        for bundle in bundles:
            qtypes = {ex.query.query_type for ex in bundle.examples}
            assert qtypes == {"noul", "choice", "score"}
            assert all(ex.state_text == bundle.state_text for ex in bundle.examples)
            for ex in bundle.examples:
                if split_name == "test_ood":
                    ood_domains.add(ex.query.domain)
                else:
                    id_domains.add(ex.query.domain)

    assert id_domains == {"incident_triage", "agent_policy_guard", "support_routing"}
    assert ood_domains == {"cloud_finops_audit"}
    assert id_domains.isdisjoint(ood_domains)


def test_probability_calibration_and_regime_entropies() -> None:
    cfg = DatasetConfig(
        seed=42,
        n_train_states=180,
        n_val_states=60,
        n_test_id_states=60,
        n_test_ambiguous_states=60,
        n_test_ood_states=45,
        queries_per_state=3,
    )
    splits = generate_splits(cfg)

    clean_entropies: list[float] = []
    clean_max_probs: list[float] = []
    ambiguous_entropies: list[float] = []
    ambiguous_max_probs: list[float] = []
    ood_max_probs: list[float] = []

    for split_name, bundles in splits.items():
        examples = flatten_bundles(bundles)
        for ex in examples:
            assert len(ex.true_probs) == ex.num_options
            assert abs(sum(ex.true_probs) - 1.0) < 1e-6
            assert all(0.0 <= p <= 1.0 for p in ex.true_probs)
            assert 0 <= ex.label < ex.num_options

            if isinstance(ex.query, NoulQuery):
                assert ex.num_options == 2
            elif isinstance(ex.query, ChoiceQuery):
                assert 3 <= ex.num_options <= 5
            elif isinstance(ex.query, ScoreQuery):
                assert ex.num_options == 5

            ent = _shannon_entropy(ex.true_probs)
            top_p = max(ex.true_probs)
            if ex.regime in {"clean", "compositional"}:
                clean_entropies.append(ent)
                clean_max_probs.append(top_p)
            elif ex.regime == "ambiguous":
                ambiguous_entropies.append(ent)
                ambiguous_max_probs.append(top_p)
            elif ex.regime == "ood":
                ood_max_probs.append(top_p)

        if split_name in {"train", "val"}:
            ambig_frac = sum(1 for b in bundles if b.regime == "ambiguous") / len(bundles)
            assert 0.12 <= ambig_frac <= 0.40

    mean_clean_ent = sum(clean_entropies) / len(clean_entropies)
    mean_ambig_ent = sum(ambiguous_entropies) / len(ambiguous_entropies)
    mean_clean_top = sum(clean_max_probs) / len(clean_max_probs)
    mean_ambig_top = sum(ambiguous_max_probs) / len(ambiguous_max_probs)
    mean_ood_top = sum(ood_max_probs) / len(ood_max_probs)

    assert mean_ambig_ent > mean_clean_ent * 2.0
    assert 0.90 <= mean_clean_top <= 0.97
    assert 0.50 <= mean_ambig_top <= 0.72
    assert 0.75 <= mean_ood_top <= 0.92


def test_permute_choice_example_correctness() -> None:
    splits = generate_splits(_small_config(seed=11))
    all_examples = flatten_bundles(splits["test_id"])
    choice_ex = next(ex for ex in all_examples if isinstance(ex.query, ChoiceQuery))
    noul_ex = next(ex for ex in all_examples if isinstance(ex.query, NoulQuery))

    n = choice_ex.num_options
    perm = [(i + 1) % n for i in range(n)]
    permuted = permute_choice_example(choice_ex, perm)

    assert isinstance(permuted.query, ChoiceQuery)
    assert isinstance(choice_ex.query, ChoiceQuery)
    assert permuted.query.options == [choice_ex.query.options[i] for i in perm]
    assert permuted.true_probs == [choice_ex.true_probs[i] for i in perm]
    assert permuted.query.options[permuted.label] == choice_ex.query.options[choice_ex.label]
    assert abs(sum(permuted.true_probs) - 1.0) < 1e-6

    # Default permutation reverses options cleanly.
    reversed_ex = permute_choice_example(choice_ex)
    assert isinstance(reversed_ex.query, ChoiceQuery)
    assert reversed_ex.query.options == list(reversed(choice_ex.query.options))

    # Validation errors on non-ChoiceQuery or bad permutation.
    with pytest.raises(ValueError, match="ChoiceQuery"):
        permute_choice_example(noul_ex, [1, 0])
    with pytest.raises(ValueError, match="valid permutation"):
        permute_choice_example(choice_ex, [0] * n)


def test_dataset_encoding_and_collation_shapes_and_masks() -> None:
    splits = generate_splits(_small_config(seed=19))
    train_examples = flatten_bundles(splits["train"])
    corpus = [ex.state_text for ex in train_examples] + [ex.query.prompt for ex in train_examples]
    for ex in train_examples:
        corpus.extend(ex.query.option_texts())
    tokenizer = DecisionTokenizer.fit(corpus, max_vocab_size=2048)

    # Pick one of each query type so option arities vary inside the same batch.
    noul_ex = next(ex for ex in train_examples if ex.query.query_type == "noul")
    choice_ex = next(ex for ex in train_examples if ex.query.query_type == "choice")
    score_ex = next(ex for ex in train_examples if ex.query.query_type == "score")
    subset: list[DecisionExample] = [noul_ex, choice_ex, score_ex]

    sample0 = encode_example(
        noul_ex, tokenizer, max_state_len=128, max_query_len=32, max_option_len=16
    )
    assert sample0.num_options == 2
    assert len(sample0.state_ids) <= 128
    assert len(sample0.query_ids) <= 32
    assert all(len(opt) <= 16 for opt in sample0.option_ids)

    ds = DecisionDataset(subset, tokenizer, max_state_len=128, max_query_len=32, max_option_len=16)
    assert len(ds) == 3
    batch = collate_decision_batch([ds[0], ds[1], ds[2]], pad_id=tokenizer.pad_id)

    bsz = 3
    n_max = max(ex.num_options for ex in subset)
    assert batch.state_ids.shape[0] == bsz
    assert batch.state_mask.shape == batch.state_ids.shape
    assert batch.state_mask.dtype == torch.bool
    assert batch.query_ids.shape[0] == bsz
    assert batch.query_mask.shape == batch.query_ids.shape
    assert batch.query_mask.dtype == torch.bool
    assert batch.option_ids.shape[:2] == (bsz, n_max)
    assert batch.option_mask.shape == batch.option_ids.shape
    assert batch.option_mask.dtype == torch.bool
    assert batch.valid_options.shape == (bsz, n_max)
    assert batch.valid_options.dtype == torch.bool
    assert batch.query_type_ids.tolist() == [
        QUERY_TYPE_TO_ID["noul"],
        QUERY_TYPE_TO_ID["choice"],
        QUERY_TYPE_TO_ID["score"],
    ]
    assert batch.labels.tolist() == [ex.label for ex in subset]
    assert batch.true_probs.shape == (bsz, n_max)
    assert batch.example_ids == [ex.example_id for ex in subset]

    # Verify padded option slots have valid_options=False, option_mask=False, true_probs=0.
    for row_idx, ex in enumerate(subset):
        assert int(batch.valid_options[row_idx].sum().item()) == ex.num_options
        assert abs(float(batch.true_probs[row_idx].sum().item()) - 1.0) < 1e-5
        if ex.num_options < n_max:
            assert not bool(batch.valid_options[row_idx, ex.num_options :].any().item())
            assert not bool(batch.option_mask[row_idx, ex.num_options :].any().item())
            assert float(batch.true_probs[row_idx, ex.num_options :].sum().item()) == 0.0

    moved = batch.to("cpu")
    assert moved.state_ids.device.type == "cpu"

    with pytest.raises(ValueError, match="empty"):
        collate_decision_batch([])


def test_bow_baseline_fit_predict_and_permutation_invariance() -> None:
    cfg = DatasetConfig(
        seed=42,
        n_train_states=150,
        n_val_states=30,
        n_test_id_states=45,
        n_test_ambiguous_states=30,
        n_test_ood_states=30,
        queries_per_state=3,
    )
    splits = generate_splits(cfg)
    train_examples = flatten_bundles(splits["train"])
    test_id_examples = flatten_bundles(splits["test_id"])
    test_ood_examples = flatten_bundles(splits["test_ood"])

    baseline = BowDecisionBaseline(c=1.5, max_features=4000, seed=42)
    baseline.fit(train_examples)

    id_probs = baseline.predict_proba(test_id_examples)
    ood_probs = baseline.predict_proba(test_ood_examples)

    assert len(id_probs) == len(test_id_examples)
    assert len(ood_probs) == len(test_ood_examples)

    for ex, probs in zip(test_id_examples, id_probs, strict=True):
        assert len(probs) == ex.num_options
        assert abs(sum(probs) - 1.0) < 1e-6
        assert all(0.0 <= p <= 1.0 for p in probs)

    for ex, probs in zip(test_ood_examples, ood_probs, strict=True):
        assert len(probs) == ex.num_options
        assert abs(sum(probs) - 1.0) < 1e-6
        assert all(0.0 <= p <= 1.0 for p in probs)

    # Check permutation invariance on ChoiceQuery examples.
    choice_examples = [ex for ex in test_id_examples if isinstance(ex.query, ChoiceQuery)][:10]
    orig_probs = baseline.predict_proba(choice_examples)
    for ex, p_orig in zip(choice_examples, orig_probs, strict=True):
        n = ex.num_options
        perm = list(reversed(range(n)))
        perm_ex = permute_choice_example(ex, perm)
        p_perm = baseline.predict_proba([perm_ex])[0]
        expected = [p_orig[i] for i in perm]
        for a, b in zip(p_perm, expected, strict=True):
            assert abs(a - b) < 1e-9

    # Sanity check: BoW learns real signal (> chance) without trivially reaching 100%.
    acc = sum(
        1
        for ex, probs in zip(test_id_examples, id_probs, strict=True)
        if probs.index(max(probs)) == ex.label
    ) / len(test_id_examples)
    assert 0.40 <= acc < 0.98


def test_ollama_eval_mock_and_unreachable_error() -> None:
    splits = generate_splits(_small_config(seed=5))
    examples = flatten_bundles(splits["test_id"])[:3]

    call_idx = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        assert request.url.path == "/api/generate"
        idx = call_idx
        call_idx += 1
        if idx == 1:
            # Simulate an unparseable response to verify parse_failures tracking.
            return httpx.Response(
                200,
                json={"response": "not valid json", "eval_count": 12, "prompt_eval_count": 90},
            )
        target = examples[idx].label
        return httpx.Response(
            200,
            json={
                "response": json.dumps({"selected_index": target, "confidence": 0.85}),
                "eval_count": 18,
                "prompt_eval_count": 110,
            },
        )

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as mock_client:
        summary = evaluate_ollama_autoregressive(
            examples,
            model="llama3.2:latest",
            base_url="http://127.0.0.1:11434",
            client=mock_client,
        )

    assert isinstance(summary, OllamaEvalSummary)
    assert summary.num_examples == 3
    assert summary.parse_failures == 1
    assert abs(summary.parse_failure_rate - (1 / 3)) < 1e-6
    assert summary.total_decode_tokens == 48
    assert len(summary.rows) == 3
    assert all(abs(sum(row.probs) - 1.0) < 1e-6 for row in summary.rows)

    def _connect_error(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    err_transport = httpx.MockTransport(_connect_error)
    with (
        httpx.Client(transport=err_transport) as err_client,
        pytest.raises(RuntimeError, match="unreachable"),
    ):
        evaluate_ollama_autoregressive(examples[:1], client=err_client)
