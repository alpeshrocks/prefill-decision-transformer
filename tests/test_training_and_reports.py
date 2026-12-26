"""Tests for supervised training, calibration metrics, temperature scaling, and reporting."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from prefill_decision.data import (
    DatasetConfig,
    DecisionDataset,
    collate_decision_batch,
    flatten_bundles,
    generate_splits,
)
from prefill_decision.eval.report import (
    RESULTS_END_MARKER,
    RESULTS_START_MARKER,
    aggregate_eval_rows,
    build_reports,
    render_results_markdown,
)
from prefill_decision.model import PrefillDecisionConfig, PrefillDecisionTransformer
from prefill_decision.tokenizer import DecisionTokenizer
from prefill_decision.training import (
    TrainConfig,
    brier_score_loss,
    compute_aurc,
    compute_calibration_metrics,
    fit_temperature_scaling,
    masked_softmax,
    sft_cross_entropy_loss,
    train_decision_model,
)

torch.set_num_threads(4)


def test_losses_and_calibration_math() -> None:
    logits = torch.tensor(
        [
            [2.0, 0.5, 99.0],
            [0.0, 1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    valid = torch.tensor(
        [
            [True, True, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    labels = torch.tensor([0, 1], dtype=torch.long)

    probs = masked_softmax(logits, valid)
    assert float(probs[0, 2].item()) == 0.0
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)

    ce = sft_cross_entropy_loss(logits, labels, valid)
    brier = brier_score_loss(logits, labels, valid)
    assert torch.isfinite(ce)
    assert float(ce.item()) > 0.0
    assert torch.isfinite(brier)
    assert 0.0 < float(brier.item()) < 2.0

    # Calibration metrics on exact true probs should yield zero excess Brier and zero KL.
    true_probs = [[0.8, 0.2], [0.1, 0.7, 0.2], [0.3, 0.4, 0.3]]
    ys = [0, 1, 2]
    cal = compute_calibration_metrics(true_probs, ys, true_probs=true_probs)
    assert cal.excess_brier_vs_bayes is not None
    assert cal.kl_to_bayes is not None
    assert cal.excess_brier_vs_bayes < 1e-12
    assert cal.kl_to_bayes < 1e-12
    assert 0.0 <= compute_aurc(true_probs, ys) <= 1.0

    # Temperature scaling reduces NLL of overconfident logits.
    val_logits = torch.tensor([[4.0, -4.0], [4.0, -4.0], [-4.0, 4.0], [4.0, -4.0]])
    val_labels = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    val_valid = torch.ones_like(val_logits, dtype=torch.bool)
    temp = fit_temperature_scaling(val_logits, val_labels, val_valid)
    assert temp > 1.0
    raw_nll = float(sft_cross_entropy_loss(val_logits, val_labels, val_valid).item())
    scaled_nll = float(sft_cross_entropy_loss(val_logits / temp, val_labels, val_valid).item())
    assert scaled_nll < raw_nll


def test_trainer_prefill_sft_and_temp_scaled(tmp_path: Path) -> None:
    cfg = DatasetConfig(
        seed=42,
        n_train_states=18,
        n_val_states=6,
        n_test_id_states=6,
        n_test_ambiguous_states=6,
        n_test_ood_states=6,
        queries_per_state=3,
    )
    splits = generate_splits(cfg)
    train_examples = flatten_bundles(splits["train"])
    val_examples = flatten_bundles(splits["val"])
    corpus = [ex.state_text for ex in train_examples] + [ex.query.prompt for ex in train_examples]
    for ex in train_examples:
        corpus.extend(ex.query.option_texts())
    tokenizer = DecisionTokenizer.fit(corpus)

    model_cfg = PrefillDecisionConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_state_layers=1,
        n_branch_layers=1,
        n_set_layers=1,
        ffn_mult=2,
        dropout=0.0,
        pad_id=tokenizer.pad_id,
    )
    model = PrefillDecisionTransformer(model_cfg)

    collate = functools.partial(collate_decision_batch, pad_id=tokenizer.pad_id)
    train_loader: DataLoader[Any] = DataLoader(
        DecisionDataset(train_examples, tokenizer),
        batch_size=16,
        shuffle=False,
        collate_fn=collate,
    )
    val_loader: DataLoader[Any] = DataLoader(
        DecisionDataset(val_examples, tokenizer),
        batch_size=16,
        shuffle=False,
        collate_fn=collate,
    )

    ckpt_path = tmp_path / "prefill_sft.pt"
    log_path = tmp_path / "train.jsonl"
    res = train_decision_model(
        model,
        train_loader,
        val_loader,
        TrainConfig(method="prefill_sft", seed=42, epochs=2, warmup_epochs=1, batch_size=16),
        checkpoint_path=ckpt_path,
        log_path=log_path,
    )
    assert res.method == "prefill_sft"
    assert res.epochs_run == 2
    assert len(res.history) == 2
    assert ckpt_path.exists()
    assert log_path.exists()

    ts_res = train_decision_model(
        model,
        val_loader,
        val_loader,
        TrainConfig(method="temp_scaled", seed=42, batch_size=16),
    )
    assert ts_res.method == "temp_scaled"
    assert ts_res.epochs_run == 0
    assert 0.1 <= ts_res.temperature <= 10.0


def test_report_sections_empty_partial_and_complete(tmp_path: Path) -> None:
    expected_headings = [
        "### 1. Accuracy and calibration comparison",
        "### 2. Per-regime and per-primitive breakdown on test_id",
        "### 3. Option-order permutation stress test",
        "### 4. Parallel-K versus sequential-K prefill benchmark",
        "### 5. Local Ollama autoregressive JSON baseline",
    ]

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_md = render_results_markdown(empty_dir)
    for heading in expected_headings:
        assert heading in empty_md
    assert "### 6." not in empty_md
    assert empty_md.count("Not yet run") == 5
    assert "\u2014" not in empty_md
    assert "\u2013" not in empty_md

    # Partial run: only test_id eval row with legacy "sft" name mapped cleanly to prefill_sft.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    row_sft = {
        "method": "sft",
        "seed": 42,
        "split": "test_id",
        "params": 1000,
        "metrics": {
            "n_samples": 100,
            "accuracy": 0.76,
            "ece": 0.03,
            "mce": 0.08,
            "brier_score": 0.34,
            "nll": 0.64,
            "aurc": 0.12,
            "mean_confidence": 0.77,
            "overconfidence_gap": 0.01,
            "excess_brier_vs_bayes": 0.20,
        },
        "by_regime": {
            "clean": {"n": 40.0, "accuracy": 0.80, "brier_score": 0.30, "ece": 0.04, "nll": 0.58},
            "compositional": {
                "n": 60.0,
                "accuracy": 0.73,
                "brier_score": 0.36,
                "ece": 0.05,
                "nll": 0.68,
            },
        },
        "by_primitive": {
            "noul": {"n": 34.0, "accuracy": 0.82, "brier_score": 0.27, "ece": 0.04, "nll": 0.44},
            "choice": {"n": 33.0, "accuracy": 0.76, "brier_score": 0.33, "ece": 0.06, "nll": 0.69},
            "score": {"n": 33.0, "accuracy": 0.70, "brier_score": 0.42, "ece": 0.06, "nll": 0.79},
        },
    }
    row_ignored = {**row_sft, "method": "rlcd_brier"}
    (partial_dir / "eval_rows.jsonl").write_text(
        json.dumps(row_sft) + "\n" + json.dumps(row_ignored) + "\n",
        encoding="utf-8",
    )
    agg = aggregate_eval_rows([row_sft, row_ignored])
    assert [r["method"] for r in agg] == ["prefill_sft"]

    partial_md = render_results_markdown(partial_dir)
    assert "Partial run note" in partial_md
    assert "Prefill star-attention (SFT)" in partial_md
    assert "rlcd_brier" not in partial_md
    assert "Not yet run" in partial_md

    # Verify build_reports updates README markers cleanly.
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        f"# Test\n\n{RESULTS_START_MARKER}\nplaceholder\n{RESULTS_END_MARKER}\n",
        encoding="utf-8",
    )
    results_md_path = build_reports(partial_dir, readme_path)
    assert results_md_path.exists()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "Prefill star-attention (SFT)" in readme_text
    assert "placeholder" not in readme_text


@pytest.mark.parametrize("bad_temp", [0.0, -1.0])
def test_invalid_temperature_rejected(bad_temp: float) -> None:
    from prefill_decision.training import apply_temperature

    with pytest.raises(ValueError, match="temperature"):
        apply_temperature(torch.zeros(2, 2), bad_temp)
