"""Command-line interface for prefill-only decision demos, baselines, and benchmarks."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch

from prefill_decision.baselines.ollama_eval import (
    evaluate_ollama_autoregressive,
    evaluate_ollama_permutation_stress,
)
from prefill_decision.data.generator import (
    DatasetConfig,
    flatten_bundles,
    generate_splits,
    permute_choice_example,
)
from prefill_decision.eval.benchmark import (
    append_jsonl,
    evaluate_bayes_oracle_on_splits,
    evaluate_bow_on_splits,
)
from prefill_decision.eval.report import build_reports
from prefill_decision.model.architecture import PrefillDecisionConfig, PrefillDecisionTransformer
from prefill_decision.model.serving import PrefillServingEngine
from prefill_decision.schemas import (
    DEFAULT_SCORE_RUBRIC,
    BundledState,
    ChoiceQuery,
    DecisionExample,
    NoulQuery,
    ScoreQuery,
    SplitName,
)
from prefill_decision.tokenizer import DecisionTokenizer
from prefill_decision.training.calibration import compute_calibration_metrics

_OLLAMA_SPLIT_CHOICES: tuple[str, ...] = (
    "balanced",
    "test_id",
    "test_ambiguous",
    "test_ood",
)


def _collect_corpus_texts(bundles: Sequence[BundledState]) -> list[str]:
    texts: list[str] = []
    for bundle in bundles:
        texts.append(bundle.state_text)
        for ex in bundle.examples:
            texts.append(ex.query.prompt)
            texts.extend(ex.query.option_texts())
    return texts


def _build_demo_bundle() -> BundledState:
    """Create a deterministic offline BundledState spanning Noul, Choice, and Score queries."""
    state_id = "demo_state_001"
    state_text = (
        "domain=incident_triage | service=payments | environment=production | "
        "canary_only=false | severity=high | customer_tier=enterprise | "
        "maintenance_window=false | change_approved=false | data_exposure=false | "
        "rollback_ready=true | error_rate_pct=7.40 | latency_p99_ms=1420 | "
        "telemetry_status=partial_outage_signal | "
        "note=elevated checkout retries on payments gateway with rollback artifact staged"
    )

    noul_query = NoulQuery(
        query_id="demo_q0_noul",
        prompt="Should this incident immediately page the primary on-call escalation rotation?",
        domain="incident_triage",
    )
    choice_query = ChoiceQuery(
        query_id="demo_q1_choice",
        prompt="Select the best operational response action for this incident state.",
        options=[
            "trigger_automated_rollback",
            "page_sre_oncall",
            "request_telemetry_verification",
            "defer_to_business_hours",
        ],
        domain="incident_triage",
    )
    score_query = ScoreQuery(
        query_id="demo_q2_score",
        prompt="Rate overall service health and operational safety under the rubric.",
        rubric_levels=list(DEFAULT_SCORE_RUBRIC),
        domain="incident_triage",
    )

    examples = [
        DecisionExample(
            example_id=noul_query.query_id,
            state_id=state_id,
            split="test_id",
            regime="compositional",
            state_text=state_text,
            query=noul_query,
            label=1,
            true_probs=[0.20, 0.80],
        ),
        DecisionExample(
            example_id=choice_query.query_id,
            state_id=state_id,
            split="test_id",
            regime="compositional",
            state_text=state_text,
            query=choice_query,
            label=0,
            true_probs=[0.68, 0.18, 0.10, 0.04],
        ),
        DecisionExample(
            example_id=score_query.query_id,
            state_id=state_id,
            split="test_id",
            regime="compositional",
            state_text=state_text,
            query=score_query,
            label=1,
            true_probs=[0.10, 0.60, 0.22, 0.06, 0.02],
        ),
    ]
    return BundledState(
        state_id=state_id,
        split="test_id",
        regime="compositional",
        state_text=state_text,
        examples=examples,
    )


def _cmd_demo(_args: argparse.Namespace) -> int:
    """Run an offline demo of prefill-only parallel serving and permutation equivariance."""
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(42)

    bundle = _build_demo_bundle()
    tokenizer = DecisionTokenizer.fit(_collect_corpus_texts([bundle]))
    config = PrefillDecisionConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_state_layers=1,
        n_branch_layers=1,
        n_set_layers=1,
        ffn_mult=2,
        dropout=0.0,
        pad_id=tokenizer.pad_id,
    )
    model = PrefillDecisionTransformer(config)
    engine = PrefillServingEngine(model, tokenizer, temperature=1.0, device="cpu")

    # Warm up CPU kernels once before timing parallel vs sequential passes.
    engine.decide_bundle(bundle, parallel=True)
    res_parallel = engine.decide_bundle(bundle, parallel=True)
    res_sequential = engine.decide_bundle(bundle, parallel=False)

    max_par_seq_drift = max(
        abs(p_par - p_seq)
        for d_par, d_seq in zip(res_parallel.decisions, res_sequential.decisions, strict=True)
        for p_par, p_seq in zip(d_par.probs, d_seq.probs, strict=True)
    )

    print("Prefill Decision Transformer offline demo")
    print(
        f"State: {bundle.state_id} | Queries: {len(bundle.examples)} | "
        f"Model params: {model.count_parameters():,}"
    )
    print(
        f"Parallel pass:   prefill_tokens={res_parallel.prefill_tokens}, "
        f"query_tokens={res_parallel.query_tokens}, decode_tokens={res_parallel.decode_tokens}, "
        f"elapsed_ms={res_parallel.elapsed_ms:.2f}"
    )
    print(
        f"Sequential pass: prefill_tokens={res_sequential.prefill_tokens}, "
        f"query_tokens={res_sequential.query_tokens}, "
        f"decode_tokens={res_sequential.decode_tokens}, "
        f"elapsed_ms={res_sequential.elapsed_ms:.2f}"
    )
    print(f"Parallel vs sequential max_prob_drift={max_par_seq_drift:.2e}")
    print("")
    print("Typed decision outputs (decode_tokens=0):")
    for dec in res_parallel.decisions:
        probs_fmt = "[" + ", ".join(f"{p:.4f}" for p in dec.probs) + "]"
        score_fmt = f"{dec.expected_score:.4f}" if dec.expected_score is not None else "None"
        print(
            f"  - [{dec.query_type}] {dec.query_id}: pred={dec.predicted_label!r} "
            f"probs={probs_fmt} confidence={dec.confidence:.4f} entropy={dec.entropy:.4f} "
            f"expected_score={score_fmt}"
        )

    choice_ex = next(ex for ex in bundle.examples if isinstance(ex.query, ChoiceQuery))
    perm = [2, 0, 3, 1]
    perm_choice_ex = permute_choice_example(choice_ex, permutation=perm)
    orig_choice_bundle = bundle.model_copy(update={"examples": [choice_ex]})
    perm_choice_bundle = bundle.model_copy(update={"examples": [perm_choice_ex]})

    orig_probs = engine.decide_bundle(orig_choice_bundle, parallel=True).decisions[0].probs
    perm_probs = engine.decide_bundle(perm_choice_bundle, parallel=True).decisions[0].probs
    unpermuted = [0.0] * len(orig_probs)
    for new_pos, orig_idx in enumerate(perm):
        unpermuted[orig_idx] = perm_probs[new_pos]
    max_prob_drift = max(abs(a - b) for a, b in zip(orig_probs, unpermuted, strict=True))

    print("")
    print(
        f"Permutation equivariance check: permutation={perm}, max_prob_drift={max_prob_drift:.2e}"
    )
    print(f"Demo completed offline in {time.perf_counter() - t_start:.2f}s.")
    return 0


def _cmd_baselines(args: argparse.Namespace) -> int:
    """Run Bayes oracle and TF-IDF logistic regression baselines on frozen splits."""
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    splits = generate_splits(DatasetConfig(seed=args.seed))
    oracle_records = evaluate_bayes_oracle_on_splits(splits)
    bow_records = evaluate_bow_on_splits(splits, seed=args.seed)

    all_records = [*oracle_records, *bow_records]
    eval_path = results_dir / "eval_rows.jsonl"
    append_jsonl(eval_path, all_records)

    print(f"Wrote {len(all_records)} baseline evaluation records to {eval_path}")
    print(f"{'Split':<16} {'Method':<14} {'Acc':>8} {'Brier':>8} {'ECE':>8} {'NLL':>8}")
    for rec in all_records:
        m = rec.metrics
        print(
            f"{rec.split:<16} {rec.method:<14} "
            f"{m.accuracy * 100.0:>7.2f}% {m.brier_score:>8.4f} {m.ece:>8.4f} {m.nll:>8.4f}"
        )
    return 0


def _cmd_bench_parallel(args: argparse.Namespace) -> int:
    """Benchmark parallel-K vs sequential-K prefill serving on frozen test_id bundles."""
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    splits = generate_splits(DatasetConfig(seed=args.seed))
    tokenizer = DecisionTokenizer.fit(_collect_corpus_texts(splits["train"]))

    d_model = int(args.d_model)
    n_heads = 4 if d_model % 8 == 0 else 2
    model_cfg = PrefillDecisionConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        pad_id=tokenizer.pad_id,
    )
    model = PrefillDecisionTransformer(model_cfg)
    engine = PrefillServingEngine(model, tokenizer, temperature=1.0, device="cpu")

    test_bundles = splits["test_id"][: max(1, int(args.num_bundles))]
    rows = engine.benchmark_parallel_vs_sequential(
        test_bundles,
        ks=(1, 2, 4, 8, 16),
        repeat=int(args.repeat),
    )

    out_path = results_dir / "parallel_bench.json"
    out_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"Parallel-K vs sequential-K prefill benchmark "
        f"(d_model={d_model}, bundles={len(test_bundles)}, repeat={args.repeat})"
    )
    print(
        f"{'K':>3} | {'Prefill (Par/Seq)':>18} | {'Decode':>6} | "
        f"{'Par (ms)':>9} | {'Seq (ms)':>9} | {'Speedup':>8}"
    )
    print("-" * 68)
    for row in rows:
        k_val = int(row["k"])
        pf_par = int(row["prefill_tokens_parallel"])
        pf_seq = int(row["prefill_tokens_sequential"])
        dec = int(row["decode_tokens"])
        par_ms = float(row["median_parallel_ms"])
        seq_ms = float(row["median_sequential_ms"])
        speedup = float(row["speedup_ratio"])
        print(
            f"{k_val:>3} | {f'{pf_par} / {pf_seq}':>18} | {dec:>6} | "
            f"{par_ms:>9.2f} | {seq_ms:>9.2f} | {speedup:>7.2f}x"
        )
    print(f"Saved benchmark results to {out_path}")
    return 0


def _sample_balanced_primitives(
    examples: Sequence[DecisionExample],
    count: int,
    *,
    seed: int,
) -> list[DecisionExample]:
    """Deterministically sample ``count`` examples interleaved across noul/choice/score."""
    if count <= 0 or not examples:
        return []
    by_prim: dict[str, list[DecisionExample]] = {"noul": [], "choice": [], "score": []}
    for ex in examples:
        by_prim.setdefault(ex.query.query_type, []).append(ex)
    rng = random.Random(seed)
    for group in by_prim.values():
        rng.shuffle(group)
    ordered_keys = [k for k in ("noul", "choice", "score") if by_prim.get(k)]
    for k in by_prim:
        if k not in ordered_keys and by_prim[k]:
            ordered_keys.append(k)

    selected: list[DecisionExample] = []
    idx = 0
    while len(selected) < min(count, len(examples)):
        added_any = False
        for key in ordered_keys:
            group = by_prim[key]
            if idx < len(group):
                selected.append(group[idx])
                added_any = True
                if len(selected) >= count:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _cmd_report(args: argparse.Namespace) -> int:
    """Build RESULTS.md (and optionally update README.md tables) from results artifacts."""
    results_dir = Path(args.results_dir)
    readme_path = Path(args.readme) if args.readme is not None else None
    results_md = build_reports(results_dir, readme_path)
    print(str(results_md))
    return 0


def _cmd_ollama(args: argparse.Namespace) -> int:
    """Evaluate a local Ollama autoregressive JSON baseline on a frozen split."""
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    split_arg = str(args.split)
    limit = max(1, int(args.limit))
    seed = int(args.seed)
    splits = generate_splits(DatasetConfig(seed=seed))

    examples: list[DecisionExample] = []
    split_by_id: dict[str, str] = {}
    if split_arg == "balanced":
        n_id = limit // 2
        n_amb = limit - n_id
        id_sample = _sample_balanced_primitives(flatten_bundles(splits["test_id"]), n_id, seed=seed)
        amb_sample = _sample_balanced_primitives(
            flatten_bundles(splits["test_ambiguous"]), n_amb, seed=seed + 1
        )
        for ex in id_sample:
            examples.append(ex)
            split_by_id[ex.example_id] = "test_id"
        for ex in amb_sample:
            examples.append(ex)
            split_by_id[ex.example_id] = "test_ambiguous"
    else:
        split_name = cast(SplitName, split_arg)
        examples = flatten_bundles(splits[split_name])[:limit]
        for ex in examples:
            split_by_id[ex.example_id] = split_name

    try:
        summary = evaluate_ollama_autoregressive(
            examples,
            model=str(args.model),
            base_url=str(args.base_url),
            timeout=float(args.timeout),
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    split_breakdown: dict[str, dict[str, float]] = {}
    rows_by_split: dict[str, list[Any]] = {}
    for row in summary.rows:
        s_name = split_by_id.get(row.example_id, split_arg)
        rows_by_split.setdefault(s_name, []).append(row)
    for s_name, s_rows in sorted(rows_by_split.items()):
        s_cal = compute_calibration_metrics(
            [r.probs for r in s_rows],
            [r.label for r in s_rows],
            true_probs=[r.true_probs for r in s_rows],
        )
        s_pf = sum(1 for r in s_rows if r.parse_failed) / len(s_rows)
        split_breakdown[s_name] = {
            "n": float(len(s_rows)),
            "accuracy": s_cal.accuracy,
            "ece": s_cal.ece,
            "brier_score": s_cal.brier_score,
            "nll": s_cal.nll,
            "parse_failure_rate": s_pf,
        }

    perm_examples = max(0, int(args.perm_examples))
    perm_flip_rate: float | None = None
    perm_n = 0
    if perm_examples > 0:
        try:
            perm_flip_rate, perm_n = evaluate_ollama_permutation_stress(
                flatten_bundles(splits["test_id"]),
                model=str(args.model),
                base_url=str(args.base_url),
                timeout=float(args.timeout),
                max_examples=perm_examples,
                seed=seed,
            )
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    summary = summary.model_copy(
        update={
            "split_breakdown": split_breakdown,
            "permutation_flip_rate": perm_flip_rate,
            "permutation_n": perm_n,
        }
    )

    payload: dict[str, Any] = summary.model_dump(mode="json")
    payload["split"] = split_arg

    if summary.rows:
        cal = compute_calibration_metrics(
            [r.probs for r in summary.rows],
            [r.label for r in summary.rows],
            true_probs=[r.true_probs for r in summary.rows],
        )
        payload["ece"] = cal.ece
        payload["brier_score"] = cal.brier_score
        payload["nll"] = cal.nll
        payload["aurc"] = cal.aurc
        payload["excess_brier_vs_bayes"] = cal.excess_brier_vs_bayes

    out_path = results_dir / "ollama_eval.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    results_md = build_reports(results_dir, readme_path=None)

    ece_str = f"{summary.ece:.4f}" if summary.ece is not None else "n/a"
    brier_str = f"{summary.brier_score:.4f}" if summary.brier_score is not None else "n/a"
    nll_str = f"{summary.nll:.4f}" if summary.nll is not None else "n/a"
    flip_str = (
        f"{perm_flip_rate * 100.0:.2f}% (n={perm_n})"
        if perm_flip_rate is not None and perm_n > 0
        else "n/a"
    )
    print(f"Ollama evaluation ({summary.model} on {split_arg}, N={summary.num_examples}):")
    print(
        f"  accuracy={summary.accuracy * 100.0:.2f}% ece={ece_str} brier={brier_str} "
        f"nll={nll_str} parse_fail_rate={summary.parse_failure_rate * 100.0:.2f}%"
    )
    print(
        f"  mean_decode_tokens={summary.mean_decode_tokens:.1f} "
        f"total_decode_tokens={summary.total_decode_tokens} "
        f"p50_ms={summary.p50_latency_ms:.1f} p95_ms={summary.p95_latency_ms:.1f} "
        f"perm_flip_rate={flip_str}"
    )
    print(f"Saved Ollama evaluation to {out_path}")
    print(f"Updated report at {results_md}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``prefill-decision`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="prefill-decision",
        description="Prefill-only permutation-invariant decision Transformer CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_demo = subparsers.add_parser(
        "demo",
        help="Run a fast offline demo of prefill-only serving and permutation equivariance.",
    )
    p_demo.set_defaults(handler=_cmd_demo)

    p_base = subparsers.add_parser(
        "baselines",
        help="Run Bayes oracle and TF-IDF logistic regression baselines on frozen splits.",
    )
    p_base.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory where eval_rows.jsonl will be written.",
    )
    p_base.add_argument("--seed", type=int, default=42, help="Dataset and baseline random seed.")
    p_base.set_defaults(handler=_cmd_baselines)

    p_bench = subparsers.add_parser(
        "bench-parallel",
        help="Benchmark parallel-K vs sequential-K prefill inference on test_id bundles.",
    )
    p_bench.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory where parallel_bench.json will be written.",
    )
    p_bench.add_argument("--d-model", type=int, default=96, help="Transformer hidden width.")
    p_bench.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Number of timed repetitions per query count K.",
    )
    p_bench.add_argument(
        "--num-bundles",
        type=int,
        default=12,
        help="Number of frozen test_id state bundles to benchmark.",
    )
    p_bench.add_argument("--seed", type=int, default=42, help="Model and dataset seed.")
    p_bench.set_defaults(handler=_cmd_bench_parallel)

    p_rep = subparsers.add_parser(
        "report",
        help="Generate RESULTS.md (and optionally update README.md tables) from results artifacts.",
    )
    p_rep.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing benchmark JSON/JSONL artifacts.",
    )
    p_rep.add_argument(
        "--readme",
        type=Path,
        default=None,
        help="Optional README.md path whose RESULTS_START..RESULTS_END block will be updated.",
    )
    p_rep.set_defaults(handler=_cmd_report)

    p_ollama = subparsers.add_parser(
        "ollama",
        help="Optional local Ollama autoregressive JSON comparison baseline.",
    )
    p_ollama.add_argument(
        "--model",
        type=str,
        default="llama3.2:latest",
        help="Local Ollama model name.",
    )
    p_ollama.add_argument(
        "--limit",
        type=int,
        default=40,
        help="Number of examples to evaluate.",
    )
    p_ollama.add_argument(
        "--split",
        type=str,
        choices=_OLLAMA_SPLIT_CHOICES,
        default="balanced",
        help="Frozen benchmark split to evaluate (or 'balanced' for test_id + test_ambiguous).",
    )
    p_ollama.add_argument(
        "--perm-examples",
        type=int,
        default=10,
        help="Number of test_id ChoiceQuery examples for option-order permutation stress.",
    )
    p_ollama.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory where ollama_eval.json will be written.",
    )
    p_ollama.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:11434",
        help="Base URL of local Ollama HTTP API.",
    )
    p_ollama.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request HTTP timeout in seconds.",
    )
    p_ollama.add_argument("--seed", type=int, default=42, help="Dataset seed.")
    p_ollama.set_defaults(handler=_cmd_ollama)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``prefill-decision`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
