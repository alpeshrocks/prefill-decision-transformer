"""Integration tests for the prefill-decision CLI, experiment runner, and report script."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from prefill_decision.cli import main as cli_main
from prefill_decision.eval.benchmark import DEFAULT_EVAL_SPLITS, load_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_rel_path: str, module_name: str) -> ModuleType:
    script_path = REPO_ROOT / script_rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_demo_offline_and_invariance(capsys: pytest.CaptureFixture[str]) -> None:
    t0 = time.perf_counter()
    rc = cli_main(["demo"])
    elapsed = time.perf_counter() - t0

    captured = capsys.readouterr()
    assert rc == 0
    assert elapsed < 5.0
    assert "decode_tokens=0" in captured.out
    assert "Parallel vs sequential max_prob_drift=" in captured.out
    assert "Permutation equivariance check:" in captured.out
    assert "max_prob_drift=" in captured.out


def test_cli_baselines_bench_parallel_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_base = cli_main(["baselines", "--results-dir", str(tmp_path)])
    assert rc_base == 0

    eval_path = tmp_path / "eval_rows.jsonl"
    assert eval_path.exists()
    eval_rows = load_jsonl(eval_path)
    methods = {str(r["method"]) for r in eval_rows}
    splits = {str(r["split"]) for r in eval_rows}
    assert methods == {"bayes_oracle", "bow_tfidf"}
    assert set(DEFAULT_EVAL_SPLITS).issubset(splits)

    rc_bench = cli_main(
        ["bench-parallel", "--results-dir", str(tmp_path), "--num-bundles", "4", "--repeat", "1"]
    )
    assert rc_bench == 0

    bench_path = tmp_path / "parallel_bench.json"
    assert bench_path.exists()
    bench_rows = json.loads(bench_path.read_text(encoding="utf-8"))
    assert isinstance(bench_rows, list)
    assert [int(r["k"]) for r in bench_rows] == [1, 2, 4, 8, 16]
    assert all(int(r["decode_tokens"]) == 0 for r in bench_rows)

    capsys.readouterr()
    rc_report = cli_main(["report", "--results-dir", str(tmp_path)])
    assert rc_report == 0
    report_out = capsys.readouterr().out.strip()
    results_md = tmp_path / "RESULTS.md"
    assert results_md.exists()
    assert str(results_md) in report_out

    md_text = results_md.read_text(encoding="utf-8")
    assert "Bayes oracle (ceiling)" in md_text
    assert "TF-IDF + logistic regression" in md_text
    assert "Parallel-K versus sequential-K prefill benchmark" in md_text


def test_cli_ollama_unreachable_returns_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(
        [
            "ollama",
            "--model",
            "llama3.2:latest",
            "--limit",
            "2",
            "--split",
            "test_id",
            "--results-dir",
            str(tmp_path),
            "--base-url",
            "http://127.0.0.1:1",
            "--timeout",
            "0.5",
        ]
    )
    captured = capsys.readouterr()
    assert rc != 0
    assert "Error:" in captured.err
    assert not (tmp_path / "ollama_eval.json").exists()


def test_cli_ollama_balanced_with_mock_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_counter = {"n": 0}
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        idx = call_counter["n"]
        call_counter["n"] += 1
        pred = idx % 2
        payload = {
            "response": json.dumps({"selected_index": pred, "confidence": 0.80}),
            "eval_count": 16,
            "prompt_eval_count": 90,
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)

    def fake_client(*_args: Any, **_kwargs: Any) -> httpx.Client:
        return real_client(transport=transport)

    monkeypatch.setattr(httpx, "Client", fake_client)

    rc = cli_main(
        [
            "ollama",
            "--model",
            "llama3.2:latest",
            "--split",
            "balanced",
            "--limit",
            "6",
            "--perm-examples",
            "2",
            "--results-dir",
            str(tmp_path),
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    ollama_path = tmp_path / "ollama_eval.json"
    assert ollama_path.exists()
    data = json.loads(ollama_path.read_text(encoding="utf-8"))
    assert data["num_examples"] == 6
    assert data["split"] == "balanced"
    assert set(data["split_breakdown"].keys()) == {"test_id", "test_ambiguous"}
    assert data["permutation_n"] == 2
    assert call_counter["n"] == 10
    assert (tmp_path / "RESULTS.md").exists()


def test_run_experiments_quick_end_to_end_and_resume(tmp_path: Path) -> None:
    runner = _load_script_module("scripts/run_experiments.py", "prefill_run_experiments")
    rc = runner.main(
        [
            "--quick",
            "--device",
            "cpu",
            "--results-dir",
            str(tmp_path),
            "--seeds",
            "42",
            "--epochs",
            "1",
        ]
    )
    assert rc == 0

    meta_path = tmp_path / "experiment_meta.json"
    eval_path = tmp_path / "eval_rows.jsonl"
    stress_path = tmp_path / "permutation_stress.jsonl"
    history_path = tmp_path / "training_history.jsonl"
    parallel_path = tmp_path / "parallel_bench.json"
    results_md = tmp_path / "RESULTS.md"

    for artifact in (meta_path, eval_path, stress_path, history_path, parallel_path, results_md):
        assert artifact.exists(), f"Missing expected artifact: {artifact.name}"

    assert "/Users/" not in meta_path.read_text(encoding="utf-8")

    eval_rows = load_jsonl(eval_path)
    expected_methods = {"bayes_oracle", "bow_tfidf", "naive_concat_sft", "prefill_sft"}
    assert {str(r["method"]) for r in eval_rows} == expected_methods
    assert len(eval_rows) == len(expected_methods) * len(DEFAULT_EVAL_SPLITS)

    stress_rows = load_jsonl(stress_path)
    assert {str(r["method"]) for r in stress_rows} == {"naive_concat_sft", "prefill_sft"}
    for row in stress_rows:
        if row["method"] == "prefill_sft":
            assert float(row["order_flip_rate"]) == 0.0
            assert float(row["max_prob_drift"]) < 1e-5

    parallel_rows = json.loads(parallel_path.read_text(encoding="utf-8"))
    assert [int(r["k"]) for r in parallel_rows] == [1, 2, 4, 8, 16]

    # Resume should skip completed pairs without duplicating rows.
    rc_resume = runner.main(
        [
            "--quick",
            "--device",
            "cpu",
            "--resume",
            "--results-dir",
            str(tmp_path),
            "--seeds",
            "42",
            "--epochs",
            "1",
        ]
    )
    assert rc_resume == 0
    assert len(load_jsonl(eval_path)) == len(eval_rows)
    assert len(load_jsonl(stress_path)) == len(stress_rows)

    temp_readme = tmp_path / "README.md"
    temp_readme.write_text(
        "# Temp\n\n<!-- RESULTS_START -->\nold\n<!-- RESULTS_END -->\n",
        encoding="utf-8",
    )
    report_script = _load_script_module("scripts/report.py", "prefill_report_script")
    rc_rep = report_script.main(["--results-dir", str(tmp_path), "--readme", str(temp_readme)])
    assert rc_rep == 0
    assert "Prefill star-attention (SFT)" in temp_readme.read_text(encoding="utf-8")
