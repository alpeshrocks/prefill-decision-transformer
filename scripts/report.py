#!/usr/bin/env python3
"""Generate Markdown benchmark reports from raw JSON/JSONL artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from prefill_decision.eval.report import build_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build RESULTS.md and update README.md tables from raw benchmark artifacts.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing eval_rows.jsonl, permutation_stress.jsonl, parallel_bench.json.",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="Path to README.md whose RESULTS_START..RESULTS_END block will be updated.",
    )
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Only write RESULTS.md without modifying README.md.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    readme_path = None if args.no_readme else Path(args.readme)
    out_path = build_reports(Path(args.results_dir), readme_path)
    print(f"Report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
