# prefill-decision-transformer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alpeshrocks/prefill-decision-transformer/blob/main/notebooks/colab_gpu_benchmark.ipynb)

Prefill-only permutation-invariant Transformer for parallel structured decisions with zero decode tokens.

Production agent loops often spend hundreds of milliseconds decoding JSON strings just to answer a yes/no gate, pick one route from four actions, or assign a rubric score. Those outputs are finite categorical distributions. When a model generates them autoregressively, it pays serial decode latency, exposes itself to option-order bias from sequential positions, and re-prefills the same state once per question.

This repository implements a compact PyTorch architecture (`PrefillDecisionTransformer`) that encodes a shared operational state once, evaluates arbitrary batches of typed queries (`NoulQuery`, `ChoiceQuery`, `ScoreQuery`) in parallel during a single prefill pass, and emits calibrated option probabilities with `decode_tokens=0`.

## Quick start

Install dependencies and run the offline demo:

```bash
uv sync
uv run prefill-decision demo
```

The demo runs on CPU in under two seconds with zero downloads. It evaluates three typed queries against one shared incident state in parallel and sequentially, verifies identical probabilities across both paths, and permutes the candidate options of the `ChoiceQuery` to verify exact order equivariance.

Other commands:

```bash
make lint        # ruff check and format check
make typecheck   # strict mypy across src/
make test        # pytest suite
make check       # lint, typecheck, and test
make baselines   # Bayes oracle and TF-IDF logistic regression
make bench       # parallel-K vs sequential-K prefill timing
make report      # rebuild results/RESULTS.md and README tables
make ollama      # optional local Ollama JSON baseline (requires Ollama server)
```

To reproduce the two-seed CPU experiment suite (seeds 42 and 137, `d_model=96`, 1 state layer, 2 branch layers, 24 epochs):

```bash
uv run python scripts/run_experiments.py --fresh --device cpu
```

For a scaled 3-seed GPU run (`d_model=192`, 2 state layers, 2 branch layers, 30 epochs), open the Colab notebook linked at the top of this page.

## How it works

A standard Transformer that concatenates `[state, query, opt_0, opt_1, ...]` assigns each option a different rotary position index. Swapping option 0 and option 2 changes every relative angle between options and the prefix, which introduces position bias into logits and predictions.

`PrefillDecisionTransformer` separates the forward pass into four stages:

1. `StateEncoderBlock` encodes the shared state tokens once with bidirectional RoPE attention at positions `0..S-1`.
2. `BranchCrossAttentionBlock` shares the projected state KV cache across all `K` parallel queries. Query tokens attend to `[state, query]` at positions `s..s+Q-1`. Each option branch `j` attends only to `[state, query, opt_j]`, never to other options, and every option branch receives the same RoPE position span `s+q..s+q+O-1`.
3. Per-option pooling combines masked attention pooling and masked mean pooling inside each branch independently.
4. `SetComparisonBlock` runs multi-head self-attention across the pooled option vectors without positional encodings, then a primitive-conditioned MLP head (`noul`, `choice`, `score`) scores each option vector independently.

Because every stage commutes with option permutations, permuting the candidate options produces the exact same permuted probabilities up to floating-point rounding (`max_prob_drift=0.000000` on 120 test examples across 5 shuffles per example and 2 seeds). In contrast, the parameter-matched `NaiveConcatDecisionModel` baseline flipped its top prediction on `31.83% +/- 8.72%` of shuffled trials (`max_prob_drift=0.311621`).

## Typed decision primitives

All inputs and outputs use Pydantic schemas in `src/prefill_decision/schemas.py`:

- `NoulQuery` answers binary yes/no gates and returns `[p_no, p_yes]`.
- `ChoiceQuery` selects from 2 to 8 variable-arity candidate strings with permutation equivariance.
- `ScoreQuery` scores ordinal rubrics (default 5 anchors from `0.00` to `1.00`) and returns full level probabilities plus `expected_score`.

## Benchmark setup

The synthetic benchmark in `src/prefill_decision/data/generator.py` generates deterministic state bundles across three in-distribution domains (`incident_triage`, `agent_policy_guard`, `support_routing`) and one held-out out-of-distribution domain (`cloud_finops_audit`). Every example stores its exact Bayes posterior `true_probs` alongside a sampled outcome `label`, allowing measurement of excess Brier score relative to the theoretical ceiling.

Split sizes for the default seed `42` run (3 queries per state):

- `train`: 900 states (2,700 examples) across clean, compositional, and ambiguous regimes
- `val`: 180 states (540 examples)
- `test_id`: 240 states (720 examples) across clean and compositional regimes
- `test_ambiguous`: 240 states (720 examples) with conflicting telemetry signals
- `test_ood`: 180 states (540 examples) from `cloud_finops_audit` with unseen field names

The tokenizer (`DecisionTokenizer`) is fit strictly on `train` with character-level fallback for unseen tokens.

## Results

Regenerate results from `results/` with `uv run python scripts/report.py`.

<!-- RESULTS_START -->

## Benchmark results

### 1. Accuracy and calibration comparison

| Split | Method | Seeds | N | Accuracy | Brier | ECE | NLL | Excess Brier vs Bayes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_id` | Bayes oracle (ceiling) | 1 | 720 | 93.06% | 0.1305 | 0.0042 | 0.2868 | 0.0000 |
| `test_id` | TF-IDF + logistic regression | 1 | 720 | 81.25% | 0.3227 | 0.1408 | 0.6045 | 0.1940 |
| `test_id` | Sequential concat (SFT) | 2 | 720 | 64.65% +/- 0.49% | 0.4637 +/- 0.0095 | 0.0598 +/- 0.0034 | 0.8357 +/- 0.0222 | 0.3384 +/- 0.0027 |
| `test_id` | Prefill star-attention (SFT) | 2 | 720 | 75.97% +/- 0.79% | 0.3434 +/- 0.0068 | 0.0315 +/- 0.0021 | 0.6400 +/- 0.0044 | 0.2083 +/- 0.0061 |
| `test_ambiguous` | Bayes oracle (ceiling) | 1 | 720 | 56.11% | 0.5272 | 0.0360 | 0.8361 | 0.0000 |
| `test_ambiguous` | TF-IDF + logistic regression | 1 | 720 | 45.28% | 0.6475 | 0.0645 | 1.1248 | 0.1329 |
| `test_ambiguous` | Sequential concat (SFT) | 2 | 720 | 37.78% +/- 1.18% | 0.7366 +/- 0.0004 | 0.1601 +/- 0.0129 | 1.3408 +/- 0.0217 | 0.2171 +/- 0.0050 |
| `test_ambiguous` | Prefill star-attention (SFT) | 2 | 720 | 41.46% +/- 1.47% | 0.7139 +/- 0.0241 | 0.1664 +/- 0.0032 | 1.2682 +/- 0.0463 | 0.2048 +/- 0.0071 |
| `test_ood` | Bayes oracle (ceiling) | 1 | 540 | 81.67% | 0.3115 | 0.0573 | 0.5744 | 0.0000 |
| `test_ood` | TF-IDF + logistic regression | 1 | 540 | 46.85% | 0.6294 | 0.0595 | 1.1511 | 0.3412 |
| `test_ood` | Sequential concat (SFT) | 2 | 540 | 31.85% +/- 1.31% | 0.7234 +/- 0.0234 | 0.1250 +/- 0.0254 | 1.3156 +/- 0.0457 | 0.4275 +/- 0.0253 |
| `test_ood` | Prefill star-attention (SFT) | 2 | 540 | 42.13% +/- 2.23% | 0.7136 +/- 0.0421 | 0.1709 +/- 0.0580 | 1.3231 +/- 0.0925 | 0.4166 +/- 0.0345 |

### 2. Per-regime and per-primitive breakdown on test_id

By regime (`clean` vs `compositional`)

| Method | Group | Seeds | N | Accuracy | Brier | ECE | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bayes oracle (ceiling) | `clean` | 1 | 282 | 91.84% | 0.1525 | 0.0185 | 0.3231 |
| TF-IDF + logistic regression | `clean` | 1 | 282 | 84.40% | 0.2874 | 0.1249 | 0.5424 |
| Sequential concat (SFT) | `clean` | 2 | 282 | 68.44% +/- 0.00% | 0.4327 +/- 0.0228 | 0.0866 +/- 0.0052 | 0.7894 +/- 0.0528 |
| Prefill star-attention (SFT) | `clean` | 2 | 282 | 76.06% +/- 0.25% | 0.3358 +/- 0.0012 | 0.0716 +/- 0.0027 | 0.6149 +/- 0.0042 |
| Bayes oracle (ceiling) | `compositional` | 1 | 438 | 93.84% | 0.1164 | 0.0130 | 0.2634 |
| TF-IDF + logistic regression | `compositional` | 1 | 438 | 79.22% | 0.3454 | 0.1530 | 0.6444 |
| Sequential concat (SFT) | `compositional` | 2 | 438 | 62.21% +/- 0.81% | 0.4837 +/- 0.0009 | 0.0575 +/- 0.0012 | 0.8655 +/- 0.0025 |
| Prefill star-attention (SFT) | `compositional` | 2 | 438 | 75.91% +/- 1.13% | 0.3482 +/- 0.0119 | 0.0492 +/- 0.0108 | 0.6561 +/- 0.0099 |

By decision primitive (`noul` / `choice` / `score`)

| Method | Group | Seeds | N | Accuracy | Brier | ECE | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bayes oracle (ceiling) | `noul` | 1 | 240 | 92.50% | 0.1383 | 0.0177 | 0.2649 |
| TF-IDF + logistic regression | `noul` | 1 | 240 | 82.08% | 0.2827 | 0.1137 | 0.4525 |
| Sequential concat (SFT) | `noul` | 2 | 240 | 80.21% +/- 0.88% | 0.2960 +/- 0.0066 | 0.0722 +/- 0.0050 | 0.4768 +/- 0.0210 |
| Prefill star-attention (SFT) | `noul` | 2 | 240 | 81.88% +/- 0.29% | 0.2739 +/- 0.0125 | 0.0474 +/- 0.0104 | 0.4442 +/- 0.0096 |
| Bayes oracle (ceiling) | `choice` | 1 | 240 | 93.75% | 0.1201 | 0.0157 | 0.3019 |
| TF-IDF + logistic regression | `choice` | 1 | 240 | 85.42% | 0.2966 | 0.1549 | 0.5964 |
| Sequential concat (SFT) | `choice` | 2 | 240 | 48.33% +/- 1.77% | 0.6322 +/- 0.0356 | 0.0913 +/- 0.0073 | 1.1598 +/- 0.0736 |
| Prefill star-attention (SFT) | `choice` | 2 | 240 | 76.67% +/- 1.77% | 0.3347 +/- 0.0133 | 0.0647 +/- 0.0093 | 0.6880 +/- 0.0167 |
| Bayes oracle (ceiling) | `score` | 1 | 240 | 92.92% | 0.1332 | 0.0075 | 0.2936 |
| TF-IDF + logistic regression | `score` | 1 | 240 | 76.25% | 0.3887 | 0.1767 | 0.7645 |
| Sequential concat (SFT) | `score` | 2 | 240 | 65.42% +/- 1.18% | 0.4630 +/- 0.0138 | 0.0809 +/- 0.0137 | 0.8705 +/- 0.0280 |
| Prefill star-attention (SFT) | `score` | 2 | 240 | 69.38% +/- 0.88% | 0.4215 +/- 0.0212 | 0.0641 +/- 0.0008 | 0.7877 +/- 0.0203 |

### 3. Option-order permutation stress test

| Method | Seeds | Choice Examples | Shuffles / Ex | Order Flip Rate | Mean Prob Drift | Max Prob Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential concat (SFT) | 2 | 120 | 5 | 31.83% +/- 8.72% | 0.093501 +/- 0.005990 | 0.311621 |
| Prefill star-attention (SFT) | 2 | 120 | 5 | 0.00% +/- 0.00% | 0.000000 +/- 0.000000 | 0.000000 |

### 4. Parallel-K versus sequential-K prefill benchmark

| Queries (K) | Prefill Tokens (Par / Seq) | Total Token Ops (Par / Seq) | Decode Tokens | Parallel (ms) | Sequential (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 952 / 952 | 1160 / 1160 | 0 | 17.05 | 16.79 | 0.98x |
| 2 | 952 / 1904 | 1512 / 2464 | 0 | 21.31 | 33.71 | 1.58x |
| 4 | 952 / 3808 | 2364 / 5220 | 0 | 37.41 | 68.94 | 1.84x |
| 8 | 952 / 7616 | 3920 / 10584 | 0 | 61.42 | 135.89 | 2.21x |
| 16 | 952 / 15232 | 7180 / 21460 | 0 | 95.32 | 264.32 | 2.77x |

### 5. Local Ollama autoregressive JSON baseline

| Model | N | Accuracy | ECE | Brier | NLL | Parse Fail Rate | Mean / Total Decode Tokens | Latency P50 / P95 (ms) | Order Flip Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:latest` | 40 | 42.50% | 0.3375 | 0.8325 | 1.4385 | 0.00% | 16.0 / 640 | 2244.4 / 2781.1 | 50.00% (n=10) |

Per-split breakdown

| Split | N | Accuracy | ECE | Brier | NLL | Parse Fail Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_id` | 20 | 40.00% | 0.4050 | 0.8809 | 1.5189 | 0.00% |
| `test_ambiguous` | 20 | 45.00% | 0.2700 | 0.7840 | 1.3581 | 0.00% |

<!-- RESULTS_END -->

## Findings

Option-order invariance holds empirically across both seeds (`42`, `137`). On 120 `ChoiceQuery` examples with 5 non-identity shuffles each, `PrefillDecisionTransformer` recorded `0.00%` order flips and `0.000000` maximum probability drift. The parameter-matched sequential concat baseline flipped `31.83% +/- 8.72%` of the time with `0.311621` max probability drift, and its `test_id` accuracy dropped to `64.65% +/- 0.49%` versus `75.97% +/- 0.79%` for star-attention (`48.33%` vs `76.67%` on `choice` queries specifically).

Prefill-once amortization scales cleanly with query count `K`. At `K=16` queries on one shared state across 12 bundles, state prefill tokens stayed flat at `952` while sequential execution processed `15,232` state tokens. Total forward token ops dropped from `21,460` to `7,180`, cutting median latency from `264.32 ms` to `95.32 ms` (`2.77x` speedup) with `0` decode tokens.

On `test_id`, the `TF-IDF + logistic regression` baseline reached `81.25%` accuracy compared to `75.97% +/- 0.79%` for the randomly initialized Transformer trained on 2,700 examples. However, on `test_id` calibration, star-attention achieved lower ECE (`0.0315 +/- 0.0021` vs `0.1408` for TF-IDF). On `test_ood`, both struggled with unseen terminology (`46.85%` for TF-IDF and `42.13%` for star-attention, vs `81.67%` Bayes ceiling).

Against local `llama3.2:latest` via Ollama on a balanced 40-example subset (`20 test_id`, `20 test_ambiguous`), the autoregressive model reached `42.50%` accuracy with `0.3375` ECE, `16.0` mean decode tokens per decision, `2244.4 ms` median latency, and a `50.00%` option-order flip rate on 10 shuffled `ChoiceQuery` examples.

## Limits

These numbers carry five clear limitations:

- The benchmark dataset is synthetic, and its decision rules and notes were written by the coding assistant without human audit. Real production logs contain noisier phrasing and unmodeled failure modes.
- Training a Transformer from random initialization on 2,700 examples leaves it underpowered relative to bag-of-words features on exact token matching. That explains why TF-IDF beats the neural model in raw `test_id` accuracy (`81.25%` vs `75.97%`) even though star-attention has lower `test_id` ECE.
- The local Ollama comparison uses a small sample (`N=40` balanced, `n=10` permutation trials) of a single quantized 3B-class model (`llama3.2:latest`) prompted zero-shot in JSON mode.
- Parallel-K latency timings were collected on a shared Apple M3 CPU while background load averaged `7.9` to `8.3` (`load_avg_1m` is recorded in `results/parallel_bench.json`). Absolute milliseconds should be treated as directional; token-op reductions are exact.
- Single-pass prefill performs zero chain-of-thought decoding. Tasks that require multi-step arithmetic, code execution, or unbounded scratchpad reasoning exceed fixed-depth forward computation.

## Repository layout

- `src/prefill_decision/schemas.py`: Pydantic schemas for `NoulQuery`, `ChoiceQuery`, `ScoreQuery`, `BundledState`, and `BatchDecisionResult`.
- `src/prefill_decision/tokenizer.py`: Deterministic word-piece tokenizer with character fallback.
- `src/prefill_decision/data/`: Deterministic benchmark generator and PyTorch collation utilities.
- `src/prefill_decision/model/`: RoPE, Star Attention, `PrefillDecisionTransformer`, `NaiveConcatDecisionModel`, and `PrefillServingEngine`.
- `src/prefill_decision/baselines/`: TF-IDF logistic regression baseline and local Ollama `/api/generate` evaluator.
- `src/prefill_decision/training/`: Masked softmax, cross-entropy, Brier score, calibration metrics, temperature scaling, and training loop.
- `src/prefill_decision/eval/`: Evaluation harness, bootstrap CIs, permutation stress test, and Markdown report generator.
- `scripts/run_experiments.py` and `scripts/report.py`: Resumable experiment runner and report builder.
- `notebooks/colab_gpu_benchmark.ipynb`: Scaled 3-seed GPU benchmark notebook for Colab.
- `DESIGN.md` and `docs/math_notes.md`: Architecture notes and formal proofs.

## Credits

The typed decision primitive framing (`Noul`, `Choice`, `Score`) and prefill-only parallel query idea draw inspiration from TypeSafe AI's Jev description. This repository is an independent PyTorch implementation and synthetic benchmark built without proprietary models or datasets.

## License

MIT License. See [LICENSE](LICENSE).
