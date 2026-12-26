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
