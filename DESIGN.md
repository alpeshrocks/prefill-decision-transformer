# Design notes

`prefill-decision-transformer` explores one architectural question: how to evaluate multiple typed structured decisions over a shared operational state in a single prefill pass with exact option-order invariance and zero autoregressive decode tokens.

## Architecture comparison

Standard generative decision prompting concatenates state, question, and numbered options into one causal sequence and decodes JSON tokens. That approach pays three penalties:

- Decode latency grows linearly with emitted JSON tokens even when the output space is a small finite set.
- Evaluating `K` questions on the same state either re-prefills the state `K` times or requires manual prompt caching across varying suffixes.
- Sequential option positions encode arbitrary list order, which flips predictions when candidates are shuffled.

The parameter-matched baseline `NaiveConcatDecisionModel` eliminates decode tokens by reading logits directly from `<opt>` marker hidden states in a bidirectional Transformer. Because it flattens `[state, query, <opt> opt_0, <opt> opt_1, ...]` with sequential RoPE indices `[0, 1, ..., L-1]`, reordering options still changes relative rotary angles. In the two-seed benchmark, that single change caused a `31.83%` option-order flip rate and dropped `choice` accuracy on `test_id` from `76.67%` to `48.33%`.

`PrefillDecisionTransformer` keeps bidirectional self-attention and RoPE where order carries meaning (inside state, inside query, and inside each individual option phrase) while removing positional asymmetry across options.

## Star-attention dataflow

Given state tokens `x_S`, query tokens `x_Q`, and `N` candidate option sequences `x_{O,1..N}`:

1. `StateEncoderBlock` encodes `x_S` with RoPE positions `0..S-1`. Neither `x_Q` nor `x_O` enters this encoder.
2. In each `BranchCrossAttentionBlock`, `compute_state_kv` projects the shared state hidden representation once into RoPE-encoded `(K_s, V_s)`. For `K` parallel queries sharing one state, `(K_s, V_s)` is broadcast across the query batch axis without recomputation.
3. Query tokens receive RoPE offsets starting at the unpadded prefix length `s_valid_len`, so right-padding in batched inference never shifts rotary positions. Query tokens attend strictly to `[state, query]`.
4. Option branch `j` receives RoPE offsets starting at `s_valid_len + q_valid_len`. Every branch `j` receives the exact same offset vector and attends strictly to `[state, query, opt_j]`. Cross-option token attention is zeroed structurally.
5. Each option branch is reduced to a single vector using the equal average of masked attention pooling and masked mean pooling.
6. `SetComparisonBlock` runs multi-head self-attention across the `N` pooled option vectors with no positional encoding and a symmetric validity mask.
7. One lightweight scoring MLP per primitive (`noul`, `choice`, `score`) maps each option vector to a scalar logit. Invalid padded option slots are filled with `-1e9`.

## Parameter matching

For the default benchmark dimensions (`d_model=96`, `n_heads=4`, `ffn_mult=3`, `n_state_layers=1`, `n_branch_layers=2`, `n_set_layers=1`), `NaiveConcatDecisionModel` stacks `n_state_layers + n_branch_layers + n_set_layers = 4` `StateEncoderBlock` layers using the same embedding width, FFN multiplier, and primitive scoring heads. Both models sit within 5% parameter count, verified by unit tests in `tests/test_permutation_invariance.py`.

## Tokenizer and zero-download constraint

To keep tests, demos, and CI runs offline and reproducible without fetching external weights, `DecisionTokenizer` builds a deterministic word-piece vocabulary from the `train` split only (frequency descending, lexicographical tie-break) plus ASCII character fallback tokens (`##c`) for unseen words. Snake-case, hyphenated, and camelCase identifiers are split into reusable subwords, and numbers longer than four digits are chunked to preserve prefix scale.

## Synthetic benchmark design

Each state bundle contains three typed queries sharing the same serialized state text: one `NoulQuery` (2 options), one `ChoiceQuery` (3 to 5 options sampled from a larger pool and shuffled), and one `ScoreQuery` (5 ordinal rubric levels). Ground-truth outcomes are sampled from explicit analytical posteriors `true_probs` so calibration metrics can report exact excess Brier score relative to the Bayes ceiling.

Regimes test different failure modes:

- `clean` states avoid overrides and conflicting signals.
- `compositional` states add negations, maintenance windows with unapproved changes, expired tokens, and field shuffling.
- `ambiguous` states introduce conflicting telemetry and flatter posteriors where overconfident predictions are penalized heavily by Brier score and NLL.
- `ood` states (`cloud_finops_audit`) introduce unseen domain names, field names, and option strings with no overlap in `train`.

## Credits

The typed decision primitive interface (`Noul`, `Choice`, `Score`) and prefill-only parallel query design draw inspiration from TypeSafe AI's Jev description. The architecture, tokenizer, synthetic benchmark, and evaluation harness in this repository are independent open-source code.
