"""TF-IDF + regularized LogisticRegression Bag-of-Words baseline for decision queries."""

from __future__ import annotations

import inspect
import math
import re
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from prefill_decision.schemas import DecisionExample, QueryType

_SPLIT_RE = re.compile(r"[_\-/|:=]+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    """Expand snake_case and punctuation delimiters into whitespace-separated tokens."""
    expanded = _SPLIT_RE.sub(" ", text.lower())
    return " ".join(_TOKEN_RE.findall(expanded))


def _format_context(example: DecisionExample) -> str:
    return _normalize_text(f"{example.state_text} {example.query.prompt}")


def _softmax_array(logits: NDArray[np.float64]) -> list[float]:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if total <= 0.0 or not math.isfinite(total):
        n = len(logits)
        return [1.0 / n for _ in range(n)]
    probs = exps / total
    return [float(p) for p in probs]


def _make_logistic_regression(*, c: float, max_iter: int, seed: int) -> LogisticRegression:
    """Create a LogisticRegression compatible with both sklearn <1.10 (C) and >=1.10 (alpha)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / c, max_iter=max_iter, random_state=seed)
    return LogisticRegression(C=c, max_iter=max_iter, random_state=seed)


def _split_whitespace(text: str) -> list[str]:
    return text.split()


class _PrimitiveModel:
    """Single-primitive TF-IDF + LogisticRegression classifier indexed by option label string."""

    def __init__(self, *, c: float, max_features: int, seed: int) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            lowercase=False,
            tokenizer=_split_whitespace,
            token_pattern=None,
        )
        self.clf: LogisticRegression | None = None
        self.single_class: str | None = None
        self.class_to_idx: dict[str, int] = {}
        self.c = c
        self.seed = seed

    def fit(self, contexts: Sequence[str], target_labels: Sequence[str]) -> _PrimitiveModel:
        if not contexts:
            return self
        unique_classes = sorted(set(target_labels))
        if len(unique_classes) == 1:
            self.single_class = unique_classes[0]
            self.class_to_idx = {self.single_class: 0}
            return self

        x_mat = self.vectorizer.fit_transform(contexts)
        clf = _make_logistic_regression(c=self.c, max_iter=1000, seed=self.seed)
        if len(unique_classes) >= len(contexts) / 2:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="The number of unique classes is greater than 50%.*",
                    category=UserWarning,
                )
                clf.fit(x_mat, list(target_labels))
        else:
            clf.fit(x_mat, list(target_labels))
        self.clf = clf
        self.class_to_idx = {str(label): idx for idx, label in enumerate(clf.classes_)}
        return self

    def predict_subset_proba(
        self,
        contexts: Sequence[str],
        option_lists: Sequence[list[str]],
    ) -> list[list[float] | None]:
        """Return normalized probabilities over each example's options, or None if any unseen."""
        if not contexts:
            return []

        if self.clf is None:
            results: list[list[float] | None] = []
            for opts in option_lists:
                if self.single_class is not None and self.single_class in opts:
                    raw = np.array(
                        [2.0 if opt == self.single_class else 0.0 for opt in opts],
                        dtype=np.float64,
                    )
                    results.append(_softmax_array(raw))
                else:
                    results.append(None)
            return results

        x_mat = self.vectorizer.transform(contexts)
        full_probs = np.asarray(self.clf.predict_proba(x_mat), dtype=np.float64)

        outputs: list[list[float] | None] = []
        for row_idx, opts in enumerate(option_lists):
            if any(opt not in self.class_to_idx for opt in opts):
                outputs.append(None)
                continue
            subset = np.array(
                [max(float(full_probs[row_idx, self.class_to_idx[opt]]), 1e-12) for opt in opts],
                dtype=np.float64,
            )
            subset_sum = float(np.sum(subset))
            outputs.append([float(p / subset_sum) for p in subset])
        return outputs


class BowDecisionBaseline:
    """TF-IDF (1-2 gram) + regularized LogisticRegression baseline for all decision primitives.

    Uses per-primitive TF-IDF + LogisticRegression indexed by canonical option text so that
    variable-arity ChoiceQuery examples are scored cleanly with strict permutation invariance,
    plus a pairwise lexical TF-IDF + LogisticRegression fallback for unseen OOD options.
    """

    def __init__(
        self,
        *,
        c: float = 1.5,
        max_features: int = 8000,
        seed: int = 42,
    ) -> None:
        self.c = c
        self.max_features = max_features
        self.seed = seed
        self._models: dict[QueryType, _PrimitiveModel] = {}
        self._pair_vectorizer: TfidfVectorizer | None = None
        self._pair_clf: LogisticRegression | None = None
        self._is_fitted = False

    def _build_pairwise_feature_matrix(
        self,
        examples: Sequence[DecisionExample],
    ) -> tuple[NDArray[np.float64], list[int]]:
        """Compute pairwise lexical interaction features in a single vectorized TF-IDF pass."""
        assert self._pair_vectorizer is not None
        ctx_texts: list[str] = []
        qry_texts: list[str] = []
        opt_texts: list[str] = []
        ctx_token_sets: list[set[str]] = []
        opt_token_sets: list[set[str]] = []
        pair_labels: list[int] = []

        for ex in examples:
            state_norm = _normalize_text(ex.state_text)
            query_norm = _normalize_text(ex.query.prompt)
            ctx_norm = f"{state_norm} {query_norm}"
            ctx_tokens = set(state_norm.split()) | set(query_norm.split())
            for opt_idx, opt in enumerate(ex.query.option_texts()):
                opt_norm = _normalize_text(opt)
                ctx_texts.append(ctx_norm)
                qry_texts.append(query_norm)
                opt_texts.append(opt_norm)
                ctx_token_sets.append(ctx_tokens)
                opt_token_sets.append(set(opt_norm.split()))
                pair_labels.append(1 if opt_idx == ex.label else 0)

        ctx_mat: Any = self._pair_vectorizer.transform(ctx_texts)
        qry_mat: Any = self._pair_vectorizer.transform(qry_texts)
        opt_mat: Any = self._pair_vectorizer.transform(opt_texts)

        cos_ctx = np.asarray(ctx_mat.multiply(opt_mat).sum(axis=1), dtype=np.float64).reshape(-1)
        cos_qry = np.asarray(qry_mat.multiply(opt_mat).sum(axis=1), dtype=np.float64).reshape(-1)

        n_rows = len(opt_texts)
        feats = np.zeros((n_rows, 5), dtype=np.float64)
        feats[:, 0] = cos_ctx
        feats[:, 1] = cos_qry
        for row_idx in range(n_rows):
            c_toks = ctx_token_sets[row_idx]
            o_toks = opt_token_sets[row_idx]
            overlap = len(c_toks & o_toks)
            feats[row_idx, 2] = overlap / max(len(o_toks), 1)
            feats[row_idx, 3] = overlap / max(len(c_toks | o_toks), 1)
            feats[row_idx, 4] = math.log1p(len(o_toks))
        return feats, pair_labels

    def fit(self, train_examples: Sequence[DecisionExample]) -> BowDecisionBaseline:
        """Fit per-primitive TF-IDF + LogisticRegression models and pairwise OOD fallback."""
        if not train_examples:
            raise ValueError("train_examples must not be empty")

        grouped_contexts: dict[QueryType, list[str]] = {"noul": [], "choice": [], "score": []}
        grouped_targets: dict[QueryType, list[str]] = {"noul": [], "choice": [], "score": []}

        pair_corpus: list[str] = []
        for ex in train_examples:
            ctx = _format_context(ex)
            opts = ex.query.option_texts()
            grouped_contexts[ex.query.query_type].append(ctx)
            grouped_targets[ex.query.query_type].append(opts[ex.label])
            pair_corpus.append(ctx)
            pair_corpus.extend(_normalize_text(opt) for opt in opts)

        self._models = {}
        for qtype in ("noul", "choice", "score"):
            qt: QueryType = qtype
            model = _PrimitiveModel(c=self.c, max_features=self.max_features, seed=self.seed)
            model.fit(grouped_contexts[qt], grouped_targets[qt])
            self._models[qt] = model

        # Fit pairwise lexical fallback scorer for unseen OOD option strings.
        self._pair_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=min(4000, self.max_features),
            sublinear_tf=True,
            lowercase=False,
            tokenizer=_split_whitespace,
            token_pattern=None,
        )
        self._pair_vectorizer.fit(pair_corpus)

        pair_x, pair_y = self._build_pairwise_feature_matrix(train_examples)
        if len(set(pair_y)) >= 2:
            pair_clf = _make_logistic_regression(c=1.0, max_iter=500, seed=self.seed)
            pair_clf.fit(pair_x, np.asarray(pair_y, dtype=np.int64))
            self._pair_clf = pair_clf
        else:
            self._pair_clf = None

        self._is_fitted = True
        return self

    def _predict_pairwise_fallback(self, example: DecisionExample) -> list[float]:
        opts = example.query.option_texts()
        if self._pair_vectorizer is None or self._pair_clf is None:
            return [1.0 / len(opts) for _ in opts]

        feats, _ = self._build_pairwise_feature_matrix([example])
        scores = np.asarray(self._pair_clf.decision_function(feats), dtype=np.float64).reshape(-1)
        return _softmax_array(scores)

    def predict_proba(self, examples: Sequence[DecisionExample]) -> list[list[float]]:
        """Predict valid probability distributions over each example's candidate options."""
        if not self._is_fitted:
            raise RuntimeError("BowDecisionBaseline must be fitted before calling predict_proba")
        if not examples:
            return []

        results: list[list[float] | None] = [None] * len(examples)
        by_type: dict[QueryType, list[int]] = {"noul": [], "choice": [], "score": []}
        for idx, ex in enumerate(examples):
            by_type[ex.query.query_type].append(idx)

        for qtype, indices in by_type.items():
            if not indices:
                continue
            model = self._models.get(qtype)
            if model is None:
                continue
            contexts = [_format_context(examples[i]) for i in indices]
            opt_lists = [examples[i].query.option_texts() for i in indices]
            preds = model.predict_subset_proba(contexts, opt_lists)
            for idx, pred in zip(indices, preds, strict=True):
                results[idx] = pred

        final_probs: list[list[float]] = []
        for idx, pred in enumerate(results):
            if pred is not None:
                final_probs.append(pred)
            else:
                final_probs.append(self._predict_pairwise_fallback(examples[idx]))
        return final_probs
