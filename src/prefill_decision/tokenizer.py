"""Deterministic zero-download tokenizer for structured operational states and queries."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<state>",
    "<query>",
    "<opt>",
    "<noul>",
    "<choice>",
    "<score>",
    "<sep>",
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'\-]*|[0-9]+(?:\.[0-9]+)?|[{}()\[\]:;,=<>!/?+\-*@#.|]")


def _split_word_with_subwords(token: str) -> list[str]:
    """Break snake_case, hyphenated, and camelCase identifiers into reusable pieces."""
    if len(token) <= 2:
        return [token.lower()]
    parts = re.split(r"([_\-])", token)
    out: list[str] = []
    for part in parts:
        if not part or part in {"_", "-"}:
            continue
        sub = re.sub(r"([a-z])([A-Z])", r"\1 \2", part).lower().split()
        out.extend(sub)
    return out if out else [token.lower()]


def pretokenize(text: str) -> list[str]:
    """Deterministically tokenize structured JSON or text into semantic word pieces."""
    raw = _TOKEN_RE.findall(text)
    tokens: list[str] = []
    for tok in raw:
        if tok[0].isalpha() or tok[0] == "_":
            tokens.extend(_split_word_with_subwords(tok))
        elif tok[0].isdigit():
            if "." in tok:
                left, right = tok.split(".", 1)
                tokens.extend([left, ".", right[:2]])
            elif len(tok) > 4:
                tokens.extend([tok[:2], tok[2:4], tok[4:]])
            else:
                tokens.append(tok)
        else:
            tokens.append(tok)
    return tokens


class DecisionTokenizer:
    """Compact deterministic word-piece plus character-fallback tokenizer."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        if vocab is None:
            self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        else:
            self.token_to_id = dict(vocab)
        self.id_to_token: dict[int, str] = {v: k for k, v in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def state_id(self) -> int:
        return self.token_to_id["<state>"]

    @property
    def query_id(self) -> int:
        return self.token_to_id["<query>"]

    @property
    def opt_id(self) -> int:
        return self.token_to_id["<opt>"]

    @property
    def sep_id(self) -> int:
        return self.token_to_id["<sep>"]

    def query_type_id(self, query_type: str) -> int:
        key = f"<{query_type}>"
        return self.token_to_id.get(key, self.query_id)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit(
        cls,
        texts: list[str],
        max_vocab_size: int = 4096,
        min_freq: int = 1,
    ) -> DecisionTokenizer:
        """Build vocabulary deterministically from a corpus."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(pretokenize(text))

        vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        for code in range(32, 127):
            ch = f"##{chr(code)}"
            if ch not in vocab:
                vocab[ch] = len(vocab)

        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for tok, freq in ordered:
            if freq < min_freq:
                continue
            if len(vocab) >= max_vocab_size:
                break
            if tok not in vocab:
                vocab[tok] = len(vocab)
        return cls(vocab)

    def encode(
        self,
        text: str,
        *,
        max_length: int | None = None,
        add_special: str | None = None,
    ) -> list[int]:
        """Encode text into token IDs with character-level fallback for unseen words."""
        ids: list[int] = []
        if add_special is not None and add_special in self.token_to_id:
            ids.append(self.token_to_id[add_special])

        for tok in pretokenize(text):
            tid = self.token_to_id.get(tok)
            if tid is not None:
                ids.append(tid)
            else:
                chars = [self.token_to_id.get(f"##{c}", self.unk_id) for c in tok[:8]]
                ids.extend(chars if chars else [self.unk_id])

        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back to readable text."""
        pieces: list[str] = []
        for idx in ids:
            tok = self.id_to_token.get(idx, "<unk>")
            if tok == "<pad>":
                continue
            pieces.append(tok[2:] if tok.startswith("##") else tok)
        return " ".join(pieces)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab": self.token_to_id}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DecisionTokenizer:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(vocab=dict(payload["vocab"]))
