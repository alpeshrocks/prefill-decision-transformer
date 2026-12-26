"""PyTorch Dataset and batch collation for typed variable-arity decision queries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from prefill_decision.schemas import DecisionExample, QueryType, RegimeName
from prefill_decision.tokenizer import DecisionTokenizer

QUERY_TYPE_TO_ID: dict[QueryType, int] = {
    "noul": 0,
    "choice": 1,
    "score": 2,
}
ID_TO_QUERY_TYPE: dict[int, QueryType] = {v: k for k, v in QUERY_TYPE_TO_ID.items()}


@dataclass(slots=True)
class EncodedDecisionSample:
    """Tokenized single decision example prior to batch padding."""

    example_id: str
    query_type: QueryType
    state_ids: list[int]
    query_ids: list[int]
    option_ids: list[list[int]]
    label: int
    true_probs: list[float]
    regime: RegimeName
    num_options: int


@dataclass(slots=True)
class CollatedDecisionBatch:
    """Padded PyTorch batch of variable-length states, queries, and variable-arity options."""

    state_ids: torch.Tensor
    state_mask: torch.Tensor
    query_ids: torch.Tensor
    query_mask: torch.Tensor
    option_ids: torch.Tensor
    option_mask: torch.Tensor
    valid_options: torch.Tensor
    query_type_ids: torch.Tensor
    labels: torch.Tensor
    true_probs: torch.Tensor
    example_ids: list[str]

    def to(self, device: torch.device | str) -> CollatedDecisionBatch:
        """Move all batch tensors to the target device."""
        return CollatedDecisionBatch(
            state_ids=self.state_ids.to(device),
            state_mask=self.state_mask.to(device),
            query_ids=self.query_ids.to(device),
            query_mask=self.query_mask.to(device),
            option_ids=self.option_ids.to(device),
            option_mask=self.option_mask.to(device),
            valid_options=self.valid_options.to(device),
            query_type_ids=self.query_type_ids.to(device),
            labels=self.labels.to(device),
            true_probs=self.true_probs.to(device),
            example_ids=self.example_ids,
        )


def encode_example(
    example: DecisionExample,
    tokenizer: DecisionTokenizer,
    max_state_len: int = 192,
    max_query_len: int = 48,
    max_option_len: int = 24,
) -> EncodedDecisionSample:
    """Encode a DecisionExample into token IDs for state, query, and each candidate option."""
    state_ids = tokenizer.encode(
        example.state_text,
        max_length=max_state_len,
        add_special="<state>",
    )
    query_ids = tokenizer.encode(
        example.query.prompt,
        max_length=max_query_len,
        add_special=f"<{example.query.query_type}>",
    )
    option_texts = example.query.option_texts()
    option_ids = [
        tokenizer.encode(opt_text, max_length=max_option_len, add_special="<opt>")
        for opt_text in option_texts
    ]
    return EncodedDecisionSample(
        example_id=example.example_id,
        query_type=example.query.query_type,
        state_ids=state_ids,
        query_ids=query_ids,
        option_ids=option_ids,
        label=example.label,
        true_probs=list(example.true_probs),
        regime=example.regime,
        num_options=len(option_texts),
    )


class DecisionDataset(Dataset[EncodedDecisionSample]):
    """PyTorch Dataset yielding tokenized EncodedDecisionSample instances."""

    def __init__(
        self,
        examples: Sequence[DecisionExample],
        tokenizer: DecisionTokenizer,
        *,
        max_state_len: int = 192,
        max_query_len: int = 48,
        max_option_len: int = 24,
        pre_encode: bool = True,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_state_len = max_state_len
        self.max_query_len = max_query_len
        self.max_option_len = max_option_len
        self._encoded: list[EncodedDecisionSample] | None = (
            [
                encode_example(
                    ex,
                    tokenizer,
                    max_state_len=max_state_len,
                    max_query_len=max_query_len,
                    max_option_len=max_option_len,
                )
                for ex in self.examples
            ]
            if pre_encode
            else None
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EncodedDecisionSample:
        if self._encoded is not None:
            return self._encoded[index]
        return encode_example(
            self.examples[index],
            self.tokenizer,
            max_state_len=self.max_state_len,
            max_query_len=self.max_query_len,
            max_option_len=self.max_option_len,
        )


def collate_decision_batch(
    samples: Sequence[EncodedDecisionSample],
    pad_id: int = 0,
) -> CollatedDecisionBatch:
    """Collate variable-length and variable-arity EncodedDecisionSamples into dense tensors."""
    if not samples:
        raise ValueError("Cannot collate an empty sequence of EncodedDecisionSample")

    batch_size = len(samples)
    max_s = max(len(s.state_ids) for s in samples)
    max_q = max(len(s.query_ids) for s in samples)
    n_max = max(s.num_options for s in samples)
    max_o = max(len(opt) for s in samples for opt in s.option_ids)

    state_ids = torch.full((batch_size, max_s), pad_id, dtype=torch.long)
    state_mask = torch.zeros((batch_size, max_s), dtype=torch.bool)
    query_ids = torch.full((batch_size, max_q), pad_id, dtype=torch.long)
    query_mask = torch.zeros((batch_size, max_q), dtype=torch.bool)
    option_ids = torch.full((batch_size, n_max, max_o), pad_id, dtype=torch.long)
    option_mask = torch.zeros((batch_size, n_max, max_o), dtype=torch.bool)
    valid_options = torch.zeros((batch_size, n_max), dtype=torch.bool)
    query_type_ids = torch.zeros((batch_size,), dtype=torch.long)
    labels = torch.zeros((batch_size,), dtype=torch.long)
    true_probs = torch.zeros((batch_size, n_max), dtype=torch.float32)
    example_ids: list[str] = []

    for i, sample in enumerate(samples):
        s_len = len(sample.state_ids)
        state_ids[i, :s_len] = torch.tensor(sample.state_ids, dtype=torch.long)
        state_mask[i, :s_len] = True

        q_len = len(sample.query_ids)
        query_ids[i, :q_len] = torch.tensor(sample.query_ids, dtype=torch.long)
        query_mask[i, :q_len] = True

        for j, opt_toks in enumerate(sample.option_ids):
            o_len = len(opt_toks)
            option_ids[i, j, :o_len] = torch.tensor(opt_toks, dtype=torch.long)
            option_mask[i, j, :o_len] = True
            valid_options[i, j] = True

        query_type_ids[i] = QUERY_TYPE_TO_ID[sample.query_type]
        labels[i] = sample.label
        true_probs[i, : sample.num_options] = torch.tensor(sample.true_probs, dtype=torch.float32)
        example_ids.append(sample.example_id)

    return CollatedDecisionBatch(
        state_ids=state_ids,
        state_mask=state_mask,
        query_ids=query_ids,
        query_mask=query_mask,
        option_ids=option_ids,
        option_mask=option_mask,
        valid_options=valid_options,
        query_type_ids=query_type_ids,
        labels=labels,
        true_probs=true_probs,
        example_ids=example_ids,
    )
