"""Synthetic decision benchmark generation and PyTorch dataset utilities."""

from prefill_decision.data.dataset import (
    ID_TO_QUERY_TYPE,
    QUERY_TYPE_TO_ID,
    CollatedDecisionBatch,
    DecisionDataset,
    EncodedDecisionSample,
    collate_decision_batch,
    encode_example,
)
from prefill_decision.data.generator import (
    DatasetConfig,
    flatten_bundles,
    generate_splits,
    load_splits,
    permute_choice_example,
    save_splits,
)

__all__ = [
    "ID_TO_QUERY_TYPE",
    "QUERY_TYPE_TO_ID",
    "CollatedDecisionBatch",
    "DatasetConfig",
    "DecisionDataset",
    "EncodedDecisionSample",
    "collate_decision_batch",
    "encode_example",
    "flatten_bundles",
    "generate_splits",
    "load_splits",
    "permute_choice_example",
    "save_splits",
]
