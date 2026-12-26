"""Prefill-only permutation-invariant decision Transformer and naive concat baseline."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from pydantic import BaseModel, Field, model_validator
from torch import Tensor

from prefill_decision.model.attention import (
    BranchCrossAttentionBlock,
    RMSNorm,
    RotaryEmbedding,
    SetComparisonBlock,
    StateEncoderBlock,
    _masked_softmax,
)
from prefill_decision.schemas import QueryType
from prefill_decision.tokenizer import SPECIAL_TOKENS

QUERY_TYPE_TO_ID: dict[QueryType, int] = {
    "noul": 0,
    "choice": 1,
    "score": 2,
}
NUM_QUERY_TYPES: int = len(QUERY_TYPE_TO_ID)
_DEFAULT_OPT_TOKEN_ID: int = SPECIAL_TOKENS.index("<opt>")
_NOUL_SPECIAL_ID: int = SPECIAL_TOKENS.index("<noul>")
_SCORE_SPECIAL_ID: int = SPECIAL_TOKENS.index("<score>")


def _normalize_query_type_ids(query_type_ids: Tensor) -> Tensor:
    """Map canonical ``{0, 1, 2}`` or tokenizer IDs ``{7, 8, 9}`` to ``{0, 1, 2}``."""
    qids = query_type_ids.long()
    is_special = (qids >= _NOUL_SPECIAL_ID) & (qids <= _SCORE_SPECIAL_ID)
    normalized = torch.where(is_special, qids - _NOUL_SPECIAL_ID, qids)
    return normalized.clamp(min=0, max=NUM_QUERY_TYPES - 1)


def _init_transformer_weights(module: nn.Module, total_layers: int, pad_id: int) -> None:
    """Initialize linear/embedding weights with dimension-aware fan-in scaling."""
    resid_scale = 1.0 / math.sqrt(max(2 * total_layers, 1))
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            base_std = 1.0 / math.sqrt(max(mod.in_features, 1))
            std = base_std * resid_scale if name.endswith(("o_proj", "w_down")) else base_std
            nn.init.normal_(mod.weight, mean=0.0, std=std)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            std = 1.0 / math.sqrt(max(mod.embedding_dim, 1))
            nn.init.normal_(mod.weight, mean=0.0, std=std)
            if mod.padding_idx is not None and 0 <= pad_id < mod.num_embeddings:
                with torch.no_grad():
                    mod.weight[mod.padding_idx].zero_()


def _build_score_heads(d_model: int) -> nn.ModuleList:
    """Create one lightweight scoring head per decision primitive (noul, choice, score)."""
    hidden = max(d_model // 2, 16)
    return nn.ModuleList(
        [
            nn.Sequential(
                nn.Linear(d_model, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
            for _ in range(NUM_QUERY_TYPES)
        ]
    )


class PrefillDecisionConfig(BaseModel):
    """Hyperparameters for ``PrefillDecisionTransformer`` and parameter-matched baselines."""

    vocab_size: int = Field(gt=0)
    d_model: int = Field(default=160, gt=0)
    n_heads: int = Field(default=4, gt=0)
    n_state_layers: int = Field(default=2, ge=1)
    n_branch_layers: int = Field(default=2, ge=1)
    n_set_layers: int = Field(default=1, ge=0)
    ffn_mult: int = Field(default=3, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    max_seq_len: int = Field(default=512, gt=0)
    pad_id: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> PrefillDecisionConfig:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.pad_id >= self.vocab_size:
            raise ValueError(f"pad_id ({self.pad_id}) must be < vocab_size ({self.vocab_size})")
        return self


class PrefillDecisionTransformer(nn.Module):
    """Prefill-only permutation-invariant Decision LLM with Shared-Prefix Star Attention."""

    def __init__(self, config: PrefillDecisionConfig) -> None:
        super().__init__()
        self.config = config
        head_dim = config.d_model // config.n_heads
        ffn_hidden = config.d_model * config.ffn_mult

        self.token_embed = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.query_type_embed = nn.Embedding(NUM_QUERY_TYPES, config.d_model)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=config.max_seq_len)

        self.state_layers = nn.ModuleList(
            [
                StateEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ffn_hidden=ffn_hidden,
                    dropout=config.dropout,
                )
                for _ in range(config.n_state_layers)
            ]
        )
        self.state_norm = RMSNorm(config.d_model)

        self.branch_layers = nn.ModuleList(
            [
                BranchCrossAttentionBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ffn_hidden=ffn_hidden,
                    dropout=config.dropout,
                )
                for _ in range(config.n_branch_layers)
            ]
        )

        self.opt_pool_proj = nn.Linear(config.d_model, 1, bias=False)
        self.opt_pool_norm = RMSNorm(config.d_model)

        self.set_layers = nn.ModuleList(
            [
                SetComparisonBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ffn_hidden=ffn_hidden,
                    dropout=config.dropout,
                )
                for _ in range(config.n_set_layers)
            ]
        )

        self.final_norm = RMSNorm(config.d_model)
        self.score_heads = _build_score_heads(config.d_model)

        total_layers = config.n_state_layers + config.n_branch_layers + config.n_set_layers
        _init_transformer_weights(self, total_layers=total_layers, pad_id=config.pad_id)

    def encode_state(self, state_ids: Tensor, state_mask: Tensor) -> Tensor:
        """Encode shared state tokens ``[B, S]`` once into contextualized ``[B, S, D]``."""
        mask_bool = state_mask.bool()
        h = self.embed_dropout(self.token_embed(state_ids))
        h = h * mask_bool.unsqueeze(-1).to(dtype=h.dtype)
        for layer in self.state_layers:
            h = layer(h, mask_bool, self.rope)
        h = self.state_norm(h)
        out: Tensor = h * mask_bool.unsqueeze(-1).to(dtype=h.dtype)
        return out

    def score_from_encoded_state(
        self,
        state_hidden: Tensor,
        state_mask: Tensor,
        query_ids: Tensor,
        query_mask: Tensor,
        option_ids: Tensor,
        option_mask: Tensor,
        valid_options: Tensor,
        query_type_ids: Tensor,
    ) -> Tensor:
        """Score options using cached ``state_hidden`` via Star Attention + SetComparison.

        Supports ``state_hidden`` of shape ``[B, S, D]`` or ``[1, S, D]`` (broadcast across ``B``
        parallel queries with state KV projected once per branch layer).
        Returns logits of shape ``[B, N_max]`` with ``-1e9`` on invalid options.
        """
        bsz, n_opts, _ = option_ids.shape
        qtype_ids = _normalize_query_type_ids(query_type_ids)
        query_mask_bool = query_mask.bool()
        option_mask_bool = option_mask.bool()
        valid_bool = valid_options.bool()

        query_h = self.token_embed(query_ids) + self.query_type_embed(qtype_ids).unsqueeze(1)
        query_h = self.embed_dropout(query_h) * query_mask_bool.unsqueeze(-1).to(
            dtype=state_hidden.dtype
        )

        option_h = self.embed_dropout(self.token_embed(option_ids))
        option_h = option_h * option_mask_bool.unsqueeze(-1).to(dtype=option_h.dtype)

        for branch_layer in self.branch_layers:
            assert isinstance(branch_layer, BranchCrossAttentionBlock)
            state_kv = branch_layer.compute_state_kv(state_hidden, self.rope)
            query_h, option_h = branch_layer(
                state_hidden=state_hidden,
                state_mask=state_mask,
                query_hidden=query_h,
                query_mask=query_mask_bool,
                option_hidden=option_h,
                option_mask=option_mask_bool,
                rope=self.rope,
                state_kv=state_kv,
            )

        # Permutation-equivariant per-option pooling (masked attention + masked mean).
        pool_scores = self.opt_pool_proj(option_h).squeeze(-1)  # [B, N, O]
        pool_weights = _masked_softmax(pool_scores, option_mask_bool)  # [B, N, O]
        attn_pool = (pool_weights.unsqueeze(-1) * option_h).sum(dim=-2)  # [B, N, D]

        opt_token_counts = (
            option_mask_bool.sum(dim=-1, keepdim=True).clamp(min=1).to(option_h.dtype)
        )
        mean_pool = (option_h * option_mask_bool.unsqueeze(-1).to(option_h.dtype)).sum(
            dim=-2
        ) / opt_token_counts

        opt_repr = self.opt_pool_norm(0.5 * (attn_pool + mean_pool))
        opt_repr = opt_repr * valid_bool.unsqueeze(-1).to(dtype=opt_repr.dtype)

        # Position-free SetComparison across pooled option vectors.
        for set_layer in self.set_layers:
            opt_repr = set_layer(opt_repr, valid_bool)

        opt_repr = self.final_norm(opt_repr)

        # Primitive-conditioned scoring head (noul / choice / score).
        all_head_logits = torch.cat([head(opt_repr) for head in self.score_heads], dim=-1)
        gather_idx = qtype_ids[:, None, None].expand(bsz, n_opts, 1)
        logits = all_head_logits.gather(dim=-1, index=gather_idx).squeeze(-1)
        return logits.masked_fill(~valid_bool, -1e9)

    def forward(
        self,
        state_ids: Tensor,
        state_mask: Tensor,
        query_ids: Tensor,
        query_mask: Tensor,
        option_ids: Tensor,
        option_mask: Tensor,
        valid_options: Tensor,
        query_type_ids: Tensor,
    ) -> Tensor:
        """Full prefill-only decision pass: encode state, then score options."""
        state_hidden = self.encode_state(state_ids, state_mask)
        return self.score_from_encoded_state(
            state_hidden=state_hidden,
            state_mask=state_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            option_ids=option_ids,
            option_mask=option_mask,
            valid_options=valid_options,
            query_type_ids=query_type_ids,
        )

    def forward_parallel_queries(
        self,
        state_ids_1d: Tensor,
        query_ids_list: list[Tensor],
        option_ids_list: list[list[Tensor]],
        query_type_ids: list[int],
    ) -> list[Tensor]:
        """Encode one shared state ONCE and score ``K`` queries in a single vectorized pass."""
        n_queries = len(query_ids_list)
        if n_queries == 0:
            return []
        if len(option_ids_list) != n_queries or len(query_type_ids) != n_queries:
            raise ValueError(
                "query_ids_list, option_ids_list, and query_type_ids must have the same length"
            )

        device = state_ids_1d.device
        pad_id = self.config.pad_id

        state_1d = state_ids_1d.squeeze(0) if state_ids_1d.ndim == 2 else state_ids_1d
        state_ids = state_1d.to(dtype=torch.long).unsqueeze(0)  # [1, S]
        state_mask = state_ids.ne(pad_id)  # [1, S]
        if not bool(state_mask.any().item()):
            state_mask = torch.ones_like(state_ids, dtype=torch.bool)

        # Prefill shared state exactly ONCE.
        state_hidden = self.encode_state(state_ids, state_mask)  # [1, S, D]

        q_max = max((int(q.numel()) for q in query_ids_list), default=1)
        q_max = max(q_max, 1)
        n_max = max((len(opts) for opts in option_ids_list), default=1)
        o_max = max(
            (int(opt.numel()) for opts in option_ids_list for opt in opts),
            default=1,
        )
        o_max = max(o_max, 1)

        query_ids_batch = torch.full((n_queries, q_max), pad_id, dtype=torch.long, device=device)
        query_mask_batch = torch.zeros((n_queries, q_max), dtype=torch.bool, device=device)

        option_ids_batch = torch.full(
            (n_queries, n_max, o_max), pad_id, dtype=torch.long, device=device
        )
        option_mask_batch = torch.zeros((n_queries, n_max, o_max), dtype=torch.bool, device=device)
        valid_options_batch = torch.zeros((n_queries, n_max), dtype=torch.bool, device=device)

        for k, (q_toks, opts) in enumerate(zip(query_ids_list, option_ids_list, strict=True)):
            q_len = int(q_toks.numel())
            if q_len > 0:
                q_t = q_toks.to(device=device, dtype=torch.long)
                query_ids_batch[k, :q_len] = q_t
                query_mask_batch[k, :q_len] = q_t.ne(pad_id)
            for j, opt_toks in enumerate(opts):
                valid_options_batch[k, j] = True
                o_len = int(opt_toks.numel())
                if o_len > 0:
                    o_t = opt_toks.to(device=device, dtype=torch.long)
                    option_ids_batch[k, j, :o_len] = o_t
                    option_mask_batch[k, j, :o_len] = o_t.ne(pad_id)

        qtype_tensor = torch.tensor(query_type_ids, dtype=torch.long, device=device)
        logits_batch = self.score_from_encoded_state(
            state_hidden=state_hidden,
            state_mask=state_mask,
            query_ids=query_ids_batch,
            query_mask=query_mask_batch,
            option_ids=option_ids_batch,
            option_mask=option_mask_batch,
            valid_options=valid_options_batch,
            query_type_ids=qtype_tensor,
        )
        return [logits_batch[k, : len(option_ids_list[k])] for k in range(n_queries)]

    def count_parameters(self) -> int:
        """Return total number of model parameters."""
        return sum(p.numel() for p in self.parameters())


class NaiveConcatDecisionModel(nn.Module):
    """Parameter-matched baseline concatenating ``[state, query, <opt> opt_0, ...]``.

    Uses sequential RoPE positions ``[0, 1, ..., L-1]`` over the full concatenated sequence,
    runs standard bidirectional Transformer layers, and scores each option from its ``<opt>``
    marker hidden state. Implements the same ``forward`` interface as
    ``PrefillDecisionTransformer``.
    """

    def __init__(
        self,
        config: PrefillDecisionConfig,
        opt_token_id: int = _DEFAULT_OPT_TOKEN_ID,
    ) -> None:
        super().__init__()
        self.config = config
        self.opt_token_id = opt_token_id
        head_dim = config.d_model // config.n_heads
        ffn_hidden = config.d_model * config.ffn_mult
        n_layers = config.n_state_layers + config.n_branch_layers + config.n_set_layers

        self.token_embed = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.query_type_embed = nn.Embedding(NUM_QUERY_TYPES, config.d_model)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=config.max_seq_len)

        self.layers = nn.ModuleList(
            [
                StateEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ffn_hidden=ffn_hidden,
                    dropout=config.dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.score_heads = _build_score_heads(config.d_model)

        _init_transformer_weights(self, total_layers=n_layers, pad_id=config.pad_id)

    def forward(
        self,
        state_ids: Tensor,
        state_mask: Tensor,
        query_ids: Tensor,
        query_mask: Tensor,
        option_ids: Tensor,
        option_mask: Tensor,
        valid_options: Tensor,
        query_type_ids: Tensor,
    ) -> Tensor:
        """Linearly concatenate state, query, and options with sequential RoPE positions."""
        bsz, n_opts, _ = option_ids.shape
        device = state_ids.device
        pad_id = self.config.pad_id

        state_mask_bool = state_mask.bool()
        query_mask_bool = query_mask.bool()
        option_mask_bool = option_mask.bool()
        valid_bool = valid_options.bool()
        qtype_ids = _normalize_query_type_ids(query_type_ids)

        marker_tok = torch.tensor([self.opt_token_id], dtype=torch.long, device=device)
        packed_seqs: list[Tensor] = []
        opt_marker_pos = torch.zeros((bsz, n_opts), dtype=torch.long, device=device)

        for b in range(bsz):
            chunks: list[Tensor] = []
            s_toks = state_ids[b][state_mask_bool[b]]
            q_toks = query_ids[b][query_mask_bool[b]]
            if s_toks.numel() > 0:
                chunks.append(s_toks)
            if q_toks.numel() > 0:
                chunks.append(q_toks)
            cursor = int(s_toks.numel() + q_toks.numel())

            for j in range(n_opts):
                if bool(valid_bool[b, j].item()):
                    opt_marker_pos[b, j] = cursor
                    chunks.append(marker_tok)
                    o_toks = option_ids[b, j][option_mask_bool[b, j]]
                    if o_toks.numel() > 0:
                        chunks.append(o_toks)
                    cursor += 1 + int(o_toks.numel())

            if chunks:
                packed_seqs.append(torch.cat(chunks, dim=0))
            else:
                packed_seqs.append(marker_tok)

        max_len = max(int(seq.numel()) for seq in packed_seqs)
        concat_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        concat_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        for b, seq in enumerate(packed_seqs):
            seq_len = int(seq.numel())
            concat_ids[b, :seq_len] = seq
            concat_mask[b, :seq_len] = True

        h = self.token_embed(concat_ids) + self.query_type_embed(qtype_ids).unsqueeze(1)
        h = self.embed_dropout(h) * concat_mask.unsqueeze(-1).to(dtype=h.dtype)

        pos_ids = torch.arange(max_len, device=device, dtype=torch.long)
        for layer in self.layers:
            h = layer(h, concat_mask, self.rope, position_ids=pos_ids)
        h = self.final_norm(h)

        gather_pos = opt_marker_pos.unsqueeze(-1).expand(bsz, n_opts, self.config.d_model)
        opt_repr = h.gather(dim=1, index=gather_pos)

        all_head_logits = torch.cat([head(opt_repr) for head in self.score_heads], dim=-1)
        gather_head = qtype_ids[:, None, None].expand(bsz, n_opts, 1)
        logits = all_head_logits.gather(dim=-1, index=gather_head).squeeze(-1)
        return logits.masked_fill(~valid_bool, -1e9)

    def count_parameters(self) -> int:
        """Return total number of model parameters."""
        return sum(p.numel() for p in self.parameters())
