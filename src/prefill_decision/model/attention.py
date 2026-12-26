"""Attention primitives, RoPE with explicit positions, and Star-Attention blocks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dimension by swapping halves with a sign flip."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary positional embeddings to query/key tensor ``x``.

    Supports flexible broadcasting of ``cos`` and ``sin`` against ``x``:
    - ``x``: ``[..., H, L, Dh]``
    - ``cos``, ``sin``: ``[L, Dh]``, ``[B, L, Dh]``, or already broadcast-aligned to ``x``.
    """
    while cos.ndim < x.ndim:
        if cos.ndim == x.ndim - 1:
            # Insert head axis right before sequence axis: [..., L, Dh] -> [..., 1, L, Dh]
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)
        else:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
    cos = cos.to(dtype=x.dtype, device=x.device)
    sin = sin.to(dtype=x.dtype, device=x.device)
    return (x * cos) + (_rotate_half(x) * sin)


def _masked_softmax(scores: Tensor, key_mask: Tensor) -> Tensor:
    """Numerically stable float32 softmax that handles all-masked rows without NaNs."""
    scores_f32 = scores.float()
    mask = key_mask.bool()
    any_valid = mask.any(dim=-1, keepdim=True)
    safe_mask = mask | ~any_valid
    scores_f32 = scores_f32.masked_fill(~safe_mask, -1e9)
    probs = torch.softmax(scores_f32, dim=-1)
    probs = probs * any_valid.float()
    return probs.to(dtype=scores.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding supporting arbitrary explicit ``position_ids`` tensors."""

    inv_freq: Tensor
    cos_cached: Tensor
    sin_cached: Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 512,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        device = self.inv_freq.device
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(cos, sin)`` with shape ``(*position_ids.shape, head_dim)``."""
        pos = position_ids.to(device=self.inv_freq.device, dtype=torch.long).clamp(min=0)
        if pos.numel() == 0:
            empty_shape = (*pos.shape, self.head_dim)
            empty = torch.empty(empty_shape, device=self.inv_freq.device, dtype=torch.float32)
            return empty, empty
        needed = int(pos.max().item()) + 1
        if needed > self.cos_cached.shape[0]:
            self._build_cache(max(needed, self.cos_cached.shape[0] * 2))
        return self.cos_cached[pos], self.sin_cached[pos]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """Gated feed-forward block using SiLU (SwiGLU)."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        out: Tensor = self.dropout(self.w_down(gated))
        return out


class StateEncoderBlock(nn.Module):
    """Bidirectional Transformer block over shared state tokens with RoPE (pos = 0..S-1)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, dropout=dropout)

    def forward(
        self,
        x: Tensor,
        state_mask: Tensor,
        rope: RotaryEmbedding,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Apply bidirectional RoPE self-attention and SwiGLU FFN to ``x`` ``[B, S, D]``."""
        bsz, seq_len, _ = x.shape
        mask_bool = state_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=x.device, dtype=torch.long)

        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = rope(position_ids)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = _masked_softmax(scores, mask_bool[:, None, None, :])
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.resid_dropout(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        result: Tensor = x * mask_bool.unsqueeze(-1).to(dtype=x.dtype)
        return result


class BranchCrossAttentionBlock(nn.Module):
    """Shared-Prefix Star Attention block over ``(state, query, option_j)`` branches.

    - Shared state KV is computed once at RoPE positions ``0..S-1`` and broadcast across
      parallel queries and across all option branches.
    - Query tokens attend to ``[state, query]`` at RoPE positions ``s_len..s_len+Q-1``.
    - Each option branch ``j`` attends strictly to ``[state, query, opt_j]`` and NEVER to
      any other option branch ``j' != j``, with EVERY option branch receiving the identical
      RoPE position range ``[s_len+q_len, ..., s_len+q_len+O-1]``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, dropout=dropout)

    def compute_state_kv(
        self,
        state_hidden: Tensor,
        rope: RotaryEmbedding,
    ) -> tuple[Tensor, Tensor]:
        """Project cached shared state hidden representations into RoPE-encoded ``(K_s, V_s)``."""
        bsz_s, state_len, _ = state_hidden.shape
        h_s = self.norm1(state_hidden)
        k_s = self.k_proj(h_s).view(bsz_s, state_len, self.n_heads, self.head_dim).transpose(1, 2)
        v_s = self.v_proj(h_s).view(bsz_s, state_len, self.n_heads, self.head_dim).transpose(1, 2)
        pos_s = torch.arange(state_len, device=state_hidden.device, dtype=torch.long)
        cos_s, sin_s = rope(pos_s)
        k_s = apply_rotary_pos_emb(k_s, cos_s, sin_s)
        return k_s, v_s

    def forward(
        self,
        state_hidden: Tensor,
        state_mask: Tensor,
        query_hidden: Tensor,
        query_mask: Tensor,
        option_hidden: Tensor,
        option_mask: Tensor,
        rope: RotaryEmbedding,
        state_kv: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Update ``query_hidden`` ``[B, Q, D]`` and ``option_hidden`` ``[B, N, O, D]``."""
        bsz, q_len_max, _ = query_hidden.shape
        _, n_opts, opt_len_max, _ = option_hidden.shape
        state_len = state_hidden.shape[1]

        state_mask_bool = state_mask.bool()
        if state_mask_bool.shape[0] == 1 and bsz > 1:
            state_mask_b = state_mask_bool.expand(bsz, state_len)
        else:
            state_mask_b = state_mask_bool

        query_mask_bool = query_mask.bool()
        option_mask_bool = option_mask.bool()

        if state_kv is None:
            k_s, v_s = self.compute_state_kv(state_hidden, rope)
        else:
            k_s, v_s = state_kv

        if k_s.shape[0] == 1 and bsz > 1:
            k_s = k_s.expand(bsz, -1, -1, -1)
            v_s = v_s.expand(bsz, -1, -1, -1)

        # Compute unpadded per-example prefix lengths so batch padding never shifts RoPE offsets.
        s_valid_len = state_mask_b.long().sum(dim=-1)  # [B]
        q_valid_len = query_mask_bool.long().sum(dim=-1)  # [B]

        pos_q = s_valid_len.unsqueeze(-1) + torch.arange(
            q_len_max, device=query_hidden.device, dtype=torch.long
        )  # [B, Q]
        pos_o = (s_valid_len + q_valid_len).unsqueeze(-1) + torch.arange(
            opt_len_max, device=option_hidden.device, dtype=torch.long
        )  # [B, O] - identical across all N option branches!

        # 1. Project query tokens and form shared prefix KV = [state, query].
        h_q = self.norm1(query_hidden)
        q_q = self.q_proj(h_q).view(bsz, q_len_max, self.n_heads, self.head_dim).transpose(1, 2)
        k_q = self.k_proj(h_q).view(bsz, q_len_max, self.n_heads, self.head_dim).transpose(1, 2)
        v_q = self.v_proj(h_q).view(bsz, q_len_max, self.n_heads, self.head_dim).transpose(1, 2)

        cos_q, sin_q = rope(pos_q)
        q_q = apply_rotary_pos_emb(q_q, cos_q, sin_q)
        k_q = apply_rotary_pos_emb(k_q, cos_q, sin_q)

        k_prefix = torch.cat((k_s, k_q), dim=-2)  # [B, H, S+Q, Dh]
        v_prefix = torch.cat((v_s, v_q), dim=-2)  # [B, H, S+Q, Dh]
        prefix_mask = torch.cat((state_mask_b, query_mask_bool), dim=-1)  # [B, S+Q]
        prefix_len = state_len + q_len_max

        # 2. Query branch attends only to [state, query] (invariant to option order).
        q_scores = torch.matmul(q_q, k_prefix.transpose(-2, -1)) * self.scale
        q_attn = _masked_softmax(q_scores, prefix_mask[:, None, None, :])
        q_attn = self.attn_dropout(q_attn)
        q_out = torch.matmul(q_attn, v_prefix)
        q_out = q_out.transpose(1, 2).contiguous().view(bsz, q_len_max, self.d_model)
        query_next = query_hidden + self.resid_dropout(self.o_proj(q_out))
        query_next = query_next + self.ffn(self.norm2(query_next))
        query_next = query_next * query_mask_bool.unsqueeze(-1).to(dtype=query_next.dtype)

        # 3. Option branch j attends ONLY to [state, query, opt_j] with shared RoPE pos_o.
        h_o = self.norm1(option_hidden)
        q_o = (
            self.q_proj(h_o)
            .view(bsz, n_opts, opt_len_max, self.n_heads, self.head_dim)
            .transpose(2, 3)
        )  # [B, N, H, O, Dh]
        k_o = (
            self.k_proj(h_o)
            .view(bsz, n_opts, opt_len_max, self.n_heads, self.head_dim)
            .transpose(2, 3)
        )
        v_o = (
            self.v_proj(h_o)
            .view(bsz, n_opts, opt_len_max, self.n_heads, self.head_dim)
            .transpose(2, 3)
        )

        cos_o, sin_o = rope(pos_o)  # [B, O, Dh]
        cos_o_exp = cos_o[:, None, None, :, :]
        sin_o_exp = sin_o[:, None, None, :, :]
        q_o = apply_rotary_pos_emb(q_o, cos_o_exp, sin_o_exp)
        k_o = apply_rotary_pos_emb(k_o, cos_o_exp, sin_o_exp)

        scores_prefix = (
            torch.matmul(q_o, k_prefix.unsqueeze(1).transpose(-2, -1)) * self.scale
        )  # [B, N, H, O, S+Q]
        scores_self = torch.matmul(q_o, k_o.transpose(-2, -1)) * self.scale  # [B, N, H, O, O]
        o_scores = torch.cat((scores_prefix, scores_self), dim=-1)  # [B, N, H, O, S+Q+O]

        prefix_key_mask = prefix_mask[:, None, None, None, :].expand(bsz, n_opts, 1, 1, prefix_len)
        self_key_mask = option_mask_bool[:, :, None, None, :]  # [B, N, 1, 1, O]
        full_key_mask = torch.cat((prefix_key_mask, self_key_mask), dim=-1)

        o_attn = _masked_softmax(o_scores, full_key_mask)
        o_attn = self.attn_dropout(o_attn)

        o_attn_prefix = o_attn[..., :prefix_len]
        o_attn_self = o_attn[..., prefix_len:]
        o_out = torch.matmul(o_attn_prefix, v_prefix.unsqueeze(1)) + torch.matmul(o_attn_self, v_o)
        o_out = o_out.transpose(2, 3).contiguous().view(bsz, n_opts, opt_len_max, self.d_model)

        option_next = option_hidden + self.resid_dropout(self.o_proj(o_out))
        option_next = option_next + self.ffn(self.norm2(option_next))
        option_next = option_next * option_mask_bool.unsqueeze(-1).to(dtype=option_next.dtype)
        return query_next, option_next


class SetComparisonBlock(nn.Module):
    """Position-free multi-head self-attention across pooled option embeddings ``[B, N, D]``.

    Omits all positional encodings across the option axis to enable relative option comparison
    while preserving exact mathematical permutation equivariance.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, dropout=dropout)

    def forward(self, x: Tensor, valid_options: Tensor) -> Tensor:
        """Compare option embeddings ``x`` ``[B, N, D]`` masked by ``valid_options`` ``[B, N]``."""
        bsz, n_opts, _ = x.shape
        valid_bool = valid_options.bool()

        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, n_opts, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, n_opts, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, n_opts, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = _masked_softmax(scores, valid_bool[:, None, None, :])
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, n_opts, self.d_model)
        x = x + self.resid_dropout(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        result: Tensor = x * valid_bool.unsqueeze(-1).to(dtype=x.dtype)
        return result
