"""Milestone 1: Modern dense Transformer decoder from scratch in PyTorch.

Architecture:
  - Pre-norm residual stream with RMSNorm
  - Rotary Positional Embeddings (RoPE)
  - Grouped-Query Attention (GQA) with optional QK-Norm & Flash SDPA
  - SwiGLU feed-forward network
  - Explicit KV cache supporting prefill + autoregressive decode
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50304  # GPT-2 50257 padded to multiple of 64 for tensor cores
    seq_len: int = 1024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4  # GQA 3:1 ratio (set equal to n_heads for MHA)
    d_ff: int = 2048  # ~8/3 * d_model rounded to multiple of 64 for SwiGLU
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = True
    # Milestone 2: optional Sparse MoE & Multi-Head Latent Attention (MLA)
    n_experts: int = 1  # >1 enables top-k MoE FFN instead of dense SwiGLU
    top_k: int = 2  # active experts per token when n_experts > 1
    # Defaults to d_ff // top_k (rounded to 64) for matched active FLOPs.
    d_ff_expert: int | None = None
    aux_loss_coef: float = 0.01  # Switch-style load-balancing loss weight
    attn_type: str = "gqa"  # "gqa" or "mla"
    kv_lora_rank: int = 128  # MLA compressed KV latent dimension
    rope_head_dim: int = 32  # MLA decoupled RoPE dimension per head
    # Milestone 6: local attention, looped depth, multi-stream residuals (all off by default)
    local_window: int = 0  # >0: local layers attend only to the last `local_window` tokens
    global_every: int = 3  # with local_window > 0, every `global_every`-th layer stays global
    n_loops: int = 1  # >1: the middle blocks run this many times with the same weights
    n_streams: int = 1  # >1: that many residual streams with learned mixing between them

    def is_local(self, layer_idx: int) -> bool:
        return self.local_window > 0 and (layer_idx + 1) % self.global_every != 0

    @property
    def loop_span(self) -> tuple[int, int]:
        """Blocks [lo, hi) are the looped middle; the first and last quarter run once."""
        q = self.n_layers // 4
        return q, self.n_layers - q

    @property
    def layer_schedule(self) -> list[int]:
        """Block index for every layer application, in the order the forward pass runs them."""
        lo, hi = self.loop_span
        return [*range(lo), *(list(range(lo, hi)) * self.n_loops), *range(hi, self.n_layers)]

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def expert_d_ff(self) -> int:
        if self.d_ff_expert is not None:
            return self.d_ff_expert
        return max(64, round((self.d_ff / max(1, self.top_k)) / 64) * 64)

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"
        assert self.n_experts >= 1, "n_experts must be >= 1"
        if self.n_experts > 1:
            assert 1 <= self.top_k <= self.n_experts, "top_k must be in [1, n_experts]"
        assert self.attn_type in ("gqa", "mla"), f"Unknown attn_type: {self.attn_type}"
        assert self.n_loops >= 1 and self.n_streams >= 1 and self.global_every >= 1
        local_ok = self.local_window == 0 or self.attn_type == "gqa"
        assert local_ok, "local attention needs attn_type='gqa'"
        if self.attn_type == "mla":
            assert self.rope_head_dim % 2 == 0 and self.rope_head_dim < self.head_dim, (
                "rope_head_dim must be even and < head_dim for MLA"
            )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast to fp32 for variance stability, then cast back
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope(
    seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos, sin caches of shape (seq_len, head_dim // 2) in fp32."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.outer(pos, freqs)  # (T, D/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to x of shape (B, H, T, D)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]  # (B, H, T, D/2)
    cos = cos[None, None, :, :].to(x.dtype)  # (1, 1, T, D/2)
    sin = sin[None, None, :, :].to(x.dtype)
    out_even = x1 * cos - x2 * sin
    out_odd = x1 * sin + x2 * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class KVCache:
    """Pre-allocated static KV cache per layer: (B, n_kv_heads, max_seq_len, head_dim)."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0
        self.max_seq_len = max_seq_len

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = k_new.size(2)
        end = self.pos + t
        assert end <= self.max_seq_len, f"KV cache overflow: {end} > {self.max_seq_len}"
        self.k[layer_idx, :, :, self.pos : end, :] = k_new
        self.v[layer_idx, :, :, self.pos : end, :] = v_new
        return self.k[layer_idx, :, :, :end, :], self.v[layer_idx, :, :, :end, :]

    def advance(self, n_tokens: int) -> None:
        self.pos += n_tokens


class MLACache:
    """Static compressed KV cache for MLA: stores only (c_kv, k_rope) per layer."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        max_seq_len: int,
        kv_lora_rank: int,
        rope_head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (n_layers, batch_size, max_seq_len)
        self.c_kv = torch.zeros((*shape, kv_lora_rank), device=device, dtype=dtype)
        self.k_rope = torch.zeros((*shape, rope_head_dim), device=device, dtype=dtype)
        self.pos = 0
        self.max_seq_len = max_seq_len

    def update(
        self,
        layer_idx: int,
        c_kv_new: torch.Tensor,
        k_rope_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = c_kv_new.size(1)
        end = self.pos + t
        assert end <= self.max_seq_len, f"MLA cache overflow: {end} > {self.max_seq_len}"
        self.c_kv[layer_idx, :, self.pos : end, :] = c_kv_new
        self.k_rope[layer_idx, :, self.pos : end, :] = k_rope_new
        return self.c_kv[layer_idx, :, :end, :], self.k_rope[layer_idx, :, :end, :]

    def advance(self, n_tokens: int) -> None:
        self.pos += n_tokens


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.window = cfg.local_window if cfg.is_local(layer_idx) else 0

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        slot: int | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape

        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, T, D)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # A looped block runs several times per token, and each run needs its own cache slot
        pos0 = 0
        if kv_cache is not None:
            pos0 = kv_cache.pos
            k, v = kv_cache.update(self.layer_idx if slot is None else slot, k, v)

        # Flash SDPA with native GQA. An explicit mask is only needed for a local window,
        # or when several new tokens arrive on top of an existing cache.
        if self.window > 0 or (kv_cache is not None and t > 1 and pos0 > 0):
            q_pos = torch.arange(pos0, pos0 + t, device=x.device)[:, None]
            k_pos = torch.arange(k.size(2), device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            if self.window > 0:
                attn_mask = attn_mask & (k_pos > q_pos - self.window)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=(self.n_rep > 1)
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=(kv_cache is None or t > 1), enable_gqa=(self.n_rep > 1)
            )

        y = y.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.wo(y)


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-style Multi-Head Latent Attention (low-rank KV compression + decoupled RoPE)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.rope_head_dim
        self.nope_dim = cfg.head_dim - cfg.rope_head_dim
        self.kv_lora_rank = cfg.kv_lora_rank

        # Query splits into non-positional (nope) and rotary (rope) subspaces
        self.wq_nope = nn.Linear(cfg.d_model, cfg.n_heads * self.nope_dim, bias=False)
        self.wq_rope = nn.Linear(cfg.d_model, cfg.n_heads * self.rope_dim, bias=False)

        # Shared low-rank KV compression + single shared rotary key
        self.w_dkv = nn.Linear(cfg.d_model, cfg.kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_lora_rank, cfg.norm_eps)
        self.w_uk = nn.Linear(cfg.kv_lora_rank, cfg.n_heads * self.nope_dim, bias=False)
        self.w_uv = nn.Linear(cfg.kv_lora_rank, cfg.n_heads * cfg.head_dim, bias=False)
        self.w_kr = nn.Linear(cfg.d_model, self.rope_dim, bias=False)

        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        # QK-Norm per subspace. The rope norms run before the rotation: a learned per-element
        # gain applied after RoPE would break its relative-position property.
        qk = cfg.qk_norm
        self.q_nope_norm = RMSNorm(self.nope_dim, cfg.norm_eps) if qk else nn.Identity()
        self.k_nope_norm = RMSNorm(self.nope_dim, cfg.norm_eps) if qk else nn.Identity()
        self.q_rope_norm = RMSNorm(self.rope_dim, cfg.norm_eps) if qk else nn.Identity()
        self.k_rope_norm = RMSNorm(self.rope_dim, cfg.norm_eps) if qk else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: MLACache | None = None,
        slot: int | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape

        q_nope = self.wq_nope(x).view(b, t, self.n_heads, self.nope_dim).transpose(1, 2)
        q_nope = self.q_nope_norm(q_nope)
        q_rope = self.wq_rope(x).view(b, t, self.n_heads, self.rope_dim).transpose(1, 2)
        q_rope = apply_rope(self.q_rope_norm(q_rope), cos, sin)

        # Compress KV into tiny latent c_kv and single rotary key k_rope
        c_kv = self.kv_norm(self.w_dkv(x))  # (B, T, kv_lora_rank)
        k_rope = self.k_rope_norm(self.w_kr(x)).view(b, 1, t, self.rope_dim)
        k_rope = apply_rope(k_rope, cos, sin).squeeze(1)  # (B, T, rope_dim)

        if kv_cache is not None:
            c_kv, k_rope = kv_cache.update(self.layer_idx if slot is None else slot, c_kv, k_rope)

        total_t = c_kv.size(1)
        k_nope = self.w_uk(c_kv).view(b, total_t, self.n_heads, self.nope_dim).transpose(1, 2)
        k_nope = self.k_nope_norm(k_nope)
        v = self.w_uv(c_kv).view(b, total_t, self.n_heads, self.head_dim).transpose(1, 2)
        k_rope_h = k_rope[:, None, :, :].expand(b, self.n_heads, total_t, self.rope_dim)

        q = torch.cat((q_nope, q_rope), dim=-1)
        k = torch.cat((k_nope, k_rope_h), dim=-1)

        is_causal = kv_cache is None or (t > 1 and kv_cache.pos == 0)
        if kv_cache is not None and t > 1 and kv_cache.pos > 0:
            q_pos = torch.arange(kv_cache.pos, kv_cache.pos + t, device=x.device)[:, None]
            k_pos = torch.arange(total_t, device=x.device)[None, :]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=(k_pos <= q_pos))
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        y = y.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MoELayer(nn.Module):
    """Sparse Top-k Mixture-of-Experts FFN with Switch-style load-balancing loss."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(cfg.d_model, cfg.expert_d_ff) for _ in range(cfg.n_experts)]
        )
        self.last_aux_loss: torch.Tensor | None = None
        self.last_max_load: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x_flat = x.view(-1, d)  # (N, D)
        n_tokens = x_flat.size(0)

        logits = self.router(x_flat)  # (N, E)
        probs = F.softmax(logits.float(), dim=-1)
        topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)  # (N, K)
        # Skip renormalization when top_k == 1: dividing by itself yields a constant 1 and a
        # zero router gradient.
        if self.top_k == 1:
            topk_weights = topk_probs.to(x.dtype)
        else:
            topk_weights = (topk_probs / topk_probs.sum(dim=-1, keepdim=True)).to(x.dtype)

        # Switch load-balancing loss: E * sum(f_i * P_i); equals 1.0 under uniform routing
        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
        f = counts / (n_tokens * self.top_k)
        p_mean = probs.mean(dim=0)
        self.last_aux_loss = self.n_experts * (f * p_mean).sum()
        self.last_max_load = f.max().detach()

        out = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            token_idx, k_slot = torch.where(topk_idx == e)
            if token_idx.numel() == 0:
                continue
            y_e = expert(x_flat[token_idx])
            out.index_add_(0, token_idx, y_e * topk_weights[token_idx, k_slot, None])
        return out.view(b, t, d)


class StreamMix(nn.Module):
    """Learned mixing for one sublayer over n residual streams of shape (B, T, n, D).

    A static version of mHC (Xie et al., 2025): the sublayer reads a weighted sum of the
    streams (`pre`), its output is added to every stream with its own weight (`post`), and
    the streams are mixed by a doubly stochastic matrix (`res`), so mixing can move signal
    between streams without growing or shrinking it. mHC also makes the three input-dependent.
    """

    def __init__(self, n_streams: int, read_idx: int) -> None:
        super().__init__()
        pre = torch.full((n_streams,), -4.0)
        pre[read_idx % n_streams] = 4.0  # each sublayer starts out reading one stream
        self.pre = nn.Parameter(pre)
        self.post = nn.Parameter(torch.zeros(n_streams))  # 2 * sigmoid(0) = 1: write to all
        self.res = nn.Parameter(4.0 * torch.eye(n_streams))  # starts close to the identity

    def weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = torch.exp(self.res.float())
        for _ in range(20):  # Sinkhorn-Knopp: normalize columns, then rows, until both sum to 1
            res = res / res.sum(dim=0, keepdim=True)
            res = res / res.sum(dim=1, keepdim=True)
        return torch.sigmoid(self.pre.float()), 2.0 * torch.sigmoid(self.post.float()), res

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        pre, post, res = (w.to(x.dtype) for w in self.weights())
        out = sublayer(torch.einsum("btnd,n->btd", x, pre))  # (B, T, D)
        return torch.einsum("ij,btjd->btid", res, x) + post[None, None, :, None] * out.unsqueeze(2)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn: nn.Module = (
            MultiHeadLatentAttention(cfg, layer_idx)
            if cfg.attn_type == "mla"
            else GroupedQueryAttention(cfg, layer_idx)
        )
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp: nn.Module = MoELayer(cfg) if cfg.n_experts > 1 else SwiGLU(cfg.d_model, cfg.d_ff)
        self.mix_attn = StreamMix(cfg.n_streams, 2 * layer_idx) if cfg.n_streams > 1 else None
        self.mix_mlp = StreamMix(cfg.n_streams, 2 * layer_idx + 1) if cfg.n_streams > 1 else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | MLACache | None = None,
        slot: int | None = None,
    ) -> torch.Tensor:
        def attn(h: torch.Tensor) -> torch.Tensor:
            return self.attn(self.norm1(h), cos, sin, kv_cache, slot)

        def mlp(h: torch.Tensor) -> torch.Tensor:
            return self.mlp(self.norm2(h))

        if self.mix_attn is None:
            x = x + attn(x)
            return x + mlp(x)
        x = self.mix_attn(x, attn)
        return self.mix_mlp(x, mlp)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        rope_dim = cfg.rope_head_dim if cfg.attn_type == "mla" else cfg.head_dim
        cos, sin = precompute_rope(cfg.seq_len, rope_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # One learned gate per extra loop pass. Zero at the start, so a looped model begins
        # as the same function as the unlooped one and opens the loop as it trains.
        self.loop_gate = nn.Parameter(torch.zeros(cfg.n_loops - 1)) if cfg.n_loops > 1 else None

        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2 * layer applications) for clean initial variance
        resid_std = 0.02 / math.sqrt(2 * len(cfg.layer_schedule))
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            if isinstance(block.mlp, MoELayer):
                for expert in block.mlp.experts:
                    nn.init.normal_(expert.w_down.weight, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

        self.last_aux_loss: torch.Tensor | None = None
        self.last_max_expert_load: torch.Tensor | None = None

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        # Deduplicate tied weights via data_ptr
        seen: set[int] = set()
        total = 0
        for name, p in self.named_parameters():
            if non_embedding and "tok_emb" in name:
                continue
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += p.numel()
        return total

    def active_params(self, non_embedding: bool = False) -> int:
        """Parameters executed per token (equals num_params for dense; top_k/n_experts for MoE)."""
        total = self.num_params(non_embedding=non_embedding)
        if self.cfg.n_experts <= 1:
            return total
        inactive_experts = self.cfg.n_experts - self.cfg.top_k
        per_expert = 3 * self.cfg.d_model * self.cfg.expert_d_ff
        return total - self.cfg.n_layers * inactive_experts * per_expert

    def flops_per_token(self, seq_len: int | None = None) -> float:
        """Exact training FLOPs/token, as PaLM and Chinchilla count them:
        6 * N_active_non_emb + 12 * L * H * D * T."""
        cfg = self.cfg
        t = seq_len or cfg.seq_len
        n = self.active_params(non_embedding=True)
        # A looped block's weights are used once per pass, so they count once per pass
        lo, hi = cfg.loop_span
        inactive = 0
        if cfg.n_experts > 1:
            inactive = (cfg.n_experts - cfg.top_k) * 3 * cfg.d_model * cfg.expert_d_ff
        looped = sum(
            sum(p.numel() for p in self.blocks[i].parameters()) - inactive for i in range(lo, hi)
        )
        n += (cfg.n_loops - 1) * looped
        # A local layer only scores the last `local_window` tokens
        attn_t = sum(min(t, cfg.local_window) if cfg.is_local(i) else t for i in cfg.layer_schedule)
        return 6.0 * n + 12.0 * cfg.n_heads * cfg.head_dim * attn_t

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | MLACache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, t = idx.shape
        pos_offset = kv_cache.pos if kv_cache is not None else 0
        assert pos_offset + t <= self.cfg.seq_len, (
            f"Sequence length {pos_offset + t} exceeds model max {self.cfg.seq_len}"
        )

        cos = self.rope_cos[pos_offset : pos_offset + t]
        sin = self.rope_sin[pos_offset : pos_offset + t]

        x = self.tok_emb(idx)  # (B, T, D)
        if self.cfg.n_streams > 1:
            x = x.unsqueeze(2).repeat(1, 1, self.cfg.n_streams, 1)  # (B, T, n, D): n copies

        lo, hi = self.cfg.loop_span
        slot = 0  # index of this layer application, which is also its KV cache slot
        for i in range(lo):
            x = self.blocks[i](x, cos, sin, kv_cache, slot)
            slot += 1
        prelude = x
        for loop in range(self.cfg.n_loops):
            if loop > 0:
                # Each pass starts again from the prelude, plus the previous pass's output
                x = prelude + self.loop_gate[loop - 1].to(x.dtype) * x
            for i in range(lo, hi):
                x = self.blocks[i](x, cos, sin, kv_cache, slot)
                slot += 1
        for i in range(hi, self.cfg.n_layers):
            x = self.blocks[i](x, cos, sin, kv_cache, slot)
            slot += 1

        if self.cfg.n_streams > 1:
            x = x.mean(dim=2)

        if kv_cache is not None:
            kv_cache.advance(t)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            if self.cfg.n_experts > 1:
                aux_terms = [
                    b.mlp.last_aux_loss
                    for b in self.blocks
                    if isinstance(b.mlp, MoELayer) and b.mlp.last_aux_loss is not None
                ]
                loads = [
                    b.mlp.last_max_load
                    for b in self.blocks
                    if isinstance(b.mlp, MoELayer) and b.mlp.last_max_load is not None
                ]
                if aux_terms:
                    aux_mean = torch.stack(aux_terms).mean()
                    self.last_aux_loss = aux_mean.detach()
                    self.last_max_expert_load = torch.stack(loads).max().detach() if loads else None
                    if self.training and self.cfg.aux_loss_coef > 0:
                        loss = loss + self.cfg.aux_loss_coef * aux_mean
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Autoregressive decoding using our pre-allocated static KVCache or MLACache."""
        self.eval()
        b, t = prompt_ids.shape
        max_len = min(self.cfg.seq_len, t + max_new_tokens)
        cache: KVCache | MLACache
        if self.cfg.attn_type == "mla":
            cache = MLACache(
                n_layers=len(self.cfg.layer_schedule),
                batch_size=b,
                max_seq_len=max_len,
                kv_lora_rank=self.cfg.kv_lora_rank,
                rope_head_dim=self.cfg.rope_head_dim,
                device=prompt_ids.device,
                dtype=self.tok_emb.weight.dtype,
            )
        else:
            cache = KVCache(
                n_layers=len(self.cfg.layer_schedule),
                batch_size=b,
                n_kv_heads=self.cfg.n_kv_heads,
                max_seq_len=max_len,
                head_dim=self.cfg.head_dim,
                device=prompt_ids.device,
                dtype=self.tok_emb.weight.dtype,
            )

        logits, _ = self(prompt_ids, kv_cache=cache)
        out = [prompt_ids]

        for _ in range(max_len - t):
            next_logits = logits[:, -1, :].float()
            if temperature <= 0.0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = (cum_probs - sorted_probs) > top_p
                    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_id = sorted_idx.gather(-1, sampled)
                else:
                    next_id = torch.multinomial(probs, num_samples=1)
            out.append(next_id)
            if cache.pos >= max_len:
                break
            logits, _ = self(next_id, kv_cache=cache)

        return torch.cat(out, dim=1)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return "Apple Silicon (MPS)" if device.type == "mps" else "CPU"


def save_model(model: Transformer, path) -> None:
    """Save weights in half precision. A tied lm_head is skipped and rebuilt on load."""
    weights = {
        k: v.half()
        for k, v in model.state_dict().items()
        if not (model.cfg.tie_embeddings and k == "lm_head.weight")
    }
    torch.save({"config": asdict(model.cfg), "state_dict": weights}, path)


def load_model(path, device: torch.device | str = "cpu") -> Transformer:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Transformer(ModelConfig(**ckpt["config"]))
    weights = {k: v.float() for k, v in ckpt["state_dict"].items()}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return model.to(device).eval()
