"""A small GPT-style decoder: pre-norm blocks, RoPE positions, tied input/output embeddings."""

import math

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn


class GPTConfig(BaseModel):
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


def rope_tables(head_dim: int, max_len: int, base: float = 10_000.0):
    """cos/sin of position * frequency, shape (max_len, head_dim / 2)."""
    freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (x1, x2) feature pair of x (..., T, head_dim) by its position's angle."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class KVCache:
    """Keys and values of the tokens seen so far, one preallocated buffer pair per layer.

    Holds at most block_size positions: RoPE only has angles for the positions trained on.
    """

    def __init__(self, cfg: GPTConfig, batch_size: int, device, dtype):
        shape = (batch_size, cfg.n_head, cfg.block_size, cfg.n_embd // cfg.n_head)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layer)]
        self.length = 0


class SelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head, self.head_dim = cfg.n_head, cfg.n_embd // cfg.n_head
        if self.head_dim % 2:
            raise ValueError("RoPE needs an even head dimension (n_embd / n_head)")
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj.is_residual = True
        self.p_drop = cfg.dropout
        self.drop = nn.Dropout(cfg.dropout)
        cos, sin = rope_tables(self.head_dim, cfg.block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, kv=None, pos=0):
        """`kv` is this layer's (k, v) cache buffers; `pos` is where x starts in the sequence."""
        b, t, _ = x.shape
        head_shape = (b, t, self.n_head, self.head_dim)
        q, k, v = (p.view(head_shape).transpose(1, 2) for p in self.qkv(x).chunk(3, dim=-1))
        cos, sin = self.rope_cos[pos : pos + t], self.rope_sin[pos : pos + t]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv is None:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.p_drop if self.training else 0.0
            )
        else:
            k_buf, v_buf = kv
            k_buf[:, :, pos : pos + t] = k
            v_buf[:, :, pos : pos + t] = v
            k, v = k_buf[:, :, : pos + t], v_buf[:, :, : pos + t]
            # New token i sits at position pos + i and sees every cached token plus itself.
            mask = torch.ones(t, pos + t, dtype=torch.bool, device=x.device).tril(diagonal=pos)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if t == 1 else mask)
        return self.drop(self.proj(out.transpose(1, 2).reshape(b, t, -1)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.n_embd)
        out = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        out.is_residual = True
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False),
            nn.GELU(),
            out,
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, kv=None, pos=0):
        x = x + self.attn(self.norm1(x), kv, pos)
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear | nn.Embedding):
            std = 0.02
            if getattr(m, "is_residual", False):  # residual paths add up across layers
                std /= math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(m.weight, mean=0.0, std=std)

    def forward(self, idx, targets=None, cache: KVCache | None = None):
        """With `cache`, idx continues the cached sequence and its keys/values are appended."""
        pos = cache.length if cache is not None else 0
        if pos + idx.shape[1] > self.cfg.block_size:
            raise ValueError(f"sequence of {pos + idx.shape[1]} > block_size {self.cfg.block_size}")
        x = self.drop(self.embed(idx))
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else (cache.k[i], cache.v[i]), pos)
        if cache is not None:
            cache.length += idx.shape[1]
        logits = self.lm_head(self.norm(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def new_cache(self, batch_size: int = 1) -> KVCache:
        weight = self.embed.weight
        return KVCache(self.cfg, batch_size, weight.device, weight.dtype)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def param_groups(self, weight_decay: float):
        """Decay matrices (weights, embeddings) but not the vectors (LayerNorm)."""
        params = list(self.parameters())
        return [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None):
        """Sample up to `max_new_tokens` after `idx` (1, T); stops after `stop_token` if given.

        Recomputes the whole window every step: simple, used for samples during training and as
        the reference that the KV-cached decoder in inference/generate.py is tested against.
        """
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            logits = logits[:, -1] / temperature
            if top_k is not None:
                cutoff = logits.topk(min(top_k, logits.size(-1))).values[:, -1, None]
                logits = logits.masked_fill(logits < cutoff, -math.inf)
            next_id = torch.multinomial(logits.softmax(-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and next_id.item() == stop_token:
                break
        self.train(was_training)
        return idx
