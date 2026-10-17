# EAGLE-3 draft model: [norm(emb(token)) ; hidden_norm(g or a)] -> one decoder layer (q/k/v on the 2H input) ->
# norm -> own LM head over the reduced draft vocabulary. Ported from the EAGLE-3 reference
# (eagle/traineagle3/cnets.py for training, eagle/model/cnets.py for inference); module names match the
# reference so public EAGLE-3 checkpoints load directly.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from src.models.target_model import TargetLLM


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, kv_heads, T, D) -> (B, kv_heads * n_rep, T, D)"""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


class Attention(nn.Module):
    """Self-attention whose q/k/v read the 2H input [emb ; hidden]."""

    def __init__(self, H: int, n_heads: int, n_kv: int, head_dim: int, rope_theta: float):
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim = n_heads, n_kv, head_dim
        self.q_proj = nn.Linear(2 * H, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(2 * H, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(2 * H, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, H, bias=False)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rope(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """x: (B, heads, T, D); position_ids: (B or 1, T)."""
        freqs = position_ids[..., None].float() * self.inv_freq            # (B, T, D/2)
        emb = torch.cat((freqs, freqs), dim=-1)[:, None]                   # (B, 1, T, D)
        return x * emb.cos().to(x.dtype) + rotate_half(x) * emb.sin().to(x.dtype)

    def project(self, x: torch.Tensor, position_ids: torch.Tensor):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        return self.rope(q, position_ids), self.rope(k, position_ids), v

    def forward_ttt(self, x, position_ids, mask, cache):
        """Train-time test (reference cnets.py). Step j = len(cache[0]) is rotated at position_ids + j. The query
        attends the step-0 keys through `mask` (causal + padding, additive) and, for every later step 1..j, only
        the key at its own position (diagonal). `cache` = [keys per step, values per step]; returns a new cache."""
        rep = self.n_heads // self.n_kv
        q, k, v = self.project(x, position_ids + len(cache[0]))
        ks, vs = cache[0] + [repeat_kv(k, rep)], cache[1] + [repeat_kv(v, rep)]
        scale = 1 / math.sqrt(self.head_dim)
        w = torch.matmul(q, ks[0].transpose(2, 3)) * scale + mask         # (B, heads, T, T)
        diag = [(q * ki).sum(-1, keepdim=True) * scale for ki in ks[1:]]  # (B, heads, T, 1) each
        w = torch.softmax(torch.cat([w] + diag, dim=-1), dim=-1, dtype=torch.float32).to(q.dtype)
        T = x.shape[1]
        out = torch.matmul(w[..., :T], vs[0])
        for i, vi in enumerate(vs[1:]):
            out = out + w[..., T + i, None] * vi
        B = x.shape[0]
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1)), [ks, vs]

    def forward_cached(self, x, position_ids, mask, past):
        """Inference (reference eagle/model/cnets.py): plain attention over past + new keys with a boolean 4D
        mask (B, 1, T, past + T), True = attend. `past` = (k, v) or None; returns the new (k, v) without
        modifying `past`."""
        rep = self.n_heads // self.n_kv
        q, k, v = self.project(x, position_ids)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        out = F.scaled_dot_product_attention(q, repeat_kv(k, rep), repeat_kv(v, rep), attn_mask=mask)
        B, T = x.shape[:2]
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1)), (k, v)


class MLP(nn.Module):
    def __init__(self, H: int, intermediate: int, act: str):
        super().__init__()
        self.gate_proj = nn.Linear(H, intermediate, bias=False)
        self.up_proj = nn.Linear(H, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, H, bias=False)
        self.act_fn = ACT2FN[act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Reference LlamaDecoderLayeremb: the residual stream is the hidden input (g or a)."""

    def __init__(self, cfg):
        super().__init__()
        H = cfg.hidden_size
        head_dim = getattr(cfg, "head_dim", None) or H // cfg.num_attention_heads
        rope = getattr(cfg, "rope_parameters", None) or {}            # transformers 5: rope_theta lives here
        theta = rope.get("rope_theta", getattr(cfg, "rope_theta", 10000.0))
        self.self_attn = Attention(H, cfg.num_attention_heads, cfg.num_key_value_heads, head_dim, theta)
        self.mlp = MLP(H, cfg.intermediate_size, cfg.hidden_act)
        self.hidden_norm = RMSNorm(H, cfg.rms_norm_eps)
        self.input_layernorm = RMSNorm(H, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(H, cfg.rms_norm_eps)

    def forward(self, emb, hidden, position_ids, mask, cache=None, past=None, ttt=False):
        x = torch.cat((self.input_layernorm(emb), self.hidden_norm(hidden)), dim=-1)
        if ttt:
            attn, state = self.self_attn.forward_ttt(x, position_ids, mask, cache)
        else:
            attn, state = self.self_attn.forward_cached(x, position_ids, mask, past)
        h = hidden + attn
        return h + self.mlp(self.post_attention_layernorm(h)), state


class DraftModel(nn.Module):
    """EAGLE-3 draft head. The token embedding is the target's (frozen, shared, not a draft parameter);
    everything else is trained: decoder layer, final norm, and an LM head over `draft_vocab_size` tokens.
    Draft token i is target token i + d2t[i]; t2d[v] marks target tokens that are in the draft vocabulary."""

    def __init__(self, target: TargetLLM, draft_vocab_size: int):
        super().__init__()
        cfg = target.model.config
        device = target.lm_head.weight.device
        self._shared = (target.embed_tokens,)   # tuple: not registered, so not in parameters() or the checkpoint
        self.midlayer = DecoderLayer(cfg)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, draft_vocab_size, bias=False)
        self.register_buffer("d2t", torch.zeros(draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(cfg.vocab_size, dtype=torch.bool))
        self.to(device)

    def set_vocab(self, used_tokens: torch.Tensor) -> None:
        """Draft vocabulary = the sorted target token ids `used_tokens` (reference scandata)."""
        used = used_tokens.sort().values.to(self.d2t.device)
        self.d2t.copy_(used - torch.arange(len(used), device=used.device))
        self.t2d.zero_()
        self.t2d[used] = True

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self._shared[0](tokens)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Draft-vocabulary logits of the layer output `a` (before the final norm)."""
        return self.lm_head(self.norm(h))

    def forward(self, hidden, tokens, position_ids, mask, past=None):
        """Inference step. hidden: fused g (first step) or the parent's `a`, (B, T, H); tokens: (B, T) target ids.
        mask: boolean 4D (B, 1, T, past + T), True = attend. Returns (a, new (k, v))."""
        emb = self.embed(tokens).to(hidden.dtype)
        return self.midlayer(emb, hidden, position_ids, mask, past=past)
