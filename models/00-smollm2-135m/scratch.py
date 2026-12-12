"""
SmolLM2-135M rebuilt from scratch in plain PyTorch.

Every component is written out by hand, with tensor shapes in comments.
Module names match Hugging Face's Llama implementation on purpose, so the
real checkpoint loads straight into this model and we can check that our
version gives the same numbers.

Shape legend used in comments:
    B = batch size        T = sequence length (tokens)
    D = hidden size (576) H = query heads (9)    Hkv = key/value heads (3)
    hd = head dim (64)    F = MLP inner size (1536)   V = vocab (49152)

Run:  python scratch.py            (checks against HF with random weights)
      python scratch.py --real     (checks against the real checkpoint)
"""
import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 49152
    hidden_size: int = 576           # D
    intermediate_size: int = 1536    # F
    num_hidden_layers: int = 30
    num_attention_heads: int = 9     # H
    num_key_value_heads: int = 3     # Hkv
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 8192

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads  # 576 / 9 = 64


# --------------------------------------------------------------------------
# 1. RMSNorm: keep the size of each token vector under control
# --------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Divide each token vector by its root-mean-square, then scale per channel.

    Unlike LayerNorm, there is no mean subtraction and no bias: only "how big
    is this vector?" is normalised away. Cheaper, and works just as well.
    """

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))  # learned per-channel gain (gamma)
        self.eps = eps

    def forward(self, x):                                     # x: (B, T, D)
        dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)  # (B, T, 1)
        return self.weight * (x / rms).to(dtype)             # (B, T, D)


# --------------------------------------------------------------------------
# 2. RoPE: tell attention *where* each token is, by rotating q and k
# --------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    """Precomputes the rotation angles for every position.

    Each head vector (64 numbers) is treated as 32 pairs. Pair i is rotated by
    angle  position * theta_i,  where theta_i = base^(-2i/64).
    Early pairs spin fast (fine position detail), late pairs spin slowly
    (coarse, long-range position).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        hd = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd))  # (hd/2,) = (32,)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids):                          # (B, T)
        angles = position_ids[..., None].float() * self.inv_freq  # (B, T, 32)
        # HF layout: the 32 angles are repeated so pair i = (dim i, dim i+32)
        emb = torch.cat([angles, angles], dim=-1)             # (B, T, 64)
        return emb.cos(), emb.sin()


def rotate_half(x):
    """(x1, x2) -> (-x2, x1): a 90-degree turn of every pair (x[i], x[i+32])."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """Standard 2-D rotation, written for all pairs at once:
    [a, b] -> [a*cos - b*sin, b*cos + a*sin]"""
    cos, sin = cos[:, None], sin[:, None]                     # add head axis: (B, 1, T, hd)
    return x * cos + rotate_half(x) * sin


# --------------------------------------------------------------------------
# 3. Grouped-Query Attention: each token looks back at earlier tokens
# --------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        D, H, Hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.H, self.Hkv, self.hd = H, Hkv, hd
        self.q_proj = nn.Linear(D, H * hd, bias=False)        # 576 -> 576
        self.k_proj = nn.Linear(D, Hkv * hd, bias=False)      # 576 -> 192  (only 3 heads!)
        self.v_proj = nn.Linear(D, Hkv * hd, bias=False)      # 576 -> 192
        self.o_proj = nn.Linear(H * hd, D, bias=False)        # 576 -> 576

    def forward(self, x, cos, sin, return_weights=False):     # x: (B, T, D)
        B, T, _ = x.shape
        # Project and split into heads
        q = self.q_proj(x).view(B, T, self.H, self.hd).transpose(1, 2)    # (B, 9, T, 64)
        k = self.k_proj(x).view(B, T, self.Hkv, self.hd).transpose(1, 2)  # (B, 3, T, 64)
        v = self.v_proj(x).view(B, T, self.Hkv, self.hd).transpose(1, 2)  # (B, 3, T, 64)

        # Position goes in here, and only into q and k (never v)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # GQA: each of the 3 k/v heads is shared by 3 query heads
        rep = self.H // self.Hkv                                          # 3
        k = k.repeat_interleave(rep, dim=1)                               # (B, 9, T, 64)
        v = v.repeat_interleave(rep, dim=1)                               # (B, 9, T, 64)

        # Scores: how well does each query match each key?
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)             # (B, 9, T, T)

        # Causal mask: token t may not look at tokens after t
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))

        weights = F.softmax(scores.float(), dim=-1).to(q.dtype)          # each row sums to 1
        out = weights @ v                                                 # (B, 9, T, 64)

        # Glue heads back together and mix them
        out = out.transpose(1, 2).reshape(B, T, self.H * self.hd)         # (B, T, 576)
        out = self.o_proj(out)                                            # (B, T, 576)
        return (out, weights) if return_weights else out


# --------------------------------------------------------------------------
# 4. SwiGLU MLP: per-token processing ("thinking" about each token alone)
# --------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        D, Fdim = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(D, Fdim, bias=False)  # decides how much passes
        self.up_proj = nn.Linear(D, Fdim, bias=False)    # the content that passes
        self.down_proj = nn.Linear(Fdim, D, bias=False)  # back to model width

    def forward(self, x):                                  # (B, T, 576)
        gate = F.silu(self.gate_proj(x))                   # (B, T, 1536), smooth 0..x switch
        up = self.up_proj(x)                               # (B, T, 1536)
        return self.down_proj(gate * up)                   # (B, T, 576)


# --------------------------------------------------------------------------
# 5. One decoder layer: norm -> attention -> add, norm -> MLP -> add
# --------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        # Pre-norm residual: the layer *adds* to x, it never overwrites it.
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# --------------------------------------------------------------------------
# 6. The whole model
# --------------------------------------------------------------------------
class Backbone(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)  # (49152, 576) lookup table
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg)

    def forward(self, input_ids):                           # (B, T) integers
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)                    # (B, T, 576)
        pos = torch.arange(T, device=input_ids.device)[None].expand(B, T)
        cos, sin = self.rotary_emb(pos)                     # (B, T, 64) each, shared by all layers
        for layer in self.layers:
            x = layer(x, cos, sin)                          # shape never changes: (B, T, 576)
        return self.norm(x)


class SmolLM2(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # tied: same matrix in and out

    def forward(self, input_ids):
        h = self.model(input_ids)                           # (B, T, 576)
        return self.lm_head(h)                              # (B, T, 49152) logits

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=20):
        """Greedy decoding, no KV cache: recompute everything each step (slow, but simple)."""
        for _ in range(max_new_tokens):
            logits = self(input_ids)[:, -1]                 # only the last position predicts the next token
            nxt = logits.argmax(-1, keepdim=True)
            input_ids = torch.cat([input_ids, nxt], dim=1)
        return input_ids


def count_params(model):
    return sum(p.numel() for p in model.parameters())  # tied weights are counted once


# --------------------------------------------------------------------------
# Check against Hugging Face
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="load the real checkpoint (needs a download)")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ckpt = "HuggingFaceTB/SmolLM2-135M"
    torch.manual_seed(0)
    if args.real:
        hf = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32)
    else:
        hf = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(ckpt), dtype=torch.float32)
    hf.eval()

    ours = SmolLM2(Config()).eval()
    missing, unexpected = ours.load_state_dict(hf.state_dict(), strict=False)
    print("weights copied | missing:", missing, "| unexpected:", unexpected)
    print(f"parameters: ours={count_params(ours):,}  hf={count_params(hf):,}")

    tok = AutoTokenizer.from_pretrained(ckpt)
    ids = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        a = ours(ids)
        b = hf(ids).logits
    diff = (a - b).abs().max().item()
    print(f"logits shape {tuple(a.shape)} | max abs difference vs HF: {diff:.2e}")
    assert diff < 1e-4, "our model does not match HF"
    print("MATCH: our from-scratch model reproduces HF's output.")

    if args.real:
        out = ours.generate(ids, 12)
        print("greedy continuation:", tok.decode(out[0]))


if __name__ == "__main__":
    main()
