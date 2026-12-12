"""
Tiny numerical examples for each component, small enough to check by hand.
No model download needed. Run:  python toy_examples.py

Each section matches a section in README.md.
"""
import math

import torch
import torch.nn.functional as F

torch.set_printoptions(precision=3, sci_mode=False)


def R(t):
    """Round a tensor to a short list for printing."""
    return [round(v, 3) for v in t.tolist()]


def header(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ---------------------------------------------------------------- 1. RMSNorm
header("1. RMSNorm: divide by the vector's 'size'")
x = torch.tensor([3.0, 4.0])
rms = torch.sqrt((x ** 2).mean())
print(f"x = {x.tolist()}  ->  rms = sqrt((9+16)/2) = {rms:.3f}")
print(f"x / rms = {R(x / rms)}   (its rms is now 1.0)")
big = x * 100
print(f"x * 100 = {big.tolist()}  ->  normalised = {R(big / torch.sqrt((big**2).mean()))}")
print("Same direction, same output: the norm removes scale, keeps direction.")

# ---------------------------------------------------------------- 2. Embedding
header("2. Embedding: a lookup table, row = token id")
E = torch.arange(12.0).view(4, 3)  # vocab of 4 tokens, width 3
print("E =\n", E)
ids = torch.tensor([2, 0, 2])
print(f"ids {ids.tolist()} -> rows\n", E[ids])
print("Token 2 appears twice and gets the identical vector both times:")
print("the embedding alone knows nothing about position or context.")

# ---------------------------------------------------------------- 3. RoPE
header("3. RoPE: rotate by an angle proportional to position")


def rot2d(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


q = torch.tensor([1.0, 0.0])
k = torch.tensor([0.6, 0.8])
theta = 0.5  # rotation speed of this pair, radians per position
for qpos, kpos in [(5, 3), (12, 10), (100, 98), (5, 1)]:
    score = rot2d(q, qpos * theta) @ rot2d(k, kpos * theta)
    print(f"q at pos {qpos:>3}, k at pos {kpos:>3}  (distance {qpos-kpos})  ->  q·k = {score:+.4f}")
print("Same distance -> same score, whatever the absolute positions.")
print("That is the whole point: attention sees *relative* position for free.")

hd, base = 64, 100000.0
inv_freq = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
print(f"\nSmolLM2 has 32 pairs per head. Rotation speeds (radians per token):")
print(f"  pair 0: {inv_freq[0]:.4f}  -> full circle every {2*math.pi/inv_freq[0]:.1f} tokens")
print(f"  pair 16: {inv_freq[16]:.5f} -> full circle every {2*math.pi/inv_freq[16]:,.0f} tokens")
print(f"  pair 31: {inv_freq[31]:.7f} -> full circle every {2*math.pi/inv_freq[31]:,.0f} tokens")
print("Fast pairs = 'clock second hand' (nearby detail), slow pairs = 'hour hand' (long range).")

# ---------------------------------------------------------------- 4. Attention
header("4. Causal attention on 4 tokens (1 head, head dim 2)")
torch.manual_seed(0)
Q = torch.randn(4, 2)
K = torch.randn(4, 2)
V = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 1.0], [0, 0]])
scores = Q @ K.T / math.sqrt(2)
print("raw scores (row = query token, col = key token):\n", scores)
mask = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
masked = scores.masked_fill(mask, float("-inf"))
print("after causal mask (-inf = future, forbidden):\n", masked)
w = F.softmax(masked, dim=-1)
print("softmax weights (each row sums to 1):\n", w)
print("output = weights @ V  (a weighted average of earlier tokens' values):\n", w @ V)
print("Token 0 can only see itself, so its output is exactly V[0].")

# ---------------------------------------------------------------- 5. GQA
header("5. Grouped-Query Attention: memory saved in the KV cache")
layers, H, Hkv, hdim, bytes_per = 30, 9, 3, 64, 2  # bf16 = 2 bytes
for name, kvh in [("multi-head (MHA, 9 kv heads)", H), ("SmolLM2 GQA (3 kv heads)", Hkv), ("multi-query (MQA, 1 kv head)", 1)]:
    per_tok = 2 * layers * kvh * hdim * bytes_per  # 2 = keys and values
    print(f"{name:32s}: {per_tok/1024:5.1f} KB per token, {per_tok*8192/1e6:6.1f} MB at 8192 tokens")
print("Query heads 0,1,2 read kv head 0; 3,4,5 read kv head 1; 6,7,8 read kv head 2.")

# ---------------------------------------------------------------- 6. SwiGLU
header("6. SwiGLU: SiLU is a smooth on/off switch")
z = torch.tensor([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
print("z       :", z.tolist())
print("silu(z) :", [round(v, 3) for v in F.silu(z).tolist()])
print("relu(z) :", F.relu(z).tolist())
print("SiLU = z * sigmoid(z): ~0 for negative z, ~z for positive z, smooth in between.")
gate = F.silu(torch.tensor([-3.0, 0.5, 3.0]))
up = torch.tensor([2.0, 2.0, 2.0])
print(f"gate {[round(v,3) for v in gate.tolist()]} * up {up.tolist()} = {[round(v,3) for v in (gate*up).tolist()]}")
print("Gate decides how much of each 'up' feature gets through, per token.")

# ---------------------------------------------------------------- 7. Residual
header("7. Residual stream: layers add, they never overwrite")
x = torch.tensor([1.0, 2.0, 3.0])
deltas = [torch.tensor([0.1, 0.0, -0.2]), torch.tensor([0.0, 0.3, 0.0])]
for i, d in enumerate(deltas):
    x = x + d
    print(f"after layer {i}: {R(x)}")
print("If a layer outputs zeros it is simply skipped; information still flows.")

# ---------------------------------------------------------------- 8. Tied head
header("8. Tied LM head: logits = similarity to every token's embedding")
E = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])  # 3-token vocab
h = torch.tensor([0.9, 0.8])                            # final hidden state
logits = h @ E.T
print(f"h = {R(h)}  logits = h @ E^T = {R(logits)}")
print(f"probabilities = {R(F.softmax(logits, -1))}")
print("The token whose embedding points the same way as h wins.")
print("SmolLM2 saves 28.3M parameters by reusing E here: the size of 8 whole layers.")
