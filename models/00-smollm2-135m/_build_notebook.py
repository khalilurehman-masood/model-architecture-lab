"""Builds smollm2_walkthrough.ipynb. Edit the cells here, then run:
    python _build_notebook.py && jupyter nbconvert --to notebook --execute --inplace smollm2_walkthrough.ipynb
"""
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


REPO = "khalilurehman-masood/model-architecture-lab"
NB = "models/00-smollm2-135m/smollm2_walkthrough.ipynb"

# =====================================================================
md(f"""
# SmolLM2, one number at a time

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/{NB})

This notebook runs every component from the [Model 0 notes](README.md) as a **plain Python program**:
lists, `for` loops, `+`, `*`, `math.exp`. No hidden PyTorch magic. Each step prints its arithmetic like a
calculator, then PyTorch does the same step and we check that both agree.

**Sentence:** `I love my country`. 4 words, 4 tokens.

| part | what | why |
|---|---|---|
| **Part 1** | A *tiny* SmolLM2: the exact same architecture, but 8 numbers per token, 2 heads, 2 layers and a 12-word vocabulary | small enough to print **every** number |
| **Part 2** | The *real* SmolLM2-135M: 576 numbers per token, 9 heads, 30 layers | the same plain-Python functions from Part 1 run layer 0 of the real model and match Hugging Face |

Runs on CPU. Part 1 needs nothing. Part 2 downloads ~270 MB the first time.
""")

md("""
## 0 · Setup and display helpers

Nothing about the model here, only printing and drawing. Every token gets one colour that stays the
same for the whole notebook, so you can follow each token's life.
""")

code('''
import math
import random

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from IPython.display import HTML, display

torch.set_grad_enabled(False)
TOKEN_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#8a63d2"]


def chips(words, notes=None, title=None):
    """Draw each token as a coloured chip, with an optional note under it."""
    html = f"<div style='font-weight:600;margin:6px 0'>{title}</div>" if title else ""
    html += "<div style='display:flex;gap:10px;flex-wrap:wrap;font-family:monospace'>"
    for i, w in enumerate(words):
        note = f"<div style='font-size:11px;color:#555;margin-top:3px'>{notes[i]}</div>" if notes else ""
        html += (f"<div style='text-align:center'><div style='background:{TOKEN_COLOURS[i % 6]};color:white;"
                 f"padding:5px 12px;border-radius:6px;font-weight:700'>{w}</div>{note}</div>")
    display(HTML(html + "</div>"))


def fmt(v, d=3):
    """[0.1234, -2.5] -> '[+0.123, -2.500]'"""
    return "[" + ", ".join(f"{x:+.{d}f}" for x in v) + "]"


def show_vectors(title, words, vectors, d=3):
    """Print one vector per token, labelled with the token."""
    print(title)
    for w, v in zip(words, vectors):
        print(f"   {w:>9} -> {fmt(v, d)}")


def heatmap(matrix, rows, cols, title, d=2, cmap="Blues", mask_upper=False, ax=None, masked_text="masked"):
    """Matrix as coloured cells with the numbers written in."""
    show = plt.subplots(figsize=(1 + 0.75 * len(cols), 0.9 + 0.5 * len(rows)))[1] if ax is None else ax
    vals = [[(float("nan") if (mask_upper and c > r) else matrix[r][c]) for c in range(len(cols))] for r in range(len(rows))]
    show.imshow(vals, cmap=cmap, aspect="auto")
    for r in range(len(rows)):
        for c in range(len(cols)):
            txt = masked_text if (mask_upper and c > r) else f"{matrix[r][c]:.{d}f}"
            dark = cmap == "Blues" and txt[:1].isdigit() and matrix[r][c] > 0.6
            show.text(c, r, txt, ha="center", va="center", fontsize=9,
                      color="white" if dark else ("black" if txt[:1] in "0123456789-+" else "#999"))
    show.set_xticks(range(len(cols)), cols)
    show.set_yticks(range(len(rows)), rows)
    for i, t in enumerate(show.get_yticklabels()):
        t.set_color(TOKEN_COLOURS[i % 6]); t.set_fontweight("bold")
    show.set_title(title, fontsize=10)
    if ax is None:
        plt.tight_layout(); plt.show()


def same(plain, torch_tensor, name):
    """Check that the plain-Python result equals PyTorch's."""
    diff = (torch.tensor(plain, dtype=torch.float64) - torch_tensor.double()).abs().max().item()
    print(f"{'OK ' if diff < 1e-4 else 'MISMATCH'} {name}: plain Python vs PyTorch, largest difference = {diff:.1e}")
''')

# =====================================================================
md("""
---
# Part 1 · A tiny SmolLM2 you can read entirely

Same design as the real model, just smaller:

| setting | tiny (this part) | real SmolLM2-135M |
|---|---|---|
| numbers per token (`D`) | **8** | 576 |
| query heads / key-value heads | **2 / 1** | 9 / 3 |
| numbers per head (`hd`) | **4** | 64 |
| MLP inner size (`F`) | **16** | 1536 |
| layers | **2** | 30 |
| vocabulary | **12 whole words** | 49,152 pieces |
| RoPE base | 100,000 | 100,000 |

The weights are random numbers rounded to 2 decimals, so the arithmetic stays readable. A random
model can't say anything sensible. The point is to watch *how* the numbers flow, and at the end
we prove this tiny model is computed exactly like Hugging Face's Llama code.
""")

code('''
D, H, H_KV, HD, F_DIM, LAYERS, BASE, EPS = 8, 2, 1, 4, 16, 2, 100000.0, 1e-5
VOCAB = ["<unk>", "I", "love", "my", "country", "you", "we", "our", "home", "is", "the", "."]

random.seed(7)
def rand_matrix(rows, cols, scale):
    """rows x cols list of lists, random numbers rounded to 2 decimals."""
    return [[round(random.uniform(-scale, scale), 2) for _ in range(cols)] for _ in range(rows)]
def rand_gamma(n):
    return [round(random.uniform(0.8, 1.2), 2) for _ in range(n)]

# A weight matrix W of shape (out, in), same convention as PyTorch's nn.Linear: out[j] = sum_i x[i] * W[j][i]
EMBED = rand_matrix(len(VOCAB), D, 1.0)
LAYER_WEIGHTS = []
for _ in range(LAYERS):
    LAYER_WEIGHTS.append({
        "input_norm": rand_gamma(D),
        "q": rand_matrix(H * HD, D, 0.6), "k": rand_matrix(H_KV * HD, D, 0.6), "v": rand_matrix(H_KV * HD, D, 0.6),
        "o": rand_matrix(D, H * HD, 0.6),
        "post_norm": rand_gamma(D),
        "gate": rand_matrix(F_DIM, D, 0.6), "up": rand_matrix(F_DIM, D, 0.6), "down": rand_matrix(D, F_DIM, 0.3),
    })
FINAL_NORM = rand_gamma(D)

print("embedding table:", len(EMBED), "words x", len(EMBED[0]), "numbers")
print("layer 0 q weight:", len(LAYER_WEIGHTS[0]["q"]), "x", len(LAYER_WEIGHTS[0]["q"][0]))
print("layer 0 k weight:", len(LAYER_WEIGHTS[0]["k"]), "x", len(LAYER_WEIGHTS[0]["k"][0]), "  <- smaller: only 1 key/value head")
''')

# --------------------------------------------------------------- 1 tokenizer
md("""
## 1 · Tokenizer: words → numbers

**What it's for:** the network can only do arithmetic, so each word becomes an integer id.

Here the tokenizer is the simplest possible one: split on spaces, look each word up in a list.
(The real SmolLM2 uses byte-pair pieces, see Part 2. For our sentence every word happens to be one
whole piece there too.)
""")

code('''
def tokenize(sentence, vocab):
    ids = []
    for word in sentence.split(" "):
        if word in vocab:
            ids.append(vocab.index(word))
        else:
            ids.append(0)  # <unk>
    return ids

sentence = "I love my country"
ids = tokenize(sentence, VOCAB)
words = [VOCAB[i] for i in ids]
T = len(ids)

for pos, (w, i) in enumerate(zip(words, ids)):
    print(f"position {pos}: {w!r:>10} -> id {i}")
chips(words, [f"id {i} · pos {p}" for p, i in enumerate(ids)], "The 4 tokens (colours stay the same all notebook)")
''')

# --------------------------------------------------------------- 2 embedding
md("""
## 2 · Embedding: id → a list of 8 numbers

**What it's for:** turns each id into a vector the model can compute with. It's just a table lookup:
**row number = token id.**
""")

code('''
print("The embedding table (12 words x 8 numbers). Rows used by our sentence are marked with <-")
for i, row in enumerate(EMBED):
    mark = f"  <- {VOCAB[i]!r} (position {ids.index(i)})" if i in ids else ""
    print(f"  id {i:>2} {VOCAB[i]:>8}: {fmt(row, 2)}{mark}")
''')

code('''
def embed(ids, table):
    vectors = []
    for i in ids:
        vectors.append(list(table[i]))   # copy row i
    return vectors

x = embed(ids, EMBED)
show_vectors("x = the residual stream after embedding (one list of 8 per token):", words, x, 2)

# PyTorch does the same with nn.Embedding / plain indexing:
same(x, torch.tensor(EMBED)[torch.tensor(ids)], "embedding")
heatmap(x, words, [f"n{j}" for j in range(D)], "Residual stream x: 4 tokens x 8 numbers", d=2, cmap="RdBu")
''')

md("""
> **Recap · residual stream.** From now on `x` (4 tokens × 8 numbers) flows through every layer. Layers
> never overwrite it. They compute a change and **add** it (`x = x + change`).
""")

# --------------------------------------------------------------- 3 rmsnorm
md("""
## 3 · RMSNorm: control the size of each token's vector

**What it's for:** each sub-block should see its input at a predictable size.

**Recipe, per token:** square each number → average → square root (that's the RMS, the "typical size")
→ divide each number by it → multiply each by its learned gain γ.

### Calculator: token `love`
""")

code('''
def rms_norm(vec, gamma, eps=EPS):
    squares = [v * v for v in vec]
    mean = sum(squares) / len(squares)
    rms = math.sqrt(mean + eps)
    return [gamma[i] * vec[i] / rms for i in range(len(vec))]

v = x[1]                      # token "love"
gamma = LAYER_WEIGHTS[0]["input_norm"]
squares = [a * a for a in v]
print("vector            ", fmt(v, 2))
print("squares           ", fmt(squares, 4))
print(f"mean of squares    = ({' + '.join(f'{s:.4f}' for s in squares)}) / 8 = {sum(squares)/8:.4f}")
rms = math.sqrt(sum(squares) / 8 + EPS)
print(f"rms                = sqrt({sum(squares)/8:.4f}) = {rms:.4f}")
print("vector / rms      ", fmt([a / rms for a in v]))
print("gamma             ", fmt(gamma, 2))
print("result (x gamma)  ", fmt(rms_norm(v, gamma)))
print()
print(f"first number, by hand: {gamma[0]} * {v[0]} / {rms:.4f} = {gamma[0] * v[0] / rms:.4f}")
''')

code('''
xn = [rms_norm(tok, gamma) for tok in x]
show_vectors("RMSNorm applied to every token separately:", words, xn)

# PyTorch version, written out with tensor operations:
xt = torch.tensor(x)
xn_t = torch.tensor(gamma) * xt / torch.sqrt(xt.pow(2).mean(-1, keepdim=True) + EPS)
same(xn, xn_t, "RMSNorm")

before = [math.sqrt(sum(a * a for a in t) / D) for t in x]
after = [math.sqrt(sum(a * a for a in t) / D) for t in xn]
chips(words, [f"rms {b:.2f} -> {a:.2f}" for b, a in zip(before, after)], "Typical size of each token's vector, before -> after")
''')

# --------------------------------------------------------------- 4 linear
md("""
## 4 · Linear layer (matrix multiply): the workhorse

**What it's for:** every projection (q, k, v, o, gate, up, down) is this one operation. Each output
number is a weighted sum of all input numbers: `out[j] = x[0]·W[j][0] + x[1]·W[j][1] + … + x[7]·W[j][7]`.

### Calculator: first number of `q` for token `love`
""")

code('''
def linear(vec, W):
    out = []
    for row in W:                                   # one row of W -> one output number
        total = 0.0
        for i in range(len(vec)):
            total += vec[i] * row[i]
        out.append(total)
    return out

Wq = LAYER_WEIGHTS[0]["q"]
v = xn[1]
terms = [f"({v[i]:+.3f} x {Wq[0][i]:+.2f})" for i in range(D)]
print("q[0] = " + " + ".join(terms[:4]))
print("     + " + " + ".join(terms[4:]))
print(f"     = {sum(v[i] * Wq[0][i] for i in range(D)):+.4f}")
print()
print("all 8 numbers of q for 'love':", fmt(linear(v, Wq)))
same(linear(v, Wq), torch.tensor(v) @ torch.tensor(Wq).T, "linear (one token)")
''')

# --------------------------------------------------------------- 5 qkv
md("""
## 5 · Attention, step 1: make q, k, v for every token

- **q (query):** what is this token looking for?
- **k (key):** what does this token contain?
- **v (value):** what will this token hand over if picked?

q has 8 numbers (2 heads × 4). k and v have only **4** (1 head × 4). That's GQA: both query heads
share one key/value head.
""")

code('''
w0 = LAYER_WEIGHTS[0]
q = [linear(t, w0["q"]) for t in xn]
k = [linear(t, w0["k"]) for t in xn]
v = [linear(t, w0["v"]) for t in xn]
show_vectors("q (8 numbers = head 0 | head 1):", words, q)
show_vectors("k (4 numbers, one shared head):", words, k)
show_vectors("v (4 numbers, one shared head):", words, v)
same(q, torch.tensor(xn) @ torch.tensor(w0["q"]).T, "q projection")
''')

md("""
## 6 · Split into heads

Just slicing: numbers 0–3 belong to head 0, numbers 4–7 to head 1. Each head runs its own small
attention in its own 4-number space.
""")

code('''
def split_heads(vec, n_heads, hd):
    return [vec[h * hd:(h + 1) * hd] for h in range(n_heads)]

q_heads = [split_heads(t, H, HD) for t in q]       # q_heads[token][head] -> 4 numbers
k_heads = [split_heads(t, H_KV, HD) for t in k]
v_heads = [split_heads(t, H_KV, HD) for t in v]
for t, w in enumerate(words):
    print(f"{w:>8}: q head0 {fmt(q_heads[t][0])} | q head1 {fmt(q_heads[t][1])} | k {fmt(k_heads[t][0])}")
''')

# --------------------------------------------------------------- 7 rope
md("""
## 7 · RoPE: stamp each token's position into q and k

**What it's for:** attention on its own can't tell word order. RoPE **rotates** q and k by an angle
that grows with position. When two rotated vectors are compared, only the *difference* in positions
remains. So attention sees relative distance.

With 4 numbers per head there are 2 pairs. Hugging Face pairs number *i* with number *i + 2*:
pair 0 = (n0, n2), pair 1 = (n1, n3).

**Speed of each pair:** `speed_i = BASE^(-2i/4)`. Angle = position × speed.
""")

code('''
def rope_angles(pos, hd, base=BASE):
    return [pos * base ** (-2 * i / hd) for i in range(hd // 2)]

for pos, w in enumerate(words):
    a = rope_angles(pos, HD)
    print(f"position {pos} ({w:>8}): pair0 angle = {a[0]:.4f} rad ({math.degrees(a[0]):6.1f} deg),"
          f"  pair1 angle = {a[1]:.6f} rad")
''')

code('''
def apply_rope(vec, pos, base=BASE):
    half = len(vec) // 2
    angles = rope_angles(pos, len(vec), base)
    out = list(vec)
    for i in range(half):
        a, b = vec[i], vec[i + half]                  # the pair
        c, s = math.cos(angles[i]), math.sin(angles[i])
        out[i] = a * c - b * s                        # standard 2-D rotation
        out[i + half] = b * c + a * s
    return out

# Calculator: q head 0 of "my" (position 2), pair 0 = (n0, n2)
vec = q_heads[2][0]
a, b = vec[0], vec[2]
ang = rope_angles(2, HD)[0]
print(f"pair 0 of 'my' head 0: a = {a:+.4f}, b = {b:+.4f}, angle = 2 x 1.0 = {ang:.1f} rad")
print(f"  new a = a*cos - b*sin = {a:+.4f}*{math.cos(ang):+.4f} - {b:+.4f}*{math.sin(ang):+.4f} = {a*math.cos(ang) - b*math.sin(ang):+.4f}")
print(f"  new b = b*cos + a*sin = {b:+.4f}*{math.cos(ang):+.4f} + {a:+.4f}*{math.sin(ang):+.4f} = {b*math.cos(ang) + a*math.sin(ang):+.4f}")
print("before:", fmt(vec), " after:", fmt(apply_rope(vec, 2)))
print("Length of the pair before/after:", round(math.hypot(a, b), 4), "->",
      round(math.hypot(apply_rope(vec, 2)[0], apply_rope(vec, 2)[2]), 4), "(rotation never changes length)")
''')

code('''
# Apply to every token's q heads and k head. v is NOT rotated.
q_rot = [[apply_rope(q_heads[t][h], t) for h in range(H)] for t in range(T)]
k_rot = [[apply_rope(k_heads[t][h], t) for h in range(H_KV)] for t in range(T)]

# PyTorch / Hugging Face style (rotate_half) for comparison:
def rotate_half_t(t):
    h = t.shape[-1] // 2
    return torch.cat([-t[..., h:], t[..., :h]], dim=-1)
pos = torch.arange(T, dtype=torch.float32)[:, None]
inv_freq = BASE ** (-torch.arange(0, HD, 2).float() / HD)
emb = torch.cat([pos * inv_freq, pos * inv_freq], dim=-1)              # (T, 4)
qt = torch.tensor(q_heads)[:, 0]                                       # head 0, (T, 4)
same([q_rot[t][0] for t in range(T)], qt * emb.cos() + rotate_half_t(qt) * emb.sin(), "RoPE")

# The key property: the score depends only on the distance between positions
qv, kv = q_heads[3][0], k_heads[1][0]
for p_q, p_k in [(3, 1), (5, 3), (12, 10)]:
    print(f"q at pos {p_q:>2}, k at pos {p_k:>2} (distance {p_q - p_k}): score = {sum(a*b for a, b in zip(apply_rope(qv, p_q), apply_rope(kv, p_k))):+.5f}")
''')

# --------------------------------------------------------------- 8 gqa
md("""
## 8 · GQA: share the one key/value head

Both query heads use key/value head 0. In code this is just "look up head `h // group`".
Nothing is copied in plain Python; PyTorch's `repeat_kv` makes real copies only so it can run everything
as one big matrix multiply.
""")

code('''
GROUP = H // H_KV   # query heads per key/value head
for h in range(H):
    print(f"query head {h} -> uses key/value head {h // GROUP}")
''')

# --------------------------------------------------------------- 9 scores
md("""
## 9 · Scores: how well does each query match each key?

`score = (q · k) / sqrt(4)`. The dot product multiplies matching numbers and adds them up. Dividing by
√(numbers per head) keeps scores from getting huge.

### Calculator: head 0, query `country` (pos 3) against key `love` (pos 1)
""")

code('''
def dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

qv, kv = q_rot[3][0], k_rot[1][0]
print("q (country, head 0, rotated):", fmt(qv))
print("k (love, kv head 0, rotated):", fmt(kv))
print("q . k = " + " + ".join(f"({qv[i]:+.3f} x {kv[i]:+.3f})" for i in range(HD)) + f" = {dot(qv, kv):+.4f}")
print(f"score = {dot(qv, kv):+.4f} / sqrt({HD}) = {dot(qv, kv) / math.sqrt(HD):+.4f}")
''')

code('''
scores = []                                     # scores[head][query][key]
for h in range(H):
    rows = []
    for i in range(T):
        rows.append([dot(q_rot[i][h], k_rot[j][h // GROUP]) / math.sqrt(HD) for j in range(T)])
    scores.append(rows)

fig, axes = plt.subplots(1, H, figsize=(9, 3))
for h in range(H):
    heatmap(scores[h], words, words, f"head {h}: raw scores (row reads column)", cmap="RdBu", ax=axes[h])
plt.tight_layout(); plt.show()
''')

# --------------------------------------------------------------- 10 mask + softmax
md("""
## 10 · Causal mask + softmax: who may each token read, and how much?

**Mask:** a token may not read tokens *after* it (it can't see the future), so those scores become −∞.
**Softmax:** turns a row of scores into weights that are all positive and sum to 1:
`weight_j = exp(score_j) / (exp(score_0) + … )`. And exp(−∞) = 0.

### Calculator: head 0, row `my` (pos 2)
""")

code('''
def softmax(xs):
    m = max(xs)                                  # subtract the max first: same result, no overflow
    exps = [math.exp(v - m) for v in xs]
    total = sum(exps)
    return [e / total for e in exps]

row = [scores[0][2][j] if j <= 2 else float("-inf") for j in range(T)]
m = max(row)
print("masked scores      :", ", ".join("-inf" if s == float("-inf") else f"{s:+.4f}" for s in row))
exps = [math.exp(s - m) for s in row]
print("exp(score - max)   :", ", ".join(f"{e:.4f}" for e in exps))
print(f"sum                = {' + '.join(f'{e:.4f}' for e in exps)} = {sum(exps):.4f}")
print("weights = exp/sum  :", ", ".join(f"{e/sum(exps):.4f}" for e in exps), f" -> they sum to {sum(e/sum(exps) for e in exps):.1f}")
''')

code('''
weights = []                                     # weights[head][query][key]
for h in range(H):
    weights.append([softmax([scores[h][i][j] if j <= i else float("-inf") for j in range(T)]) for i in range(T)])

fig, axes = plt.subplots(1, H, figsize=(9, 3))
for h in range(H):
    heatmap(weights[h], words, words, f"head {h}: attention weights", mask_upper=True, ax=axes[h])
plt.tight_layout(); plt.show()

for i, w in enumerate(words):
    chips(words[:i + 1], [f"{weights[0][i][j]:.2f}" for j in range(i + 1)], f"'{w}' reads (head 0 weights):")
''')

# --------------------------------------------------------------- 11 weighted sum
md("""
## 11 · Weighted sum of values: information moves between tokens

Each token's output = its weights × the `v` of the tokens it can see. **This is the only place in the
whole model where tokens exchange information.**

### Calculator: head 0, token `country`
""")

code('''
def weighted_sum(ws, vectors):
    out = [0.0] * len(vectors[0])
    for wgt, vec in zip(ws, vectors):
        for d in range(len(vec)):
            out[d] += wgt * vec[d]
    return out

i = 3
for j in range(T):
    print(f"  {weights[0][i][j]:.4f} x v[{words[j]:>8}] = {weights[0][i][j]:.4f} x {fmt(v_heads[j][0])} = {fmt([weights[0][i][j]*a for a in v_heads[j][0]])}")
print("  sum (output of head 0 for 'country') =", fmt(weighted_sum(weights[0][i], [v_heads[j][0] for j in range(T)])))
''')

code('''
head_out = [[weighted_sum(weights[h][i], [v_heads[j][h // GROUP] for j in range(T)]) for h in range(H)] for i in range(T)]
for i, w in enumerate(words):
    print(f"{w:>8}: head0 {fmt(head_out[i][0])} | head1 {fmt(head_out[i][1])}")
''')

# --------------------------------------------------------------- 12 merge + o
md("""
## 12 · Merge heads + output projection

Glue the 2 heads (4 + 4 numbers) back into 8, then mix them with one more linear layer (`o`).
""")

code('''
merged = [head_out[i][0] + head_out[i][1] for i in range(T)]      # list + list = joined list
attn_out = [linear(m, w0["o"]) for m in merged]
show_vectors("attention output (the change attention wants to add):", words, attn_out)
''')

# --------------------------------------------------------------- 13 residual
md("""
## 13 · Residual add: `a + b = c`, number by number

### Calculator: token `I`
""")

code('''
def add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

print("   x      ", fmt(x[0]))
print(" + change ", fmt(attn_out[0]))
print(" = new x  ", fmt(add(x[0], attn_out[0])))
x_mid = [add(x[t], attn_out[t]) for t in range(T)]
''')

# --------------------------------------------------------------- 14 mlp
md("""
## 14 · MLP (SwiGLU): process each token on its own

1. `gate = linear(x, W_gate)` and `up = linear(x, W_up)`: 8 → 16 numbers each
2. `silu(gate)`: a smooth switch. About 0 for negative numbers, about the number itself for positive ones
3. multiply `silu(gate) × up` number by number: the gate decides how much of each `up` number passes
4. `down`: 16 → 8 numbers

### Calculator: SiLU
""")

code('''
def silu(z):
    return z / (1 + math.exp(-z))       # = z * sigmoid(z)

for z in [-4, -1, 0, 1, 4]:
    print(f"silu({z:+d}) = {z:+d} / (1 + exp({-z:+d})) = {silu(z):+.4f}")
''')

code('''
def mlp(vec, w):
    gate = linear(vec, w["gate"])
    up = linear(vec, w["up"])
    hidden = [silu(gate[i]) * up[i] for i in range(len(gate))]
    return linear(hidden, w["down"])

t = 1  # token "love"
h_in = rms_norm(x_mid[t], w0["post_norm"])
gate, up = linear(h_in, w0["gate"]), linear(h_in, w0["up"])
print("token 'love', after post-attention RMSNorm:", fmt(h_in))
print("gate (16)        :", fmt(gate, 2))
print("silu(gate)       :", fmt([silu(g) for g in gate], 2))
print("up (16)          :", fmt(up, 2))
print("silu(gate) x up  :", fmt([silu(g) * u for g, u in zip(gate, up)], 2))
print("down -> 8 numbers:", fmt(mlp(h_in, w0)))
print(f"e.g. number 0: silu({gate[0]:+.3f}) x {up[0]:+.3f} = {silu(gate[0]):+.3f} x {up[0]:+.3f} = {silu(gate[0]) * up[0]:+.4f}")

g = torch.tensor(h_in)
same(mlp(h_in, w0), F.linear(F.silu(F.linear(g, torch.tensor(w0["gate"]))) * F.linear(g, torch.tensor(w0["up"])), torch.tensor(w0["down"])), "MLP")
''')

# --------------------------------------------------------------- 15 full layer
md("""
## 15 · The whole decoder layer as one plain program

Everything above, joined in order. Read it top to bottom: it **is** the layer.
""")

code('''
def attention(xs, w, cfg):
    """xs: list of token vectors (already normalised). Returns (outputs, weights[head][query][key])."""
    H, H_KV, HD, base = cfg["H"], cfg["H_KV"], cfg["HD"], cfg["BASE"]
    group, T = H // H_KV, len(xs)
    q = [split_heads(linear(t, w["q"]), H, HD) for t in xs]
    k = [split_heads(linear(t, w["k"]), H_KV, HD) for t in xs]
    v = [split_heads(linear(t, w["v"]), H_KV, HD) for t in xs]
    q = [[apply_rope(q[p][h], p, base) for h in range(H)] for p in range(T)]
    k = [[apply_rope(k[p][h], p, base) for h in range(H_KV)] for p in range(T)]
    all_weights, outputs = [], []
    for h in range(H):
        kv = h // group
        head_weights = []
        for i in range(T):
            row = [dot(q[i][h], k[j][kv]) / math.sqrt(HD) if j <= i else float("-inf") for j in range(T)]
            head_weights.append(softmax(row))
        all_weights.append(head_weights)
    for i in range(T):
        merged = []
        for h in range(H):
            merged += weighted_sum(all_weights[h][i], [v[j][h // group] for j in range(T)])
        outputs.append(linear(merged, w["o"]))
    return outputs, all_weights


def decoder_layer(xs, w, cfg):
    normed = [rms_norm(t, w["input_norm"], cfg["EPS"]) for t in xs]
    attn, attn_weights = attention(normed, w, cfg)
    xs = [add(xs[t], attn[t]) for t in range(len(xs))]                       # residual add 1
    xs = [add(t, mlp(rms_norm(t, w["post_norm"], cfg["EPS"]), w)) for t in xs]  # residual add 2
    return xs, attn_weights


TINY = {"H": H, "H_KV": H_KV, "HD": HD, "BASE": BASE, "EPS": EPS}
out0, _ = decoder_layer(x, LAYER_WEIGHTS[0], TINY)
show_vectors("output of layer 0:", words, out0)
''')

# --------------------------------------------------------------- 16 lm head
md("""
## 16 · Stack the layers, final norm, LM head → a guess for the next word

**LM head (tied):** the score for each vocabulary word = dot product of the final vector with that
word's **embedding row**. Same table as step 2, reused. Softmax turns the scores into probabilities.
Every position guesses the word that comes *after* it.
""")

code('''
def model_forward(ids, embed_table, layers, final_norm, cfg, trace=None):
    xs = embed(ids, embed_table)
    if trace is not None: trace.append(("embedding", [list(t) for t in xs]))
    for n, w in enumerate(layers):
        xs, _ = decoder_layer(xs, w, cfg)
        if trace is not None: trace.append((f"after layer {n}", [list(t) for t in xs]))
    xs = [rms_norm(t, final_norm, cfg["EPS"]) for t in xs]
    logits = [[dot(t, row) for row in embed_table] for t in xs]      # tied LM head
    return logits

trace = []
logits = model_forward(ids, EMBED, LAYER_WEIGHTS, FINAL_NORM, TINY, trace)

for stage, vecs in trace:
    show_vectors(stage, words, vecs, 2)
''')

code('''
probs = [softmax(l) for l in logits]
best = [max(range(len(VOCAB)), key=lambda j: p[j]) for p in probs]
final = rms_norm(trace[-1][1][3], FINAL_NORM)          # final vector of 'country'
wid = best[3]
print(f"Calculator, position 3 ('country'): score for the word '{VOCAB[wid]}' = final vector . embedding row of '{VOCAB[wid]}'")
print("  final vector :", fmt(final))
print("  embedding row:", fmt(EMBED[wid], 2))
print("  score = " + " + ".join(f"({final[i]:+.2f} x {EMBED[wid][i]:+.2f})" for i in range(D)) + f" = {dot(final, EMBED[wid]):+.4f}")
print("  all 12 scores:", ", ".join(f"{VOCAB[j]} {logits[3][j]:+.2f}" for j in range(len(VOCAB))))
fig, axes = plt.subplots(1, T, figsize=(14, 3), sharey=True)
for t in range(T):
    axes[t].bar(range(len(VOCAB)), probs[t], color=TOKEN_COLOURS[t])
    axes[t].set_xticks(range(len(VOCAB)), VOCAB, rotation=90, fontsize=8)
    axes[t].set_title(f"after '{words[t]}'", fontsize=10)
plt.suptitle("Next-word probabilities at each position (random weights, so the guesses mean nothing)", fontsize=10)
plt.tight_layout(); plt.show()
chips(words, [f"guesses '{VOCAB[b]}' ({probs[t][b]:.2f})" for t, b in enumerate(best)], "Each position's top guess")
''')

# --------------------------------------------------------------- 17 proof
md("""
## 17 · Proof: our plain program = Hugging Face's Llama code

Build a real Hugging Face `LlamaForCausalLM` (the class SmolLM2 uses) with the tiny settings, put our
numbers into it, and compare the outputs.
""")

code('''
from transformers import LlamaConfig, LlamaForCausalLM

cfg = LlamaConfig(vocab_size=len(VOCAB), hidden_size=D, intermediate_size=F_DIM, num_hidden_layers=LAYERS,
                  num_attention_heads=H, num_key_value_heads=H_KV, rope_theta=BASE, rms_norm_eps=EPS,
                  tie_word_embeddings=True, max_position_embeddings=64)
hf_tiny = LlamaForCausalLM(cfg).eval()

sd = {"model.embed_tokens.weight": torch.tensor(EMBED), "model.norm.weight": torch.tensor(FINAL_NORM)}
names = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
         "input_norm": "input_layernorm", "post_norm": "post_attention_layernorm"}
for n, w in enumerate(LAYER_WEIGHTS):
    for ours, theirs in names.items():
        sd[f"model.layers.{n}.{theirs}.weight"] = torch.tensor(w[ours])
hf_tiny.load_state_dict(sd, strict=False)

hf_logits = hf_tiny(torch.tensor([ids])).logits[0]
same(logits, hf_logits, "whole tiny model (logits)")
''')

# =====================================================================
md("""
---
# Part 2 · The real SmolLM2-135M

Same functions, real weights. Now each token carries **576** numbers, so we print only the first few.
Layer 0 runs through the **plain-Python** program from Part 1 and is checked against Hugging Face.
All 30 layers would take a long time in pure Python, so for the full model we use Hugging Face's
output and look inside it.
""")

code('''
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(CKPT)
model = AutoModelForCausalLM.from_pretrained(CKPT, attn_implementation="eager").float().eval()
c = model.config
print(f"D={c.hidden_size}, heads={c.num_attention_heads}, kv heads={c.num_key_value_heads}, "
      f"head dim={c.hidden_size // c.num_attention_heads}, MLP={c.intermediate_size}, layers={c.num_hidden_layers}, vocab={c.vocab_size}")
''')

md("""
## 1 · The real tokenizer

Byte-pair pieces, not whole words in general. `Ġ` means "starts with a space". For *this* sentence,
every word is one whole piece.
""")

code('''
real_ids = tok(sentence).input_ids
pieces = tok.convert_ids_to_tokens(real_ids)
real_words = [p.replace("Ġ", "␣") for p in pieces]
for p, (w, i) in enumerate(zip(real_words, real_ids)):
    print(f"position {p}: {w!r:>11} -> id {i}")
chips(real_words, [f"id {i}" for i in real_ids], "Real tokens (␣ = leading space)")

for test in ["I love my country", "paracetamol", "Urdu: پاکستان"]:
    print(f"{test!r:>22} -> {tok.convert_ids_to_tokens(tok(test).input_ids)}")
''')

md("""
## 2 · Pull the real weights into plain Python lists

Same dictionary layout as the tiny model, so the **same functions** work unchanged.
""")

code('''
def layer_as_lists(n):
    L = model.model.layers[n]
    return {"input_norm": L.input_layernorm.weight.tolist(), "post_norm": L.post_attention_layernorm.weight.tolist(),
            "q": L.self_attn.q_proj.weight.tolist(), "k": L.self_attn.k_proj.weight.tolist(),
            "v": L.self_attn.v_proj.weight.tolist(), "o": L.self_attn.o_proj.weight.tolist(),
            "gate": L.mlp.gate_proj.weight.tolist(), "up": L.mlp.up_proj.weight.tolist(),
            "down": L.mlp.down_proj.weight.tolist()}

REAL = {"H": c.num_attention_heads, "H_KV": c.num_key_value_heads, "HD": c.hidden_size // c.num_attention_heads,
        "BASE": c.rope_theta if hasattr(c, "rope_theta") else c.rope_parameters["rope_theta"], "EPS": c.rms_norm_eps}
real_layer0 = layer_as_lists(0)
real_x = [model.model.embed_tokens.weight[i].tolist() for i in real_ids]
print("q weight:", len(real_layer0["q"]), "x", len(real_layer0["q"][0]), "| k weight:", len(real_layer0["k"]), "x", len(real_layer0["k"][0]))
show_vectors("embedding, first 6 of 576 numbers per token:", real_words, [t[:6] for t in real_x], 4)
''')

md("""
## 3 · Layer 0 of the real model, in plain Python

About 14 million multiply-adds with `for` loops: takes about a second. Then we grab Hugging Face's
own layer-0 output with a hook and compare.
""")

code('''
import time
t0 = time.time()
plain_out0, plain_w0 = decoder_layer(real_x, real_layer0, REAL)
print(f"plain Python layer 0 took {time.time() - t0:.1f} s")

captured = {}
hook = model.model.layers[0].register_forward_hook(lambda m, i, o: captured.update(out=o[0] if isinstance(o, tuple) else o))
out = model(torch.tensor([real_ids]), output_attentions=True, output_hidden_states=True)
hook.remove()

same(plain_out0, captured["out"][0], "real layer 0 output")
same(plain_w0, out.attentions[0][0], "real layer 0 attention weights (all 9 heads)")
show_vectors("layer 0 output, first 6 numbers per token:", real_words, [t[:6] for t in plain_out0], 4)
''')

md("""
## 4 · What each token reads: real attention, all 9 heads

Rows are readers, columns are what they read. `I` can only read itself. Notice how much weight goes
to the very first token: the **attention sink** from the notes.
""")

code('''
def show_heads(layer):
    att = out.attentions[layer][0]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for h in range(9):
        heatmap(att[h].tolist(), real_words, real_words, f"layer {layer} · head {h}", mask_upper=True, ax=axes[h // 3][h % 3], masked_text="")
    plt.suptitle(f"Layer {layer}: attention weights of all 9 heads (row reads column; blank = masked future)", fontsize=12)
    plt.tight_layout(); plt.show()

show_heads(0)
show_heads(15)
show_heads(29)
''')

md("""
## 5 · Each token's life: the size of its vector, layer by layer

`hidden_states[k]` is the residual stream after layer *k* − 1. Watch the first token: around layer 11 its
vector suddenly becomes enormous. That's the "massive activation" that makes it an attention sink.
""")

code('''
hs = out.hidden_states                                  # 31 tensors of (1, 4, 576)
plt.figure(figsize=(9, 3.5))
for t, w in enumerate(real_words):
    plt.plot(range(-1, len(hs) - 2), [hs[k][0, t].norm().item() for k in range(len(hs) - 1)], label=w, color=TOKEN_COLOURS[t], lw=2)
plt.yscale("log"); plt.xlabel("after layer n  (−1 = the embedding)"); plt.ylabel("vector size (log scale)")
plt.legend(); plt.title("Size of each token's vector as it moves up the model"); plt.tight_layout(); plt.show()
''')

md("""
## 6 · Each token's life: what it would predict at every layer (logit lens)

At every layer, apply the final norm + LM head early and read the top guess. Each position is
guessing the **next** word.
""")

code('''
rows = []
for k in range(len(hs)):
    h = hs[k][0] if k == len(hs) - 1 else model.model.norm(hs[k][0])   # the last entry is already normed
    p = torch.softmax(model.lm_head(h), -1)
    top_p, top_i = p.max(-1)
    rows.append([(tok.decode([i]).replace(" ", "␣").replace("\\n", "\\\\n"), pp) for i, pp in zip(top_i.tolist(), top_p.tolist())])

html = "<table style='border-collapse:collapse;font-family:monospace;font-size:12px'><tr><th></th>"
html += "".join(f"<th style='color:{TOKEN_COLOURS[t]};padding:3px 10px'>after {w}</th>" for t, w in enumerate(real_words)) + "</tr>"
for k, row in enumerate(rows):
    name = "embedding" if k == 0 else ("output" if k == len(rows) - 1 else f"layer {k - 1}")
    html += f"<tr><td style='color:#666;padding:2px 8px'>{name}</td>"
    for word, pp in row:
        shade = int(255 - 180 * pp)
        html += f"<td style='background:rgb({shade},{shade+10 if shade < 245 else 255},255);padding:2px 10px'>{word} <span style='color:#666'>{pp:.2f}</span></td>"
    html += "</tr>"
display(HTML(html + "</table>"))
''')

md("""
## 7 · The final prediction

Only the last position matters when generating: what comes after `country`?
""")

code('''
p = torch.softmax(out.logits[0, -1], -1)
top_p, top_i = p.topk(10)
labels = [tok.decode([i]).replace(" ", "␣").replace("\\n", "\\\\n") for i in top_i.tolist()]
plt.figure(figsize=(9, 3))
plt.barh(range(10)[::-1], top_p.tolist(), color=TOKEN_COLOURS[3])
plt.yticks(range(10)[::-1], labels); plt.xlabel("probability")
plt.title("Top 10 next tokens after 'I love my country'"); plt.tight_layout(); plt.show()

gen = model.generate(torch.tensor([real_ids]), max_new_tokens=12, do_sample=False)
print("greedy continuation:", tok.decode(gen[0]))
''')

md("""
---
### What to try next

- Change `sentence` in Part 1 to other words from `VOCAB` and rerun: watch the attention grids change size.
- In Part 2, try `sentence = "Water is hot"` or a short Urdu phrase and compare the token chips.
- In section 3 of Part 2, run `decoder_layer` on `layer_as_lists(5)` with the output of layer 4 from
  `hs[5]`, and check it against `hs[6]`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "smollm2_walkthrough.ipynb")
print("wrote smollm2_walkthrough.ipynb with", len(cells), "cells")
