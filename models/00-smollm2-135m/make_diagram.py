"""
Draws figures/full_model.svg: the whole of SmolLM2-135M, every operation of
one decoder layer, with real shapes and the life of each of the 5 tokens of
"The capital of France is".

Tensors are drawn to scale: every tensor is 5 coloured strips (one per token,
same colour all the way down), and strip width is proportional to the feature
size (576, 192, 64, 1536 ...). So you can *see* k_proj shrink, the MLP
expand, and the heads split and merge.

The attention weights, RoPE angles and final predictions are real numbers
computed from the checkpoint (~270 MB download on first run).

    python make_diagram.py
"""
import html
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "The capital of France is"
OUT = Path(__file__).parent / "figures" / "full_model.svg"

# ---------------------------------------------------------------- style
TOK_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # one hue per token, fixed order
INK, INK2, LINE, PANEL, ACCENT = "#191919", "#666666", "#c8c8c8", "#f6f6f4", "#0e3d7e"
SANS = "Inter, Segoe UI, Helvetica, Arial, sans-serif"
MONO = "Consolas, Menlo, monospace"
W = 1500
X_LABEL, X_DRAW, X_SHAPE = 24, 330, 1150     # three columns: what / picture / shape+params
SCALE = 0.25                                  # px per feature: 576 -> 144 px
STRIP, GAP = 7, 2                             # one token = 7 px tall strip


def esc(s):
    return html.escape(str(s))


class Canvas:
    def __init__(self):
        self.parts, self.y = [], 0

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, fill=INK, weight=400, anchor="start", font=SANS, italic=False):
        st = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                 f'text-anchor="{anchor}" font-family="{font}"{st}>{esc(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke="none", rx=3, sw=1, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def line(self, x1, y1, x2, y2, stroke=LINE, sw=1.5, arrow=False, dash=None):
        m = ' marker-end="url(#arrow)"' if arrow else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{m}{d}/>')

    def path(self, d, stroke=LINE, sw=1.5, fill="none", arrow=False, dash=None):
        m = ' marker-end="url(#arrow)"' if arrow else ""
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}"{m}{da}/>')

    # ---- a tensor: `groups` blocks of 5 token strips, each block `dim` features wide
    def tensor(self, x, y, dim, groups=1, gap=4, title=None):
        w = max(dim * SCALE, 3)
        for g in range(groups):
            gx = x + g * (w + gap)
            for t in range(5):
                self.rect(gx, y + t * (STRIP + GAP), w, STRIP, TOK_COL[t], rx=1.5)
        total_w = groups * w + (groups - 1) * gap
        if title:
            self.text(x + total_w / 2, y - 5, title, 11, INK2, anchor="middle")
        return total_w, 5 * (STRIP + GAP) - GAP

    # ---- one step row: label on the left, picture in the middle, shape on the right
    def step(self, n, name, desc, shape, params="", height=60, code=None):
        y = self.y
        lines = len(desc) if isinstance(desc, list) else 1
        height = max(height, 34 + 16 * lines + (16 if code else 0) + 10)
        self.text(X_LABEL, y + 16, f"{n}", 12, INK2, 600)
        self.text(X_LABEL + 28, y + 16, name, 14, INK, 600)
        for i, d in enumerate(desc if isinstance(desc, list) else [desc]):
            self.text(X_LABEL + 28, y + 34 + i * 16, d, 12, INK2)
        if code:
            code = code.replace("ᵀ", ".T")
            self.text(X_LABEL + 28, y + 34 + 16 * len(desc if isinstance(desc, list) else [desc]), code, 11, ACCENT, font=MONO)
        self.text(X_SHAPE, y + 16, shape.replace("→", "->"), 13, INK, 600, font=MONO)
        if params:
            self.text(X_SHAPE, y + 34, params, 12, INK2)
        self.line(X_LABEL, y + height - 6, W - 24, y + height - 6, "#ececec", 1)
        self.y += height
        return y

    def section(self, title, sub=""):
        self.y += 18
        self.rect(16, self.y, W - 32, 34, PANEL, rx=6)
        self.text(30, self.y + 23, title, 16, INK, 700)
        if sub:
            self.text(W - 30, self.y + 23, sub, 12, INK2, anchor="end")
        self.y += 50


def real_numbers():
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float32, attn_implementation="eager").eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    att0 = out.attentions[0][0]                     # layer 0: (9 heads, 5, 5)
    probs = torch.softmax(out.logits[0], -1)        # (5, 49152)
    top = []
    for t in range(probs.shape[0]):
        v, i = probs[t].topk(3)
        top.append([(tok.decode([a]), b) for a, b in zip(i.tolist(), v.tolist())])
    pieces = [tok.decode([i]) for i in ids[0].tolist()]
    return ids[0].tolist(), pieces, att0, top


def draw():
    ids, pieces, att0, top = real_numbers()
    show = [p.replace(" ", "␣") for p in pieces]
    c = Canvas()

    # ------------------------------------------------------------ header
    c.y = 20
    c.text(24, c.y + 22, "SmolLM2-135M, every operation, one prompt", 26, INK, 700)
    c.text(24, c.y + 46, f'Prompt "{PROMPT}" → 5 tokens. Each token keeps its colour from input to prediction, so you can follow its life through the model.', 14, INK2)
    c.y += 64
    for t, s in enumerate(show):
        x = 24 + t * 150
        c.rect(x, c.y, 16, 16, TOK_COL[t], rx=3)
        c.text(x + 24, c.y + 13, f"{s}  (pos {t})", 13, INK, 600, font=MONO)
    c.y += 30
    c.text(24, c.y + 12, "How to read a tensor: one strip per token, strip width proportional to the number of features "
           f"(576 features = {576*SCALE:.0f} px). Shapes are (batch, tokens, features) or (batch, heads, tokens, head_dim). Batch = 1.", 12, INK2)
    c.y += 20
    # column headers
    c.y += 14
    c.text(X_LABEL, c.y, "STEP", 11, INK2, 700)
    c.text(X_DRAW, c.y, "WHAT HAPPENS TO THE 5 TOKENS", 11, INK2, 700)
    c.text(X_SHAPE, c.y, "SHAPE  ·  PARAMETERS", 11, INK2, 700)
    c.y += 6

    # ------------------------------------------------------------ input
    c.section("A · Input: text → numbers", "runs once")
    y = c.step("A1", "Tokenizer (byte-level BPE)", ["Splits text into pieces from a", "49,152-entry vocabulary. ␣ = leading space."],
               "text → (1, 5) ints", "no parameters", 84)
    for t in range(5):
        x = X_DRAW + t * 150
        c.rect(x, y + 6, 136, 30, "#ffffff", TOK_COL[t], 6, 2)
        c.text(x + 68, y + 26, show[t], 14, INK, 600, "middle", MONO)
        c.text(x + 68, y + 54, f"id {ids[t]}", 12, INK2, anchor="middle", font=MONO)
        c.text(x + 68, y + 70, f"position {t}", 11, INK2, anchor="middle")

    y = c.step("A2", "Embedding lookup", ["Row `id` of a 49,152 × 576 table.", "Same token → same row, wherever it is."],
               "(1, 5) → (1, 5, 576)", "28,311,552 params (21%)", 74, "embed_tokens(ids)")
    w, h = c.tensor(X_DRAW, y + 14, 576)
    for t in range(5):
        c.text(X_DRAW + w + 10, y + 14 + t * (STRIP + GAP) + 7, f"{show[t]}: 576 numbers", 10.5, INK2, font=MONO)
    c.text(X_DRAW + w + 150, y + 34, "this is the residual stream: it flows down through all 30 layers", 12, ACCENT, italic=True)

    # ------------------------------------------------------------ layer 0
    c.section("B · Decoder layer 0, every operation", "layers 1–29 are identical (own weights)")
    y = c.step("B1", "Residual stream in", "x: 5 vectors of 576 numbers", "(1, 5, 576)", "", 58)
    c.tensor(X_DRAW, y + 10, 576, title=None)
    c.text(X_DRAW + 160, y + 30, "a copy of x skips around the attention block (rejoins at B11)", 12, INK2)

    y = c.step("B2", "RMSNorm (input_layernorm)", ["Divide each token's vector by its RMS,", "then scale each channel by learned γ."],
               "(1, 5, 576) → same", "576 params", 70, "x / rms(x) * γ")
    c.tensor(X_DRAW, y + 10, 576)
    c.text(X_DRAW + 160, y + 30, "each strip rescaled on its own: tokens never mix here", 12, INK2)

    y = c.step("B3", "Project to Q, K, V", ["Three matrices. K and V are 3× smaller:", "only 3 key/value heads (GQA)."],
               "q (1,5,576)  k,v (1,5,192)", "331,776 + 110,592 + 110,592", 82, "q_proj · k_proj · v_proj")
    c.tensor(X_DRAW, y + 22, 576, title="q  576")
    c.tensor(X_DRAW + 200, y + 22, 192, title="k  192")
    c.tensor(X_DRAW + 290, y + 22, 192, title="v  192")
    c.text(X_DRAW + 390, y + 46, "q: what am I looking for?   k: what do I contain?   v: what do I hand over?", 12, INK2)

    y = c.step("B4", "Split into heads", ["576 = 9 heads × 64,  192 = 3 heads × 64.", "Each head works in its own 64-dim slice."],
               "q (1,9,5,64)  k,v (1,3,5,64)", "reshape, no params", 82, ".view(...).transpose(1, 2)")
    c.tensor(X_DRAW, y + 22, 64, 9, 3, "q: 9 heads × 64")
    c.tensor(X_DRAW + 200, y + 22, 64, 3, 3, "k: 3 heads")
    c.tensor(X_DRAW + 290, y + 22, 64, 3, 3, "v: 3 heads")

    # RoPE with real angles of the fastest pair (1 rad per position)
    y = c.step("B5", "RoPE on q and k (not v)", ["Rotate 32 pairs per head by position × speed.", "Shown: fastest pair, 1 radian per position."],
               "shapes unchanged", "cos, sin (1, 5, 64) · no params", 96, "q*cos + rotate_half(q)*sin")
    for t in range(5):
        cx, cy, r = X_DRAW + 40 + t * 110, y + 46, 26
        c.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{LINE}" stroke-width="1.2"/>')
        ang = t * 1.0
        c.line(cx, cy, cx + r * math.cos(-ang), cy + r * math.sin(-ang), TOK_COL[t], 3)
        c.text(cx, cy + r + 16, f"pos {t}: {math.degrees(ang):.0f}°", 11, INK2, anchor="middle")
    c.text(X_DRAW + 570, y + 32, "slowest of the 32 pairs: 0.0000143 rad", 12, INK2)
    c.text(X_DRAW + 570, y + 48, "per position. Fast pairs = nearby detail,", 12, INK2)
    c.text(X_DRAW + 570, y + 64, "slow pairs = long range.", 12, INK2)

    # GQA sharing
    y = c.step("B6", "Share K/V across heads (GQA)", ["Each KV head serves 3 query heads.", "repeat_kv copies it, no new numbers."],
               "k,v (1,3,5,64) → (1,9,5,64)", "no params · KV cache 3× smaller", 96, "repeat_kv(k, 3)")
    qx = [X_DRAW + i * 46 for i in range(9)]
    kx = [X_DRAW + 46 + g * 138 for g in range(3)]
    for i in range(9):
        c.rect(qx[i], y + 8, 36, 18, "#eef4fc", ACCENT, 3, 1)
        c.text(qx[i] + 18, y + 21, f"q{i}", 11, ACCENT, 600, "middle")
        c.line(qx[i] + 18, y + 26, kx[i // 3] + 18, y + 62, ACCENT, 1)
    for g in range(3):
        c.rect(kx[g], y + 62, 36, 18, ACCENT, rx=3)
        c.text(kx[g] + 18, y + 75, f"kv{g}", 11, "#ffffff", 600, "middle")
    c.text(X_DRAW + 450, y + 30, "query heads 0–2 read kv head 0,", 12, INK2)
    c.text(X_DRAW + 450, y + 46, "3–5 read kv 1, 6–8 read kv 2", 12, INK2)

    y = c.step("B7", "Scores = q · k / √64", ["Every token scores every token, per head.", "√64 = 8 keeps softmax from saturating."],
               "(1, 9, 5, 5)", "no params · grows as tokens²", 60, "q @ k.transpose(-2,-1) / 8")
    for hh in range(9):
        gx = X_DRAW + hh * 58
        for a in range(5):
            for b in range(5):
                c.rect(gx + b * 9, y + 6 + a * 9, 8, 8, "#d9d9d9", rx=1)
    c.text(X_DRAW + 530, y + 24, "9 grids of 5 × 5", 12, INK2)
    c.text(X_DRAW + 530, y + 40, "row = reader, col = read", 12, INK2)

    # Causal mask + softmax with REAL layer-0 attention (mean over heads)
    mean_att = att0.mean(0)
    y = c.step("B8", "Causal mask + softmax", ["Future scores → −∞, then each row → weights", "summing to 1. Real layer-0 weights shown", "(average of the 9 heads)."],
               "(1, 9, 5, 5)", "no params", 280, "masked_fill(future, -inf).softmax(-1)")
    cell, gx, gy = 44, X_DRAW + 110, y + 40
    for b in range(5):
        c.text(gx + b * cell + cell / 2, gy - 8, show[b], 11, TOK_COL[b], 700, "middle", MONO)
    c.text(gx + 2.5 * cell, gy - 24, "key: who is being looked at", 11, INK2, anchor="middle")
    for a in range(5):
        c.text(gx - 8, gy + a * cell + cell / 2 + 4, show[a], 11, TOK_COL[a], 700, "end", MONO)
        for b in range(5):
            x0, y0 = gx + b * cell, gy + a * cell
            if b > a:
                c.rect(x0 + 1, y0 + 1, cell - 2, cell - 2, "#f3f3f3", rx=2)
                c.text(x0 + cell / 2, y0 + cell / 2 + 4, "×", 12, "#bbbbbb", anchor="middle")
            else:
                v = mean_att[a, b].item()
                shade = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"][min(int(v * 7), 6)]
                c.rect(x0 + 1, y0 + 1, cell - 2, cell - 2, shade, rx=2)
                c.text(x0 + cell / 2, y0 + cell / 2 + 4, f"{v:.2f}", 10, "#ffffff" if v > 0.43 else INK, anchor="middle")
    c.text(gx - 90, gy + 2.5 * cell, "query", 11, INK2, anchor="middle")
    c.text(gx - 90, gy + 2.5 * cell + 14, "(reader)", 11, INK2, anchor="middle")
    # "who can see whom" arrows panel
    ax = gx + 5 * cell + 50
    c.text(ax, gy - 8, "which tokens each token can read:", 12, INK, 600)
    for a in range(5):
        yy = gy + 8 + a * 34
        c.text(ax, yy + 10, show[a], 12, TOK_COL[a], 700, font=MONO)
        for b in range(a + 1):
            c.rect(ax + 90 + b * 62, yy, 56, 16, TOK_COL[b], rx=3)
            c.text(ax + 118 + b * 62, yy + 12, show[b], 10, "#ffffff", 700, "middle", MONO)
        c.text(ax + 90 + 5 * 62 + 6, yy + 12, f"{a + 1} visible", 11, INK2)
    c.text(ax, gy + 190, '"The" can only read itself; "is" reads all five.', 12, ACCENT, italic=True)

    y = c.step("B9", "Weighted sum of values", ["Each token's output = weights × v of the", "tokens it can see. Info moves between tokens."],
               "(1,9,5,5) @ (1,9,5,64) → (1,9,5,64)", "no params", 74, "weights @ v")
    c.tensor(X_DRAW, y + 22, 64, 9, 3, "9 heads × 64, now mixed across tokens")

    y = c.step("B10", "Merge heads + output projection", ["Glue 9 × 64 back into 576, then mix", "the heads' findings with one matrix."],
               "(1,9,5,64) → (1,5,576) → (1,5,576)", "o_proj 331,776", 70, "o_proj(out.reshape(1, 5, 576))")
    c.tensor(X_DRAW, y + 14, 576)

    y = c.step("B11", "Residual add #1", ["x = x + attention(x). Nothing is", "overwritten, only added."],
               "(1, 5, 576)", "no params", 64, "x = x + attn_out")
    w, _ = c.tensor(X_DRAW, y + 12, 576)
    c.text(X_DRAW + w + 16, y + 34, "⊕  ← the skip-connection copy from B1 rejoins here", 13, INK2)

    y = c.step("B12", "RMSNorm (post_attention_layernorm)", "Same idea as B2, its own γ.",
               "(1, 5, 576) → same", "576 params", 54)
    c.tensor(X_DRAW, y + 8, 576)
    c.text(X_DRAW + 160, y + 28, "a second copy skips around the MLP (rejoins at B16)", 12, INK2)

    y = c.step("B13", "MLP: gate and up projections", ["Two parallel expansions 576 → 1536.", "Each token on its own: no mixing here."],
               "(1,5,576) → 2 × (1,5,1536)", "884,736 × 2", 82, "gate_proj(x) · up_proj(x)")
    c.tensor(X_DRAW, y + 22, 1536, title="gate  1536")
    c.tensor(X_DRAW + 400, y + 22, 1536, title="up  1536")

    y = c.step("B14", "SiLU on gate, multiply with up", ["silu(z) ≈ 0 when z < 0, ≈ z when z > 0:", "the gate switches each up-feature on/off."],
               "(1, 5, 1536)", "no params", 74, "silu(gate) * up")
    c.tensor(X_DRAW, y + 14, 1536)
    c.text(X_DRAW + 400, y + 34, "1,536 features per token: 59% of all parameters live in these MLPs", 12, INK2)

    y = c.step("B15", "Down projection", "Squeeze back to the stream width.",
               "(1,5,1536) → (1,5,576)", "884,736", 58, "down_proj(...)")
    c.tensor(X_DRAW, y + 8, 576)

    y = c.step("B16", "Residual add #2 → layer output", ["x = x + mlp(x). Same shape as the input,", "so layers stack like Lego."],
               "(1, 5, 576)", "layer total 3,540,096", 64, "x = x + mlp_out")
    w, _ = c.tensor(X_DRAW, y + 12, 576)
    c.text(X_DRAW + w + 16, y + 34, "⊕  ← the copy from B12 rejoins here", 13, INK2)

    # ------------------------------------------------------------ stack
    c.section("C · Layers 1 → 29", "29 more copies of section B")
    y = c.step("C1", "Repeat B1–B16, 29 more times", ["Shape never changes. Each layer reads the", "stream and adds its own small update."],
               "(1, 5, 576) → (1, 5, 576)", "29 × 3,540,096 = 102,662,784", 120)
    for k in range(6):
        c.tensor(X_DRAW + k * 14, y + 8 + k * 12, 576)
    c.text(X_DRAW + 250, y + 56, "× 29", 22, INK, 700)
    c.text(X_DRAW + 340, y + 44, "RoPE cos/sin is computed once and shared by all 30 layers.", 12, INK2)
    c.text(X_DRAW + 340, y + 62, "Each layer has its own weights; the KV cache stores k, v for all 30.", 12, INK2)

    # ------------------------------------------------------------ output
    c.section("D · Output: vectors → next-token guesses", "runs once")
    y = c.step("D1", "Final RMSNorm", "One last normalisation of the stream.",
               "(1, 5, 576) → same", "576 params", 54, "norm(x)")
    c.tensor(X_DRAW, y + 8, 576)

    y = c.step("D2", "LM head (tied to the embedding)", ["Dot product of each vector with all 49,152", "token embeddings = one score per token."],
               "(1, 5, 576) → (1, 5, 49152)", "0 new params (reuses A2's table)", 74, "x @ embed_tokens.weightᵀ")
    for t in range(5):
        yy = y + 12 + t * (STRIP + GAP)
        c.rect(X_DRAW, yy, 520, STRIP, TOK_COL[t], rx=1.5)
        c.add(f'<rect x="{X_DRAW + 250}" y="{yy - 1}" width="20" height="{STRIP + 2}" fill="#ffffff"/>')
    c.text(X_DRAW + 260, y + 66, "(drawn cut: really 49,152 scores per token, 85× wider than the stream)", 11, INK2, anchor="middle")
    c.text(X_DRAW + 540, y + 26, "same matrix as the embedding:", 12, ACCENT, italic=True)
    c.text(X_DRAW + 540, y + 42, "saves 28.3M params, 8 layers' worth", 12, ACCENT, italic=True)

    y = c.step("D3", "Softmax → next-token guesses", ["Training: all 5 guesses are scored at once.",
               "Generation: only the last one is used.", "Real top-3 from the checkpoint:"],
               "(1, 5, 49152) → probabilities", "", 170, "softmax(logits[:, -1])")
    for t in range(5):
        x = X_DRAW + t * 160
        c.rect(x, y + 6, 148, 22, TOK_COL[t], rx=4)
        c.text(x + 74, y + 21, f"after {show[t]}", 12, "#ffffff", 700, "middle", MONO)
        nxt = show[t + 1] if t + 1 < 5 else "?"
        c.text(x + 74, y + 44, f"true next: {nxt}", 11, INK2, anchor="middle", font=MONO)
        for k, (tokstr, p) in enumerate(top[t]):
            yy = y + 56 + k * 24
            c.rect(x, yy, 148 * p, 16, "#9dc8f7" if k else "#2370cd", rx=2)
            c.text(x + 4, yy + 12, tokstr.replace(" ", "␣").replace("\n", "\\n")[:12], 11,
                   "#ffffff" if (k == 0 and p > 0.3) else INK, 600, font=MONO)
            c.text(x + 146, yy + 12, f"{p:.2f}", 11, INK2, anchor="end")
    (a, pa), (b, pb) = top[4][0], top[4][1]
    c.text(X_SHAPE, y + 72, f"After 'is', the model says '{a.replace(' ', '␣')}' ({pa:.2f})", 12, INK)
    c.text(X_SHAPE, y + 88, f"with '{b.replace(' ', '␣')}' second ({pb:.2f}).", 12, INK)
    c.text(X_SHAPE, y + 104, "Greedy decoding picks the first.", 12, INK2)

    # ------------------------------------------------------------ totals
    c.section("E · Where the 134,515,008 parameters are")
    y = c.y
    parts = [("Embedding / LM head (tied)", 28311552), ("Attention × 30", 26542080), ("MLP × 30", 79626240), ("RMSNorm × 61", 35136)]
    total = sum(p for _, p in parts)
    x = X_DRAW
    cols = ["#9dc8f7", "#338ced", "#0e3d7e", "#f2a600"]
    for (name, p), col in zip(parts, cols):
        w = 800 * p / total
        c.rect(x, y, max(w - 2, 2), 26, col, rx=3)
        x += w
    c.y += 40
    for i, ((name, p), col) in enumerate(zip(parts, cols)):
        xx, yy = X_DRAW + (i % 2) * 420, c.y + (i // 2) * 22
        c.rect(xx, yy, 12, 12, col, rx=2)
        c.text(xx + 18, yy + 11, f"{name}: {p:,} (" + (f"{100*p/total:.1f}%" if p / total > 0.001 else "<0.1%") + ")", 12, INK)
    c.y += 60

    H = c.y + 20
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK2}"/></marker></defs>',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>'] + c.parts + ["</svg>"]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(svg), encoding="utf-8")
    print(f"saved {OUT} ({W}×{H})")


if __name__ == "__main__":
    draw()
