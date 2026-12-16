"""Builds smollm2_walkthrough.ipynb. Edit the cells here, then run:
    python _build_notebook.py && jupyter nbconvert --to notebook --execute --inplace smollm2_walkthrough.ipynb

Part 1 is deliberately written WITHOUT functions: every step is plain code,
top to bottom, with a comment on each line, so the flow can be read like a story.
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

A language model sounds mysterious, but inside it's only additions, multiplications and a few
`for` loops, repeated many times. This notebook shows that, one line at a time.

| part | what you'll see |
|---|---|
| **Part 0** | The 6 programming ideas the whole model is built from, starting at `a + b` |
| **Part 1** | A *tiny* SmolLM2 (same design, 8 numbers per word), written as plain code with **no functions**: every step top to bottom, every line commented, with *why* each step exists |
| **Part 2** | The *real* SmolLM2-135M, checked against our code |

**Sentence:** `I love my country`. Runs on CPU. Part 2 downloads ~270 MB the first time.

**New to this?** Read [the tiny model, explained like I'm telling a friend](tiny_model_story.md) first: the same calculation as Part 1, as a story, step by step: what problem each step solves and how.
""")

md("""
## Setup (drawing tools only, you can skip reading this cell)

This cell only defines helpers for **showing** results: coloured word chips, coloured tables and a
checker that compares our answer with PyTorch's. None of the model's logic is in here.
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
    """Draw each word as a coloured chip, with an optional note under it."""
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
    print(title)
    for w, v in zip(words, vectors):
        print(f"   {w:>9} -> {fmt(v, d)}")


def heatmap(matrix, rows, cols, title, d=2, cmap="Blues", mask_upper=False, ax=None, masked_text="masked"):
    """A table drawn as coloured cells with the numbers written in."""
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
    """Check that our plain-Python answer equals PyTorch's."""
    diff = (torch.tensor(plain, dtype=torch.float64) - torch_tensor.double()).abs().max().item()
    print(f"{'OK ' if diff < 1e-4 else 'MISMATCH'} {name}: our plain code vs PyTorch, largest difference = {diff:.1e}")

print("drawing tools ready")
''')

# =====================================================================
md("""
---
# Part 0 · The programming ideas the whole model uses

Everything in a language model is built from six small ideas. We'll meet each one here with
everyday numbers, then see every one of them again inside the model.

| idea | where it shows up in the model |
|---|---|
| 1. `a + b` | the residual add |
| 2. a list of numbers | how the model describes each word |
| 3. a `for` loop that adds up | almost every step |
| 4. adding two lists | the residual add, again |
| 5. multiply-and-add (dot product) | attention scores, every projection |
| 6. a table of numbers (list of lists) | the vocabulary table and every weight matrix |
""")

md("### Idea 1 · `a + b`")
code('''
a = 2                        # put the number 2 in a box named "a"
b = 3                        # put the number 3 in a box named "b"
c = a + b                    # add the two boxes, keep the answer in a new box named "c"
print("a + b =", a, "+", b, "=", c)

d = a * b                    # multiplication works the same way
print("a * b =", a, "*", b, "=", d)
''')

md("""
### Idea 2 · A list of numbers

A model can't store "the meaning of *love*" as a word. It stores a **list of numbers** instead. Each
number is like a dial: maybe one dial means "is this a feeling?", another "is this a place?". In a
trained model nobody chooses what the dials mean; training finds that out.
""")
code('''
love = [0.9, 0.1, -0.3]      # a made-up description of "love" with 3 dials
print("the whole list:", love)
print("dial 0:", love[0])    # Python counts positions from 0, not 1
print("dial 2:", love[2])    # the third number
print("how many dials:", len(love))   # len() tells us the length of the list
''')

md("""
### Idea 3 · A `for` loop that adds up

A loop repeats the same step for every number in a list. Here it adds up a list, keeping a
**running total**. Most of the model is loops like this one.
""")
code('''
numbers = [0.5, -1.0, 2.0]               # three numbers to add up
total = 0.0                              # the running total starts at zero
for i in range(len(numbers)):            # i will be 0, then 1, then 2
    total = total + numbers[i]           # add the number at position i to the running total
    print(f"step {i}: add {numbers[i]:+.1f} -> running total is now {total:+.1f}")
print("final sum =", total)
''')

md("### Idea 4 · Adding two lists, position by position")
code('''
a = [1.0, 2.0, 3.0]                      # first list
b = [0.5, -1.0, 0.0]                     # second list, same length
c = []                                   # an empty list that will collect the answers
for i in range(len(a)):                  # go through positions 0, 1, 2
    c.append(a[i] + b[i])                # add the two numbers at this position, put the answer at the end of c
    print(f"position {i}: {a[i]} + {b[i]} = {a[i] + b[i]}")
print("a + b =", c)
''')

md("""
### Idea 5 · Multiply-and-add: the dot product (how much do two lists agree?)

Multiply the numbers at the same position, then add all the products. The result is **big and positive
when the two lists point the same way**, near zero when they have nothing in common, and negative when
they disagree. The model uses this to decide which words are related.

Example: describe foods with 3 dials, `[sweet, spicy, cold]`.
""")
code('''
mango     = [0.9, 0.0, 0.2]              # very sweet, not spicy, a little cold
ice_cream = [0.8, 0.0, 1.0]              # sweet, not spicy, very cold
chilli    = [0.0, 1.0, 0.0]              # only spicy

# mango . ice_cream
total = 0.0                              # running total of the products
for i in range(3):                       # for each of the 3 dials
    product = mango[i] * ice_cream[i]    # multiply the two numbers at this dial
    total = total + product              # add the product to the running total
    print(f"dial {i}: {mango[i]} x {ice_cream[i]} = {product:.2f}   running total = {total:.2f}")
print("mango . ice_cream =", round(total, 2), " <- they agree a lot (both sweet)\\n")

# mango . chilli
total = 0.0                              # start again from zero for the new pair
for i in range(3):
    product = mango[i] * chilli[i]
    total = total + product
    print(f"dial {i}: {mango[i]} x {chilli[i]} = {product:.2f}   running total = {total:.2f}")
print("mango . chilli =", round(total, 2), " <- nothing in common")
''')

md("""
### Idea 6 · A table (a list of lists), and running a list through it

A **table** is a list whose items are lists. Two things the model does with tables:

1. **Look up a row:** `table[3]` gives row 3. That's how words get their list of numbers.
2. **Run a list through the table:** take the dot product of your list with *every row*. Each row is a
   "question" or "detector", and each answer is one new number. This is called a **linear layer**,
   and it's the model's most common step.
""")
code('''
# Two detector rows, each one asks a question about a food [sweet, spicy, cold]
detectors = [
    [0.5, 0.0, 0.5],     # row 0 asks: "is this a dessert?"  (likes sweet and cold)
    [0.0, 1.0, -0.5],    # row 1 asks: "is this hot food?"   (likes spicy, dislikes cold)
]
food = [0.8, 0.0, 1.0]                   # ice cream

answers = []                             # one answer per detector row
for r in range(len(detectors)):          # go through the rows one by one
    row = detectors[r]                   # the row we are using now
    total = 0.0                          # dot product of food with this row
    for i in range(len(food)):
        total = total + food[i] * row[i]
    answers.append(total)                # keep this row's answer
    print(f"row {r}: {food} . {row} = {total:+.2f}")
print("the food went in as 3 numbers and came out as", len(answers), "new numbers:", answers)
''')

md("""
### Two maths helpers: `math.sqrt` and `math.exp`

- `math.sqrt(16)` is 4: the square root.
- `math.exp(x)` is *e* (≈ 2.718) multiplied by itself *x* times. The model uses it because the answer
  is **always positive** and grows **very fast**: big scores become *much* bigger than small ones.
""")
code('''
import math                               # Python's built-in maths tools
print("sqrt(16) =", math.sqrt(16))
for x in [-5, -1, 0, 1, 2, 5]:
    print(f"exp({x:+d}) = {math.exp(x):10.4f}")   # always positive; negative x gives tiny numbers
''')

# =====================================================================
md("""
---
# Part 1 · A tiny SmolLM2, written out by hand

This is the same design as the real SmolLM2-135M, made small enough to print every number:

| setting | tiny (here) | real SmolLM2 |
|---|---|---|
| numbers describing each word (`D`) | **8** | 576 |
| attention heads (query / key-value) | **2 / 1** | 9 / 3 |
| numbers per head (`HD`) | **4** | 64 |
| MLP inner size (`F_DIM`) | **16** | 1536 |
| layers | **2** | 30 |
| vocabulary | **12 whole words** | 49,152 pieces |

The weights below are random numbers, because a real model learns them from billions of sentences.
So this tiny model can't say anything sensible. What it shows is **how** the numbers flow, and at the
end we prove it computes exactly what Hugging Face's real code computes.

**The big picture before we start.** A model reads `I love my country` and must guess the next word.
It will:
1. turn each word into a list of 8 numbers (its first rough "description"),
2. repeat 2 times (30 in the real model): let the words **look at each other** (attention), then let
   each word **think on its own** (MLP), each time *adding* improvements to its description,
3. compare the last word's final description with every word in the vocabulary to pick the next word.
""")

code('''
# ---- Model sizes ----
D = 8            # each word is described by 8 numbers
H = 2            # 2 query heads ("2 questions asked at once")
H_KV = 1         # 1 key/value head, shared by both query heads
HD = 4           # each head works with 4 numbers (H * HD = 8 = D)
F_DIM = 16       # the MLP expands 8 numbers to 16 while "thinking"
LAYERS = 2       # the whole layer is repeated 2 times
BASE = 100000.0  # a setting for RoPE (position stamps), same as the real model
EPS = 1e-5       # a tiny number added before dividing, so we never divide by zero

# ---- The vocabulary: every word this tiny model knows ----
VOCAB = ["<unk>", "I", "love", "my", "country", "you", "we", "our", "home", "is", "the", "."]

# ---- Random weights, rounded to 2 decimals so the arithmetic stays readable ----
random.seed(7)                                    # same random numbers every time you run this

EMBED = []                                        # the vocabulary table: 12 rows x 8 numbers
for word_id in range(len(VOCAB)):
    row = []
    for i in range(D):
        row.append(round(random.uniform(-1.0, 1.0), 2))
    EMBED.append(row)

LAYER_WEIGHTS = []                                # one dictionary of tables per layer
for layer in range(LAYERS):
    w = {}                                        # a dictionary: names -> tables
    # sizes of each table as (number of rows, numbers per row, how spread out the random numbers are)
    shapes = {"q": (H * HD, D, 0.6), "k": (H_KV * HD, D, 0.6), "v": (H_KV * HD, D, 0.6), "o": (D, H * HD, 0.6),
              "gate": (F_DIM, D, 0.6), "up": (F_DIM, D, 0.6), "down": (D, F_DIM, 0.3)}
    for name in ["input_norm", "q", "k", "v", "o", "post_norm", "gate", "up", "down"]:
        if name.endswith("norm"):                 # a norm only needs 8 "volume knobs" near 1.0
            w[name] = [round(random.uniform(0.8, 1.2), 2) for _ in range(D)]   # 8 random knobs between 0.8 and 1.2
        else:                                     # every other weight is a table
            rows, cols, spread = shapes[name]
            w[name] = [[round(random.uniform(-spread, spread), 2) for _ in range(cols)]   # one row of random numbers...
                       for _ in range(rows)]                                            # ...repeated for every row
    LAYER_WEIGHTS.append(w)
FINAL_NORM = [round(random.uniform(0.8, 1.2), 2) for _ in range(D)]   # knobs for the very last norm

print("vocabulary table:", len(EMBED), "rows x", len(EMBED[0]), "numbers")
for name in ["q", "k", "v", "o", "gate", "up", "down"]:
    t = LAYER_WEIGHTS[0][name]
    print(f"layer 0 table {name!r:>6}: {len(t):>2} rows x {len(t[0]):>2} numbers per row")
''')

# --------------------------------------------------------------- 1 tokenizer
md("""
## Step 1 · Tokenizer: words → numbers

### Why do we need this?
A computer can only do arithmetic. Before anything else, each word needs a **number tag**. The
tokenizer cuts the sentence into pieces (here: whole words) and replaces each one with its position in
the vocabulary list.

The tag is only a **name**, not a meaning: `country` = 4 is not "twice" `love` = 2. The meaning comes in
the next step.
""")

code('''
sentence = "I love my country"            # the sentence we will follow through the whole model
pieces = sentence.split(" ")              # cut at every space -> ["I", "love", "my", "country"]

ids = []                                  # the number tag of each word will go here
for word in pieces:                       # go through the words one by one
    if word in VOCAB:                     # do we know this word?
        word_id = VOCAB.index(word)       # its position in the vocabulary list is its id
    else:
        word_id = 0                       # unknown word -> id 0, the "<unk>" tag
    ids.append(word_id)
    print(f"{word!r:>10} -> found at position {word_id} of VOCAB -> id {word_id}")

words = []                                # the word for each id (used for labels from now on)
for word_id in ids:
    words.append(VOCAB[word_id])
T = len(ids)                              # T = number of tokens = 4
print("ids =", ids, "  T (number of tokens) =", T)
chips(words, [f"id {i} · position {p}" for p, i in enumerate(ids)], "Our 4 tokens. Each keeps this colour for the whole notebook:")
''')

# --------------------------------------------------------------- 2 embedding
md("""
## Step 2 · Embedding: number tag → a list of 8 numbers

### Why do we need this?
An id like `4` carries no meaning. The model needs a description it can compute with: a list of
numbers where **similar words get similar lists** (so their dot product, Idea 5, is high).

The model keeps a **table with one row per vocabulary word** (12 rows × 8 numbers here, 49,152 × 576 in
the real model). Training slowly adjusts these rows until words used in similar ways end up with
similar rows. Using it is simple: **row number = word id**.

The result, 4 lists of 8 numbers, is called the **residual stream**: the working notes for each word
that every later step reads and *adds* to.
""")

code('''
print("The vocabulary table. Rows used by our sentence are marked:")
for word_id in range(len(EMBED)):                    # print every row of the table
    marker = "  <- used" if word_id in ids else ""
    print(f"  row {word_id:>2} ({VOCAB[word_id]:>7}): {fmt(EMBED[word_id], 2)}{marker}")

x = []                                               # x = the residual stream: one list per token
for t in range(T):                                   # for each token position 0..3
    word_id = ids[t]                                 # its id
    row = EMBED[word_id]                             # look up that row of the table
    x.append(list(row))                              # copy it (so later changes don't touch the table)
print()
show_vectors("x (the residual stream after embedding):", words, x, 2)

same(x, torch.tensor(EMBED)[torch.tensor(ids)], "embedding lookup")
heatmap(x, words, [f"n{i}" for i in range(D)], "x: 4 tokens, 8 numbers each", d=2, cmap="RdBu")
''')

md("""
> Notice: so far each word knows **only itself**. `my` has the same 8 numbers whatever sentence it is
> in. Making each word aware of its neighbours is the job of the layers.
""")

# --------------------------------------------------------------- 3 rmsnorm
md("""
## Step 3 · RMSNorm: set every word's list to a standard size

### Why do we need this?
Each layer **adds** something to every word's list. After many layers the numbers can grow large, and
different words can end up at very different sizes. That's a problem: every next step multiplies these
numbers by weights, so a list that is 10× too big gives answers 10× too big, and the step after that
makes it worse. (The demo cell below shows how fast that runs away.)

So before each block, the model rescales every word's list to a **standard size**, like a volume knob
that brings every speaker to the same loudness. It keeps the *direction* (which numbers are big or
small relative to each other) and removes only the overall loudness.

### How
1. square every number, 2. average the squares, 3. square root → the **RMS** ("root mean square",
the typical size), 4. divide every number by it, 5. multiply each number by its own learned knob γ
(gamma), so training can still make some numbers louder than others.
""")

code('''
# Demo: why sizes must be controlled. Multiply by 1.5 again and again, like layers adding on top of each other.
value = 1.0
for step in range(10):
    value = value * 1.5                      # each "layer" makes it 1.5x bigger
    print(f"after {step + 1:>2} steps: {value:8.2f}")
print("After only 10 steps it is 57x bigger. With 30 layers it would be ~190,000x. Normalising stops this.")
''')

code('''
gamma = LAYER_WEIGHTS[0]["input_norm"]       # 8 learned volume knobs for layer 0's first norm
print("gamma (learned knobs):", fmt(gamma, 2), "\\n")

x_norm = []                                  # the normalised list of each token will go here
for t in range(T):                           # one token at a time: tokens never mix in this step
    vec = x[t]                               # this token's 8 numbers

    squares_total = 0.0                      # 1) add up the squares
    for i in range(D):
        squares_total = squares_total + vec[i] * vec[i]

    mean_square = squares_total / D          # 2) average of the squares
    rms = math.sqrt(mean_square + EPS)       # 3) square root = typical size (EPS avoids dividing by 0)

    new_vec = []
    for i in range(D):
        new_vec.append(gamma[i] * vec[i] / rms)   # 4) divide by the size, 5) times the knob
    x_norm.append(new_vec)

    print(f"{words[t]:>8}: sum of squares = {squares_total:.4f}, mean = {mean_square:.4f}, rms = {rms:.4f}")
    if t == 1:                               # show the full calculator once, for "love"
        print(f"          first number: {gamma[0]} x {vec[0]} / {rms:.4f} = {gamma[0] * vec[0] / rms:+.4f}")

print()
show_vectors("after RMSNorm:", words, x_norm)
xt = torch.tensor(x)
same(x_norm, torch.tensor(gamma) * xt / torch.sqrt(xt.pow(2).mean(-1, keepdim=True) + EPS), "RMSNorm")
''')

# --------------------------------------------------------------- 4 attention intro + qkv
md("""
## Step 4 · Attention: let each word look at the words before it

### Why do we need this?
Each word's list still describes the word **alone**. But meaning depends on context: in `I love my
country`, the word `my` refers to `I`, and to guess what comes after `country` the model must know the
whole sentence. So every word needs to **collect information from the other words**.

Attention is the **only** step in the whole model where words exchange information.

### The idea: a tiny search engine inside the model
Each word makes three new lists from its own description:

| list | role | everyday analogy |
|---|---|---|
| **q** (query) | what am I looking for? | the words you type into a search box |
| **k** (key) | what do I contain? | the title of a web page |
| **v** (value) | what do I hand over if picked? | the content of that page |

Then each word compares its **q** with every earlier word's **k** (dot product, Idea 5: high = good
match), turns the match scores into shares that sum to 1, and takes that blend of their **v** lists.

**Why three different lists and not just the word's own description?** Because "what I'm looking for"
and "what I offer" are different things. The word `my` *looks for* a person, but *offers* "possession".
Three separate tables (q, k, v) let the model learn each role on its own.

**Why only earlier words?** The model generates text left to right. When it writes word 4, word 5
doesn't exist yet. Training must match that, otherwise the model could just peek at the answer.

### 4a · Make q, k and v (three linear layers, Idea 6)
""")

code('''
w0 = LAYER_WEIGHTS[0]                        # layer 0's tables

q = []                                       # q[t] = the query list of token t (8 numbers)
k = []                                       # k[t] = the key list of token t   (4 numbers)
v = []                                       # v[t] = the value list of token t (4 numbers)
for t in range(T):                           # for every token
    vec = x_norm[t]                          # its normalised description

    q_vec = []                               # run it through the q table: one dot product per row
    for row in w0["q"]:                      # 8 rows -> 8 numbers
        total = 0.0
        for i in range(D):
            total = total + vec[i] * row[i]
        q_vec.append(total)
    q.append(q_vec)

    k_vec = []                               # same with the k table: only 4 rows -> 4 numbers
    for row in w0["k"]:
        total = 0.0
        for i in range(D):
            total = total + vec[i] * row[i]
        k_vec.append(total)
    k.append(k_vec)

    v_vec = []                               # same with the v table: 4 rows -> 4 numbers
    for row in w0["v"]:
        total = 0.0
        for i in range(D):
            total = total + vec[i] * row[i]
        v_vec.append(total)
    v.append(v_vec)

# Calculator: the first number of q for "love"
vec, row = x_norm[1], w0["q"][0]
print("q[love][0] = " + " + ".join(f"({vec[i]:+.2f} x {row[i]:+.2f})" for i in range(D)))
print(f"           = {sum(vec[i] * row[i] for i in range(D)):+.4f}\\n")

show_vectors("q (8 numbers: the first 4 are head 0, the last 4 are head 1):", words, q)
show_vectors("k (4 numbers, one head shared by both query heads):", words, k)
show_vectors("v (4 numbers, same sharing):", words, v)
same(q, torch.tensor(x_norm) @ torch.tensor(w0["q"]).T, "q table")
''')

md("""
### 4b · Two heads: ask two questions at once

**Why?** One search can only look for one kind of thing. Splitting q into **heads** lets each word run
several searches in parallel: maybe one head finds "who does this word refer to?" and another "what
was the previous word?". Here the 8 numbers of q become 2 heads × 4 numbers.

**Why only one key/value head (GQA)?** When the model writes long texts it must **remember k and v of
every past word** (the "KV cache"), and that memory adds up fast. Sharing one k/v head between both
query heads halves that memory, and in practice costs little quality. The real model shares 3 k/v
heads among 9 query heads.
""")

code('''
q_heads = []                                 # q_heads[t][h] = 4 numbers of head h for token t
for t in range(T):
    head0 = q[t][0:4]                        # numbers 0,1,2,3 -> head 0
    head1 = q[t][4:8]                        # numbers 4,5,6,7 -> head 1
    q_heads.append([head0, head1])
    print(f"{words[t]:>8}: q head0 {fmt(head0)} | q head1 {fmt(head1)} | shared k {fmt(k[t])}")

GROUP = H // H_KV                            # 2 query heads per key/value head
for h in range(H):
    print(f"query head {h} uses key/value head {h // GROUP}")
''')

# --------------------------------------------------------------- RoPE
md("""
### 4c · RoPE: stamp each word's position into q and k

### Why do we need this?
A dot product doesn't care **where** a word is. Give attention `dog bites man` or `man bites dog` and,
without position information, every word gets exactly the same match scores: the sentence is just a
bag of words. The demo cell below shows this with our own numbers.

**The trick:** rotate each pair of numbers in q and k by an angle that grows with the word's position,
like the hand of a clock: position 0 → 0°, position 1 → 57°, position 2 → 115°… When a rotated q meets
a rotated k, the two rotations partly cancel, and **only the difference in positions is left**. So
attention learns "the word 2 places back", not "the word at slot 7". That's why the same sentence
gets the same treatment whether it's at the start of a document or in the middle.

**Why rotate instead of just adding a position number?** Rotation never changes the size of the list
(only its direction), so it doesn't disturb the meaning numbers. And the "only the distance matters"
property falls out automatically.

With 4 numbers per head there are 2 pairs: (n0, n2) and (n1, n3) (that's how Hugging Face pairs them).
Pair 0 turns fast (1 radian ≈ 57° per position), pair 1 turns very slowly. Fast pairs tell neighbours
apart; slow pairs measure long distances.
""")

code('''
# Demo: without positions, swapping the earlier words changes nothing.
# Query = "my"; keys = "I" and "love". Order A: I, love. Order B: love, I.
q_my = q_heads[2][0]
for order_name, order in [("I, love", [0, 1]), ("love, I", [1, 0])]:
    scores_here = []
    for t in order:                                   # the keys, in this order
        total = 0.0
        for i in range(HD):
            total = total + q_my[i] * k[t][i]         # plain dot product, no position
        scores_here.append(f"{words[t]}: {total:+.3f}")
    print(f"order [{order_name}] -> scores of 'my': {scores_here}")
print("Same numbers either way: without RoPE, word order is invisible to attention.")
''')

code('''
q_rot = []                                  # q_rot[t][h]: q of token t, head h, after rotation
k_rot = []                                  # k_rot[t]: k of token t after rotation (only 1 head)
for t in range(T):                          # t is also the position: 0, 1, 2, 3
    # rotation angle of each pair = position x speed of that pair
    angle0 = t * BASE ** (-0 / HD)          # pair 0 speed = 1.0 -> fast
    angle1 = t * BASE ** (-2 / HD)          # pair 1 speed = 0.00316 -> slow
    angles = [angle0, angle1]
    print(f"position {t} ({words[t]:>8}): pair 0 turns {math.degrees(angle0):6.1f} deg, pair 1 turns {math.degrees(angle1):.2f} deg")

    rotated_heads = []
    for h in range(H):                      # rotate both q heads
        old = q_heads[t][h]
        new = list(old)
        for p in range(2):                  # the 2 pairs: (n0, n2) and (n1, n3)
            a = old[p]                      # first number of the pair
            b = old[p + 2]                  # second number of the pair
            c = math.cos(angles[p])
            s = math.sin(angles[p])
            new[p] = a * c - b * s          # the standard 2-D rotation formula
            new[p + 2] = b * c + a * s
        rotated_heads.append(new)
    q_rot.append(rotated_heads)

    old = k[t]                              # rotate the k head the same way (v is NOT rotated)
    new = list(old)
    for p in range(2):
        a, b = old[p], old[p + 2]
        c, s = math.cos(angles[p]), math.sin(angles[p])
        new[p] = a * c - b * s
        new[p + 2] = b * c + a * s
    k_rot.append(new)

# Calculator: pair 0 of "my" (position 2), q head 0
a, b, ang = q_heads[2][0][0], q_heads[2][0][2], 2.0
print(f"\\n'my' head 0 pair 0: a = {a:+.4f}, b = {b:+.4f}, angle = 2 x 1.0 = {ang} rad")
print(f"  new a = a x cos - b x sin = {a:+.4f} x {math.cos(ang):+.4f} - {b:+.4f} x {math.sin(ang):+.4f} = {q_rot[2][0][0]:+.4f}")
print(f"  new b = b x cos + a x sin = {b:+.4f} x {math.cos(ang):+.4f} + {a:+.4f} x {math.sin(ang):+.4f} = {q_rot[2][0][2]:+.4f}")
print(f"  length before = {math.hypot(a, b):.4f}, after = {math.hypot(q_rot[2][0][0], q_rot[2][0][2]):.4f}  (rotation keeps the size)")

# Check against PyTorch / Hugging Face's way of writing it ("rotate_half")
pos = torch.arange(T, dtype=torch.float32)[:, None]
inv_freq = BASE ** (-torch.arange(0, HD, 2).float() / HD)
emb = torch.cat([pos * inv_freq, pos * inv_freq], dim=-1)
qt = torch.tensor([q_heads[t][0] for t in range(T)])
same([q_rot[t][0] for t in range(T)], qt * emb.cos() + torch.cat([-qt[:, 2:], qt[:, :2]], -1) * emb.sin(), "RoPE")
''')

# --------------------------------------------------------------- scores
md("""
### 4d · Match scores: q · k, divided by √4

Each word's q is compared with every word's k using the dot product. A high score means "this is
what I'm looking for".

**Why divide by √4 (= 2)?** A dot product adds up one product per number, so longer lists give bigger
sums (the real model has 64 numbers per head, not 4). Scores that are too big make the next step
(softmax) put *all* the attention on a single word and ignore everything else, and the model then
learns badly. Dividing by √(numbers per head) keeps scores in a comfortable range.
""")

code('''
scores = []                                      # scores[h][i][j]: head h, word i asking, word j being asked
for h in range(H):
    kv_head = h // GROUP                         # which shared k head this query head uses (always 0 here)
    table = []
    for i in range(T):                           # i = the word that is asking (query)
        row = []
        for j in range(T):                       # j = the word being looked at (key)
            total = 0.0
            for n in range(HD):                  # dot product of 4 numbers
                total = total + q_rot[i][h][n] * k_rot[j][n]
            row.append(total / math.sqrt(HD))    # divide by sqrt(4) = 2
        table.append(row)
    scores.append(table)

# Calculator: head 0, "country" asking about "love"
qv, kv = q_rot[3][0], k_rot[1]
print("q(country) . k(love) = " + " + ".join(f"({qv[n]:+.3f} x {kv[n]:+.3f})" for n in range(HD)))
total = sum(qv[n] * kv[n] for n in range(HD))
print(f"                     = {total:+.4f};  / sqrt(4) = {total / 2:+.4f}")

fig, axes = plt.subplots(1, H, figsize=(9, 3))
for h in range(H):
    heatmap(scores[h], words, words, f"head {h}: match scores (row asks, column answers)", cmap="RdBu", ax=axes[h])
plt.tight_layout(); plt.show()
''')

# --------------------------------------------------------------- mask + softmax
md("""
### 4e · Hide the future, then turn scores into shares (softmax)

**Hide the future (causal mask):** a word may only look at itself and earlier words. We set the scores
of later words to −∞ (minus infinity), so they end up with a share of exactly 0.

**Why softmax?** Scores can be any number, even negative. We need **shares**: all positive and adding
up to 1 (like percentages), so the blend in the next step is a fair average. Softmax does it in two
moves: `exp` makes every score positive and makes big scores *much* bigger (see the `exp` table in
Part 0), then dividing by the total makes the shares add up to 1. And `exp(−∞)` = 0, which is how the
mask works.

(We subtract the biggest score before `exp`. It gives the same shares but avoids huge numbers.)
""")

code('''
weights = []                                     # weights[h][i][j]: how much word i takes from word j
for h in range(H):
    table = []
    for i in range(T):                           # for each asking word
        masked = []                              # 1) hide the future
        for j in range(T):
            if j <= i:
                masked.append(scores[h][i][j])   # allowed: itself or an earlier word
            else:
                masked.append(float("-inf"))     # a later word: forbidden

        biggest = max(masked)                    # 2) softmax: subtract the biggest score
        exps = []
        for s in masked:
            exps.append(math.exp(s - biggest))   # always positive; exp(-inf) = 0
        total = sum(exps)
        shares = []
        for e in exps:
            shares.append(e / total)             # divide by the total -> adds up to 1
        table.append(shares)

        if h == 0 and i == 2:                    # show the full calculator once: head 0, word "my"
            print("head 0, word 'my':")
            print("  scores with future hidden:", ["-inf" if s == float("-inf") else round(s, 4) for s in masked])
            print("  exp(score - biggest)     :", [round(e, 4) for e in exps])
            print(f"  total = {total:.4f}")
            print("  shares = exp / total     :", [round(s, 4) for s in shares], "-> they add up to", round(sum(shares), 4))
    weights.append(table)

fig, axes = plt.subplots(1, H, figsize=(9, 3))
for h in range(H):
    heatmap(weights[h], words, words, f"head {h}: shares (each row adds up to 1)", mask_upper=True, ax=axes[h])
plt.tight_layout(); plt.show()
for i in range(T):
    chips(words[:i + 1], [f"{weights[0][i][j]:.2f}" for j in range(i + 1)], f"'{words[i]}' takes these shares (head 0):")
''')

# --------------------------------------------------------------- weighted sum
md("""
### 4f · Blend the values: information finally moves between words

Each word builds its new information as **shares × values** of the words it can see: a weighted
average, like mixing paint. 30% of `I`'s value + 30% of `love`'s + … This is the moment `country`
actually receives something from `I`, `love` and `my`.
""")

code('''
head_out = []                                     # head_out[i][h]: 4 blended numbers for word i, head h
for i in range(T):
    per_head = []
    for h in range(H):
        blend = [0.0, 0.0, 0.0, 0.0]              # start from 4 zeros
        for j in range(T):                        # add share x value of every word j
            share = weights[h][i][j]
            for n in range(HD):
                blend[n] = blend[n] + share * v[j][n]   # v is the shared value head
        per_head.append(blend)
    head_out.append(per_head)

# Calculator: head 0, word "country"
for j in range(T):
    s = weights[0][3][j]
    print(f"  {s:.4f} x v({words[j]:>7}) {fmt(v[j])} = {fmt([s * n for n in v[j]])}")
print("  added up = new info for 'country' (head 0):", fmt(head_out[3][0]))
''')

md("""
### 4g · Join the heads and mix them (output table `o`)

The 2 heads each produced 4 numbers. We glue them back into 8 and pass them through one more table,
`o`. **Why?** Each head found something different; `o` combines their findings into one message,
written in the same 8-number "language" as the residual stream, so it can be added to it.
""")

code('''
attn_out = []                                     # the message attention wants to add to each word
for i in range(T):
    joined = head_out[i][0] + head_out[i][1]      # list + list glues them: 4 + 4 = 8 numbers
    message = []
    for row in w0["o"]:                           # the o table: 8 rows -> 8 numbers
        total = 0.0
        for n in range(D):
            total = total + joined[n] * row[n]
        message.append(total)
    attn_out.append(message)
show_vectors("attention's message for each word:", words, attn_out)
''')

# --------------------------------------------------------------- residual
md("""
## Step 5 · Residual add: `a + b = c`, number by number (Idea 4)

### Why add instead of replacing?
The layer doesn't overwrite the word's description; it **adds** its message on top: `x = x + message`.

- **Nothing is lost.** The original information is still there; the layer only contributes a change.
  If a layer has nothing useful to say, it can output roughly zeros and the word passes through untouched.
- **Learning works through many layers.** During training, the correction signal flows backwards from
  the output to every layer. The `+` gives it a direct road back, so even layer 0 in a 30-layer model
  still learns. Without it, very deep models are very hard to train.
""")

code('''
x_mid = []                                     # x after the attention block
for t in range(T):
    new = []
    for i in range(D):
        new.append(x[t][i] + attn_out[t][i])   # old number + attention's message = new number
    x_mid.append(new)

print("token 'I', number by number:")
for i in range(D):
    print(f"  n{i}: {x[0][i]:+.3f} + {attn_out[0][i]:+.3f} = {x_mid[0][i]:+.3f}")
''')

# --------------------------------------------------------------- MLP
md("""
## Step 6 · MLP: each word thinks on its own

### Why do we need this?
Attention **moves** information between words. Its blending is a weighted average, so it can mix
facts but can't do much *with* them. The MLP is where each word, on its own, **processes** what it now
knows: a large set of detectors (16 here, 1,536 in the real model) that each fire on a particular
pattern in the word's list and add a matching update. Researchers think much of a model's stored
knowledge ("Paris is the capital of France") lives in these MLP tables.

### How
1. **norm** the list again (Step 3's recipe, its own knobs),
2. two tables **expand** 8 → 16 numbers: `gate` and `up`,
3. **SiLU** on gate: about 0 for negative numbers, about the number itself for positive ones,
4. multiply `silu(gate) × up` number by number: the gate decides how much of each detector gets through,
5. `down` table squeezes 16 → 8 numbers, ready to be added to the stream.

**Why expand to 16?** More room means more detectors at the same time.

**Why is the bendy SiLU step essential?** Two tables in a row without it are no better than one table:
multiplying by 3 and then by 2 is the same as multiplying by 6. A non-straight step in between breaks
that, so stacking steps can build up more complicated behaviour. The demo below shows it.
""")

code('''
# Demo: two straight steps collapse into one; a bend in the middle stops that.
for value in [-2.0, -1.0, 1.0, 2.0]:
    two_steps = (value * 3) * 2                         # step 1: x3, step 2: x2
    one_step = value * 6                                # always identical to a single x6
    s = value * 3
    bent = (s / (1 + math.exp(-s))) * 2                 # x3, then SiLU, then x2
    print(f"x = {value:+.0f}: (x*3)*2 = {two_steps:+.1f}, x*6 = {one_step:+.1f}  |  with SiLU in between: {bent:+.3f}")
print("Negative inputs get squashed to about 0, positive ones pass: no single multiplication can do that.")

print()
for z in [-4.0, -1.0, 0.0, 1.0, 4.0]:
    print(f"silu({z:+.0f}) = {z:+.0f} / (1 + exp({-z:+.0f})) = {z / (1 + math.exp(-z)):+.4f}")
''')

code('''
post_gamma = w0["post_norm"]                     # the second norm's own knobs
x_out = []                                       # x after the whole layer 0
for t in range(T):
    vec = x_mid[t]

    # 1) RMSNorm (same recipe as Step 3)
    squares_total = 0.0
    for i in range(D):
        squares_total = squares_total + vec[i] * vec[i]
    rms = math.sqrt(squares_total / D + EPS)
    normed = []
    for i in range(D):
        normed.append(post_gamma[i] * vec[i] / rms)

    # 2) expand with two tables: gate and up (16 rows each)
    gate = []
    for row in w0["gate"]:
        total = 0.0
        for i in range(D):
            total = total + normed[i] * row[i]
        gate.append(total)
    up = []
    for row in w0["up"]:
        total = 0.0
        for i in range(D):
            total = total + normed[i] * row[i]
        up.append(total)

    # 3) + 4) SiLU on gate, then multiply with up, number by number
    hidden = []
    for n in range(F_DIM):
        switch = gate[n] / (1 + math.exp(-gate[n]))     # silu(gate) = how open this detector's switch is
        hidden.append(switch * up[n])

    # 5) squeeze back to 8 numbers with the down table
    mlp_out = []
    for row in w0["down"]:
        total = 0.0
        for n in range(F_DIM):
            total = total + hidden[n] * row[n]
        mlp_out.append(total)

    # residual add #2: x = x + MLP message
    new = []
    for i in range(D):
        new.append(vec[i] + mlp_out[i])
    x_out.append(new)

    if t == 1:                                           # show the inside of the MLP for "love"
        print("inside the MLP for 'love':")
        print("  gate       :", fmt(gate, 2))
        print("  silu(gate) :", fmt([g / (1 + math.exp(-g)) for g in gate], 2))
        print("  up         :", fmt(up, 2))
        print("  silu x up  :", fmt(hidden, 2))
        print("  down -> 8  :", fmt(mlp_out))
        print(f"  e.g. detector 0: silu({gate[0]:+.3f}) = {gate[0] / (1 + math.exp(-gate[0])):+.3f}, x up {up[0]:+.3f} = {hidden[0]:+.4f}\\n")

show_vectors("x after layer 0 (attention + MLP, both added):", words, x_out)
''')

# --------------------------------------------------------------- full program
md("""
## Step 7 · The whole model as one plain program

Here is everything from Steps 2–6, joined into one program, with a loop that runs the layer **2
times** (30 in the real model). It's long on purpose: nothing is hidden in functions, so you can read
it from top to bottom. Layer 0 must give exactly the numbers we just computed by hand.
""")

code('''
# ===== 1. Embedding: look up each word's row in the vocabulary table =====
stream = []                                           # the residual stream: one list of 8 numbers per word
for t in range(T):                                    # for each word position
    stream.append(list(EMBED[ids[t]]))                # copy that word's row from the table
history = []                                          # we'll keep a snapshot after every stage, to watch each word's life
history.append(("embedding", [list(s) for s in stream]))

# ===== 2. The layers: the same recipe, repeated with each layer's own tables =====
for layer in range(LAYERS):                           # layer = 0, then 1
    w = LAYER_WEIGHTS[layer]                          # this layer's tables

    # ---- 2a. RMSNorm before attention (Step 3) ----
    normed = []                                       # the normalised list of each word
    for t in range(T):                                # each word on its own
        squares_total = 0.0                           # add up the squares
        for i in range(D):
            squares_total = squares_total + stream[t][i] * stream[t][i]
        rms = math.sqrt(squares_total / D + EPS)      # typical size of this word's list
        new = []
        for i in range(D):
            new.append(w["input_norm"][i] * stream[t][i] / rms)   # divide by size, times the knob
        normed.append(new)

    # ---- 2b. q, k, v tables (Step 4a) ----
    Q = []                                            # Q[t]: 8 numbers
    K = []                                            # K[t]: 4 numbers
    V = []                                            # V[t]: 4 numbers
    for t in range(T):
        q_vec = []
        for row in w["q"]:                            # one dot product per row of the q table
            total = 0.0
            for i in range(D):
                total = total + normed[t][i] * row[i]
            q_vec.append(total)
        Q.append(q_vec)
        k_vec = []
        for row in w["k"]:                            # same with the k table
            total = 0.0
            for i in range(D):
                total = total + normed[t][i] * row[i]
            k_vec.append(total)
        K.append(k_vec)
        v_vec = []
        for row in w["v"]:                            # same with the v table
            total = 0.0
            for i in range(D):
                total = total + normed[t][i] * row[i]
            v_vec.append(total)
        V.append(v_vec)

    # ---- 2c. split q into 2 heads, rotate q and k by position (Steps 4b, 4c) ----
    Q_rot = []                                        # Q_rot[t][h]: 4 rotated numbers
    K_rot = []                                        # K_rot[t]: 4 rotated numbers
    for t in range(T):                                # t is also the position
        angle0 = t * BASE ** (-0 / HD)                # fast pair's angle
        angle1 = t * BASE ** (-2 / HD)                # slow pair's angle
        angles = [angle0, angle1]
        heads = []
        for h in range(H):                            # each query head
            old = Q[t][h * HD:(h + 1) * HD]           # this head's 4 numbers
            new = list(old)
            for p in range(2):                        # the 2 pairs: (n0, n2) and (n1, n3)
                a = old[p]
                b = old[p + 2]
                new[p] = a * math.cos(angles[p]) - b * math.sin(angles[p])
                new[p + 2] = b * math.cos(angles[p]) + a * math.sin(angles[p])
            heads.append(new)
        Q_rot.append(heads)
        old = K[t]                                    # the one shared key head
        new = list(old)
        for p in range(2):
            a = old[p]
            b = old[p + 2]
            new[p] = a * math.cos(angles[p]) - b * math.sin(angles[p])
            new[p + 2] = b * math.cos(angles[p]) + a * math.sin(angles[p])
        K_rot.append(new)

    # ---- 2d. scores, hide the future, softmax, blend values (Steps 4d, 4e, 4f) ----
    joined = []                                       # joined[i]: both heads' blends glued together (8 numbers)
    for i in range(T):
        joined.append([])                             # start empty for each word
    for h in range(H):                                # each head runs its own search
        for i in range(T):                            # word i is asking
            row = []                                  # its scores against every word j
            for j in range(T):
                if j <= i:                            # itself or an earlier word: allowed
                    total = 0.0
                    for n in range(HD):
                        total = total + Q_rot[i][h][n] * K_rot[j][n]
                    row.append(total / math.sqrt(HD)) # scaled match score
                else:
                    row.append(float("-inf"))         # a later word: hidden
            biggest = max(row)                        # softmax, step 1: subtract the biggest
            exps = []
            for score in row:
                exps.append(math.exp(score - biggest))
            exp_total = sum(exps)                     # softmax, step 2: divide by the total
            shares = []
            for e in exps:
                shares.append(e / exp_total)
            mix = [0.0, 0.0, 0.0, 0.0]                # blend: shares x values
            for j in range(T):
                for n in range(HD):
                    mix[n] = mix[n] + shares[j] * V[j][n]
            joined[i] = joined[i] + mix               # glue this head's 4 numbers on

    # ---- 2e. output table o, then residual add #1 (Steps 4g, 5) ----
    for t in range(T):
        message = []
        for row in w["o"]:                            # mix the heads' findings into 8 numbers
            total = 0.0
            for n in range(D):
                total = total + joined[t][n] * row[n]
            message.append(total)
        for i in range(D):
            stream[t][i] = stream[t][i] + message[i] # add attention's message to the stream

    # ---- 2f. RMSNorm, MLP, residual add #2 (Step 6) ----
    for t in range(T):
        squares_total = 0.0                           # norm again, with the post-attention knobs
        for i in range(D):
            squares_total = squares_total + stream[t][i] * stream[t][i]
        rms = math.sqrt(squares_total / D + EPS)
        nv = []
        for i in range(D):
            nv.append(w["post_norm"][i] * stream[t][i] / rms)
        hidden = []                                   # 16 detectors
        for n in range(F_DIM):
            g = 0.0                                   # gate row n
            u = 0.0                                   # up row n
            for i in range(D):
                g = g + nv[i] * w["gate"][n][i]
                u = u + nv[i] * w["up"][n][i]
            switch = g / (1 + math.exp(-g))           # silu: how open this detector's switch is
            hidden.append(switch * u)
        for i in range(D):                            # down table: 16 -> 8, added straight to the stream
            total = 0.0
            for n in range(F_DIM):
                total = total + hidden[n] * w["down"][i][n]
            stream[t][i] = stream[t][i] + total

    history.append((f"after layer {layer}", [list(s) for s in stream]))   # snapshot

# ===== Check: layer 0 here = layer 0 computed by hand in Steps 3-6 =====
same(history[1][1], torch.tensor(x_out), "layer 0 (program) vs layer 0 (by hand)")
for stage, vectors in history:
    show_vectors(stage, words, vectors, 2)
''')


# --------------------------------------------------------------- output
md("""
## Step 8 · From the final list to a guess for the next word

### Why do we need this?
After the last layer, each word's list holds everything the model worked out. Now it must become a
choice among the 12 vocabulary words.

**How:** normalise one last time, then compare the list with **every row of the vocabulary table**
using the dot product (Idea 5). A high score means "the final list points the same way as this word's
row", so that word is a good next word. It's the same table as Step 2, reused. (That's called **tied
embeddings**, and it saves a lot of numbers: in the real model, 28 million.) Softmax turns the 12
scores into probabilities.

**Every position guesses the word that comes after it.** In training, all 4 guesses are checked at
once (`I` should predict `love`, and so on). When generating, only the last guess is used.
""")

code('''
final = []                                            # the final normalised list of each word
for t in range(T):
    squares_total = 0.0                               # one last RMSNorm, with the final knobs
    for i in range(D):
        squares_total = squares_total + stream[t][i] * stream[t][i]
    rms = math.sqrt(squares_total / D + EPS)
    new = []
    for i in range(D):
        new.append(FINAL_NORM[i] * stream[t][i] / rms)
    final.append(new)

logits = []                                           # logits[t][word_id]: score of each vocabulary word
for t in range(T):
    row_scores = []
    for word_id in range(len(VOCAB)):                 # compare with every row of the vocabulary table
        total = 0.0
        for i in range(D):
            total = total + final[t][i] * EMBED[word_id][i]   # dot product = how well they agree
        row_scores.append(total)
    logits.append(row_scores)

probs = []                                            # softmax: 12 scores -> 12 probabilities
for t in range(T):
    biggest = max(logits[t])
    exps = []
    for score in logits[t]:
        exps.append(math.exp(score - biggest))
    exp_total = sum(exps)
    p_row = []
    for e in exps:
        p_row.append(e / exp_total)
    probs.append(p_row)

best = []                                             # the highest-probability word at each position
for t in range(T):
    top = 0                                           # assume word 0 is best, then look for better ones
    for word_id in range(len(VOCAB)):
        if probs[t][word_id] > probs[t][top]:
            top = word_id
    best.append(top)

wid = best[3]
print(f"Calculator, after 'country': score of '{VOCAB[wid]}' = final list . vocabulary row of '{VOCAB[wid]}'")
print("  " + " + ".join(f"({final[3][i]:+.2f} x {EMBED[wid][i]:+.2f})" for i in range(D)) + f" = {logits[3][wid]:+.3f}")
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

md("""
## Step 9 · Proof: our plain program = Hugging Face's real Llama code

We build a real Hugging Face `LlamaForCausalLM` (the exact class SmolLM2 uses) with the tiny sizes,
copy our numbers into it, and compare.
""")

code('''
from transformers import LlamaConfig, LlamaForCausalLM

cfg = LlamaConfig(vocab_size=len(VOCAB), hidden_size=D, intermediate_size=F_DIM, num_hidden_layers=LAYERS,
                  num_attention_heads=H, num_key_value_heads=H_KV, rope_theta=BASE, rms_norm_eps=EPS,
                  tie_word_embeddings=True, max_position_embeddings=64)
hf_tiny = LlamaForCausalLM(cfg).eval()

state = {"model.embed_tokens.weight": torch.tensor(EMBED), "model.norm.weight": torch.tensor(FINAL_NORM)}
hf_names = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
            "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
            "input_norm": "input_layernorm", "post_norm": "post_attention_layernorm"}
for layer in range(LAYERS):
    for ours, theirs in hf_names.items():
        state[f"model.layers.{layer}.{theirs}.weight"] = torch.tensor(LAYER_WEIGHTS[layer][ours])
hf_tiny.load_state_dict(state, strict=False)

same(logits, hf_tiny(torch.tensor([ids])).logits[0], "whole tiny model (all 48 scores)")
''')

# =====================================================================
md("""
---
# Part 2 · The real SmolLM2-135M

Part 1 wrote every step out by hand. The real model has 576 numbers per word and 30 layers, so here the
**same steps are packed into functions** (next cell). Each function is one step from Part 1, with the
same name in the comment. Layer 0 of the real model runs through them in plain Python and is checked
against Hugging Face. For all 30 layers we use Hugging Face's output and look inside it.
""")

code('''
# The steps of Part 1, packed into reusable functions. Same arithmetic, same order.
def embed(ids, table):                       # Step 2
    return [list(table[i]) for i in ids]

def rms_norm(vec, gamma, eps):               # Step 3
    rms = math.sqrt(sum(v * v for v in vec) / len(vec) + eps)
    return [gamma[i] * vec[i] / rms for i in range(len(vec))]

def linear(vec, W):                          # Idea 6: one dot product per row
    return [sum(vec[i] * row[i] for i in range(len(vec))) for row in W]

def apply_rope(vec, pos, base):              # Step 4c
    half = len(vec) // 2
    out = list(vec)
    for i in range(half):
        ang = pos * base ** (-2 * i / len(vec))
        a, b = vec[i], vec[i + half]
        out[i] = a * math.cos(ang) - b * math.sin(ang)
        out[i + half] = b * math.cos(ang) + a * math.sin(ang)
    return out

def softmax(xs):                             # Step 4e
    m = max(xs)
    e = [math.exp(v - m) for v in xs]
    return [v / sum(e) for v in e]

def attention(xs, w, cfg):                   # Steps 4a-4g
    H, H_KV, HD, base, T = cfg["H"], cfg["H_KV"], cfg["HD"], cfg["BASE"], len(xs)
    group = H // H_KV
    q = [linear(t, w["q"]) for t in xs]
    k = [linear(t, w["k"]) for t in xs]
    v = [linear(t, w["v"]) for t in xs]
    q = [[apply_rope(q[p][h * HD:(h + 1) * HD], p, base) for h in range(H)] for p in range(T)]
    k = [[apply_rope(k[p][h * HD:(h + 1) * HD], p, base) for h in range(H_KV)] for p in range(T)]
    v = [[v[p][h * HD:(h + 1) * HD] for h in range(H_KV)] for p in range(T)]
    all_w = []
    for h in range(H):
        all_w.append([softmax([sum(a * b for a, b in zip(q[i][h], k[j][h // group])) / math.sqrt(HD)
                               if j <= i else float("-inf") for j in range(T)]) for i in range(T)])
    outs = []
    for i in range(T):
        merged = []
        for h in range(H):
            mix = [0.0] * HD
            for j in range(T):
                for n in range(HD):
                    mix[n] += all_w[h][i][j] * v[j][h // group][n]
            merged += mix
        outs.append(linear(merged, w["o"]))
    return outs, all_w

def mlp(vec, w):                             # Step 6
    gate, up = linear(vec, w["gate"]), linear(vec, w["up"])
    return linear([(g / (1 + math.exp(-g))) * u for g, u in zip(gate, up)], w["down"])

def decoder_layer(xs, w, cfg):               # Steps 3-6 (one whole layer)
    normed = [rms_norm(t, w["input_norm"], cfg["EPS"]) for t in xs]
    attn, attn_w = attention(normed, w, cfg)
    xs = [[a + b for a, b in zip(xs[t], attn[t])] for t in range(len(xs))]
    xs = [[a + b for a, b in zip(t, mlp(rms_norm(t, w["post_norm"], cfg["EPS"]), w))] for t in xs]
    return xs, attn_w

# Quick check: the functions reproduce Part 1's layer 0 exactly
TINY = {"H": H, "H_KV": H_KV, "HD": HD, "BASE": BASE, "EPS": EPS}
same(decoder_layer(embed(ids, EMBED), LAYER_WEIGHTS[0], TINY)[0], torch.tensor(x_out), "functions vs Part 1 by hand")
''')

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
