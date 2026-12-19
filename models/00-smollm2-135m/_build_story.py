"""Builds tiny_model_story.md.

The story uses a tiny model with HAND-DESIGNED weights: every slot of every
notebook has a meaning (person, feeling, ...), and every table was written by
hand so that "I love my country" flows through in a way you can explain in words.
All numbers in the story are computed here, so they are exact.

    python _build_story.py
"""
import math
from pathlib import Path

HERE = Path(__file__).parent

# =====================================================================
# The hand-designed model (same design as SmolLM2: RMSNorm, GQA attention, SwiGLU MLP, tied head)
# =====================================================================
SLOTS = ["person", "feeling", "belongs", "thing", "done", "speaker"]
SLOT_MEANING = {
    "person": "this is (or points to) a person",
    "feeling": "this is (or carries) a feeling",
    "belongs": "this is (or carries) belonging to someone",
    "thing": "this is a thing or place",
    "done": "the thought is complete, the sentence can end",
    "speaker": "this is about the speaker",
}
D, H, HD, EPS = 6, 2, 3, 1e-5
WORDS = ["I", "love", "my", "country"]
VOCAB = ["I", "love", "my", "country", "."]
E = {"I": [1, 0, 0, 0, 0, 0], "love": [0, 1, 0, 0, 0, 0], "my": [0, 0, 1, 0, 0, 0],
     "country": [0, 0, 0, 1, 0, 0], ".": [0, 0, 0, 0, 1, 0]}
KNOB = 0.408                                     # = 1/sqrt(6): a clean word still reads 1 after normalising
G1, G2, GF = [KNOB] * D, [KNOB] * D, [2.0] * D


def r(**kw):
    out = [0] * D
    for k_, val in kw.items():
        out[SLOTS.index(k_)] = val
    return out


Z = [0] * D
# Query table: 6 rows = head 0 (person?, feeling?, belongs?) then head 1 (person?, feeling?, belongs?)
WQ = [r(feeling=4, belongs=4), Z, r(thing=4),     # head 0: feelings and "my" ask for a person; things ask "whose?"
      Z, r(thing=4), Z]                           # head 1: things ask "what feeling?"
QCOLS = ["h0: person?", "h0: feeling?", "h0: belongs?", "h1: person?", "h1: feeling?", "h1: belongs?"]
WK = [r(person=1), r(feeling=1), r(belongs=1)]    # badge: am I a person / a feeling / a belonging word?
KCOLS = ["is a person", "is a feeling", "is belonging"]
WV = [r(person=1), r(feeling=1), r(belongs=1)]    # folder: hands over person / feeling / belonging info
VCOLS = ["person info", "feeling info", "belonging info"]
WO = [[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1], Z, Z, Z]  # both heads' findings into person/feeling/belongs
WGATE = [r(feeling=2, belongs=2, thing=2, person=-4),   # detector 0: "a loved, owned thing: thought complete?"
         r(person=3)]                                     # detector 1: "is a person involved?"
WUP = [r(thing=1), r(person=1)]
WDOWN = [[0, 0], [0, 0], [0, 0], [0, 0], [3, 0], [0, 2]]  # detector 0 writes "done", detector 1 writes "speaker"
DET_NAMES = ["complete thought?", "person involved?"]


def norm(vec, g):
    rms = math.sqrt(sum(a * a for a in vec) / D + EPS)
    return [g[i] * vec[i] / rms for i in range(D)], rms


def lin(vec, M):
    return [sum(vec[i] * row[i] for i in range(len(vec))) for row in M]


def softmax(row):
    m = max(row)
    e = [math.exp(s - m) for s in row]
    return [a / sum(e) for a in e], e, m


T = len(WORDS)
x = [list(E[w_]) for w_ in WORDS]
n1 = [norm(t, G1)[0] for t in x]
q = [lin(t, WQ) for t in n1]
k = [lin(t, WK) for t in n1]
v = [lin(t, WV) for t in n1]
sc = [[[sum(q[i][h * HD + n] * k[j][n] for n in range(HD)) / math.sqrt(HD) if j <= i else -math.inf
        for j in range(T)] for i in range(T)] for h in range(H)]
sh = [[softmax(sc[h][i])[0] for i in range(T)] for h in range(H)]
bl = [[[sum(sh[h][i][j] * v[j][n] for j in range(T)) for n in range(HD)] for h in range(H)] for i in range(T)]
msg = [lin(bl[i][0] + bl[i][1], WO) for i in range(T)]
h1 = [[x[t][d] + msg[t][d] for d in range(D)] for t in range(T)]
n2 = [norm(t, G2)[0] for t in h1]
gate = [lin(t, WGATE) for t in n2]
up = [lin(t, WUP) for t in n2]
sw = [[g / (1 + math.exp(-g)) for g in row] for row in gate]
det = [[a * b for a, b in zip(s, u)] for s, u in zip(sw, up)]
mlp = [lin(t, WDOWN) for t in det]
h2 = [[h1[t][d] + mlp[t][d] for d in range(D)] for t in range(T)]
nf = [norm(t, GF)[0] for t in h2]
lg = [[sum(nf[t][d] * E[w_][d] for d in range(D)) for w_ in VOCAB] for t in range(T)]
pr = [softmax(row)[0] for row in lg]

C = 3  # we follow "country"


# =====================================================================
# Formatting helpers
# =====================================================================
def f(a, d=2):
    if a == -math.inf:
        return "−∞"
    if abs(a) < 0.5 * 10 ** -d:
        a = 0.0
    return ("−" if a < 0 else "") + f"{abs(a):.{d}f}"


def table(cols, rows, first="word"):
    head = f"| {first} | " + " | ".join(cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    return "\n".join([head, sep] + [f"| {name} | " + " | ".join(cells) + " |" for name, cells in rows])


def vtable(cols, data, names=WORDS, first="word", bold_row=None):
    rows = []
    for t, name in enumerate(names):
        cells = [f(a) for a in data[t]]
        if bold_row == t:
            cells = [f"**{c}**" for c in cells]
            name = f"**{name}**"
        rows.append((name, cells))
    return table(cols, rows, first)


def stamp(name, vals, cols):
    on = [f"{c} {f(a)}" for c, a in zip(cols, vals) if abs(a) >= 0.005]
    rest = " (everything else 0)" if len(on) < len(cols) else ""
    return f"> **Passport of country:** `{name}` = " + (", ".join(on) if on else "all 0") + rest


SOFT = softmax(sc[0][C])

out = []
w = out.append

# =====================================================================
w(f"""# The tiny model, explained with numbers that mean something

> Companion to the [notebook](smollm2_walkthrough.ipynb) and the [playground](playground/index.html).
> Generated by `_build_story.py`, which computes every number below.

This story has two parts:

1. **The whole model as a meeting.** No numbers at all, just the picture of what happens.
2. **The same meeting with real numbers**, in a tiny model whose weights I **designed by hand** so that
   every number means something. A `1` in the *person* slot means "this is a person", and you can
   read every calculation in plain words.

Why hand-designed? In a real model, and in the notebook's random tiny model, a number like `0.38`
has no meaning you can name, so you end up tracking numbers with no story behind them. Here every
column of every table has a name, so you always know whose number it is and why it's there.

---

# Part 1 · The model as a meeting

Picture 4 people sitting in a row: **I, love, my, country**. Each one has a **notebook** with a
short description of themselves. That's the embedding.

Two rules of the room:
- Everyone can see the people to their **left** and themselves, never anyone to their right. That's the
  causal mask: when the model writes, the words on the right don't exist yet.
- The meeting goes in **rounds** (layers). The real SmolLM2 has 30 rounds; our tiny one has 1.

Every round, everyone does the same 7 moves:

| move | in the meeting | in the model | alone or together? |
|---|---|---|---|
| 1 | Speak at a normal volume, so nobody drowns the others out | RMSNorm | alone (**lane**) |
| 2 | Write a **question card** ("what do I want to know?"), wear a **name badge** ("what can I tell you?"), prepare a **folder** ("what I'll hand over") | q, k, v | alone (**lane**) |
| 3 | Stamp your seat number on the card and badge | RoPE | alone (**lane**) |
| 4 | Hold your card up against the badges of everyone to your left; the better the match, the more attention you give them | scores, shares | **together (crossroads)** |
| 5 | Copy a mix of their folders, more from those you paid attention to | blend | **together (crossroads)** |
| 6 | Write that **into** your notebook, under what's already there; never erase | output table + residual add | alone (**lane**) |
| 7 | Think quietly: check your notebook against what you know, and write down any conclusion | MLP + residual add | alone (**lane**) |

After the last round, the **last person speaks**: they compare their notebook with a dictionary
describing every word, and say the best match. That's the next word.

Only moves 4 and 5 involve other people. Everything else, each person does alone in their own
**lane**. If you remember just one thing, remember that.

---

# Part 2 · The same meeting with numbers that mean something

## The notebook has 6 named slots

In this tiny model every notebook is a list of 6 numbers, and each slot has a meaning:

| slot | name | meaning when it's high |
|---|---|---|
""" + "\n".join(f"| {i} | **{s}** | {SLOT_MEANING[s]} |" for i, s in enumerate(SLOTS)) + f"""

From now on, every table uses these names as its columns. You never have to remember what "slot 3" is.

**Naming rule:** `step[word]`, for example `q[country]`. A single number is `step[word].slot`, for
example `x[country].thing`.

---

## The start: notebooks (embedding) · **LANE**

Each word copies its row from the vocabulary table. I designed each row to switch on exactly one meaning:

{vtable(SLOTS, x)}

`I` is a person, `love` is a feeling, `my` means "belongs to someone", `country` is a thing or place.
Right now **nobody knows anything about the others**: `country` doesn't know it's loved, or whose it is.

{stamp("x[country]", x[C], SLOTS)}

---

## Move 1 · Normal volume (RMSNorm) · **LANE**

**Made from:** the word's own notebook and the knobs γ1. No other word.

Each word's notebook is divided by its own typical size (rms), then multiplied by the knobs. I set every
knob to 0.408 (= 1/√6), so that a notebook with a single `1` still reads `1` after normalising.

For `country`: squares add up to 1, ÷ 6 = 0.1667, √ = rms 0.408. Then *thing*: 0.408 × 1 ÷ 0.408 = **1.00**.

{vtable(SLOTS, n1)}

Nothing visibly changes here, because all four words start at the same volume. Watch for it again in
move 7: by then the notebooks have collected information and got louder, and the norm brings them back.

---

## Move 2 · Question card, name badge, folder (q, k, v) · **LANE**

**Made from:** the word's own normalised notebook and three tables. No other word.

### The name badge (k): "what can I tell you?"

The key table copies three slots onto the badge:

{vtable(KCOLS, k)}

### The folder (v): "what I'll hand over"

Same idea: the folder holds the same three kinds of information.

{vtable(VCOLS, v)}

`country`'s badge and folder are empty: in this toy, nobody needs to find it.

### The question card (q): "what do I want to know?"

This is where the design gets interesting. There are **two heads**, so every word writes **two
questions** (head 0 and head 1), each able to ask for a person, a feeling or a belonging word. I wrote
the query table so that:

- `love` (a feeling) asks with head 0: **"who feels this? I'm looking for a person."**
- `my` (belonging) asks with head 0: **"whose? I'm looking for a person."**
- `country` (a thing) asks with head 0: **"whose am I? I'm looking for a belonging word"**, and
  with head 1: **"how is it felt about? I'm looking for a feeling."**
- `I` asks nothing: all zeros.

{vtable(QCOLS, q)}

How `country`'s card is made: `q[country].h0:belongs?` = `n1[country]` · row 2 of the query table =
thing 1.00 × 4 = **4.00**. Row 2 of the table has a 4 in the *thing* column and zeros everywhere else.
That single 4 *is* the rule "things ask whose they are".

**Why two question heads but one badge and one folder?** Each word asks two different questions, but
has only one badge and one folder to show. That's GQA: both question heads share the same key and
value. The real SmolLM2 has 9 question heads sharing 3 badges.

{stamp("q[country]", q[C], QCOLS)}

---

## Move 3 · Seat numbers (RoPE) · *switched off in this story*

In the real model, every card and badge is **turned** by an angle that depends on the seat number, so
that "the person right next to me" means something. Without it, the room is a bag of people: swap
`I` and `love` and every match below would come out exactly the same.

I've switched it off here for one honest reason: turning mixes pairs of slots together, so *person*
would leak into *belongs*, and the slot names would stop being readable. All our questions are about
**meaning** ("find a person"), not about **seats** ("find my neighbour"), so they still work without it.
The real model always uses it. The [playground](playground/index.html) has it on, and you can switch it
off there to see the difference.

---

## Move 4 · Hold the card against the badges (scores and shares) · **CROSSROADS**

This is the first time words touch each other. **Only the other words' badges (k) cross over here.**

**Score** = question card · badge ÷ √3 (the square root of the 3 numbers per head). A matching question
and badge give 4 × 1 ÷ 1.73 = **2.31**. Anything that doesn't match gives **0**. Words to the right are
hidden (−∞).

**Made from:** `q[country]` head 0 and each word's `k`, one at a time:

| score | card · badge | in words | ÷ √3 |
|---|---|---|---|
""" + "\n".join(
    f"| `score₀[country→{WORDS[j]}]` | " +
    " + ".join(f"({f(q[C][n])}×{f(k[j][n])})" for n in range(HD)) +
    f" | \"whose?\" meets {'a belonging badge: **match**' if j == 2 else 'no belonging badge'} | **{f(sc[0][C][j])}** |"
    for j in range(T)) + f"""

Head 1 ("how is it felt about?") matches `love` instead: """ +
    ", ".join(f"`score₁[country→{WORDS[j]}]` = {f(sc[1][C][j])}" for j in range(T)) + f""".

**Shares** = softmax of each row. `exp` makes a score of 2.31 about ten times bigger than a score of 0 (e^2.31 ≈ 10.1, e^0 = 1), then everything is divided by the total so the shares add up to 1. (Subtracting the biggest score first gives the same shares with smaller numbers.)

| country's row, head 0 | I | love | my | country |
|---|---|---|---|---|
| score | """ + " | ".join(f(s) for s in sc[0][C]) + f""" |
| exp(score − {f(SOFT[2])}) | """ + " | ".join(f"{a:.3f}" for a in SOFT[1]) + f""" |
| **share** (÷ total {sum(SOFT[1]):.3f}) | """ + " | ".join(f"**{a:.2f}**" for a in sh[0][C]) + f""" |

All shares. Rows are who is looking, columns who is looked at:

**Head 0** ("who's the person? / whose?")

{table(WORDS, [(WORDS[i], [f(sh[0][i][j]) if j <= i else "–" for j in range(T)]) for i in range(T)], "looking ↓ / at →")}

**Head 1** ("how is it felt about?")

{table(WORDS, [(WORDS[i], [f(sh[1][i][j]) if j <= i else "–" for j in range(T)]) for i in range(T)], "looking ↓ / at →")}

(– = hidden: a word to the right.)

Read them like sentences:
- `love` gives **{sh[0][1][0]*100:.0f}%** of head 0 to `I`: "the one who feels is I".
- `my` gives **{sh[0][2][0]*100:.0f}%** of head 0 to `I`: "my means I's".
- `country` gives **{sh[0][3][2]*100:.0f}%** of head 0 to `my` ("whose? → my"), and **{sh[1][3][1]*100:.0f}%** of head 1 to `love` ("felt how? → loved").
- `I` can only see itself, so it gives itself 100%. That's not a choice; there's nobody to its left.
- When a head asks nothing (all zeros), every score is 0 and its attention spreads evenly
  (`love` head 1: 50/50, `my` head 1: a third each). That's a little harmless blur.

---

## Move 5 · Copy from the folders (blend) · **CROSSROADS**

**Now the other words' folders (v) cross over.** Each word takes share × folder from everyone it can see.

**Made from:** `country`'s shares and every word's `v`. Head 0:

| from | share | × folder (person, feeling, belonging info) | = copied |
|---|---|---|---|
""" + "\n".join(
    f"| {WORDS[j]} | {sh[0][C][j]:.2f} | ({', '.join(f(a) for a in v[j])}) | ({', '.join(f(sh[0][C][j] * a) for a in v[j])}) |"
    for j in range(T)) + f"""
| **sum** | | | **`blend₀[country]` = ({', '.join(f(a) for a in bl[C][0])})** |

Head 1 copies mostly `love`'s folder: `blend₁[country]` = ({', '.join(f(a) for a in bl[C][1])}).

**This is the moment `country` learns about the sentence.** Head 0 brought back mostly *belonging*
(from `my`), head 1 brought back mostly *feeling* (from `love`).

---

## Move 6 · Write it into the notebook (output table + residual add) · **LANE**

**Made from:** `country`'s two blends, the output table, and its own old notebook.

The output table adds what both heads found into the matching slots: person info → *person*, feeling
info → *feeling*, belonging info → *belongs*. That gives each word's message:

{vtable(SLOTS, msg)}

Then the **residual add**, `h[w] = x[w] + msg[w]`, slot by slot. Nothing is erased:

| slot | `x[country]` | + `msg[country]` | = `h[country]` | in words |
|---|---|---|---|---|
""" + "\n".join(
    f"| {s} | {f(x[C][d])} | {f(msg[C][d])} | **{f(h1[C][d])}** | " +
    {"person": "a little blur", "feeling": "**country is now loved**", "belongs": "**country now belongs to someone**",
     "thing": "still a thing: kept, because we added instead of replacing", "done": "", "speaker": ""}[s] + " |"
    for d, s in enumerate(SLOTS)) + f"""

All four notebooks after attention:

{vtable(SLOTS, h1, bold_row=C)}

Read them: `love` now carries *person* (it knows who feels), `my` carries *person* (it knows it means
"I's"), and `country` carries *feeling* and *belongs*. `I` heard only itself, so its *person* got louder.

{stamp("h[country]", h1[C], SLOTS)}

---

## Move 7 · Think quietly (MLP) · **LANE**

**Made from:** `country`'s own notebook and the MLP tables. No other word. Attention *collected*
facts; now each word *draws a conclusion* from them on its own.

1. **Normal volume again.** `h[country]` is louder now, so RMSNorm scales it back: `n2[country]` =
   """ + ", ".join(f"{s} {f(a)}" for s, a in zip(SLOTS, n2[C]) if abs(a) >= 0.005) + f""".
2. **Two detectors** (the real model has 1,536). Each has a **gate** (how strongly it fires) and an
   **up** (what it would add):
   - detector 0, **"complete thought?"**: gate = 2×feeling + 2×belongs + 2×thing − 4×person, up = thing.
     It fires for a loved, owned thing, and people push it down.
   - detector 1, **"person involved?"**: gate = 3×person, up = person.
3. **SiLU switch:** a negative gate leaves the switch nearly shut, a positive gate opens it.
4. **Let through** = switch × up.

| word | detector | gate | switch = silu(gate) | up | let through |
|---|---|---|---|---|---|
""" + "\n".join(
    f"| {WORDS[t]} | {DET_NAMES[d]} | {f(gate[t][d])} | {f(sw[t][d])} | {f(up[t][d])} | **{f(det[t][d])}** |"
    for t in range(T) for d in range(2)) + f"""

`country`'s detector 0 in full: gate = 2×{f(n2[C][1])} + 2×{f(n2[C][2])} + 2×{f(n2[C][3])} − 4×{f(n2[C][0])} = **{f(gate[C][0])}**,
switch = {f(gate[C][0])} ÷ (1 + e^(−{f(gate[C][0])})) = {f(sw[C][0])}, × up {f(up[C][0])} = **{f(det[C][0])}**.
For `love` and `my` the same detector's gate is negative, so their switch stays shut: they aren't a
"loved, owned thing".

5. **Write the conclusion back** (down table): detector 0 writes into *done* (× 3), detector 1 into *speaker* (× 2).
6. **Residual add** again: `h2[w] = h[w] + mlp[w]`.

{vtable(SLOTS, h2, bold_row=C)}

`country` now says: a thing, loved, owned, and **the thought is complete** (*done* = {f(h2[C][4])}).
The *person* words (`I`, and `love`/`my` through what they copied) picked up *speaker*.

{stamp("h2[country]", h2[C], SLOTS)}

---

## The last person speaks (final norm + dictionary) · **LANE**

**Made from:** `country`'s final notebook and the vocabulary table (the same rows as at the start).

Normalise once more, with the final knobs turned up to 2 so the model speaks confidently. Then compare
with every word's dictionary row (dot product). A word scores high when its row points the same way as
the notebook:

`final[country]` = """ + ", ".join(f"{s} {f(a)}" for s, a in zip(SLOTS, nf[C]) if abs(a) >= 0.005) + f"""

| candidate next word | its row switches on | score = final · row | probability |
|---|---|---|---|
""" + "\n".join(
    f"| `{VOCAB[j]}` | {[s for s, a in zip(SLOTS, E[VOCAB[j]]) if a][0]} | {f(lg[C][j])} | **{pr[C][j]*100:.0f}%** |"
    for j in sorted(range(len(VOCAB)), key=lambda j: -pr[C][j])) + f"""

The `.` row switches on *done*, and *done* is by far `country`'s loudest slot, so the model says
**`I love my country .`** ({pr[C][4]*100:.0f}%). It ends the sentence because move 7 concluded the
thought was complete.

(The other three positions also make guesses, but I only designed the tables for the last word, so
theirs aren't meaningful.)

---

## country's passport

Its whole life on one page. Only the two crossroads rows use anything from other words.

| step | lane or crossroads | what country knows | person | feeling | belongs | thing | done | speaker |
|---|---|---|---|---|---|---|---|---|
| start (`x`) | lane | "I am a thing" | """ + " | ".join(f(a) for a in x[C]) + f""" |
| question card (`q`) | lane | asks "whose?" (head 0) and "felt how?" (head 1) | | | | | | |
| shares | **crossroads** | head 0 → my {sh[0][C][2]:.2f}, head 1 → love {sh[1][C][1]:.2f} | | | | | | |
| after attention (`h`) | **crossroads**, then lane | "I am loved, and I belong to someone" | """ + " | ".join(f(a) for a in h1[C]) + f""" |
| after thinking (`h2`) | lane | "a loved, owned thing: the thought is complete" | """ + " | ".join(f(a) for a in h2[C]) + f""" |
| guess | lane | the next word is `.` ({pr[C][4]*100:.0f}%) | | | | | | |

---

## What changes in the real model

| this story | real SmolLM2-135M |
|---|---|
| 6 slots, each with a name | 576 slots, none with a clean name. Meanings are spread across many slots and overlap |
| weights written by hand to tell a story | weights *learned* from 2 trillion words; nobody wrote the rules, training found them |
| questions about meaning only, so RoPE could stay off | RoPE always on; many heads ask about position ("previous word", "start of sentence") |
| 2 question heads, 1 shared badge and folder | 9 question heads, 3 shared badges and folders |
| 2 detectors | 1,536 detectors per layer |
| 1 round | 30 rounds: each round, words learn from neighbours who have already learned from theirs |

The moves are exactly the same. When the real model's numbers look meaningless, picture this story
happening underneath, smeared across 576 unnamed slots.

**What to do next:** in the [playground](playground/index.html), change one number in a table and read
the result this story's way: *who is asking, whose badge matches, what gets copied, what gets concluded*.
""")

(HERE / "tiny_model_story.md").write_text("\n".join(out), encoding="utf-8")
print("wrote tiny_model_story.md")
print("country shares h0", [round(a, 2) for a in sh[0][C]], "h1", [round(a, 2) for a in sh[1][C]],
      "guess", VOCAB[max(range(5), key=lambda j: pr[C][j])], round(max(pr[C]), 3))
