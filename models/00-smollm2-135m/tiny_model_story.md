# The tiny model, explained like I'm telling a friend

> Companion to Part 1 of [`smollm2_walkthrough.ipynb`](smollm2_walkthrough.ipynb). Every number here is
> the real number that notebook computes, so you can read this on your phone and then find the same
> numbers in the notebook. We mostly follow one word, **`country`**, because it's the last word, the one
> whose job is to guess what comes next.

---

## Before we start: what game are we playing?

Imagine I hand you `I love my country ___` and ask you to fill the blank. You'd read the words, think
about how they relate, and guess something like `.` or `and`.

A language model plays exactly this game, but it can only do arithmetic. So the whole model is one long
answer to this question:

> **How do you turn a sentence into numbers, let the words "talk" to each other using only `+` and `×`,
> and then turn the numbers back into a word?**

Here's the road map. Every step exists because the step before left a problem behind:

| # | problem we face | what we do about it |
|---|---|---|
| 1 | computers can't read words | give each word a number tag |
| 2 | a tag like `4` means nothing | swap the tag for a list of 8 "description" numbers |
| 3 | lists will grow and drift in size as we keep adding to them | rescale every list to a standard size |
| 4 | each word only knows itself | let every word look at earlier words and pull in what's relevant (attention) |
| 5 | we don't want to lose what the word already knew | *add* the new information instead of replacing |
| 6 | attention only mixes, it doesn't think | give every word private "thinking" time (MLP) |
| 7 | one round isn't enough | repeat steps 3–6 (2 times here, 30 in the real model) |
| 8 | we have numbers, but we need a word | compare with every word in the vocabulary, pick the best match |

A quick warning about the numbers: in a real model, every number in every table was *learned* from
billions of sentences. Our tiny model's tables are **random**. So its final guess will be nonsense. That's
fine: we're here to see *how the machine works*, not to get a good answer. (Part 2 of the notebook does the
same thing with the real, trained model.)

---

## Step 1 · "Computers can't read words" → the tokenizer

**The problem.** The model can only add and multiply. You can't multiply the word `love`.

**The fix.** Keep a fixed list of known words (the *vocabulary*) and replace each word by its position in that list.

Our tiny vocabulary has 12 words:

```
0 <unk>   1 I   2 love   3 my   4 country   5 you   6 we   7 our   8 home   9 is   10 the   11 .
```

So `I love my country` becomes **`[1, 2, 3, 4]`**.

**Watch out:** these are just name tags, like seat numbers in a classroom. `country` = 4 is not "twice
`love`" = 2. If we fed these straight into multiplications, the model would think that. So we need step 2.

*(The real SmolLM2 cuts text into word pieces instead of whole words, and has 49,152 of them. For our
sentence it happens to be the same: each word is one piece.)*

---

## Step 2 · "A tag means nothing" → the embedding

**The problem.** We need each word as something we can compute with, where **similar words get
similar numbers**.

**The fix.** The model keeps a big table with **one row per vocabulary word**, each row a list of 8
numbers. To "embed" a word, you just read its row. Row number = word id.

| word | id | its 8 numbers (its row) |
|---|---|---|
| I | 1 | [−0.93, −0.13, −0.86, −0.82, −0.15, +0.65, −0.75, −0.55] |
| love | 2 | [+0.25, +0.90, +0.15, −0.21, +0.95, −0.91, +0.72, −0.42] |
| my | 3 | [−0.71, −0.76, −0.38, +0.63, −0.64, +0.16, +0.28, −0.26] |
| **country** | 4 | **[+0.10, −0.87, −0.88, −0.59, +0.36, −0.14, −0.37, +0.17]** |

Think of the 8 numbers as 8 dials describing the word. In a trained model, training slowly turns these
dials until words used in similar ways (say `country` and `nation`) end up with similar settings. Ours
are random, so the dials don't mean anything yet.

These 4 lists have a special name: the **residual stream**. Think of it as **each word's notebook**.
Everything that happens from now on either *reads* this notebook or *writes more into it*.

**The new problem this leaves:** right now `country`'s notebook only says "I am the word country". It
has no idea it comes after `my`, or that the sentence is about loving something. Every word is alone.
Fixing that is what the layers do. But first, a bit of housekeeping.

---

## Step 3 · "Sizes will drift" → RMSNorm

**The problem.** Every layer *adds* things to each word's notebook. Add, add, add… and the numbers can
grow large, with some words ending up much "louder" than others. That's dangerous because the next
steps multiply these numbers by tables. Something 10× too big gives an answer 10× too big, and the step
after makes it worse. (In the notebook there's a little demo: multiplying by 1.5 just ten times already
makes a number 57× bigger.)

**The fix.** Before each block, set every word's list to a **standard loudness**, like a volume knob.
We keep the *pattern* (which numbers are big or small compared to each other) and remove only the
overall loudness.

**Let's do it for `country`:**

1. Square each number:
   `0.10² = 0.01, (−0.87)² = 0.76, (−0.88)² = 0.77, (−0.59)² = 0.35, 0.36² = 0.13, …`
2. Add the squares: **2.20**. Average them (÷ 8): **0.276**
3. Square root: √0.276 = **0.525**. That's the "typical size" (the RMS) of `country`'s list.
4. Divide every number by 0.525. Now the list has typical size 1.
5. Multiply each number by its own learned knob γ (gamma). Our knobs are
   `[0.94, 1.15, 1.18, 0.86, 0.87, 0.89, 0.89, 0.99]`. They let training keep some dials a bit louder than others.

First number: 0.94 × 0.10 ÷ 0.525 = **+0.18**. Doing all 8:

`country` after RMSNorm: **[+0.18, −1.91, −1.98, −0.97, +0.60, −0.24, −0.63, +0.32]**

Same pattern of signs as before, just at a standard size. Notice that each word is handled **completely
on its own** here: no word looks at any other.

---

## Step 4 · "Every word is alone" → attention

This is the heart of the model, so let's take it slowly.

**The problem.** To guess the word after `country`, the model must know the *whole* sentence: who is
speaking (`I`), the feeling (`love`), whose country (`my`). But `country`'s notebook only knows `country`.
It needs to **collect information from the other words**. And not equally from all of them: some
matter more than others.

**The idea: a tiny search engine.** Every word does three things:

| | what it means | search-engine version |
|---|---|---|
| **q**, query | "what am I looking for?" | what you type in the search box |
| **k**, key | "here's what I contain" | the title of a web page |
| **v**, value | "here's what I'll hand over if you pick me" | the content of the page |

Then each word compares its query with everyone's keys, decides how much to read from each word, and
takes a blend of their values.

Why three different lists instead of just using the word's description? Because *what you're looking
for* and *what you offer* are different things. `my` is *looking for* a person but *offers* "belonging
to someone". Three separate tables let the model learn each role.

### 4a · Making q, k, v

Each one is made by running the normalised list through a table (a "linear layer": one dot product per
row of the table, Idea 6 in the notebook).

- **q** has 8 numbers per word (2 heads × 4, see 4b)
- **k** and **v** have only 4 per word

`country`'s query: **[+1.46, −0.12, +0.90, +2.84 | +1.53, +1.06, −0.46, +0.11]**

Everyone's keys and values:

| word | k (what I contain) | v (what I'll hand over) |
|---|---|---|
| I | [−1.21, +1.27, −1.75, −0.75] | [−0.47, −0.01, −0.76, +1.09] |
| love | [−0.40, −0.81, +0.86, −0.29] | [−0.03, +0.39, −1.37, +0.27] |
| my | [+0.78, +0.23, −1.06, +0.88] | [−0.43, −0.36, +1.97, −0.89] |
| country | [−0.68, +0.77, −0.91, +0.09] | [−1.21, −2.23, −1.25, +1.73] |

### 4b · Two heads: asking two questions at once

**The problem.** One search can only look for one kind of thing. But a word might want to know two
different things at once: "who is the subject?" and "what was the word right before me?".

**The fix.** Cut the query into pieces, called **heads**, and run a separate search with each piece.
`country`'s 8 query numbers become head 0 = `[+1.46, −0.12, +0.90, +2.84]` and head 1 = `[+1.53, +1.06, −0.46, +0.11]`.

And why do keys and values have only 4 numbers (one head)? Because when a model writes a long text it has
to **remember the k and v of every word so far**. With thousands of words that memory gets big. So both
query heads **share** one key/value head. That's called **GQA** (grouped-query attention). The real model
shares 3 key/value heads among 9 query heads.

### 4c · "The search can't see word order" → RoPE

**The problem.** Here's a surprise: the search we just described **doesn't care about order**. Compare
`dog bites man` with `man bites dog`: same words, so same keys, so the same matches. In the notebook we
check this with our own numbers. `my` scores `I` at −6.38 and `love` at +1.55, and if you swap `I` and
`love` around, it gets exactly the same two scores. For the model, the sentence is just a bag of words.

**The fix.** Before comparing, **rotate** each query and key by an angle that depends on the word's
position, like the hand of a clock:

| word | position | fast pair turns by | slow pair turns by |
|---|---|---|---|
| I | 0 | 0° | 0° |
| love | 1 | 57° | 0.18° |
| my | 2 | 115° | 0.36° |
| country | 3 | 172° | 0.54° |

Why does rotating help? When you compare two rotated lists, the two rotations partly cancel out, and
**only the difference between their positions is left**. So the model learns things like "look 1 word
back" instead of "look at slot number 7". And rotating never changes a list's size, so it doesn't
disturb the meaning numbers.

The 4 numbers of a head form 2 pairs (n0 with n2, n1 with n3). The fast pair tells nearby words apart;
the slow one only matters across long distances (in a sentence of 4 words it barely moves).

`country`'s head-0 query, before → after turning by 172° (fast pair) and 0.54° (slow pair):

`[+1.46, −0.12, +0.90, +2.84]` → **`[−1.57, −0.14, −0.68, +2.84]`**

The fast pair (1st and 3rd numbers) swung almost all the way round; the slow pair hardly moved.
Keys get the same treatment. Values are **not** rotated: position should decide *who you listen to*,
not *what you hear*.

### 4d · Match scores: "how well does each word fit what I'm looking for?"

**The fix.** Dot product (multiply matching numbers, add them up). Big and positive = good match.

`country` (head 0) checking each word's key:

| key of | calculation | sum | ÷ 2 |
|---|---|---|---|
| I | (−1.57×−1.21) + (−0.14×+1.27) + (−0.68×−1.75) + (+2.84×−0.75) | +0.77 | **+0.38** |
| love | (−1.57×−0.94) + (−0.14×−0.81) + (−0.68×+0.13) + (+2.84×−0.29) | +0.68 | **+0.34** |
| my | (−1.57×+0.64) + (−0.14×+0.22) + (−0.68×+1.15) + (+2.84×+0.88) | +0.67 | **+0.34** |
| country | (−1.57×+0.80) + (−0.14×+0.77) + (−0.68×+0.81) + (+2.84×+0.10) | −1.64 | **−0.82** |

**Why divide by 2?** 2 is √4, the square root of the numbers per head. Longer lists give bigger sums
(the real model has 64 numbers per head), and if scores get too big, the next step puts *all* the
attention on one word and ignores the rest. Dividing keeps scores in a calm range.

So `country` (head 0) finds `I`, `love` and `my` roughly equally interesting, and itself not very.

### 4e · "Scores aren't shares, and no peeking at the future" → mask + softmax

**Problem 1: no peeking.** The model writes left to right. When it's at `my`, the word `country` doesn't
exist yet. If during training `my` could see `country`, it would just copy the answer instead of
learning. So each word may only look at **itself and the words before it**. The scores for later words
are set to −∞ (minus infinity).

For `country` nothing is hidden: it's the last word and can see everyone. For `I`, everything after it
is hidden, so `I` can only look at itself.

**Problem 2: scores aren't shares.** Scores can be negative and don't add up to anything special. We
want **shares**: all positive, adding up to 1, like slicing a pie.

**The fix: softmax.**
1. Take `exp` of each score (subtracting the biggest one first, just to keep the numbers small).
   `exp` makes everything positive and makes bigger scores *much* bigger. And exp(−∞) = 0, so hidden
   words get a share of exactly 0.
2. Divide by the total so they add up to 1.

For `country`, head 0:

| | I | love | my | country |
|---|---|---|---|---|
| score | +0.38 | +0.34 | +0.34 | −0.82 |
| exp(score − 0.38) | 1.000 | 0.954 | 0.953 | 0.300 |
| ÷ total (3.207) = **share** | **0.31** | **0.30** | **0.30** | **0.09** |

So `country` will build its new information from about a third each of `I`, `love` and `my`, and only
9% of itself. All shares, for both heads (rows = the word reading, columns = the word being read):

```
head 0            I     love    my   country        head 1            I     love    my   country
I               1.00     -      -      -           I               1.00     -      -      -
love            0.88   0.12     -      -           love            0.65   0.35     -      -
my              0.11   0.68   0.21     -           my              0.15   0.21   0.63     -
country         0.31   0.30   0.30   0.09          country         0.42   0.22   0.18   0.18
```

You can see the triangle: nobody reads a later word. And `I`, the first word, gives 100% to itself,
because it has no one else to read.

### 4f · Blend the values: information finally moves

**The fix.** Each word takes its shares of everyone's **value** lists and adds them up, like mixing
paint: 31% of `I`'s colour, 30% of `love`'s, and so on.

For `country`, head 0:

| from | share | × value | = contribution |
|---|---|---|---|
| I | 0.31 | [−0.47, −0.01, −0.76, +1.09] | [−0.15, −0.00, −0.24, +0.34] |
| love | 0.30 | [−0.03, +0.39, −1.37, +0.27] | [−0.01, +0.12, −0.41, +0.08] |
| my | 0.30 | [−0.43, −0.36, +1.97, −0.89] | [−0.13, −0.11, +0.59, −0.27] |
| country | 0.09 | [−1.21, −2.23, −1.25, +1.73] | [−0.11, −0.21, −0.12, +0.16] |
| **total** | | | **[−0.40, −0.20, −0.18, +0.32]** |

**This is the moment it all happens.** `country` now holds information that came *from the other words*.
This blending is the **only** place in the whole model where words exchange anything. Every other step
handles each word on its own.

Head 1 does the same with its own shares and gives `[−0.50, −0.39, −0.49, +0.67]`.

### 4g · Join the heads and translate back: the `o` table

**The problem.** We have two separate findings (head 0 and head 1, 4 numbers each). We need *one*
message, written in the same 8-number "language" as the notebook, so we can add it in.

**The fix.** Glue the two heads together (4 + 4 = 8 numbers) and run them through one more table, `o`
("output"), which mixes the two findings.

Attention's message for `country`: **[+0.23, +0.76, −0.06, +0.18, +0.11, −0.13, −0.56, −0.05]**

---

## Step 5 · "Don't throw away what you knew" → the residual add

**The problem.** We could replace `country`'s notebook with attention's message. But then we'd lose the
original information ("I am the word country"). And if attention had nothing useful to say this time,
the word would be ruined.

**The fix.** Simply **add**. It's just `a + b = c`, one dial at a time:

```
country's notebook:   [+0.10, -0.87, -0.88, -0.59, +0.36, -0.14, -0.37, +0.17]
+ attention message:  [+0.23, +0.76, -0.06, +0.18, +0.11, -0.13, -0.56, -0.05]
= new notebook:       [+0.33, -0.11, -0.94, -0.41, +0.47, -0.27, -0.93, +0.12]
```

Two big wins from this one little `+`:
- **Nothing is lost.** A layer only *contributes a change*. If it has nothing to say, it outputs about
  zero and the word passes through unchanged.
- **Learning reaches every layer.** During training, the "you were wrong, adjust this way" signal has
  to travel backwards from the output to the first layer. The `+` gives it a direct road back, so even
  layer 0 of a 30-layer model keeps learning. Without it, deep models barely train at all.

---

## Step 6 · "Attention only mixes, it doesn't think" → the MLP

**The problem.** Attention gathered information, but look at what it actually did: weighted *averages*.
Averaging can mix facts together, but it can't really *do* anything with them, like noticing "loving
+ my + country → this is about patriotism". Each word needs some private time to **process** what it
now knows.

**The fix: a bank of detectors.** Every word, separately, goes through:

1. **RMSNorm again** (same recipe as Step 3, its own knobs). `country`'s typical size is now 0.54.
2. **Expand to 16 numbers, twice.** Two tables, `gate` and `up`, each with 16 rows. Think of 16
   detectors: `gate` says *how strongly each detector fires*, `up` says *what that detector would add*.
   Why 16, more than 8? More room means more detectors working at once (the real model expands 576 →
   1,536).
3. **SiLU on the gate: a soft on/off switch.** Big positive gate → the switch is open (output ≈ the gate
   itself). Negative gate → the switch is nearly shut (output squashed to a small number near zero).
   For `country`:

   | detector | gate | SiLU(gate) | switch is… |
   |---|---|---|---|
   | 2 | +2.50 | +2.31 | wide open |
   | 14 | +1.36 | +1.08 | open |
   | 9 | −1.91 | −0.25 | almost shut |
   | 8 | −0.01 | −0.00 | shut |

4. **Multiply switch × up**, detector by detector. Only open detectors let their `up` value through.
   Detector 2: 2.31 × (−0.60) = −1.38. Detector 14: 1.08 × (−1.56) = −1.69. These two dominate.
5. **Squeeze back to 8 numbers** with the `down` table, so it fits the notebook:
   MLP's message for `country`: **[−0.32, −0.11, −1.07, +1.01, +0.09, −0.62, −0.75, +0.66]**
6. **Add it to the notebook** (residual add again):
   `[+0.33, −0.11, −0.94, −0.41, +0.47, −0.27, −0.93, +0.12] + message`
   = **[+0.01, −0.22, −2.01, +0.60, +0.56, −0.89, −1.68, +0.77]**

**Why the SiLU bend matters so much.** Without it, step 2 → step 5 would be two tables in a row, and two
tables in a row are no better than one: "×3 then ×2" is always the same as "×6". The bend in the middle
treats negative and positive values differently, and no single multiplication can do that. That's what
lets stacked layers build up more and more complex behaviour. Researchers think much of what a model
"knows" (like "Paris is the capital of France") lives in these MLP tables.

**That's one complete layer:** norm → attention → add → norm → MLP → add.

---

## Step 7 · "One round isn't enough" → repeat the layer

**The problem.** After one layer, `country` has heard from the other words once. But those other words
were still "naive" when it listened to them. They hadn't heard from *their* neighbours yet. Real
understanding builds up in rounds.

**The fix.** Run the same recipe again, with a **new set of tables** for each layer. Our tiny model does it
twice; the real SmolLM2 does it **30 times**.

`country`'s notebook through its life:

| stage | country's 8 numbers | typical size |
|---|---|---|
| embedding | [+0.10, −0.87, −0.88, −0.59, +0.36, −0.14, −0.37, +0.17] | 0.52 |
| after layer 0 | [+0.01, −0.22, −2.01, +0.60, +0.56, −0.89, −1.68, +0.77] | 1.06 |
| after layer 1 | [+0.25, +0.46, −2.14, +1.26, +1.47, −0.00, −1.76, +1.23] | 1.29 |

See how the size grows as layers keep adding to it? That's exactly why Step 3 (norm before every block) exists.

---

## Step 8 · "We have numbers, we need a word" → the LM head

**The problem.** `country`'s final notebook is 8 numbers. We need one word from the vocabulary.

**The fix.**
1. **One last RMSNorm**: `[+0.20, +0.39, −1.83, +1.04, +1.08, −0.00, −1.18, +1.09]`
2. **Compare with every word's row in the vocabulary table** (dot product again). A high score means
   "my final notebook points the same way as this word's description", so that word is a good next word.
   It's the **same table as Step 2**, reused (that's called *tied embeddings*, and in the real model it
   saves 28 million numbers).
3. **Softmax** turns the 12 scores into probabilities.

For the position after `country`:

| word | score | probability |
|---|---|---|
| **the** | +2.01 | **0.29** |
| country | +1.69 | 0.21 |
| . | +1.43 | 0.16 |
| home | +1.09 | 0.12 |
| I | +0.62 | 0.07 |
| … (7 more) | | 0.15 together |

So our tiny model guesses **`I love my country the`**. Nonsense, as promised: the tables are random.
A trained model would have tuned every table so that this last step lands on something like `.` or `and`.

**One more trick:** *every* position makes a guess, not just the last one:

| after | should guess | tiny model guesses |
|---|---|---|
| I | love | `.` (0.50) |
| love | my | `love` (0.33) |
| my | country | `my` (0.55) |
| country | ? | `the` (0.29) |

During **training**, all of these are checked against the real next word in one go, so one sentence
gives 4 lessons at once. During **writing**, only the last guess is used. The chosen word is added to
the sentence and the whole thing runs again for the next word.

---

## The whole picture in one breath

> Words become **ids** → ids become **lists of numbers** (each word's notebook) → in every layer:
> **normalise**, let each word **search** the earlier words (q·k), turn matches into **shares**
> (softmax), **blend** their values, **add** that to the notebook, normalise again, let each word
> **think** alone with a bank of detectors (MLP), **add** that too → after the last layer, **compare**
> the last word's notebook with every vocabulary word and pick the best match.

Everything is just `+`, `×`, `exp` and `sqrt`, done many times. "Learning" means adjusting the numbers in
the tables (embedding, q, k, v, o, gate, up, down, and the norm knobs) until the guesses come out right.

## From tiny to real

| | tiny (this story) | real SmolLM2-135M |
|---|---|---|
| numbers in each notebook | 8 | 576 |
| query heads / shared k-v heads | 2 / 1 | 9 / 3 |
| numbers per head | 4 | 64 |
| detectors in the MLP | 16 | 1,536 |
| layers | 2 | 30 |
| vocabulary | 12 words | 49,152 pieces |
| total numbers in the tables | 1,288 | 134,515,008 |

The steps are identical. The real model just has more dials, more detectors and more rounds. And its
numbers were learned, so its guesses make sense. Part 2 of the notebook and the
[full-model diagram](figures/full_model.svg) show it at full size.
