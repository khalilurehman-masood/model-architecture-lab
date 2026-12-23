# 01 · Gemma 4 E2B: a small model built for phones

> **Role in this lab:** the first model studied as "SmolLM2, except…". Everything SmolLM2 had is still
> here. Gemma 4 E2B adds ten changes, almost all aimed at one goal: **run well on a phone**, where memory
> (not arithmetic) is the limit.

| | |
|---|---|
| Organisation | Google DeepMind |
| Checkpoint | [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B) (base model) · Apache-2.0 |
| Technical report | [arXiv 2607.02770](https://arxiv.org/abs/2607.02770) (July 2026) |
| HF class | `Gemma4ForConditionalGeneration`: text decoder + vision encoder + audio encoder |
| Parameters | **5.10B in total, "2.3B effective"** (we counted: 5.104B total, 2.28B in the text decoder without its lookup table) |
| Text decoder | 35 layers · width 1536 · 8 query heads, **1** key/value head · vocabulary 262,144 · context 128K |
| Runs on CPU? | Layer by layer, yes (the notebook fetches about 100 MB). The whole text model needs about 4.4 GB download and 5 GB RAM |
| Tags | `task: text-generation` (+ image, audio in) · `modality: text` · `track: architecture` |
| This study covers | the **text decoder**. Vision and audio encoders get their own studies later |

**Files in this folder**

| file | what it is |
|---|---|
| `README.md` | these notes (read anywhere) |
| `gemma4_e2b_walkthrough.ipynb` | Part 1: a tiny Gemma 4 in plain code, checked against Hugging Face. Part 2: the real model, layer 0 on real weights, optional full model ([open in Colab](https://colab.research.google.com/github/khalilurehman-masood/model-architecture-lab/blob/main/models/01-gemma-4-e2b/gemma4_e2b_walkthrough.ipynb)) |

---

## 1. Delta card: what's old, what's new

**Inherited from SmolLM2 (Model 0)**, unchanged in idea:

| part | SmolLM2 | Gemma 4 E2B |
|---|---|---|
| tokenizer | 49,152 BPE pieces, English-centred | 262,144 SentencePiece pieces, 140+ languages |
| residual stream | width 576 | width 1536 |
| RMSNorm | before each block | before **and after** each block (new, see §3.5) |
| attention | 9 query heads, 3 k/v heads (GQA) | 8 query heads, **1** k/v head (MQA: the extreme form of GQA) |
| RoPE | base 100,000, every layer | base 10,000 locally, 1,000,000 globally, partly applied (new, §3.4) |
| MLP | SwiGLU (SiLU switch) | GeGLU (GELU switch) |
| output | tied to the embedding | tied, plus soft-capping (new, §3.9) |

**New in Gemma 4 E2B** (each explained in §3):

| # | new part | one line | what it saves or fixes |
|---|---|---|---|
| 1 | scaled embedding | multiply each row by √1536 = 39.2 | lets one table serve as both input and output |
| 2 | **per-layer embeddings (PLE)** | every layer gets its own 256 extra numbers per word, from a lookup table | adds capacity that costs storage, not compute |
| 3 | **QK-norm + V-norm** | normalise each head's q, k, v | stops attention scores blowing up; no ÷√d needed |
| 4 | **sliding window** | 28 of 35 layers only see the last 512 tokens | caps their memory |
| 5 | local / global pattern | 4 local, then 1 global, ×7; global heads are 512 wide | long range through few layers |
| 6 | **proportional RoPE** | global layers rotate only ¼ of each head | position-free "content" channels for long-range lookups |
| 7 | sandwich norms | norm after attention and after the MLP too | no block can swamp the notebook |
| 8 | GELU switch | GELU instead of SiLU in the MLP | small change of curve |
| 9 | layer scalar | each layer's output × one learned number | keeps numbers inside the fp16 range |
| 10 | **KV sharing** | layers 15–34 reuse keys/values from layers 13 and 14 | cache memory |
| + | logit soft-capping | final scores squashed into ±30 | training stability |

---

## 2. The whole picture

```
 <bos> I love my country          5 tokens (Gemma always starts with <bos>)
          │
 embedding row × √1536            1×5×1536            ─┐
          │                                            │ PLE: word rows from a 262,144 × 8,960 table
          │                                            │ + a projection of the embedding
          │                                            │ → 35 little notes of 256 numbers per word
 ┌────────┴──────── layer L (× 35) ─────────────────┐  │
 │ norm → q (8 heads) k v (1 head) → QK-norm, V-norm │  │
 │ → RoPE (local: all of it / global: ¼ of it)       │  │
 │ → scores (no ÷√d) → mask (+ window 512 if local)  │  │
 │ → softmax → blend → o → norm → + residual         │  │
 │ norm → GeGLU MLP → norm → + residual              │  │
 │ PLE note for layer L (gated) → norm → + residual ◄─┘
 │ × layer scalar                                     │
 └───────────────────────────────────────────────────┘
          │
 final norm → × embedding table (tied) → soft-cap ±30 → next token
```

**The 35-layer map** (from the config):

```
layer:  0 1 2 3 [4] 5 6 7 8 [9] 10 11 12 13 [14] | 15 16 17 18 [19] ... 30 31 32 33 [34]
type:   L L L L  G  L L L L  G   L  L  L  L   G  |  L  L  L  L   G       L  L  L  L   G
k, v:   ─────────── each makes its own ──────────  |  ── reuses: local ← 13, global ← 14 ──
MLP:    6,144                                      |  12,288 (double-wide)
```

L = local (window 512, head 256). G = global (sees everything, head 512). Global layers: 4, 9, 14, 19,
24, 29, 34. The last layer is always global (the model card says so, and the config agrees).

---

## 3. The new parts, one by one

Each part: **problem → fix → real numbers**. Old parts get a short recap box.

### 3.1 Tokenizer and scaled embedding

> **Recap (SmolLM2 §3.1–3.2):** text → pieces → ids → one row of the vocabulary table per token.

- **Bigger, multilingual vocabulary.** 262,144 pieces. Measured on the same sentences:

  | sentence | words | Gemma 4 | SmolLM2 |
  |---|---|---|---|
  | I love my country | 4 | 4 tokens | 4 tokens |
  | The patient was given paracetamol for fever. | 7 | 9 | 11 |
  | مریض کو بخار کے لیے پیراسیٹامول دی گئی۔ (Urdu) | 8 | **15** | **48** |

  For Urdu that's about 2 tokens per word instead of 6: more text fits, and the model sees real word
  pieces instead of byte soup. The price is a huge table (262,144 rows × 1536 = 403M parameters).
- **`<bos>` always first.** It gives every sequence the same first position, a safe place to park
  attention that has nowhere better to go (the attention sink from Model 0).
- **Scaled embedding (NEW).** Each row is multiplied by √1536 = 39.2.
  *Problem:* the same table is reused at the end to score every word, where small values work best,
  but the layers expect notebooks of size about 1. *Fix:* store rows small, multiply on the way in.
  *Real numbers:* after scaling, every token's notebook has rms **exactly 1.000** in layer 0.

### 3.2 Per-layer embeddings (PLE) · the biggest idea in this model

**Problem.** A word gets one description at the start, and then 35 layers mix it with everything else.
Deep layers lose sight of *exactly which word* a token is. Making the model bigger to compensate would
cost compute and memory on every token.

**Fix.** Give **every layer its own small note about every word**: 256 numbers per layer, so 35 × 256 =
8,960 numbers per word, stored in a table of 262,144 × 8,960 = **2.35 billion** numbers.

**Why it's cheap:** the table is **only looked up**: one row per token, no multiplication. On a phone it
can stay in slow storage and stream in only the rows needed. That's the "E" in E2B: **2.3B effective**
parameters do the arithmetic; the lookup table is extra. The model card explains it in exactly these terms.

**How a note is made (per token):**
1. **word part:** the token's PLE row × √256 = 16, cut into 35 chunks of 256
2. **context part:** the scaled embedding through a 1536 → 8,960 projection, × 1/√1536, cut into 35
   chunks, each RMSNormed
3. **note = (word part + context part) × 1/√2**

**How a layer uses its note** (at the end of the layer):
gate = GELU(notebook → 256 numbers) · gate × note · → 1536 numbers · RMSNorm · **add** to the notebook.
The current context decides how much of the word-specific note gets in.

**Real numbers, layer 0:** the PLE addition has rms 2.5–4.3 per token, against a notebook of rms about 45
at that point: a small nudge, not a takeover.

**Where it came from:** Gemma 3n (2025) introduced PLE; the report says Gemma 4's small models reuse it.

### 3.3 QK-norm, V-norm, and no ÷√d

> **Recap (SmolLM2 §3.5):** score = q · k. Softmax turns a row of scores into shares.

**Problem.** If q or k grow large during training, scores explode, softmax puts all attention on one
word, and training becomes unstable. SmolLM2's ÷√d helps but doesn't stop q and k from growing.

**Fix.** RMSNorm each **head** of q and k separately (with learned knobs), and normalise v (without knobs).
Every q and k now has a controlled size, so a score can't run away.

**Consequence:** Hugging Face's Gemma 4 code sets `scaling = 1.0`: **no division by √d at all.** The norms'
learned knobs decide how sharp attention is.

**MQA:** all 8 query heads share **one** key/value head (SmolLM2: 9 queries, 3 k/v heads). The per-token
cache is 8× smaller than with one k/v head per query head.

### 3.4 Local and global layers, sliding window, proportional RoPE

**Problem.** With a 128K context, every layer would compare every token with every earlier token, and
would have to **keep every earlier token's k and v in memory**. On a phone that memory is the real limit.

**Fix, part 1: sliding window.** 28 of 35 layers are **local**: they only see the last **512** tokens. Their
cache never grows beyond 512 tokens, however long the text.

**Fix, part 2: a few global layers.** Every 5th layer (and always the last) is **global**: it sees
everything. Long-range information still gets through, just via 7 layers instead of 35. Global heads are
**twice as wide** (512 numbers instead of 256). The report doesn't spell out why; a fair reading is that
fewer layers carry the long range, so each gets more room.

**Fix, part 3: proportional RoPE (p-RoPE) in global layers.**
> **Recap (SmolLM2 §3.6):** RoPE turns pairs of numbers by position × speed, so q · k sees distance.

- local layers: base 10,000, **all** 128 pairs of each head rotate
- global layers: base 1,000,000, only **64 of 256 pairs** (¼) rotate; the other 192 pairs never turn

*Why leave ¾ unrotated?* Unrotated numbers compare tokens by **content only**, with no position: "find
the token that means X, wherever it is". That's what a long-range lookup needs. The rotated quarter
still lets the layer tell near from far. (The report also claims p-RoPE reduces the global layers' cache;
it doesn't explain how, so this note just records the claim.)

**Config vs marketing:** the model card says global layers "feature unified keys and values". The
report says that applies to the bigger models *except E2B and E4B*, and E2B's config has
`attention_k_eq_v: false`. The config and the code win.

### 3.5 Sandwich norms

> **Recap (SmolLM2 §3.3–3.4):** pre-norm: `x = x + block(norm(x))`.

**New:** `x = x + norm(block(norm(x)))`. The block's **output** is normalised before it's added.

**Why:** it caps how loud any one block's message can be, so no layer can swamp the notebook. Gemma 4 has
four norms per layer (before/after attention, before/after MLP), plus one more after the PLE note.

### 3.6 GeGLU MLP

> **Recap (SmolLM2 §3.8):** gate and up tables expand, a switch decides how much passes, down shrinks back.

**New:** the switch is GELU (tanh form) instead of SiLU. Same idea, slightly different curve:

| z | −3 | −1 | 0 | 1 | 3 |
|---|---|---|---|---|---|
| GELU | −0.004 | −0.159 | 0 | 0.841 | 2.996 |
| SiLU | −0.142 | −0.269 | 0 | 0.731 | 2.858 |

GELU shuts negative values more firmly. Width: 1536 → **6,144** → 1536 (12,288 in layers 15–34, §3.8).

### 3.7 Layer scalar

**What:** after everything else, the whole notebook is multiplied by one learned number per layer.

**Why (the report):** "to enable stable inference in fp16": 16-bit floats can only hold numbers up to
about 65,000, so activations must stay bounded.

**Real values** (fetched from the checkpoint):

| layer | 0 | 1 | 2 | … | 13 | 14 | 15 | … | 25–32 | 33 | 34 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scalar | **0.019** | 0.227 | 0.738 | | **0.074** | **0.049** | 0.262 | | 0.78–0.88 | 0.605 | 0.161 |

**Real numbers, layer 0:** attention and the MLP raise each notebook's rms from 1.0 to about **45**; × 0.019
brings it back to about **0.84**. In practice layer 0's scalar acts as a volume reset.

**Observation (mine, not the report's):** the tiny scalars sit at layer 0 and at layers **13 and 14**, exactly
the two layers whose keys and values the last 20 layers reuse. A coincidence, or do the "producer" layers
want to change the notebook as little as possible? Worth an experiment.

### 3.8 KV sharing and double-wide MLPs

**Problem.** Even with sliding windows, every layer stores its own keys and values.

**Fix.** Layers 15–34 **don't make keys or values**. Each reuses those of the last earlier layer of its
kind: local layers reuse **layer 13**, global layers reuse **layer 14**. They still make their **own
queries**: they ask their own questions against the same badges and folders. Only 15 layers store a cache.

**Double-wide MLP:** layers 15–34 have an MLP of 12,288 instead of 6,144 (`use_double_wide_mlp`). The
report doesn't say why; a natural reading is that it gives back capacity the missing k/v tables took away.

**Found in the file:** the checkpoint still **stores** k/v weights for layers 15–34 (real, non-zero
numbers), but Hugging Face's code never loads them. Check the code, not just the weights.

### 3.9 Final norm, tied head, soft-capping

> **Recap (SmolLM2 §3.9):** final norm, then compare with every row of the vocabulary table.

**New: soft-capping.** Each score z becomes `30 × tanh(z / 30)`. Small scores pass almost unchanged; large
ones can never go past ±30. **Why:** a confidently wrong guess with score +200 would produce a huge,
destabilising training correction; capped at +30 it stays manageable.

---

## 4. Where the 5.1B parameters live

Counted from the model's shapes (no weights needed):

| part | parameters | share |
|---|---|---|
| **PLE lookup table** | **2.349 B** | **46.0%** |
| MLPs (35 layers) | 1.557 B | 30.5% |
| main vocabulary table (= output head) | 0.403 B | 7.9% |
| audio encoder | 0.307 B | 6.0% |
| attention (q, k, v, o, norms) | 0.278 B | 5.5% |
| vision encoder | 0.169 B | 3.3% |
| other text (norms, PLE gates, scalars) | 0.028 B | 0.5% |
| PLE projection + norms | 0.014 B | 0.3% |
| **total** | **5.104 B** | |

Text decoder without the PLE table: **2.28B**, matching the model card's "2.3B effective".

Two things stand out against SmolLM2: attention is now only **5.5%** of the model (MQA and KV sharing
shrank it), and the MLPs carry the bulk of the computing weights.

---

## 5. Memory and compute

**Weights (bf16):** text decoder without PLE ≈ 4.6 GB; PLE table ≈ 4.7 GB (can stay in storage and be
looked up row by row).

**KV cache: why the design choices matter.** My own arithmetic from the config (bf16, one sequence):

| design | cache per token | cache at 128K tokens |
|---|---|---|
| hypothetical: all 35 layers global, head 256, 1 k/v head | 35.8 KB | ≈ 4.7 GB |
| Gemma 4 pattern **without** KV sharing (28 local capped at 512 tokens + 7 global) | 14.3 KB (global part) | ≈ 1.9 GB |
| **actual Gemma 4 E2B** (only layers 0–14 store: 12 local + 3 global) | 6.1 KB (global part) | **≈ 0.8 GB** |

The local layers add only a few MB in every case, because their cache stops at 512 tokens. So at long
context, **sliding windows + KV sharing cut the cache about 6×** compared with plain global attention.

**Compute per token:** about 2 × effective parameters ≈ **4.6 GFLOPs**. The PLE lookup adds no
multiplications.

---

## 6. Training (documented facts only)

From the technical report and model card:
- Pre-trained on data in 140+ languages; text, image and audio inputs; base and instruction-tuned versions.
- The instruction-tuned models have a configurable **thinking mode** (reasoning traces before answering).
- Small models (E2B, E4B) reuse Gemma 3n's per-layer embeddings.
- The layer scalar exists for stable fp16 inference.

None of this changes the architecture studied here. Training details (data mix, distillation) are for a
training-track note later.

---

## 7. Experiments

### 7a. Verified in the notebook

| check | result |
|---|---|
| tiny Gemma 4 in plain code vs Hugging Face `Gemma4ForCausalLM` (all scores, after soft-capping) | match, max difference 2.1e-05 |
| real layer 0, step by step vs Hugging Face's own Gemma 4 layer (real weights) | match, max difference 7.2e-07 |
| parameter count | 5.104B total; 2.28B without the PLE table |

### 7b. Full model (run once, outputs saved in the notebook)

- **Next token after `I love my country`:** `.` 25% · `,` 20% · `and` 17% · `!` 4% · `but` 3%.
- **Logit lens:** for ~20 layers the guesses are random pieces from many languages. Real English words appear
  around layers 21–23; the final guesses sharpen in the last ~5 layers. Same late pattern as SmolLM2.
- **Notebook sizes stay between about 0.5 and 3 in every layer, for every token, including `<bos>`.**
  SmolLM2's first token jumped to about 19,000 (its "massive activation"). Gemma's doesn't.
- **Greedy continuation:** `I love my country. I love my country. I love my country`: a base model
  repeating itself, common without sampling.

---

## 8. Critical evaluation

**What it improves**
- **Memory at long context:** sliding windows, MQA and KV sharing together cut the cache about 6× (§5).
- **Capacity without compute:** PLE adds 2.35B parameters that cost lookups, not multiplications.
- **Stability:** QK-norm, sandwich norms, layer scalars and soft-capping all bound the numbers. In practice
  no token's notebook ever blows up, unlike SmolLM2.
- **Multilingual efficiency:** Urdu costs about 3× fewer tokens than with SmolLM2.

**What it sacrifices**
- **Long-range reasoning goes through only 7 global layers**, and the last 20 layers can't make new keys:
  they search the same "badges" layers 13 and 14 made. Retrieval quality at very long context relies on
  those few layers.
- **More parts, more ways to go wrong:** two RoPE settings, two head sizes, two MLP widths, KV routing.
  Porting the model to another runtime is much harder than porting a Llama.
- **The PLE table is huge on disk** (4.7 GB): "2.3B effective" still means about 10 GB to download.
- **One k/v head** limits how many different "kinds" of keys a layer can offer.

**When to prefer something else:** short contexts on a desktop GPU (the memory tricks buy little), or
when you need a simple architecture to modify (SmolLM2-style is far easier).

**Reusable ideas:** PLE (cheap capacity for any memory-bound device), KV sharing across layers, QK-norm
(now common in many models), position-free channels via partial RoPE.

---

## 9. Open questions and research ideas

*All mine, not claims from the Gemma team.*

1. **Why are the scalars tiny at layers 0, 13 and 14?** 13 and 14 are the KV producers. Test: scale those
   scalars up or down and measure perplexity, compared with doing the same to a random other layer.
2. **Does the missing massive activation come from the layer scalars or the sandwich norms?** Remove each
   (on the tiny model, then on real weights with a few layers) and watch `<bos>`'s notebook size.
3. **How much does PLE actually do?** Zero the PLE note in one layer at a time (a knockout like Model 0's
   E3/E4) and measure the change in next-token probability.
4. **Unused k/v weights in layers 15–34:** are they leftovers from training before KV sharing was switched on?
   Compare them with layers 13/14's weights.
5. **Urdu medical text:** tokens per word with Gemma's tokenizer on a real clinical sample, as a follow-up to
   Model 0's tokenizer comparison.

---

## 10. Concepts introduced in this study

New: `scaled embedding` · `per-layer embeddings (PLE)` · `effective parameters` · `QK-norm` · `V-norm` ·
`no ÷√d scaling` · `MQA` · `sliding-window attention` · `local/global layer pattern` · `proportional RoPE` ·
`sandwich norms` · `GeGLU` · `layer scalar` · `KV sharing` · `double-wide MLP` · `logit soft-capping`

Recapped from Model 0: `tokenizer` · `embedding` · `residual stream` · `RMSNorm` · `q/k/v attention` ·
`causal mask` · `RoPE` · `GQA` · `KV cache` · `gated MLP` · `tied head` · `attention sink` · `logit lens`
