# 00 · SmolLM2-135M: the baseline anatomy

> **Role in this lab:** the reference model. Every later model is described as
> "SmolLM2, except…". Nothing here is new; everything here is reused later.

| | |
|---|---|
| Organisation | Hugging Face (HuggingFaceTB) |
| Released | November 2024 · paper February 2025 ([arXiv 2502.02737](https://arxiv.org/abs/2502.02737)) |
| Checkpoint | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · Apache-2.0 |
| HF class | `LlamaForCausalLM` (the model *is* a Llama, just small) |
| Parameters | **134,515,008** (verified by counting, see `scratch.py`) |
| Shape | 30 layers · width 576 · 9 query heads · 3 KV heads · MLP 1536 · vocab 49,152 · context 8,192 |
| Training (documented) | 2T tokens: FineWeb-Edu, DCLM, The Stack + new curated sets. Instruct version: SFT then DPO |
| Runs on CPU? | Yes, easily. ~540 MB in fp32, ~270 MB in bf16 |
| Tags | `task: text-generation` · `modality: text` · `track: training` (its contribution is data, not architecture) |

**Files in this folder**

| file | what it does | needs download? |
|---|---|---|
| `scratch.py` | the whole model rebuilt by hand, checked against HF | no (`--real` for real weights) |
| `trace.py` | prints every module in execution order with shapes | no |
| `toy_examples.py` | hand-checkable numbers for each component | no |
| `knockout_experiments.py` | breaks one component at a time in the real model | **yes**, ~270 MB |
| `playground/index.html` | **interactive playground**: a smaller copy (3 words, 4 numbers, 1 head, 1 layer). Change any weight or switch a component off and watch every step recompute; tap a number to see its arithmetic. Open the file in any browser | no |
| `tiny_model_story.md` | **start here if the model still feels blurry**: the model as a meeting of 4 people, then the same meeting in a tiny model with **hand-designed weights where every slot has a meaning** (person, feeling, belongs, thing, …), so every number can be read in words. Built by `_build_story.py` | no |
| `smollm2_walkthrough.ipynb` | **every component as a plain Python program, number by number**, on "I love my country" ([open in Colab](https://colab.research.google.com/github/khalilurehman-masood/model-architecture-lab/blob/main/models/00-smollm2-135m/smollm2_walkthrough.ipynb)) | Part 2 only |
| `make_diagram.py` | draws `figures/full_model.svg` (every operation, real numbers) | **yes** |
| `logit_lens.py` | draws `figures/logit_lens.svg` (the model's guess after every layer) | **yes** |
| `results/` | outputs of the above | |

---

## 1. Delta card

SmolLM2 is the "standard decoder recipe" that most open language models have used since Llama (2023).
So for this one model, *everything* is inherited and *nothing* is new:

| Component | Origin | Used again later in… |
|---|---|---|
| Byte-level BPE tokenizer | GPT-2 (2019) | almost every LM |
| Decoder-only, causal attention | GPT (2018) | almost every LM |
| Pre-norm residual blocks | GPT-2; analysed by Xiong et al. 2020 | almost every LM |
| RMSNorm | Zhang & Sennrich 2019 | Gemma, Qwen, Nemotron, LFM… |
| RoPE | Su et al. 2021 (RoFormer) | almost every LM since 2023 |
| Grouped-Query Attention | Ainslie et al. 2023 | Gemma, Qwen, LFM2… |
| SwiGLU MLP | Shazeer 2020 | most LMs (Gemma uses a GELU variant) |
| Tied input/output embeddings | Press & Wolf 2017 | common in small models |

What *is* new in SmolLM2 is the **training data** (FineMath, Stack-Edu, SmolTalk) and the multi-stage
data mixing. That is training research, not architecture research. This is the first concrete
example of the rule we agreed on: *if only the weights change, it is training, not architecture.*

---

## 2. The whole picture

```mermaid
flowchart TD
    A["text: 'The capital of France is'"] --> B["Tokenizer (BPE)<br/>5 token ids"]
    B --> C["Embedding lookup<br/>1×5 → 1×5×576"]
    C --> L
    subgraph L["Decoder layer × 30 (shape stays 1×5×576)"]
        direction TB
        N1[RMSNorm] --> AT["Attention<br/>9 query heads, 3 KV heads, RoPE"]
        AT --> R1(("+ residual"))
        R1 --> N2[RMSNorm] --> M["SwiGLU MLP<br/>576 → 1536 → 576"]
        M --> R2(("+ residual"))
    end
    L --> FN["Final RMSNorm"]
    FN --> H["LM head (tied to embedding)<br/>1×5×576 → 1×5×49152"]
    H --> P["softmax on last position → next token"]
```

The single most useful mental model: **a 576-number vector per token flows from bottom to top
(the "residual stream"). Each layer reads it, computes a small change, and adds that change back.**
Attention moves information *between* tokens; the MLP processes each token *on its own*.

Real shapes from `results/trace.md` (input "The capital of France is", 5 tokens):

| step | module | input | output | params |
|---|---|---|---|---|
| 1 | `embed_tokens` | 1×5 | 1×5×576 | 28,311,552 |
| 2 | `rotary_emb` | (positions) | cos, sin: 1×5×64 each | 0 |
| 3 | `layers.0.input_layernorm` | 1×5×576 | 1×5×576 | 576 |
| 4 | `layers.0.self_attn.q_proj` | 1×5×576 | 1×5×576 | 331,776 |
| 5 | `layers.0.self_attn.k_proj` | 1×5×576 | **1×5×192** | 110,592 |
| 6 | `layers.0.self_attn.v_proj` | 1×5×576 | **1×5×192** | 110,592 |
| 7 | `layers.0.self_attn.o_proj` | 1×5×576 | 1×5×576 | 331,776 |
| 8 | `layers.0.post_attention_layernorm` | 1×5×576 | 1×5×576 | 576 |
| 9 | `layers.0.mlp.gate_proj` / `up_proj` | 1×5×576 | 1×5×1536 | 884,736 each |
| 10 | `layers.0.mlp.down_proj` | 1×5×1536 | 1×5×576 | 884,736 |
| 11 | layers 1…29 | same | same | 3,540,096 each |
| 12 | `norm` | 1×5×576 | 1×5×576 | 576 |
| 13 | `lm_head` | 1×5×576 | 1×5×49152 | (shared with step 1) |

(`rotary_emb` receives the hidden states too, but only to read their dtype and device. It only uses the positions.)

### The full model, every operation

Each of the 5 tokens keeps one colour from input to prediction. Every tensor is drawn as 5 strips
(one per token), and strip width is proportional to the number of features. So you can watch
`k_proj` shrink the vector to a third, the heads split and merge, and the MLP expand 2.7× and come
back. The attention weights (B8), RoPE angles (B5) and predictions (D3) are real numbers from the
checkpoint, not illustrations.

![SmolLM2-135M full model diagram](figures/full_model.svg)

*Open the image on its own (click it) to zoom in. Regenerate with `python make_diagram.py`.*

What to look for:
- **B3 → B4:** q, k and v are the same 5 tokens, just sliced into heads. Nothing mixes between tokens yet.
- **B8:** the only place where tokens exchange information. "The" reads only itself (weight 1.00);
  "is" spreads its attention over all five. Notice how much every row gives to "The" (0.25–0.61 here):
  that's the attention sink (§7) already forming in layer 0.
- **B13–B15:** the widest tensors in the model, but each token is still processed alone.
- **D3:** all 5 positions make a guess in one pass. That's how training gets 5 lessons from one sentence.

---

## 3. Guided tour, component by component

Each component follows the same pattern: **what it is for → intuition → shapes here → code → what
breaks without it.** The toy numbers come from `toy_examples.py` (output in `results/toy_examples.txt`).

### 3.1 Tokenizer: text → integers

**For:** the network only handles numbers, and a fixed list of pieces keeps the vocabulary finite.

**Intuition:** byte-level BPE starts from raw bytes and repeatedly merges the most frequent
neighbouring pair into a new token, until it has 49,152 tokens. Common words become a single token;
rare words are spelled out of pieces. `Ġ` marks "this piece starts with a space".

**Here, measured with the real tokenizer:**

| input | words | tokens | pieces |
|---|---|---|---|
| The patient was given paracetamol for fever. | 7 | 11 | `The Ġpatient Ġwas Ġgiven Ġpar acet am ol Ġfor Ġfever .` |
| `def add(a, b): return a + b` | 7 | 11 | `def Ġadd ( a , Ġb ): Ġreturn Ġa Ġ+ Ġb` |
| مریض کو بخار کے لیے پیراسیٹامول دی گئی۔ (same sentence in Urdu) | 8 | **48** | mostly raw UTF-8 byte fragments |

The vocabulary was learned mainly from English web text and code, so Urdu costs about **6 tokens per
word** against roughly 1.5 for English. That means less fits in the context window, there are more
steps to generate, and the model sees Urdu as byte soup. Every later model's tokenizer is worth the same
check (see research ideas, §8).

**Special tokens:** 17 of them, e.g. `<|endoftext|>` (id 0, both BOS and EOS here), `<|im_start|>`/`<|im_end|>`
(chat format), and code markers like `<file_sep>` and `<jupyter_code>` that come from the code training data.

### 3.2 Embedding: integer → vector

**For:** turns each token id into a 576-number vector the network can compute with.

**Intuition:** a lookup table with 49,152 rows and 576 columns. Row *i* is the learned "starting meaning"
of token *i*. The toy example shows the important limit: the same token always gets the same row, so on
its own the embedding knows nothing about context or position.

**Shapes:** `(1, 5)` ids → `(1, 5, 576)`. The table is **28.3M parameters, 21% of the whole model**,
which is unusually large because the model is so small (see §4).

```python
self.embed_tokens = nn.Embedding(49152, 576)
x = self.embed_tokens(input_ids)        # (B, T) -> (B, T, 576)
```

### 3.3 The residual stream: the model's working memory

**For:** lets 30 layers build on each other without destroying what earlier layers produced, and
lets the training signal flow straight back to early layers.

**Intuition:** think of the 576-number vector as a shared whiteboard per token. Each sub-block reads the
board, writes a small note, and *adds* it: `x = x + f(x)`. Nothing is erased. If a block outputs zeros,
it is simply skipped (toy example 7). That is why skipping a whole layer (experiment E3) usually hurts
only moderately.

```python
x = x + self.self_attn(self.input_layernorm(x), cos, sin)
x = x + self.mlp(self.post_attention_layernorm(x))
```

**Pre-norm vs post-norm:** the norm sits *before* each sub-block, on the branch only; the stream itself
is never normalised until the very end. The original 2017 Transformer normalised *after* adding, which
made deep stacks hard to train. Pre-norm keeps a clean "highway" through all 30 layers.

### 3.4 RMSNorm: keep vector sizes under control

**For:** as notes pile up on the stream, vectors grow. Each sub-block should see its input at a
predictable scale, otherwise its weights would have to cope with wildly different sizes.

**Intuition:** divide the vector by its root-mean-square ("typical size"), then multiply each of the
576 channels by a learned gain γ. The direction is kept; only the overall size is removed.

**Toy:** `[3, 4]` → rms = √((9+16)/2) = 3.536 → `[0.849, 1.131]`. And `[300, 400]` gives exactly the
same output, because scale is removed.

**vs LayerNorm:** LayerNorm also subtracts the mean and adds a bias. RMSNorm drops both: it's cheaper,
and in practice just as good. **Shapes:** `(1,5,576)` → `(1,5,576)`, 576 parameters (γ). There are 61 of
them in the model: 2 per layer plus the final one.

```python
rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)
return self.weight * (x / rms)
```

**Experiment E5** resets every γ to 1. That isolates the learned scaling from the normalising itself.

### 3.5 Attention: tokens read from earlier tokens

**For:** the only place where information moves *between* positions. Without it, each token
would be processed in isolation and "France" could never inform "is → Paris".

**Intuition, in three roles per token:**
- **Query (q):** "what am I looking for?"
- **Key (k):** "what do I contain?" (an advertisement)
- **Value (v):** "what I hand over if you pick me"

Each token scores every earlier token with q·k, turns the scores into weights with softmax
(they sum to 1), and takes a weighted average of their values. The result is projected back to width 576.

**Steps with real shapes (T = 5):**

| step | operation | shape |
|---|---|---|
| project | q = x·Wq, k = x·Wk, v = x·Wv | q: 1×5×576, k/v: 1×5×192 |
| split heads | 576 = 9 heads × 64, 192 = 3 heads × 64 | q: 1×9×5×64, k/v: 1×3×5×64 |
| position | rotate q and k with RoPE (§3.6) | unchanged |
| share k/v | repeat each KV head 3× (GQA, §3.7) | k/v: 1×9×5×64 |
| score | q·kᵀ / √64 | 1×9×5×5 |
| mask | future positions → −∞ | 1×9×5×5 |
| softmax | each row sums to 1 | 1×9×5×5 |
| mix | weights · v | 1×9×5×64 |
| merge | concatenate the heads | 1×5×576 |
| output | · Wo | 1×5×576 |

**Why divide by √64?** A dot product of two 64-number vectors gets bigger as the dimension grows.
Without scaling, softmax becomes extremely peaked (almost one-hot) and gradients vanish. Dividing by √d keeps
scores in a comfortable range.

**Why the causal mask?** During training the model predicts every next token in parallel. If token 3
could see token 4, it could copy the answer. Setting future scores to −∞ makes their softmax weight
exactly 0. Toy example 4 shows the triangle of zeros and that token 0 can only see itself.

**Why 9 heads?** Each head can learn a different kind of lookup (previous token, matching
word, start of sentence…) in its own 64-dim subspace. `o_proj` then mixes the heads' findings.

**Cost:** the score matrix is T×T per head, so compute grows with the **square** of the sequence length.
At 8,192 tokens that is 67M scores per head per layer. This quadratic cost is the reason the whole
"efficient attention / state-space / linear attention" family exists. Keep it in mind for every later model.

### 3.6 RoPE: where is each token?

**For:** attention by itself is order-blind. Shuffle the earlier tokens and the weighted average is
identical. The model needs position information.

**Intuition:** treat each 64-dim head vector as 32 little 2-D arrows. Rotate arrow *i* by an angle of
`position × speed_i`. When you then take q·k, the rotations partly cancel and **only the difference in
positions survives**. So attention naturally sees *relative* distance.

**Toy (example 3):** q at position 5 and k at position 3 score +0.9974. Positions 12 and 10 score
+0.9974. Positions 100 and 98 score +0.9974. Same distance gives the same score; a different distance
(5 and 1) gives +0.4777.

**Speeds in SmolLM2** (base θ = 100,000):

| pair | radians per token | full turn every |
|---|---|---|
| 0 | 1.0 | 6 tokens |
| 16 | 0.0032 | ~2,000 tokens |
| 31 | 0.0000143 | ~438,000 tokens |

Like the hands of a clock: fast pairs tell apart neighbouring tokens, slow pairs tell apart distant
ones. A bigger base slows all the hands, which helps with longer contexts. Original Llama used
10,000; this model uses 100,000 for its 8k context.

**Two details:**
- RoPE is applied only to **q and k**, never to v. Position should affect *who you attend to*, not
  *what content you receive*.
- HF pairs dimension *i* with *i+32* (the "rotate_half" layout), not neighbours *i* and *i+1*. It's the
  same maths with a different memory layout. Mixing the two up is a classic bug when porting weights.

```python
x_rot = x * cos + rotate_half(x) * sin          # [a,b] -> [a·cos − b·sin, b·cos + a·sin]
```

**Experiment E2** removes RoPE entirely. Prediction: perplexity rises a lot, but not to "random", because
the causal mask still leaks *some* order information (later tokens can see more tokens).

### 3.7 Grouped-Query Attention: share keys and values

**For:** saving memory during generation. When generating, the model stores every past token's k and v
(the KV cache) so it doesn't recompute them. That cache, not the weights, is often the memory bottleneck.

**Intuition:** 9 query heads ask 9 different questions, but they only need 3 different "indexes" to
search. Query heads 0–2 share KV head 0, heads 3–5 share KV head 1, and heads 6–8 share KV head 2.

**Here (toy example 5, bf16):**

| variant | KV heads | cache per token | cache at 8,192 tokens |
|---|---|---|---|
| Multi-head (MHA) | 9 | 67.5 KB | 566 MB |
| **SmolLM2 (GQA)** | **3** | **22.5 KB** | **189 MB** |
| Multi-query (MQA) | 1 | 7.5 KB | 63 MB |

GQA is the compromise: most of MQA's savings, most of MHA's quality. Parameter savings are a bonus
(k_proj and v_proj are 576→192 instead of 576→576).

### 3.8 SwiGLU MLP: per-token processing

**For:** attention gathers information; the MLP *transforms* it, one token at a time. Much of the
model's stored "knowledge" (facts, word associations) is thought to live in MLP weights. **59% of all
parameters are here.**

**Intuition:** expand 576 → 1536, apply a gate, shrink 1536 → 576. There are two parallel expansions:
- `up` produces candidate features
- `gate` passes through SiLU and decides, per feature, how much gets through

SiLU(z) = z·sigmoid(z) is roughly 0 for negative z and roughly z for positive z, but smooth (toy
example 6: silu(−4) = −0.07, silu(4) = 3.93). Multiplying gate × up lets the token's own content switch
features on and off. Empirically this beats a plain ReLU MLP at the same parameter count.

**Why 1536?** A plain MLP traditionally expands 4× (576 → 2304) with 2 matrices. SwiGLU has 3 matrices,
so the width is cut to roughly 8/3 × 576 ≈ 1536 to keep the parameter count about the same.

```python
return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

### 3.9 Final norm + LM head: vector → next-token probabilities

**For:** turning the final 576-number vector into a score for each of the 49,152 tokens.

**Intuition (toy example 8):** logits = h · Eᵀ, the dot product of the hidden vector with *every token's
embedding*. The token whose embedding points the same way as h wins. Softmax then turns scores into
probabilities.

**Tied weights:** the output matrix *is* the embedding table (same tensor). That saves 28.3M parameters,
the size of 8 whole layers, which matters a lot at this scale. The trade-off is that one matrix must
serve both as "how to read a token" and "how to recognise when to write it". Larger models usually untie them.

**Only the last position matters for generation:** logits are computed for all 5 positions (that's
how training gets 5 predictions from one pass), but to generate you only read position 5.

### 3.10 Generation and the KV cache

`scratch.py`'s `generate()` is the honest, slow version: each new token re-runs the whole sequence.
Real implementations keep each layer's k and v from earlier steps (the KV cache, sized in §3.7), so each new
token costs one position's worth of compute, plus attention over the cache. This is why the cache size,
not the parameter count, decides how long a context fits in memory.

---

## 4. Where the 134.5M parameters live

| part | params | share |
|---|---|---|
| Embedding (= LM head, tied) | 28,311,552 | 21.0% |
| Attention × 30 (q, k, v, o) | 26,542,080 | 19.7% |
| MLP × 30 (gate, up, down) | 79,626,240 | 59.2% |
| RMSNorm × 61 | 35,136 | 0.03% |
| **total** | **134,515,008** | |

Per layer: attention 884,736 + MLP 2,654,208 + norms 1,152 = 3,540,096.

**Observation (mine):** this is a *deep and thin* model: 30 layers but only 576 wide. A typical 125M
model of the GPT-2 era had 12 layers at width 768. Meta's MobileLLM paper (2024) argued that for
sub-billion models, depth beats width at the same parameter count. SmolLM2-135M follows that shape.
Whether the SmolLM authors chose it for that reason, I haven't confirmed.

---

## 5. Memory and compute

| | value |
|---|---|
| weights fp32 / bf16 | 538 MB / 269 MB |
| KV cache (bf16) | 22.5 KB per token, 189 MB at full 8k context |
| compute per generated token | ≈ 2 × params ≈ 0.27 GFLOPs, plus attention over the cache |
| attention score matrix | T × T per head per layer, quadratic in length |

Rule of thumb from the "2 × params" line: each parameter is used once per token, as one multiply and one add.

---

## 6. Training (documented facts only)

From the model card and paper:
- **Pre-training:** 2T tokens for the 135M model (the 1.7B saw ~11T). Data: FineWeb-Edu, DCLM, The Stack,
  plus new datasets the team built: FineMath (maths), Stack-Edu (educational code), SmolTalk (instructions).
- **Objective:** next-token prediction (cross-entropy), the same loss as every model in this family.
- **Instruct version:** supervised fine-tuning on SmolTalk-style data, then DPO (Direct Preference
  Optimization) on UltraFeedback.
- **Paper's main claim:** careful, multi-stage data mixing (adjusting the mix based on results from the
  previous stage) is what makes a small model strong.

None of this changes the architecture. It belongs in the training track.

---

## 7. Experiments

### 7a. Verified here (random weights, no download)

- `python scratch.py` → our hand-written model loads HF's weights with **no missing or extra keys**,
  has exactly **134,515,008** parameters, and its logits match HF's to within **9.9e-06**
  (`results/scratch_check_random_weights.txt`).
- `python trace.py` → the full shape table in `results/trace.md`.

### 7b. Run on your laptop (real weights)

```bash
python scratch.py --real            # same check with real weights + a greedy continuation
python knockout_experiments.py      # E1–E6, a few minutes on CPU
```

**My predictions.** Write down yours before you run it, then compare:

| exp | knockout | my prediction |
|---|---|---|
| E2 | remove RoPE | large rise in perplexity, broken but not random text |
| E3 | skip one layer | layer 0 (and maybe the last) hurt far more than middle layers; middle layers fairly redundant |
| E4 | no attention vs no MLP | early-layer MLPs may hurt surprisingly much (early MLPs often act as "extended embeddings") |
| E5 | reset RMSNorm γ to 1 | noticeably worse; learned gains are far from 1 in places |
| E6 | attention on token 0 | in many middle/late layers, far above the even-spread value: an "attention sink" |

**About E6, the attention sink:** softmax forces every row of weights to sum to 1, so a head that wants
to "do nothing" still has to put its attention *somewhere*. Models learn to dump it on the first token,
which every position can see. Xiao et al. (2023, StreamingLLM) documented this. It matters later:
Qwen4's config shows a sigmoid output gate on attention (`output_gate_type: sigmoid`), a mechanism the
Qwen team has linked to removing sinks. We'll check that claim when we get there.

### 7c. Token life: the logit lens (real weights, already run)

What would the model predict if it stopped after layer *k*? Apply the final norm and LM head early,
at every layer, and read the top guess. `python logit_lens.py` (any prompt with `--prompt`).

![Logit lens](figures/logit_lens.svg)

Full table: `results/logit_lens.md`. **What it shows** (my reading of this one run, not a claim
from the SmolLM2 authors):

1. **Row "embedding" predicts the input token itself** ("The" → "The" at 1.00). Not a bug: with tied
   weights, the LM head compares a vector to every embedding, and an untouched embedding matches
   itself best. Layer 0 immediately moves away from that.
2. **For ~20 layers the guesses are "punctuation soup"** (`,`, `␣`, `-`). The useful prediction forms
   late: "capital → of" appears at layer 23, "of → the" at layer 23, "France → is" at layer 27.
3. **"Paris" climbs from rank ~3,000 to rank 2 only in the last 7 layers** (526 at layer 23 → 31 at 28 → 2 at
   the output). The fact is assembled at the end, not stored in one early place.
4. **Position 0 ("The") freezes from layer 11 on** at a flat 0.03 guess. Its vector norm jumps from ~100
   after layer 10 to ~19,400 after layer 11, while the other tokens never go above ~750. A huge, fixed vector on the first
   token is the "massive activation" behind the attention sink (Sun et al. 2024): it serves as a parking
   spot for attention, not as a prediction.
5. Caveat: the logit lens is a rough tool. Middle layers aren't trained to be read by the final head,
   so "punctuation soup" can partly mean "not in a readable format yet" rather than "knows nothing".

---

## 8. Critical evaluation

**What this recipe gets right**
- Simple and uniform: one block repeated 30 times, easy to implement, optimise and quantise.
- Pre-norm + residual + RMSNorm trains stably at any depth.
- GQA cuts the generation-time memory bottleneck by 3× at little quality cost.

**What it sacrifices / its limits**
- **Quadratic attention:** compute and score memory grow with T², and the KV cache grows linearly with
  T, without bound. *This is the main limitation later models attack.*
- **Every token gets the same compute:** "the" and "paracetamol" both go through all 30 layers and all
  MLP weights. Mixture-of-Experts and early-exit ideas attack this.
- **Fixed, English-centric tokenizer:** Urdu costs ~4× more tokens than English.
- **Tied embeddings + a big vocab** eat 21% of a tiny model's budget.

**When to prefer something else:** very long inputs (→ sliding-window, state-space or linear-attention
hybrids), very tight memory during generation (→ MQA, MLA, cache compression), non-English
text (→ a different tokenizer).

---

## 9. Open questions and research ideas

*All of these are my own suggestions, not claims from the SmolLM2 authors.*

1. **Tokenizer tax for Urdu medical text.** Measure tokens-per-word on an Urdu clinical corpus for each
   model's tokenizer as we go through the queue. A small, publishable comparison that matches your
   Urdu NLP interest.
2. **Layer redundancy.** If E3 shows middle layers are nearly redundant, can you drop 3–5 of them and
   recover with a short fine-tune on CPU? How much of the "depth beats width" story survives?
3. **Sink and RoPE interaction.** Does the attention sink still form when RoPE is removed (E2 + E6 together)?
4. **When does a fact appear?** Run the logit lens on 20 factual prompts and record the first layer where
   the right answer enters the top 10. Is it always the last ~7 layers? Does E3 (skipping those layers)
   destroy facts but keep grammar?
5. **Tied vs untied.** Only testable by training, but on a tiny scale it's feasible on CPU later with the
   shared harness: same model, tied vs untied, 5M params, compare loss curves.

---

## 10. Concepts introduced in this study

Later models will include a short recap box for each of these, rewritten in their own numbers.

`byte-level BPE` · `token embedding` · `residual stream` · `pre-norm` · `RMSNorm` · `self-attention (Q/K/V)` ·
`scaled dot-product` · `causal mask` · `multi-head attention` · `RoPE` · `GQA` · `KV cache` · `SwiGLU / SiLU` ·
`tied embeddings` · `LM head / logits` · `next-token cross-entropy` · `perplexity` · `attention sink`
