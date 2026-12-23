# Concepts index

Where each concept was **first explained in full**. Later model pages carry their own recap boxes, so
this page is only for going deeper or finding where something came from.

| concept | one-line meaning | first explained |
|---|---|---|
| byte-level BPE | text → pieces from merging frequent byte pairs | [00 §3.1](../models/00-smollm2-135m/README.md#31-tokenizer-text--integers) |
| token embedding | lookup table: token id → vector | [00 §3.2](../models/00-smollm2-135m/README.md#32-embedding-integer--vector) |
| residual stream | layers *add* to a shared vector, never overwrite | [00 §3.3](../models/00-smollm2-135m/README.md#33-the-residual-stream-the-models-working-memory) |
| pre-norm | normalise the branch input, not the stream | 00 §3.3 |
| RMSNorm | divide by root-mean-square, scale per channel | [00 §3.4](../models/00-smollm2-135m/README.md#34-rmsnorm-keep-vector-sizes-under-control) |
| self-attention (Q/K/V) | weighted average of earlier tokens' values, weights from q·k | [00 §3.5](../models/00-smollm2-135m/README.md#35-attention-tokens-read-from-earlier-tokens) |
| causal mask | no peeking at future tokens | 00 §3.5 |
| multi-head attention | several lookups in parallel subspaces | 00 §3.5 |
| RoPE | rotate q and k by position, so q·k sees relative distance | [00 §3.6](../models/00-smollm2-135m/README.md#36-rope-where-is-each-token) |
| GQA | several query heads share one key/value head | [00 §3.7](../models/00-smollm2-135m/README.md#37-grouped-query-attention-share-keys-and-values) |
| KV cache | store past keys/values to avoid recomputing | 00 §3.7, §3.10 |
| SwiGLU / SiLU | gated MLP: one branch switches the other | [00 §3.8](../models/00-smollm2-135m/README.md#38-swiglu-mlp-per-token-processing) |
| tied embeddings | output head reuses the input embedding matrix | [00 §3.9](../models/00-smollm2-135m/README.md#39-final-norm--lm-head-vector--next-token-probabilities) |
| perplexity | exp(mean loss): how surprised the model is | 00 §7 |
| attention sink | heads park unused attention on token 0 | 00 §7 |
| scaled embedding | multiply each embedding row by √width | [01 3.1](../models/01-gemma-4-e2b/README.md#31-tokenizer-and-scaled-embedding) |
| per-layer embeddings (PLE) | each layer gets its own looked-up note per word | [01 3.2](../models/01-gemma-4-e2b/README.md#32-per-layer-embeddings-ple--the-biggest-idea-in-this-model) |
| QK-norm, V-norm | normalise each head's q, k, v; no ÷√d needed | [01 3.3](../models/01-gemma-4-e2b/README.md#33-qk-norm-v-norm-and-no-d) |
| MQA | all query heads share one key/value head | [01 3.3](../models/01-gemma-4-e2b/README.md#33-qk-norm-v-norm-and-no-d) |
| sliding-window attention | local layers see only the last N tokens | [01 3.4](../models/01-gemma-4-e2b/README.md#34-local-and-global-layers-sliding-window-proportional-rope) |
| proportional RoPE | rotate only part of each head; the rest compares content only | [01 3.4](../models/01-gemma-4-e2b/README.md#34-local-and-global-layers-sliding-window-proportional-rope) |
| sandwich norms | normalise a block's output before adding it | [01 3.5](../models/01-gemma-4-e2b/README.md#35-sandwich-norms) |
| GeGLU | gated MLP with a GELU switch | [01 3.6](../models/01-gemma-4-e2b/README.md#36-geglu-mlp) |
| layer scalar | one learned number scales each layer's output | [01 3.7](../models/01-gemma-4-e2b/README.md#37-layer-scalar) |
| KV sharing | later layers reuse an earlier layer's keys and values | [01 3.8](../models/01-gemma-4-e2b/README.md#38-kv-sharing-and-double-wide-mlps) |
| logit soft-capping | cap × tanh(score / cap) | [01 3.9](../models/01-gemma-4-e2b/README.md#39-final-norm-tied-head-soft-capping) |
