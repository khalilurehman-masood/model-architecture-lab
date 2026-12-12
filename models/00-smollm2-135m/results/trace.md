# Forward-pass trace: SmolLM2-135M

Input: `The capital of France is` → 5 tokens ['The', 'Ġcapital', 'Ġof', 'ĠFrance', 'Ġis']

Rows are in the order modules *finish*, so a parent appears after its children. Only layer 0 is expanded; layers 1–29 are identical.

| # | module | type | input | output | params |
|---|---|---|---|---|---|
| 0 | &nbsp;&nbsp;`model.embed_tokens` | Embedding | 1×5 | 1×5×576 | 28,311,552 |
| 1 | &nbsp;&nbsp;`model.rotary_emb` | LlamaRotaryEmbedding | 1×5×576 | 1×5×64, 1×5×64 | 0 |
| 2 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.input_layernorm` | LlamaRMSNorm | 1×5×576 | 1×5×576 | 576 |
| 3 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.self_attn.q_proj` | Linear | 1×5×576 | 1×5×576 | 331,776 |
| 4 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.self_attn.k_proj` | Linear | 1×5×576 | 1×5×192 | 110,592 |
| 5 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.self_attn.v_proj` | Linear | 1×5×576 | 1×5×192 | 110,592 |
| 6 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.self_attn.o_proj` | Linear | 1×5×576 | 1×5×576 | 331,776 |
| 7 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.self_attn` | LlamaAttention | 1×5×576 | 1×5×576 | 884,736 |
| 8 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.post_attention_layernorm` | LlamaRMSNorm | 1×5×576 | 1×5×576 | 576 |
| 9 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.mlp.gate_proj` | Linear | 1×5×576 | 1×5×1536 | 884,736 |
| 10 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.mlp.act_fn` | SiLUActivation | 1×5×1536 | 1×5×1536 | 0 |
| 11 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.mlp.up_proj` | Linear | 1×5×576 | 1×5×1536 | 884,736 |
| 12 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.mlp.down_proj` | Linear | 1×5×1536 | 1×5×576 | 884,736 |
| 13 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0.mlp` | LlamaMLP | 1×5×576 | 1×5×576 | 2,654,208 |
| 14 | &nbsp;&nbsp;&nbsp;&nbsp;`model.layers.0 … 29` | LlamaDecoderLayer | 1×5×576 | 1×5×576 | 3,540,096 each |
| 44 | &nbsp;&nbsp;`model.norm` | LlamaRMSNorm | 1×5×576 | 1×5×576 | 576 |
| 45 | `model` | LlamaModel | 1×5 | 1×5×576 | 134,515,008 |
| 46 | `lm_head` | Linear | 1×5×576 | 1×5×49152 | 28,311,552 |
