# Coverage

Hugging Face task categories (from [huggingface.co/tasks](https://huggingface.co/tasks)) against the
models studied. The point is to see the gaps, not to fill every cell. One anchor model per row is enough.

Most tasks share a backbone and differ only at the two ends:

| task family | input side | output side | first studied in |
|---|---|---|---|
| Text generation | tokenizer + embeddings | LM head, next-token loss | 00 SmolLM2 ✅ |
| Text classification / NER | same | pooled or per-token classifier | — |
| Embeddings / reranking | same | pooled vector, contrastive loss | — |
| Image classification / features | patch embedding | class head or pooled vector | — (queue #3) |
| Object detection / segmentation | patch embedding | boxes / masks | — |
| OCR / document AI | patches + layout | text decoder | — |
| Speech recognition | mel spectrogram + conv stem | text decoder / CTC / RNN-T | — (queue #6) |
| Text-to-speech | text tokens | audio codec tokens | — |
| Vision-language | vision encoder + projector | LM head | — (Gemma 4, Qwen4 partly) |
| Image generation | noised latents | noise / velocity prediction | — |
| Tabular | feature encoding | class / value | — |
| Reinforcement learning | observations | actions, values | — |
| Robotics (vision-action) | images + state | action chunks | — |

## Mechanism coverage

| family | mechanism | studied in |
|---|---|---|
| sequence mixing | full causal attention, MHA/GQA | 00 |
| sequence mixing | sliding-window attention | — (#1) |
| sequence mixing | state-space (Mamba-2) | — (#2) |
| sequence mixing | short convolutions | — (#4) |
| sequence mixing | linear attention / delta rule | — (#5) |
| position | RoPE | 00 |
| channel mixing | SwiGLU MLP | 00 |
| channel mixing | mixture of experts | — (#5) |
| normalisation | RMSNorm, pre-norm | 00 |
| embeddings | tied input/output | 00 |
| embeddings | per-layer embeddings | — (#1) |
| generation | autoregressive, KV cache | 00 |
| generation | multi-token prediction | — (#5) |
| generation | diffusion | — (watch list) |
