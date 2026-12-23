# Model index

One row per model **seen**, studied or not. Track tags: `arch` (the computation graph changes),
`train` (only weights or data change), `infer` (only how it runs changes).

| # | model | lab | checkpoint date | idea date | params | modalities | main novelty | track | CPU | status |
|---|---|---|---|---|---|---|---|---|---|---|
| 00 | [SmolLM2-135M](models/00-smollm2-135m/) | Hugging Face | 2024-11 | — (standard Llama recipe, 2023) | 134.5M | text | data-centric multi-stage training | train | real weights | ✅ studied |
| 01 | [Gemma 4 E2B](models/01-gemma-4-e2b/) | Google DeepMind | 2026 (report arXiv 2607.02770, July 2026) | PLE: Gemma 3n (2025) | 5.10B total, 2.3B effective | text, image, audio | per-layer embeddings, KV sharing, sliding/global 4:1, p-RoPE, QK-norm | arch | layer by layer; full text model ≈ 5 GB RAM | ✅ studied |
| — | Nemotron 3 Nano 4B | NVIDIA | 2026 | Mamba-2: 2024 | 4.0B | text | Mamba-2/attention hybrid | arch | real weights (bf16) | queued #2 |
| — | LFM2.5-350M | Liquid AI | 2026 (LFM2 report arXiv 2511.23404) | | 355M | text | short convolutions + attention | arch | real weights | queued #4 |
| — | Qwen4-35B-A3B | Alibaba Qwen | 2026 | | 57B total, ~3B active | text, image | linear-attention hybrid + MoE + more | arch | config only | queued #5 |
| — | Nemotron 3.5 Bolt E2B | NVIDIA | 2026 | = Gemma 4 E2B | ~5B | text, image, audio | none architecturally (Gemma 4 architecture) | train | — | delta note later |
| — | Nemotron-Labs-Diffusion-3B | NVIDIA | 2026 | | 3.8B | text | diffusion text generation | arch | real weights (bf16) | watch list |

Dates are filled in precisely (from the paper or the official announcement) when each model is studied.
