# Model Architecture Lab

A long-term study of how modern AI models work inside: one model at a time, from the inside out.

The goal isn't to cover many models. It's to be able to **explain, implement, test and compare**
each architectural idea, and eventually to improve on one.

## How it works

1. **Model 0 is a plain baseline** ([SmolLM2-135M](models/00-smollm2-135m/)). It teaches the standard
   decoder anatomy once.
2. **After that, newest models first.** Each one is studied as a difference from what came before.
3. **Rhythm:** two language models, then one off-domain model (vision, audio, diffusion, tabular,
   RL…), repeating. See [QUEUE.md](QUEUE.md).
4. **Every model page stands on its own.** Concepts seen before get a short *recap box* rewritten in
   that model's own numbers, so you never have to go back. New concepts get the full treatment.

## The study template (every model folder)

| step | question | output |
|---|---|---|
| 1. Card + delta | What is it, and what is new compared to models already studied? | `README.md` top |
| 2. Guided tour | What does each component do, with real shapes? | `trace.py` → `results/trace.md` |
| 3. Deep dive | For each **new** component: problem → intuition → toy numbers → code | `README.md`, `toy_examples.py` |
| 4. From scratch | Can I rebuild it, and does it match the official output? | `scratch.py` |
| 5. Knockout | What breaks if I remove or change it? | `knockout_experiments.py` → `results/` |
| 6. Evaluation | What does it improve, sacrifice, and when would I pick something else? | `README.md` |
| 7. Ideas | Open questions and possible experiments (mine, kept separate from the authors' claims) | `README.md` |

**Math level:** intuition, shapes and small numbers. No proofs. An equation appears only next to the
code that implements it.

**Hardware:** CPU only (16 GB RAM). Models up to ~3–4B parameters load with real weights. Larger models
are traced from their config with tiny random weights, which shows the full architecture and every shape.

## Layout

```text
README.md          this file
QUEUE.md           what's next and why
MODEL_INDEX.md     every model seen: date, lab, size, novelty, status
COVERAGE.md        Hugging Face task categories × models studied (gaps visible)
concepts/          index of every concept and where it was first explained
lab/               shared tools: shape tracer, knockout helpers
models/
  00-smollm2-135m/ the baseline
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd models/00-smollm2-135m
python toy_examples.py        # no download
python trace.py               # no download (config + tokenizer only, a few MB)
python scratch.py             # no download: from-scratch model vs HF, random weights
python scratch.py --real      # downloads ~270 MB
python knockout_experiments.py
# or open smollm2_walkthrough.ipynb in Colab: every component as plain Python, number by number
```

## Rules this repo follows

- **Architecture vs training vs inference.** If the inference computation graph changes, it's
  architecture. If only the weights change, it's training. If only *how* the graph runs changes
  (quantisation, caching, speculative decoding), it's inference. Each model is tagged.
- **Checkpoint date ≠ idea date.** The index records both when known.
- **Don't trust the marketing.** Every architecture claim is checked against the config and the code.
- **Facts vs my observations.** Claims from papers and model cards are marked as such. My own
  observations and ideas sit in clearly labelled sections.
