"""
Knockout experiments: break one component at a time in the REAL model and
measure the damage. This answers "what is this component for?" by experiment.

Run on your laptop (needs the ~270 MB checkpoint download, CPU is fine):
    python knockout_experiments.py              # about 1-3 minutes on a laptop CPU
    python knockout_experiments.py --random     # smoke test with random weights (numbers meaningless)

Writes results/knockout_results.md

Experiments
  E1  Baseline perplexity + a greedy continuation
  E2  Remove RoPE (no position information at all)
  E3  Skip one whole layer at a time (30 runs)
  E4  Remove only attention vs only MLP in each layer (60 runs)
  E5  Reset every RMSNorm gain to 1 (keep the normalising, drop the learned scaling)
  E6  Attention sink: how much attention goes to the very first token, per layer
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.knockout import greedy, knockout, perplexity, replace_output, skip_module, zero_output  # noqa: E402

CKPT = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "The capital of France is"

# A short, plain English passage written for this lab (so no licensing issues).
TEXT = """The river starts high in the mountains as a thin line of melted snow. In spring it grows quickly,
carrying stones, leaves and small branches down the valley. Farmers along its banks depend on the water
for their fields, and every year they repair the small channels that guide it toward the crops. In the
summer the river becomes slow and warm, and children from the nearby village swim in its shallow pools.
By autumn the water is clear again, and fish return to lay their eggs in the gravel. When winter comes,
the edges of the river freeze, but the center keeps moving under the ice. Old people in the village say
that the river has changed its path many times over the last hundred years. Maps from their grandparents'
time show it running almost a kilometre to the east. Engineers now measure the flow every month, because
a sudden flood could damage the bridge that connects the village to the town. The bridge was built of
stone, and it has survived many storms, but the engineers worry that the foundations are getting weaker."""


def section(lines, title):
    lines.append(f"\n## {title}\n")
    print(f"\n=== {title}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="random weights, only to check the script runs")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(CKPT)
    if args.random:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(CKPT), attn_implementation="eager")
    else:
        model = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    n_layers = model.config.num_hidden_layers
    t0 = time.time()
    lines = [f"# Knockout results: SmolLM2-135M\n\nWeights: {'RANDOM (smoke test, ignore numbers)' if args.random else 'real checkpoint'}  ",
             f"Eval text: {len(tok(TEXT).input_ids)} tokens. Perplexity = how surprised the model is (lower is better)."]

    # ---------------- E1
    section(lines, "E1 Baseline")
    base = perplexity(model, tok, TEXT)
    cont = greedy(model, tok, PROMPT)
    lines += [f"- perplexity: **{base:.2f}**", f"- `{PROMPT}` → `{cont.strip()}`"]
    print(f"perplexity {base:.2f} | {PROMPT!r} -> {cont!r}")

    # ---------------- E2
    section(lines, "E2 Remove RoPE (cos=1, sin=0: every position looks the same)")
    no_rope = lambda out: (torch.ones_like(out[0]), torch.zeros_like(out[1]))  # noqa: E731
    with replace_output(model, "model.rotary_emb", no_rope):
        p = perplexity(model, tok, TEXT)
        c = greedy(model, tok, PROMPT)
    lines += [f"- perplexity: **{p:.2f}** ({p/base:.1f}× baseline)", f"- `{PROMPT}` → `{c.strip()}`",
              "- The causal mask still leaks *some* order information (later tokens see more context), "
              "which is why models trained without RoPE can work at all. This model was trained *with* RoPE, so it relies on it."]
    print(f"perplexity {p:.2f} | -> {c!r}")

    # ---------------- E3
    section(lines, "E3 Skip one whole layer at a time")
    lines += ["| layer skipped | perplexity | × baseline |", "|---|---|---|"]
    layer_ppl = []
    for i in range(n_layers):
        with skip_module(model, f"model.layers.{i}"):
            p = perplexity(model, tok, TEXT)
        layer_ppl.append(p)
        lines.append(f"| {i} | {p:.2f} | {p/base:.2f} |")
        print(f"skip layer {i:2d}: {p:.2f}")

    # ---------------- E4
    section(lines, "E4 Remove only attention, or only the MLP, in one layer")
    lines += ["| layer | no attention | no MLP |", "|---|---|---|"]
    for i in range(n_layers):
        with knockout(model, f"model.layers.{i}.self_attn", zero_output):
            pa = perplexity(model, tok, TEXT)
        with knockout(model, f"model.layers.{i}.mlp", zero_output):
            pm = perplexity(model, tok, TEXT)
        lines.append(f"| {i} | {pa:.2f} | {pm:.2f} |")
        print(f"layer {i:2d}: no-attn {pa:8.2f}  no-mlp {pm:8.2f}")

    # ---------------- E5
    section(lines, "E5 Reset every RMSNorm gain to 1")
    saved = {}
    for name, mod in model.named_modules():
        if type(mod).__name__.endswith("RMSNorm"):
            saved[name] = mod.weight.data.clone()
            mod.weight.data.fill_(1.0)
    p = perplexity(model, tok, TEXT)
    for name, w in saved.items():
        model.get_submodule(name).weight.data.copy_(w)
    g = torch.cat([w for w in saved.values()])
    lines += [f"- {len(saved)} norm layers reset. Learned gains ranged from {g.min():.3f} to {g.max():.3f} (mean {g.mean():.3f}).",
              f"- perplexity: **{p:.2f}** ({p/base:.1f}× baseline)"]
    print(f"perplexity {p:.2f} (gains were {g.min():.3f}..{g.max():.3f})")

    # ---------------- E6
    section(lines, "E6 Attention sink: share of attention on token 0")
    ids = tok(TEXT, return_tensors="pt").input_ids[:, :256]
    with torch.no_grad():
        att = model(ids, output_attentions=True).attentions  # one (1, 9, T, T) per layer
    lines += ["Average over heads and over query positions 16+ (early positions have few choices anyway).  ",
              f"If every query spread its attention evenly over the tokens it can see, token 0 would get "
              f"{sum(1/(q+1) for q in range(16, ids.shape[1]))/(ids.shape[1]-16):.3f} on average.\n",
              "| layer | attention on token 0 |", "|---|---|"]
    for i, a in enumerate(att):
        share = a[0, :, 16:, 0].mean().item()
        lines.append(f"| {i} | {share:.3f} |")
        print(f"layer {i:2d}: {share:.3f}")

    lines.append(f"\n_Total runtime: {time.time()-t0:.0f} s on {torch.get_num_threads()} CPU threads._")
    out = Path(__file__).parent / "results" / ("knockout_results_random.md" if args.random else "knockout_results.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
