"""
Logit lens: what would the model predict if it stopped after layer k?

At every point in the residual stream, apply the final RMSNorm and the LM head
(exactly what happens after layer 30) and read off the top next-token guess.
This shows each token's "life": how its guess forms, layer by layer.

    python logit_lens.py                       # real weights (~270 MB download)
    python logit_lens.py --prompt "Water boils at"

Writes figures/logit_lens.svg (embedded in README.md) and results/logit_lens.md
"""
import argparse
import html
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "HuggingFaceTB/SmolLM2-135M"
HERE = Path(__file__).parent

# Sequential blue ramp (light = low probability, dark = high)
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def colour(p):
    i = min(int(p * (len(RAMP) - 1) + 0.5), len(RAMP) - 1)
    return RAMP[i], ("#ffffff" if i >= 4 else "#191919")


def show(tok, tid):
    s = tok.decode([tid])
    s = s.replace("\n", "\\n")
    return s.replace(" ", "␣") if s.strip() == "" or s.startswith(" ") else s


@torch.no_grad()
def lens(model, ids):
    """Returns [stage][position] -> (top_id, top_prob, probs) for 31 stages."""
    captured = []
    hooks = [model.model.embed_tokens.register_forward_hook(lambda m, i, o: captured.append(o))]
    for layer in model.model.layers:
        hooks.append(layer.register_forward_hook(
            lambda m, i, o: captured.append(o[0] if isinstance(o, tuple) else o)))
    model(ids)
    for h in hooks:
        h.remove()
    out = []
    for h in captured:                                   # each (1, T, 576)
        probs = torch.softmax(model.lm_head(model.model.norm(h))[0].float(), -1)  # (T, 49152)
        top_p, top_i = probs.max(-1)
        out.append([(top_i[t].item(), top_p[t].item(), probs[t]) for t in range(ids.shape[1])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--watch", default=" Paris", help="track the rank of this token at the last position")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float32).eval()
    ids = tok(args.prompt, return_tensors="pt").input_ids
    T = ids.shape[1]
    inputs = [show(tok, i) for i in ids[0].tolist()]
    watch_id = tok(args.watch, add_special_tokens=False).input_ids[0]
    stages = lens(model, ids)
    names = ["embedding"] + [f"after layer {k}" for k in range(len(stages) - 1)]
    names[-1] = "layer 29 = output"

    # ---------------- markdown
    md = [f"# Logit lens: `{args.prompt}`\n",
          "Top next-token guess (probability) at each position, if the model stopped at that point.\n",
          "| stage | " + " | ".join(f"after `{s}`" for s in inputs) + f" | rank of `{args.watch.strip()}` (last pos) |",
          "|---|" + "---|" * (T + 1)]
    for name, row in zip(names, stages):
        rank = int((row[-1][2] > row[-1][2][watch_id]).sum().item()) + 1
        md.append(f"| {name} | " + " | ".join(f"`{show(tok, i)}` {p:.2f}" for i, p, _ in row) + f" | {rank:,} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "logit_lens.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------------- svg
    cw, ch, left, top = 132, 22, 118, 92
    extra = 96
    W = left + cw * T + extra + 20
    H = top + ch * len(stages) + 70
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="16" y="26" font-size="16" font-weight="600" fill="#191919">Logit lens · SmolLM2-135M · "{html.escape(args.prompt)}"</text>',
         '<text x="16" y="46" font-size="12" fill="#666666">Each cell: the top next-token guess if the model stopped at that row '
         '(final norm + LM head applied early). Darker = more confident.</text>']
    for t, name in enumerate(inputs):
        x = left + t * cw + cw / 2
        s.append(f'<text x="{x}" y="70" font-size="11" fill="#666666" text-anchor="middle">position {t}</text>')
        s.append(f'<text x="{x}" y="86" font-size="13" font-weight="600" fill="#191919" text-anchor="middle">{html.escape(name)}</text>')
    s.append(f'<text x="{left + T*cw + extra/2}" y="70" font-size="11" fill="#666666" text-anchor="middle">rank of</text>')
    s.append(f'<text x="{left + T*cw + extra/2}" y="86" font-size="13" font-weight="600" fill="#191919" text-anchor="middle">{html.escape(args.watch.strip())}</text>')
    for r, (name, row) in enumerate(zip(names, stages)):
        y = top + r * ch
        s.append(f'<text x="{left-8}" y="{y+15}" font-size="11" fill="#666666" text-anchor="end">{name}</text>')
        for t, (i, p, _) in enumerate(row):
            fill, ink = colour(p)
            x = left + t * cw
            label = show(tok, i)
            s.append(f'<g><title>{html.escape(names[r])} · after "{html.escape(inputs[t])}": {html.escape(label)} ({p:.3f})</title>'
                     f'<rect x="{x+1}" y="{y+1}" width="{cw-2}" height="{ch-2}" rx="3" fill="{fill}" stroke="#e6e6e6" stroke-width="0.5"/>'
                     f'<text x="{x+8}" y="{y+15}" font-size="11.5" fill="{ink}" font-family="Consolas, Menlo, monospace">{html.escape(label[:12])}</text>'
                     f'<text x="{x+cw-8}" y="{y+15}" font-size="10.5" fill="{ink}" text-anchor="end">{p:.2f}</text></g>')
        rank = int((row[-1][2] > row[-1][2][watch_id]).sum().item()) + 1
        s.append(f'<text x="{left + T*cw + extra/2}" y="{y+15}" font-size="11.5" fill="#191919" text-anchor="middle">{rank:,}</text>')
    # legend
    ly = top + ch * len(stages) + 24
    s.append(f'<text x="{left}" y="{ly+12}" font-size="11" fill="#666666">probability</text>')
    for k, c in enumerate(RAMP):
        s.append(f'<rect x="{left+80+k*34}" y="{ly}" width="32" height="16" rx="3" fill="{c}" stroke="#e6e6e6" stroke-width="0.5"/>')
        s.append(f'<text x="{left+96+k*34}" y="{ly+30}" font-size="10" fill="#666666" text-anchor="middle">{k/(len(RAMP)-1):.2f}</text>')
    s.append("</svg>")
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "figures" / "logit_lens.svg").write_text("\n".join(s), encoding="utf-8")
    print("\n".join(md))
    print("\nsaved figures/logit_lens.svg and results/logit_lens.md")


if __name__ == "__main__":
    main()
