"""
Guided tour, step 1: run one real forward pass through the Hugging Face
model and print every module in execution order with its shapes.

    python trace.py            # random weights, no download needed
    python trace.py --real     # real checkpoint (shapes are identical either way)

Writes results/trace.md
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.tracer import to_markdown, trace  # noqa: E402

CKPT = "HuggingFaceTB/SmolLM2-135M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()

    if args.real:
        model = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(CKPT))
    model.eval()

    tok = AutoTokenizer.from_pretrained(CKPT)
    text = "The capital of France is"
    ids = tok(text, return_tensors="pt").input_ids
    pieces = tok.convert_ids_to_tokens(ids[0])

    print(f"Input text: {text!r}")
    print(f"Token ids : {ids[0].tolist()}")
    print(f"Tokens    : {pieces}   ('Ġ' marks a leading space)\n")

    rows = trace(model, ids, max_depth=5)
    table = to_markdown(rows)
    print(table)

    out = Path(__file__).parent / "results" / "trace.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        f"# Forward-pass trace: SmolLM2-135M\n\nInput: `{text}` → {len(pieces)} tokens {pieces}\n\n"
        "Rows are in the order modules *finish*, so a parent appears after its children. "
        "Only layer 0 is expanded; layers 1–29 are identical.\n\n" + table + "\n",
        encoding="utf-8",
    )
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
