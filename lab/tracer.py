"""
Shape tracer: run one forward pass and record every module that fires,
in order, with its input/output shapes and parameter count.

Works on any PyTorch model (HF or our own), so every future model study
can reuse it.

    from lab.tracer import trace
    rows = trace(model, input_ids, max_depth=4)
    print(to_markdown(rows))
"""
import torch


def _shape(x):
    if isinstance(x, torch.Tensor):
        return "×".join(str(s) for s in x.shape)
    if isinstance(x, (tuple, list)):
        parts = [_shape(t) for t in x if isinstance(t, torch.Tensor)]
        return ", ".join(parts) if parts else "-"
    if hasattr(x, "logits"):  # HF ModelOutput
        return _shape(x.logits)
    if hasattr(x, "last_hidden_state"):
        return _shape(x.last_hidden_state)
    return "-"


def trace(model, *inputs, max_depth=4, skip_repeats=True, **kwargs):
    """Returns a list of dicts: order, depth, name, type, in_shape, out_shape, params.

    skip_repeats: after layer 0 of a stack (e.g. `layers.1`, `layers.2` ...),
    only the layer's top-level row is kept, so the table stays readable.
    """
    rows, hooks = [], []

    def keep(name):
        depth = name.count(".") + 1 if name else 0
        if depth > max_depth:
            return False
        if skip_repeats:
            parts = name.split(".")
            for i, p in enumerate(parts[:-1]):
                if p.isdigit() and p != "0":
                    return False  # inside layers.N (N>0): hide its children
        return True

    for name, mod in model.named_modules():
        if not name or not keep(name):
            continue

        def hook(m, inp, kw, out, name=name):
            if not inp:  # HF often passes the main tensor as a keyword
                inp = tuple(v for v in kw.values() if isinstance(v, torch.Tensor))[:1]
            rows.append(
                dict(
                    order=len(rows),
                    depth=name.count("."),
                    name=name,
                    type=type(m).__name__,
                    in_shape=_shape(inp),
                    out_shape=_shape(out),
                    params=sum(p.numel() for p in m.parameters(recurse=True)),
                )
            )

        hooks.append(mod.register_forward_hook(hook, with_kwargs=True))

    try:
        with torch.no_grad():
            model(*inputs, **kwargs)
    finally:
        for h in hooks:
            h.remove()
    # hooks fire when a module *finishes*, so parents come after children.
    # Sorting by order keeps the true execution order; that is what we want.
    return rows


def _collapse(rows):
    """Merge runs like layers.1, layers.2 ... layers.29 that look identical into one row."""
    out = []
    for r in rows:
        prev = out[-1] if out else None
        same = (
            prev is not None
            and prev["type"] == r["type"]
            and prev["in_shape"] == r["in_shape"]
            and prev["out_shape"] == r["out_shape"]
            and prev["params"] == r["params"]
            and prev["name"].rsplit(".", 1)[0] == r["name"].rsplit(".", 1)[0]
            and r["name"].rsplit(".", 1)[-1].isdigit()
        )
        if same:
            first = prev.get("first", prev["name"])
            prev.update(first=first, name=f"{first} … {r['name'].rsplit('.', 1)[-1]}", count=prev.get("count", 1) + 1)
        else:
            out.append(dict(r))
    return out


def to_markdown(rows, collapse=True):
    if collapse:
        rows = _collapse(rows)
    lines = ["| # | module | type | input | output | params |", "|---|---|---|---|---|---|"]
    for r in rows:
        indent = "&nbsp;&nbsp;" * r["depth"]
        lines.append(
            f"| {r['order']} | {indent}`{r['name']}` | {r['type']} | {r['in_shape']} | {r['out_shape']} | "
            + (f"{r['params']:,} each" if r.get("count") else f"{r['params']:,}") + " |"
        )
    return "\n".join(lines)
