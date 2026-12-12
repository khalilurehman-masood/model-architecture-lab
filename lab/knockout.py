"""
Knockout helpers: temporarily break one component of a model, measure what
changes, then restore it.

The idea: "what is this component for?" is best answered by removing it and
watching what fails.

    with knockout(model, "model.layers.5.mlp", zero_output):
        ppl = perplexity(model, tok, text)
"""
import contextlib
import math

import torch


@contextlib.contextmanager
def knockout(model, module_name, fn):
    """Replace the output of `module_name` with fn(output) during the block."""
    mod = model.get_submodule(module_name)

    def hook(m, inp, out):
        if isinstance(out, tuple):
            return (fn(out[0]),) + tuple(out[1:])
        return fn(out)

    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def replace_output(model, module_name, fn):
    """Like knockout, but fn receives and returns the *whole* output (tuple or tensor)."""
    h = model.get_submodule(module_name).register_forward_hook(lambda m, i, o: fn(o))
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def skip_module(model, module_name):
    """Make a module return its own input unchanged, e.g. skip a whole decoder layer."""
    mod = model.get_submodule(module_name)

    def hook(m, args, kwargs, out):
        x = args[0] if args else kwargs["hidden_states"]
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x

    h = mod.register_forward_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def patched(obj, attr, value):
    """Temporarily set obj.attr = value (e.g. replace a function or a weight)."""
    old = getattr(obj, attr)
    setattr(obj, attr, value)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def zero_output(t):
    return torch.zeros_like(t)


@torch.no_grad()
def perplexity(model, tok, text, max_len=512):
    """exp(average next-token loss). Lower = model is less surprised by the text.
    Rough scale for a small LM on clean English: ~10-30 is healthy, 100+ is broken."""
    ids = tok(text, return_tensors="pt").input_ids[:, :max_len]
    out = model(ids, labels=ids)
    return math.exp(out.loss.item())


@torch.no_grad()
def greedy(model, tok, prompt, n=20):
    ids = tok(prompt, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
