"""Synthetic originals for testing L1: a double with real weights, given an activation profile
that random initialisation does not produce (embeddings x3, residual writers growing 1.25x per
block, context stream x2, final norm or output projection x4, VAE latents shifted and scaled).

Calibrating a smaller double against such a teacher's statistics must recover the profile."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from doubler import make
from doubler.calibrate.fit import _save
from doubler.calibrate.probe import embedders, final_module, find_stacks, writers
from doubler.calibrate.stats import Target, is_vae


def imprint(module) -> None:
    stacks = find_stacks(module)
    with torch.no_grad():
        for sname, blocks in stacks.items():
            for mods in embedders(module, sname, stacks).values():
                for m in mods:
                    m.weight.mul_(3.0)
            for j, b in enumerate(blocks):
                for key, mods in writers(b).items():
                    f = 0.5 * 1.25**j * (2.0 if key == "c" else 1.0)
                    for m in mods:
                        m.weight.mul_(f)
                        if getattr(m, "bias", None) is not None:
                            m.bias.mul_(f)
        fm = final_module(module, stacks)
        if fm is not None:
            fm.weight.mul_(4.0)
            if getattr(fm, "bias", None) is not None:
                fm.bias.mul_(4.0)


def teacher(fixture: Path, out: Path, budget: str = "40MB", min_layers: int = 3) -> Path:
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    make(fixture, budget=budget, out=out, report=False, min_layers=min_layers)
    t = Target(out, dtype="float32")
    for m in t.modules.values():
        if is_vae(m):
            conv = getattr(m, "quant_conv", None) or m.encoder.conv_out
            with torch.no_grad():
                conv.weight.mul_(5.0)
                conv.bias.add_(0.7)
        else:
            imprint(m)
    _save(t, json.loads((out / "_doubler/plan.json").read_text())["plan"], out)
    return out


# a corpus a tiny language model learns in a few hundred steps: what "behaviour" means for L2
_ANIMALS = ("cat", "dog", "fox", "horse", "bird", "fish", "lion", "mouse")
_VERBS = ("sees", "follows", "finds", "watches", "chases", "meets")
_PLACES = ("garden", "forest", "river", "house", "field", "village")


def corpus() -> list[str]:
    from doubler.calibrate.behaviour import TEXTS

    out = list(TEXTS)
    for i, a in enumerate(_ANIMALS):
        for j, v in enumerate(_VERBS):
            b = _ANIMALS[(i + j + 1) % len(_ANIMALS)]
            out.append(f"The {a} {v} the {b} in the {_PLACES[(i * j) % len(_PLACES)]}.")
    return out


def trained_lm(fixture: Path, out: Path, steps: int = 300, budget: str = "40MB", min_layers: int = 4,
               seed: int = 7) -> Path:  # fmt: skip
    """A small language model trained on `corpus()`: an original whose behaviour (perplexity,
    next tokens) random weights cannot have. Built with its own seed, so no double shares its
    initialisation."""
    import transformers as T

    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    make(fixture, budget=budget, out=out, report=False, min_layers=min_layers, seed=seed)
    torch.manual_seed(seed)
    model = T.AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    tok = T.AutoTokenizer.from_pretrained(out)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = corpus()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        batch = [texts[int(i)] for i in torch.randint(0, len(texts), (8,), generator=g)]
        enc = tok(batch, padding=True, return_tensors="pt")
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        loss = model(**enc, labels=labels).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    t = Target(out, dtype="float32")
    with torch.no_grad():
        for p_t, p in zip(t.modules[""].parameters(), model.parameters(), strict=True):
            p_t.copy_(p)
    _save(t, json.loads((out / "_doubler/plan.json").read_text())["plan"], out)
    return out
