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


# a small text-to-image original that follows its prompts: what L2 has to keep in a pipeline
SHAPE_COLOURS = {"red": (1.0, -0.8, -0.8), "green": (-0.8, 1.0, -0.8), "blue": (-0.8, -0.8, 1.0),
                 "yellow": (1.0, 1.0, -0.8)}  # fmt: skip
SHAPES = ("circle", "square", "stripe")
BACKGROUNDS = {"white": 0.9, "black": -0.9}


def shape_prompt(colour: str, shape: str, bg: str) -> str:
    return f"a {colour} {shape} on a {bg} background"


def shape_picture(colour: str, shape: str, bg: str, size: int, g: torch.Generator) -> torch.Tensor:
    """A picture in [-1, 1] of the prompt, at a random place and size."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    cx, cy = (torch.rand(2, generator=g) - 0.5) * 0.8
    r = 0.3 + 0.25 * float(torch.rand(1, generator=g))
    if shape == "circle":
        mask = (x - cx) ** 2 + (y - cy) ** 2 < r**2
    elif shape == "square":
        mask = ((x - cx).abs() < r) & ((y - cy).abs() < r)
    else:
        mask = (y - cy).abs() < r / 3
    img = torch.full((3, size, size), BACKGROUNDS[bg])
    for c in range(3):
        img[c][mask] = SHAPE_COLOURS[colour][c]
    return img


def trained_sd(fixture: Path, out: Path, steps: int = 1500, budget: str = "120MB", size: int = 128,
               seed: int = 7) -> Path:  # fmt: skip
    """An SD 1.5-shaped pipeline whose UNet is trained (DDPM, 10 % empty prompts for CFG) on
    pictures of coloured shapes: its outputs depend on the prompt as a real model's do."""
    from diffusers import DDPMScheduler

    src = teacher(fixture, out, budget=budget, min_layers=2)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    t = Target(src, dtype="float32")
    pipe = t.pipe
    unet, vae, te, tok = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    keys = [(c, s, b) for c in SHAPE_COLOURS for s in SHAPES for b in BACKGROUNDS]
    with torch.no_grad():
        enc = tok([shape_prompt(*k) for k in keys] + [""], padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt")  # fmt: skip
        emb = te(enc["input_ids"])[0]
        pics = torch.stack([shape_picture(*k, size, g) for k in keys for _ in range(6)])
        lat = vae.encode(pics).latent_dist.mean * vae.config.scaling_factor
        lat = lat / lat.std()  # unit-variance latents, as the scaling factor makes them for SD
    labels = torch.arange(len(keys)).repeat_interleave(6)
    sched = DDPMScheduler.from_config(pipe.scheduler.config)
    unet.train()
    unet.requires_grad_(True)
    opt = torch.optim.AdamW(unet.parameters(), lr=3e-4)
    for _ in range(steps):
        i = torch.randint(0, len(lat), (16,), generator=g)
        x0, cond = lat[i], emb[labels[i]].clone()
        cond[torch.rand(16, generator=g) < 0.1] = emb[-1]  # unconditional, for CFG
        noise = torch.randn(x0.shape, generator=g)
        ts = torch.randint(0, sched.config.num_train_timesteps, (16,), generator=g)
        pred = unet(sched.add_noise(x0, noise, ts), ts, encoder_hidden_states=cond).sample
        loss = torch.nn.functional.mse_loss(pred, noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
    unet.eval()
    unet.requires_grad_(False)
    _save(t, json.loads((src / "_doubler/plan.json").read_text())["plan"], src)
    return src
