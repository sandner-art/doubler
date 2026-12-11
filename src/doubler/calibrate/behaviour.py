"""What a model does, in numbers any double can be compared with (the brief's L2 measures).

Collected next to the activation statistics, from the same `Target`, so the original's run on a
GPU yields both; the report measures the double the same way. All measures are relative (ratios,
cosines, curves normalised to 1), so a 50 MB double and a 12 GB original are comparable:

- diffusion pipelines, at `Spec.behaviour_steps` steps, one seed for all prompts:
  - **settle**: per step, distance of the latents to the final latents, normalised by that
    distance after the first step (how early an image settles);
  - **cfg**: how far the final latents move when guidance drops to 1 (relative);
  - **variety**: how far apart the final latents of three seeds of one prompt are (relative);
  - **prompt**: how far apart the final latents of the prompts are, divided by variety (how much
    the prompt matters next to the seed);
  - **final**: the final latents of each prompt, pooled to 8 x 8: agreement with the original's
    prompt effects (each prompt's latents minus the mean over prompts; the shared seed cancels);
- language models: **nll** per token of fixed texts (perplexity), **top1** next-token ids
  (agreement), **length** of greedy answers to the prompts (128 new tokens at most);
- encoders: **similarity**, the cosine matrix of the outputs for 8 texts and/or 8 pictures.

L0 and L1 doubles keep none of this (random weights): their numbers are the baseline an L2 double
has to beat. Pooled latents and token ids are outputs of the original, kept only in the stats
file (the `taken` field says so).
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import time

import torch
import torch.nn.functional as F

from .drive import Spec, images

log = logging.getLogger("doubler")

TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the window and the smell of rain filled the room.",
    "In 1969, two astronauts walked on the surface of the Moon.",
)
MAX_NEW = 128
POOL = 8


def _r(x: float) -> float:
    return float(f"{x:.4g}") if math.isfinite(x) else x


def _rl(t: torch.Tensor) -> list:
    return [_r(v) for v in t.flatten().tolist()]


# --------------------------------------------------------------------------- collect
def collect_behaviour(t, spec: Spec) -> dict:
    """Behaviour of the model a `Target` holds (see the module docstring)."""
    from .stats import _vision_only, is_dual, ram

    t0 = time.time()
    with torch.no_grad():
        if t.pipe is not None:
            out = {"kind": "diffusion", **_diffusion(t.pipe, spec)}
        else:
            out = {}
            for n, m in t.driven().items():
                if _is_lm(m) and t.tokenizer is not None:
                    out[n or "."] = {"kind": "lm", **_lm(m, t.tokenizer, t.device)}
                elif is_dual(m) or _vision_only(m) or t.tokenizer is not None:
                    out[n or "."] = {"kind": "encoder", **_encoder(m, t, spec)}
            out = {"kind": "models", "components": out}
    log.info("behaviour: measured (%.0f s%s)", time.time() - t0, ram())
    return out


def _is_lm(m) -> bool:
    name = type(m).__name__
    return ("CausalLM" in name or "ConditionalGeneration" in name) and hasattr(m, "generate")


# ------------------------------------------------------------------ diffusion
def _latents(out) -> torch.Tensor:
    z = out if torch.is_tensor(out) else getattr(out, "images", None)
    if z is None:
        z = out[0]
    return z.detach().float().cpu()


def _pool(z: torch.Tensor, aspect: float = 1.0) -> torch.Tensor:
    """Final latents as (channels, 8, 8): video frames averaged, packed tokens put on a grid of
    the picture's `aspect` (height over width; packed tokens run row by row)."""
    z = z[0] if z.ndim in (4, 5) or (z.ndim == 3 and z.shape[0] == 1) else z
    if z.ndim == 4:  # (C, F, H, W)
        z = z.mean(1)
    if z.ndim == 2:  # packed (seq, C)
        rows = int(round(math.sqrt(z.shape[0] * aspect)))
        cols = z.shape[0] // rows if rows else 0
        if rows * cols != z.shape[0]:
            return z.mean(0)[:, None, None].expand(-1, POOL, POOL)
        z = z.T.reshape(z.shape[1], rows, cols)
    return F.adaptive_avg_pool2d(z[None], POOL)[0]


def _dist(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm())


def _diffusion(pipe, spec: Spec) -> dict:
    from ..modular import is_modular
    from ..seeding import float32_noise

    sig = inspect.signature(pipe.__call__).parameters
    modular = is_modular(pipe)
    steps = spec.behaviour_steps
    g_default = guidance_scale(pipe)
    # a modular pipeline guides through its guider component and has no step callback: the
    # guider's scale stands in for `guidance_scale`, the scheduler's steps for the callback
    guider = _guider(pipe)
    scheduler = getattr(pipe, "scheduler", None) if modular else None

    def run(prompt, seed, traj=None, guidance=None):
        kw = {"output": "latents"} if modular else {"output_type": "latent"}
        if traj is not None and "callback_on_step_end" in sig:

            def cb(p, i, ts, cbk):
                traj.append(cbk["latents"].detach().float().cpu())
                return cbk

            kw["callback_on_step_end"] = cb
            kw["callback_on_step_end_tensor_inputs"] = ["latents"]
        if guidance is not None and guider is None:
            kw["guidance_scale"] = guidance
        with _steps_into(scheduler if traj is not None and "callback_on_step_end" not in sig else None, traj), \
                _scale(guider, guidance), float32_noise():  # fmt: skip
            out = pipe(prompt=prompt, num_inference_steps=steps, height=spec.hw[0], width=spec.hw[1],
                       generator=torch.Generator().manual_seed(seed), **kw)  # fmt: skip
        return _latents(out)

    aspect = spec.hw[0] / spec.hw[1]
    finals, curves = [], []
    for p in spec.prompts:
        traj: list = []
        z = run(p, spec.seed, traj)
        finals.append(z)
        if len(traj) >= 2:  # the callback's latents (packed for FLUX), against its own last step
            d0 = _dist(traj[0], traj[-1]) or 1.0
            curves.append([_dist(x, traj[-1]) / d0 for x in traj])
    seeds = [finals[0]] + [run(spec.prompts[0], spec.seed + k) for k in (1, 2)]
    norm = sum(float(z.norm()) for z in finals) / len(finals) or 1.0
    variety = _mean_pairwise(seeds) / norm
    spread = _mean_pairwise(finals) / norm
    out = {
        "steps": steps,
        "variety": _r(variety),
        "prompt": _r(spread / variety) if variety > 0 else None,
        "final": [_rl(_pool(z, aspect)) for z in finals],
        "pool": list(_pool(finals[0], aspect).shape),
    }
    # more seeds for the agreement (`Spec.extra["agreement_seeds"]`, default 1): one seed's
    # prompt effects are a near-binary measure where a sampler's path oscillates (SD 1.5)
    n_seeds = int(spec.extra.get("agreement_seeds", 1) or 1)
    if n_seeds > 1:
        out["final_seeds"] = [[_rl(_pool(run(p, spec.seed + 10 * k), aspect)) for p in spec.prompts]
                              for k in range(1, n_seeds)]  # fmt: skip
    if curves:
        out["settle"] = [_r(sum(c[i] for c in curves) / len(curves)) for i in range(len(curves[0]))]
    if g_default is not None and g_default > 1:
        moved = [_dist(run(p, spec.seed, guidance=1.0), z) / (float(z.norm()) or 1.0)
                 for p, z in zip(spec.prompts, finals, strict=True)]  # fmt: skip
        out["cfg"] = {"guidance": g_default, "moved": _r(sum(moved) / len(moved))}
    return out


def _guider(pipe):
    from ..modular import is_modular

    g = getattr(pipe, "guider", None) if is_modular(pipe) else None
    return (
        g if g is not None and isinstance(getattr(g, "guidance_scale", None), int | float) else None
    )


def guidance_scale(pipe) -> float | None:
    """A pipeline's default guidance scale: its guider's (modular pipelines), else the default of
    its `guidance_scale` argument; None without either."""
    g = _guider(pipe)
    if g is not None:
        return float(g.guidance_scale)
    p = inspect.signature(pipe.__call__).parameters.get("guidance_scale")
    return float(p.default) if p is not None and isinstance(p.default, int | float) else None


@contextlib.contextmanager
def _steps_into(scheduler, traj):
    """Record the latents after each sampler step (`scheduler.step`'s result), where a pipeline
    has no step callback."""
    if scheduler is None or not hasattr(scheduler, "step"):
        yield
        return
    step = scheduler.step
    own = vars(scheduler).get("step")  # an instance's own wrapper, if one is already in place

    def wrapped(*a, **k):
        out = step(*a, **k)
        x = out[0] if isinstance(out, tuple) else getattr(out, "prev_sample", out)
        if torch.is_tensor(x):
            traj.append(x.detach().float().cpu())
        return out

    scheduler.step = wrapped
    try:
        yield
    finally:
        if own is not None:
            scheduler.step = own
        else:
            del scheduler.step  # the class's method again


@contextlib.contextmanager
def _scale(guider, guidance):
    """A modular pipeline's guider at another scale for one run (1: no unconditioned pass)."""
    if guider is None or guidance is None:
        yield
        return
    old = guider.guidance_scale
    guider.guidance_scale = guidance
    try:
        yield
    finally:
        guider.guidance_scale = old


def _mean_pairwise(zs: list) -> float:
    pairs = [(a, b) for i, a in enumerate(zs) for b in zs[i + 1 :]]
    return sum(_dist(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0


# ------------------------------------------------------------------ language models
def _lm(model, tok, device) -> dict:
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    texts = list(TEXTS)
    enc = tok(texts, padding=True, return_tensors="pt")
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    logits = model(input_ids=ids, attention_mask=mask).logits.float()
    logp = F.log_softmax(logits[:, :-1], -1)
    tgt, m = ids[:, 1:], mask[:, 1:].float()
    nll = -(logp.gather(-1, tgt[..., None])[..., 0] * m).sum() / m.sum()
    top1 = logits[:, :-1].argmax(-1)
    lengths = mask.sum(1).tolist()
    top = [top1[i, : int(n) - 1].tolist() for i, n in enumerate(lengths)]
    eos = (
        model.generation_config.eos_token_id if getattr(model, "generation_config", None) else None
    )
    eos = set(eos if isinstance(eos, list) else [eos]) - {None}
    gens = []
    from .drive import PROMPTS

    for p in PROMPTS:
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)  # fmt: skip
        else:
            text = p
        x = tok(text, return_tensors="pt")["input_ids"].to(device)
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_NEW,
                           do_sample=False, pad_token_id=tok.pad_token_id)[0, x.shape[1]:].tolist()  # fmt: skip
        stop = next((i + 1 for i, v in enumerate(y) if v in eos), None)
        gens.append(stop if stop is not None else MAX_NEW + 1)  # MAX_NEW + 1: did not stop
    return {"nll": _r(float(nll)), "top1": top, "length": gens, "max_new": MAX_NEW}


# ------------------------------------------------------------------ encoders
def _cos(e: torch.Tensor) -> list:
    e = F.normalize(e.float().flatten(1), dim=-1)
    s = e @ e.T
    i, j = torch.triu_indices(len(e), len(e), 1)
    return _rl(s[i, j])


def _pooled(out) -> torch.Tensor:
    if torch.is_tensor(out):
        return out if out.ndim == 2 else out.mean(1)
    for k in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, k, None)
        if v is not None:
            return v
    h = out.last_hidden_state
    return h.mean(1)


def pictures(size: int) -> torch.Tensor:
    """Eight distinct procedural pictures: the four test patterns and transformed copies."""
    a = images(4, size)
    return torch.cat(
        [a, torch.stack([a[0].flip(-1), -a[1], a[2].transpose(-1, -2), a[3].roll(size // 3, -1)])]
    )


def _encoder(m, t, spec: Spec) -> dict:
    from .stats import _vision_only, is_dual

    out = {}
    if is_dual(m) or _vision_only(m):
        vis = getattr(m.config, "vision_config", None) or m.config
        size = getattr(vis, "image_size", 224)
        size = size[0] if isinstance(size, list | tuple) else size
        px = pictures(size)
        ch = getattr(vis, "num_channels", 3)
        if ch != 3:
            px = px[:, :1].repeat(1, ch, 1, 1)
        px = px.to(t.device, t.dtype)
        e = (
            m.get_image_features(pixel_values=px)
            if hasattr(m, "get_image_features")
            else m(pixel_values=px)
        )
        out["images"] = _cos(_pooled(e))
    if t.tokenizer is not None and not _vision_only(m):
        texts = list(spec.prompts) + list(TEXTS)
        enc = t.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(t.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        if hasattr(m, "get_text_features"):
            e = _pooled(m.get_text_features(**enc))
        else:
            h = m(**enc)
            h = getattr(h, "last_hidden_state", None) if not torch.is_tensor(h) else h
            if h is None:
                return out
            w = enc["attention_mask"][..., None].to(h.dtype)
            e = (h * w).sum(1) / w.sum(1)
        out["texts"] = _cos(e)
    return out


# --------------------------------------------------------------------------- compare
def _corr(a: list, b: list) -> float | None:
    x, y = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if len(x) < 3 or len(x) != len(y) or x.std() == 0 or y.std() == 0:
        return None
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def _agreement(t_finals: list, s_finals: list) -> float | None:
    """Cosine between the original's and the double's prompt effects: each prompt's pooled final
    latents minus their mean over the prompts. All prompts share one seed, so the initial noise,
    which random doubles keep, cancels; what is left is what the prompt changes."""
    if len(t_finals) < 2 or len(t_finals) != len(s_finals):
        return None
    x, y = torch.tensor(t_finals), torch.tensor(s_finals)
    if x.shape != y.shape:
        return None
    x, y = x - x.mean(0, keepdim=True), y - y.mean(0, keepdim=True)
    if float(x.norm()) == 0 or float(y.norm()) == 0:
        return None
    return float(F.cosine_similarity(x.flatten(), y.flatten(), dim=0))


def compare_behaviour(teacher: dict, student: dict) -> dict:
    """Per measure: the double's value next to the original's, and how they compare."""
    out: dict = {}
    if teacher.get("kind") == "diffusion" and student.get("kind") == "diffusion":
        r: dict = {}
        ag = _agreement(teacher["final"], student["final"])
        if ag is not None:
            r["agreement"] = ag
        ts, ss = teacher.get("final_seeds"), student.get("final_seeds")
        if ag is not None and ts and ss and len(ts) == len(ss):
            per = [ag] + [_agreement(a, b) for a, b in zip(ts, ss, strict=True)]
            per = [x for x in per if x is not None]
            m = sum(per) / len(per)
            r["agreement seeds"] = {"mean": m, "min": min(per), "max": max(per), "seeds": len(per)}
        if (
            teacher.get("settle")
            and student.get("settle")
            and len(teacher["settle"]) == len(student["settle"])
        ):
            r["settle"] = {"original": teacher["settle"], "double": student["settle"],
                           "max_diff": max(abs(a - b) for a, b in zip(teacher["settle"], student["settle"], strict=True))}  # fmt: skip
        for k in ("variety", "prompt"):
            if teacher.get(k) and student.get(k):
                r[k] = {
                    "original": teacher[k],
                    "double": student[k],
                    "log2": math.log2(student[k] / teacher[k]),
                }
        if (
            teacher.get("cfg")
            and student.get("cfg")
            and teacher["cfg"]["moved"] > 0
            and student["cfg"]["moved"] > 0
        ):
            r["cfg"] = {"original": teacher["cfg"]["moved"], "double": student["cfg"]["moved"],
                        "log2": math.log2(student["cfg"]["moved"] / teacher["cfg"]["moved"])}  # fmt: skip
        out[""] = r
        return out
    for name, T in (teacher.get("components") or {}).items():
        S = (student.get("components") or {}).get(name)
        if not S or S.get("kind") != T.get("kind"):
            continue
        r = {}
        if T["kind"] == "lm":
            r["nll"] = {"original": T["nll"], "double": S["nll"]}
            pairs = [(a, b) for ta, sa in zip(T["top1"], S["top1"], strict=False)
                     for a, b in zip(ta, sa, strict=False)]  # fmt: skip
            if pairs:
                r["top1"] = sum(a == b for a, b in pairs) / len(pairs)
            r["length"] = {"original": T["length"], "double": S["length"], "max_new": T["max_new"]}
        else:
            for k in ("texts", "images"):
                if k in T and k in S:
                    c = _corr(T[k], S[k])
                    if c is not None:
                        r[k] = c
        out["" if name == "." else name] = r
    return out
