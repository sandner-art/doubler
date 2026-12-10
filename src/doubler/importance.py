"""L2, step 0: which heads a double's UNet keeps, chosen by what they do (0.3.0.dev7).

`inherit` keeps, for each width of a component (SD 1.5's UNet: 320, 640, 1280), one set of
channels that every tensor of that width shares: the residual stream, the attention heads, the
skips into the up blocks. With `l2_init="first"` they are the leading heads, an arbitrary
choice. Here each head-sized unit of a width (40, 80, 160 channels for SD 1.5; 64 for SDXL) is
scored on the original: what makes its channels is zeroed everywhere (every parameter whose
first dimension is that width), and the original's noise prediction is compared with the
unchanged one on calls recorded from its own pipeline, together with what the prompt changes
(the output's difference between two prompts' conditioning, as distillation's contrast). The
double keeps the units whose removal moves the output most (`importance`, LAPTOP-Diff's one-shot
output-loss criterion applied to heads instead of layers).

With `fold`, every dropped unit is merged into the kept unit whose weights are most like its
own, channel by channel: where channels are made, the merged one is their mean; where they are
read, the reading weights add (`inherit._merge`); attention queries add, so query-key products
keep their size. Merging rather than dropping keeps something of what the dropped channels
carried (model folding, Wang et al. 2025, arXiv:2502.10216; Minitron, arXiv:2407.14679).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import torch

log = logging.getLogger("doubler")


def units(cfg_o: dict, cfg_d: dict) -> dict[int, tuple[int, int]]:
    """Per width the double cuts: (the double's width, channels per head) of a diffusers UNet."""
    bo, bd = cfg_o.get("block_out_channels") or [], cfg_d.get("block_out_channels") or []
    heads = cfg_o.get("num_attention_heads") or cfg_o.get("attention_head_dim")
    if isinstance(heads, int):
        heads = [heads] * len(bo)
    out = {}
    for i, (w, w2) in enumerate(zip(bo, bd, strict=False)):
        if w2 >= w or w in out:
            continue
        h = heads[i] if heads and i < len(heads) else None
        u = w // h if h and w % h == 0 else math.gcd(w, w2)
        if w2 % u:
            u = math.gcd(u, w2)
        out[w] = (w2, u)
    return out


def _producers(model, w: int) -> list[torch.nn.Parameter]:
    """Parameters that make channels of width `w` (first dimension `w`)."""
    return [p for p in model.parameters() if p.ndim >= 1 and p.shape[0] == w]


@torch.no_grad()
def score_units(model, calls: list, plan: dict[int, tuple[int, int]], device, dtype,
                contrast: float = 3.0) -> dict[int, list[float]]:  # fmt: skip
    """Per width, each unit's score: the relative change of the output, plus `contrast` times
    that of the prompt's effect, when the unit's channels are no longer made."""
    from .distil import _map, _outputs, _swap, _to

    to = _to(device, dtype)
    pairs = []
    for i, (a, kw) in enumerate(calls):
        o = calls[(i + 1) % len(calls)][1]
        pairs.append((a, kw, _swap(kw, o)))

    def run():
        outs = []
        for a, kw, sw in pairs:
            y = _outputs(model(*_map(a, to), **_map(kw, to)))
            y = next(iter(y.values())).float()
            ys = None
            if sw is not None:
                ys = next(iter(_outputs(model(*_map(a, to), **_map(sw, to))).values())).float()
            outs.append((y, ys))
        return outs

    base = run()

    def err(outs):
        e, c, nc = 0.0, 0.0, 0
        for (y, ys), (b, bs) in zip(outs, base, strict=True):
            e += float(((y - b) ** 2).mean() / (b**2).mean().clamp_min(1e-12))
            if ys is not None and bs is not None:
                d, db = y - ys, b - bs
                c += float(((d - db) ** 2).mean() / (db**2).mean().clamp_min(1e-12))
                nc += 1
        return e / len(outs) + contrast * (c / nc if nc else 0.0)

    scores = {}
    for w, (_, u) in plan.items():
        ps = _producers(model, w)
        sc = []
        for k in range(w // u):
            sl = slice(k * u, (k + 1) * u)
            saved = [p.data[sl].clone() for p in ps]
            for p in ps:
                p.data[sl] = 0
            sc.append(err(run()))
            for p, s in zip(ps, saved, strict=True):
                p.data[sl] = s
        scores[w] = sc
        log.info("L2 selection: width %d, %d units of %d: scores %s", w, w // u, u,
                 " ".join(f"{s:.3g}" for s in sc))  # fmt: skip
    return scores


def _unit_vectors(model, w: int, u: int) -> torch.Tensor:
    """(units, u, D): for each unit, each channel's weights wherever width-`w` channels are made."""
    rows = [p.detach().float().reshape(w, -1).cpu() for p in _producers(model, w)]
    v = torch.cat(rows, 1)  # (w, D)
    return v.reshape(w // u, u, -1)


def fold_clusters(model, w: int, u: int, keep: list[int]) -> list[list[int]]:
    """Each kept unit's channels, with those of the dropped units most like it merged in."""
    v = torch.nn.functional.normalize(_unit_vectors(model, w, u), dim=-1)
    drop = [k for k in range(w // u) if k not in keep]
    into = {k: [] for k in keep}
    for d in drop:  # mean cosine of the channels at the same position
        sims = [float((v[d] * v[k]).sum(-1).mean()) for k in keep]
        into[keep[max(range(len(keep)), key=lambda i: sims[i])]].append(d)
    return [[k * u + j] + [d * u + j for d in into[k]] for k in keep for j in range(u)]


def choose(double_dir, source, spec=None, fold: bool = False, device: str | None = None,
           dtype: str = "auto", offload: bool | str = False, variant: str | None = None,
           seed: int = 0, n_prompts: int = 8, n_calls: int = 24, contrast: float = 3.0) -> dict | None:  # fmt: skip
    """The selection for `inherit` of a pipeline double's UNet: ``{component: {"chosen" or
    "merged": {width: ...}, "scores": {width: [...]}, "units": {width: [w', u]}}}``, or None
    when the double's denoiser is not a UNet the original's calls can be recorded for."""
    import json

    from .calibrate.drive import Spec
    from .calibrate.stats import Target
    from .distil import Recorder, _denoiser, prompts

    double_dir = Path(double_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = spec or Spec()
    t0 = time.time()
    teacher = Target(source, dtype=dtype, device=device, offload=offload, variant=variant)
    name = _denoiser(teacher) if teacher.pipe is not None else None
    if name is None:
        log.info("L2 selection: no UNet pipeline; leading heads kept")
        return None
    model = teacher.modules[name]
    cfg_o = dict(model.config)
    cfg_d = json.loads((double_dir / name / "config.json").read_text())
    plan = units(cfg_o, cfg_d)
    if not plan:
        return None
    torch.manual_seed(seed)
    rec = Recorder(model, limit=4 * n_prompts * spec.behaviour_steps)
    try:
        teacher.drive(Spec(prompts=tuple(prompts(n_prompts)), size=spec.size, height=spec.height, width=spec.width, steps=spec.behaviour_steps,
                           seed=seed, images=spec.images))  # fmt: skip
    finally:
        rec.close()
    calls = rec.calls
    if len(calls) > n_calls:  # evenly over prompts and steps
        calls = [calls[round(i * (len(calls) - 1) / (n_calls - 1))] for i in range(n_calls)]
    t_dtype = next(model.parameters()).dtype
    scores = score_units(model, calls, plan, device, t_dtype, contrast)
    teacher.release()
    sel: dict = {"units": {w: list(v) for w, v in plan.items()}, "scores": scores}
    key = "merged" if fold else "chosen"
    sel[key] = {}
    for w, (w2, u) in plan.items():
        keep = sorted(sorted(range(w // u), key=lambda k: -scores[w][k])[: w2 // u])
        if fold:
            sel[key][w] = fold_clusters(model, w, u, keep)
        else:
            sel[key][w] = [k * u + j for k in keep for j in range(u)]
        sel.setdefault("kept_units", {})[w] = keep
    teacher.close()
    log.info("L2 selection (%s) of %s: units kept %s, in %.0f s", key, name,
             {w: v for w, v in sel["kept_units"].items()}, time.time() - t0)  # fmt: skip
    return {name: sel}
