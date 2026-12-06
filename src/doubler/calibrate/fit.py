"""L1 calibration: scale a double's random weights so its activations match the original's.

For every stack, in call order, and every block in it, one scale factor per stream multiplies
the block's residual writers (and, before the first block, the embedders) so that the block's
output RMS equals the original's at the same depth fraction. In pre-norm networks a writer's
scale moves the block output monotonically, so a 1-D search per factor is enough. Then the
final module (an LM's final norm, a denoiser's ``proj_out``) matches the output scale, and a
VAE's encoder gets a per-channel affine map so its latents have the original's mean and std.

Calibration replays the calls each component received while the double ran the calibration
spec, so it sees the inputs it will see in use (its own calibrated text embeddings, its own
latents), and nothing of the original but the statistics.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch

from ..snapshot import replace_file
from ..wiring import is_denoiser
from .drive import Spec, images, recording
from .drive import _is_video_vae as _is_video_vae_safe
from .probe import (
    Stop,
    embedders,
    final_module,
    find_stacks,
    primary_output,
    rms,
    stream_outputs,
    writers,
)
from .stats import Target, parts, target_at, vae_target

log_ = logging.getLogger("doubler")


# --------------------------------------------------------------------------- measuring on replays
def _replay(module, calls) -> None:
    with torch.no_grad():
        for args, kwargs in calls:
            with contextlib.suppress(Stop):
                module(*args, **kwargs)


def _measure_block(module, calls, block, key: str, inputs: bool = False) -> float | None:
    vals: list[float] = []
    shapes: dict = {}

    def pre(mod, args, kwargs):
        x = args[0] if args and torch.is_tensor(args[0]) else kwargs.get("hidden_states")
        c = kwargs.get("encoder_hidden_states")
        shapes.clear()
        for k, t in (("x", x), ("c", c)):
            if torch.is_tensor(t):
                shapes[tuple(t.shape)] = k
                if inputs and k == key:
                    vals.append(rms(t))
        if inputs:
            raise Stop

    def post(mod, args, out):
        for k, t in stream_outputs(out, shapes):
            if k == key:
                vals.append(rms(t))
        raise Stop

    h1 = block.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = block.register_forward_hook(post) if not inputs else None
    try:
        _replay(module, calls)
    finally:
        h1.remove()
        if h2:
            h2.remove()
    return sum(vals) / len(vals) if vals else None


def _measure_output(module, calls, logits: bool) -> float | None:
    vals = []

    def hook(mod, args, out):
        t = primary_output(out)
        if t is not None:
            vals.append(float(t.float().std()) if logits else rms(t))

    h = module.register_forward_hook(hook)
    try:
        _replay(module, calls)
    finally:
        h.remove()
    return sum(vals) / len(vals) if vals else None


# --------------------------------------------------------------------------- 1-D fits
def fit_scale(
    mods: list, measure, target: float, lo: float = -10.0, hi: float = 10.0
) -> float | None:
    """Scale `mods` (weights and biases) by exp(t), t in [lo, hi], so measure() == target."""
    params = [
        p
        for m in mods
        for p in (getattr(m, "weight", None), getattr(m, "bias", None))
        if p is not None
    ]
    if not params or not target or target <= 0:
        return None
    orig = [p.data.clone() for p in params]

    def err(t):
        for p, o in zip(params, orig, strict=True):
            p.data.copy_(o * math.exp(t))
        r = measure()
        return math.inf if not r or r <= 0 or not math.isfinite(r) else abs(math.log(r / target))

    grid = [lo + (hi - lo) * i / 12 for i in range(13)] + [0.0]
    errs = [(err(t), t) for t in grid]
    best_e, best_t = min(errs)
    step = (hi - lo) / 12
    a, b = best_t - step, best_t + step
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    ec, ed = err(c), err(d)
    for _ in range(16):
        if ec < ed:
            b, d, ed = d, c, ec
            c = b - g * (b - a)
            ec = err(c)
        else:
            a, c, ec = c, d, ed
            d = a + g * (b - a)
            ed = err(d)
    for e, t in ((ec, c), (ed, d)):
        if e < best_e:
            best_e, best_t = e, t
    err(best_t)
    return math.exp(best_t)


def fit_module(module, calls, teacher: dict, log: list) -> None:
    stacks = find_stacks(module)
    tstacks = teacher.get("stacks") or {}
    names = sorted((s for s in stacks if s in tstacks), key=lambda s: tstacks[s].get("order", 0))
    parents_done: set[str] = set()
    for sname in names:
        T, blocks = tstacks[sname], stacks[sname]
        parent = sname.rsplit(".", 1)[0] if "." in sname else ""
        if parent not in parents_done and T.get("in"):
            for key, mods in embedders(module, sname, stacks).items():
                if key in T["in"]:
                    f = fit_scale(mods, lambda k=key, b0=blocks[0]: _measure_block(module, calls, b0, k, inputs=True),
                                  T["in"][key]["rms"])  # fmt: skip
                    log.append({"stack": sname, "where": f"input.{key}", "factor": f})
        parents_done.add(parent)
        for j, blk in enumerate(blocks):
            for key, mods in writers(blk).items():
                t = target_at(T["blocks"], j, len(blocks), key)
                if t is None:
                    continue
                f = fit_scale(mods, lambda b=blk, k=key: _measure_block(module, calls, b, k), t)
                log.append({"stack": sname, "block": j, "stream": key, "factor": f})
    out = (teacher.get("output") or {}).get("scale")
    fm = final_module(module, stacks)
    if out and fm is not None:
        logits = hasattr(module, "lm_head")
        f = fit_scale([fm], lambda: _measure_output(module, calls, logits), out)
        log.append({"where": "output", "factor": f})


def fit_vae(vae, spec: Spec, teacher: dict, log: list) -> None:
    """Per-channel affine on the layer producing the latent moments, then the decoder scale."""
    conv = getattr(vae, "quant_conv", None)
    if conv is None or getattr(conv, "weight", None) is None:
        conv = vae.encoder.conv_out
    p0 = next(vae.parameters())
    # the original's statistics go where the double runs (the GPU, while calibrating there)
    tm = torch.tensor(teacher["latent_mean"], device=p0.device)
    ts = torch.tensor(teacher["latent_std"], device=p0.device)
    x = images(spec.images, spec.size).to(p0.device, p0.dtype)
    if _is_video_vae_safe(vae):
        x = x.unsqueeze(2)
    with torch.no_grad():
        z = vae.encode(x).latent_dist.mean.float()
        dims = [d for d in range(z.ndim) if d != 1]
        sm, ss = z.mean(dim=dims), z.std(dim=dims)
        c = len(tm)
        a = ts / ss.clamp_min(1e-6)
        w = conv.weight.data
        w[:c] *= a.view(-1, *([1] * (w.ndim - 1))).to(w.dtype)
        if conv.bias is not None:
            conv.bias.data[:c] = (a * conv.bias.data[:c].float() + (tm - a * sm)).to(
                conv.bias.dtype
            )
        z = vae.encode(x).latent_dist.mean
    log.append({"where": "vae.latents", "channels": c})
    target = teacher.get("decode_rms")
    out = getattr(vae.decoder, "conv_out", None)
    if target and out is not None:

        def measure():
            with torch.no_grad():
                return rms(vae.decode(z).sample)

        f = fit_scale([out], measure, target)
        log.append({"where": "vae.decode", "factor": f})


# --------------------------------------------------------------------------- whole doubles
def calibrate(
    double_dir, stats: dict, log_to: list | None = None, device: str | None = None,
    vae_only: bool = False,
) -> list:  # fmt: skip
    """Calibrate a built double in place against `stats`; returns the log of fitted factors.
    `device`: where to run the double while fitting (default: CUDA when there is one).
    `vae_only`: only the VAE's latent affine and decoder scale (L2: latent channels are not cut,
    so the original's latent statistics still apply; the blocks keep their inherited scales)."""
    double_dir = Path(double_dir)
    plan = json.loads((double_dir / "_doubler" / "plan.json").read_text())["plan"]
    spec = Spec.from_dict(stats["spec"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tgt = Target(double_dir, dtype="float32", device=device)
    log: list = log_to if log_to is not None else []
    teachers = stats["components"]
    for name, module in ({} if vae_only else tgt.driven()).items():
        key = name or "."
        if key not in teachers:
            log.append({"component": key, "skipped": "no statistics"})
            continue
        # a denoiser's inputs depend on its own outputs (the latent trajectory): fit, then
        # re-capture the calls on the new trajectory and fit again
        rounds = 2 if is_denoiser(name, type(module).__name__) else 1
        for prefix, part in parts(module):
            teacher = _subset(teachers[key], prefix)
            for r in range(rounds):
                t1 = time.time()
                with recording({}, record=False, capture={name: part}) as (_, _, caps):
                    tgt.drive(spec)
                calls = caps[name].calls
                if not calls:
                    log.append(
                        {"component": key, "part": prefix, "skipped": "not called by the driver"}
                    )
                    break
                sub: list = []
                fit_module(part, calls, teacher, sub)
                log_.info("L1: %s%s round %d/%d: %d factors fitted on %d calls (%.0f s)", key, f" {prefix}" if prefix else "",
                          r + 1, rounds, len(sub), len(calls), time.time() - t1)  # fmt: skip
                log.append(
                    {
                        "component": key,
                        "part": prefix,
                        "round": r + 1,
                        "calls": len(calls),
                        "fits": sub,
                    }
                )
    for name, vae in tgt.vaes().items():
        key = name or "."
        if vae_target(teachers.get(key) or {}) is not None:
            sub = []
            t1 = time.time()
            fit_vae(vae, spec, teachers[key]["vae"], sub)
            log_.info("L1: %s latents and decoder (%.0f s)", key, time.time() - t1)
            log.append({"component": key, "fits": sub})
    _save(tgt, plan, double_dir)
    log_.info("L1: calibrated on %s in %.0f s", device, time.time() - t0)
    return log


def _subset(teacher: dict, prefix: str) -> dict:
    """The statistics of one tower, with stack names relative to it."""
    if not prefix:
        return teacher
    stacks = {
        k[len(prefix) :]: v
        for k, v in (teacher.get("stacks") or {}).items()
        if k.startswith(prefix)
    }
    return {"stacks": stacks, "output": None}


def _save(tgt: Target, plan: dict, out: Path, copy: bool = False) -> None:
    """Write calibrated weights in the planned dtype; every other file stays as it was. With
    `copy`, the modules themselves are left as they are (a checkpoint during training)."""
    import copy as _copy

    for name, module in tgt.modules.items():
        if copy:
            module = _copy.deepcopy(module).cpu()
        comp = tgt.layout.components[name]
        dtype = plan["components"][name or "."]["dtype"]
        folder = out / comp.subfolder if comp.subfolder else out
        keep = {
            p.name: p.read_bytes()
            for p in folder.iterdir()
            if p.is_file() and not p.name.endswith(".safetensors")
        }
        for p in folder.glob("*.safetensors"):
            p.unlink()
        with tempfile.TemporaryDirectory() as tmp:
            module.to(getattr(torch, dtype)).save_pretrained(tmp, safe_serialization=True)
            for p in Path(tmp).glob("*.safetensors"):
                shutil.move(str(p), folder / p.name)
            if (Path(tmp) / "model.safetensors.index.json").exists() or (
                Path(tmp) / "diffusion_pytorch_model.safetensors.index.json"
            ).exists():
                for p in Path(tmp).glob("*.index.json"):
                    shutil.move(str(p), folder / p.name)
        for n, b in keep.items():
            replace_file(folder / n, b)
