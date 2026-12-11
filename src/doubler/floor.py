"""How much per-call error a pipeline's behaviour measures tolerate (0.3.0.dev9).

An L2 double of SD 1.5 distilled for 15000 steps matched each of the original's UNet calls to 3 %
(relative per channel) and what a prompt changes in a call to 0.57 (relative squared error), and
its prompt agreement stayed at 0.10. Is that a double that has not learned, or a measure that a
few per cent per call already destroys (classifier-free guidance multiplies the conditioned part
of the prediction by its scale, and the sampler compounds it over its steps)?

`noise_floor` answers it on the original itself: its denoiser's weights get Gaussian noise of a
given size relative to each tensor's spread, and for each size it reports the per-call errors on
the scale of distillation's loss parts (`output`, `contrast output`, `guidance`: what the prompt
changes against the empty prompt) and the behaviour measures of the noisy original against the
clean one (prompt agreement, prompt spread, CFG response). A double with the same per-call errors
can expect about the same agreement.
"""

from __future__ import annotations

import contextlib
import logging
import time

import torch

log = logging.getLogger("doubler")


@torch.no_grad()
def call_errors(model, ref_outs: list, calls: list, device, dtype, pairs=None, w=None) -> dict:
    """Per-call errors of `model` against reference outputs of the same calls (`ref_outs` from
    `reference_outputs`): output (as distillation's), prompt contrast (each conditioned call
    against its partner's conditioning) and the guidance direction (conditioned minus
    unconditioned: the halves of a guidance call, or a guider's two calls in `pairs`).

    For guided calls also, as Imran (NeurIPS 2026 AXIOM workshop, "Why classifier-free guidance
    is fragile under quantization") measures them, per pair and averaged: ``error alignment``,
    the cosine of the two passes' errors (1: shared, passed once; lower: disagreeing, multiplied
    by the scale); ``amplification``, the guided error over the unconditioned error at scale
    `w`; and ``pollution``, how much more the errors disagree than the outputs do."""
    from .distil import _guided, _map, _nmse, _outputs, _swap, _to

    to = _to(device, dtype)

    def first(y):
        return next(iter(_outputs(y).values())).float()

    def rel(d, db):
        return float(((d - db) ** 2).mean() / (db**2).mean().clamp_min(1e-12))

    out, con, gui, ys, branch = [], [], [], [], []
    for (a, kw), ref in zip(calls, ref_outs, strict=True):
        b, bs, j = ref if len(ref) == 3 else (*ref, None)
        y = first(model(*_map(a, to), **_map(kw, to)))
        ys.append(y)
        out.append(float(_nmse(y, b)))
        h = _guided(a, kw)
        if h:
            gui.append(rel(y[h:] - y[:h], b[h:] - b[:h]))
            branch.append(_branch(y[:h], y[h:], b[:h], b[h:], w))
        if bs is not None and j is not None:
            sw = _swap(kw, calls[j][1])
            ys_ = first(model(*_map(a, to), **_map(sw, to)))
            con.append(rel(y - ys_, b - bs))
    for c, u in pairs or []:
        gui.append(rel(ys[c] - ys[u], ref_outs[c][0] - ref_outs[u][0]))
        branch.append(_branch(ys[u], ys[c], ref_outs[u][0], ref_outs[c][0], w))

    def mean(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None

    r = {"output": mean(out), "contrast output": mean(con), "guidance": mean(gui)}
    if branch:
        for i, k in enumerate(("error alignment", "amplification", "pollution")):
            r[k] = mean([x[i] for x in branch])
    return r


def _branch(yu, yc, bu, bc, w) -> tuple:
    """Error alignment, amplification at scale `w`, and pollution of one guided pair (the
    unconditioned and conditioned outputs `yu`, `yc` against their references `bu`, `bc`)."""
    du, dc = (yu - bu).flatten().double(), (yc - bc).flatten().double()
    nu = float(du.norm())
    if nu == 0 or float(dc.norm()) == 0:
        return (None, None, None)
    rho = float(torch.dot(du, dc) / (du.norm() * dc.norm()))
    amp = float((du + w * (dc - du)).norm()) / nu if w else None
    h = float((bc - bu).norm()) / (float(bu.norm()) or 1.0)
    poll = float((dc - du).norm()) / nu / h if h else None
    return (rho, amp, poll)


def sample_calls(calls: list, n: int) -> tuple[list, list[tuple[int, int]]]:
    """About `n` of `calls`, evenly spread, a guider's pairs kept together: ``(calls, pairs)``
    with the pairs as indices into the returned list."""
    from .distil import guidance_pairs

    pairs = guidance_pairs(calls)
    second = {u if u > c else c for c, u in pairs}
    first_of = {min(c, u): (c, u) for c, u in pairs}
    units = [first_of.get(i, (i,)) for i in range(len(calls)) if i not in second]
    k = max(1, round(n / (2 if pairs else 1)))
    if len(units) > k:
        units = (
            [units[round(i * (len(units) - 1) / (k - 1))] for i in range(k)] if k > 1 else units[:1]
        )
    out, idx = [], []
    for unit in units:
        start = len(out)
        out.extend(calls[i] for i in sorted(unit))
        if len(unit) == 2:
            c, u = unit
            idx.append((start + (c > u), start + (u > c)))
    return out, idx


def partners(calls: list, pairs: list[tuple[int, int]]) -> list[int | None]:
    """For each call, the call whose text conditioning its prompt contrast swaps in: the next
    conditioned call with other conditioning (unconditioned calls get none; guidance measures
    what the prompt changes against the empty prompt). Without guider pairs, the next call, as
    before."""
    from .distil import _swap

    n = len(calls)
    if not pairs:
        return [(i + 1) % n if _swap(calls[i][1], calls[(i + 1) % n][1]) is not None else None
                for i in range(n)]  # fmt: skip
    uncond = {u for _, u in pairs}
    out = []
    for i in range(n):
        j = None
        if i not in uncond:
            for d in range(1, n):
                k = (i + d) % n
                if k not in uncond and _swap(calls[i][1], calls[k][1]) is not None:
                    j = k
                    break
        out.append(j)
    return out


@torch.no_grad()
def reference_outputs(model, calls: list, part: list, device, dtype) -> list:
    """``(output, output with the partner's conditioning, partner)`` per call."""
    from .distil import _map, _outputs, _swap, _to

    to = _to(device, dtype)

    def first(y):
        return next(iter(_outputs(y).values())).float()

    refs = []
    for (a, kw), j in zip(calls, part, strict=True):
        b = first(model(*_map(a, to), **_map(kw, to)))
        bs = None
        if j is not None:
            bs = first(model(*_map(a, to), **_map(_swap(kw, calls[j][1]), to)))
        refs.append((b, bs, j))
    return refs


def noise_floor(source, spec=None, levels=(0.001, 0.003, 0.01, 0.03, 0.1), device: str | None = None,
                dtype: str = "auto", offload: bool | str = False, variant: str | None = None,
                seed: int = 0, n_calls: int = 24, target=None) -> dict:  # fmt: skip
    """Behaviour of a pipeline's original with noise in its denoiser's weights, per noise size
    (relative to each tensor's standard deviation): ``{"denoiser", "rows": [{"noise", "output",
    "contrast output", "guidance", "agreement", "prompt", "cfg", "variety"}, ...]}``; the first
    row is the clean original against itself.

    A level is a noise size, a weight format (`FORMATS`: fp16, bf16 and GGUF's Q8_0, Q5_0 and
    Q4_0) or a compute precision (`COMPUTE`: "fp16 compute", "bf16 compute": the denoiser's weights
    and activations in that precision, the rest of the pipeline as loaded), so that quantized
    weights and lower precision land on the same measures as Gaussian noise; each row gives the
    weights' relative change (``weights``) beside the per-call errors.

    `target`: an original already loaded (a ``Target``, say the one the statistics used), left
    open with its weights restored; otherwise the floor loads its own and closes it. FLUX.3
    [klein] loaded twice in a row does not fit a Kaggle session's RAM."""
    from .calibrate.drive import Spec
    from .calibrate.stats import Target

    spec = spec or Spec()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    own = target is None
    t = target or Target(source, dtype=dtype, device=device, offload=offload, variant=variant)
    try:
        return _noise_floor(t, spec, levels, device, seed, n_calls, t0)
    finally:
        if own:
            t.close()


def _noise_floor(t, spec, levels, device, seed: int, n_calls: int, t0: float) -> dict:
    from .calibrate.behaviour import collect_behaviour, compare_behaviour, guidance_scale
    from .calibrate.drive import Spec
    from .calibrate.stats import ram
    from .distil import Recorder, _denoiser, _guided, prompts

    log.info("noise floor: %s ready (%.0f s%s)", t.source, time.time() - t0, ram())
    name = _denoiser(t) if t.pipe is not None else None
    if name is None:
        raise ValueError("noise_floor: a diffusion pipeline with a UNet or transformer is needed")
    model = t.modules[name]
    p_dtype = next(model.parameters()).dtype
    torch.manual_seed(seed)
    rec = Recorder(model, limit=4 * 8 * spec.behaviour_steps)
    try:
        t.drive(Spec(prompts=tuple(prompts(8)), size=spec.size, height=spec.height, width=spec.width, steps=spec.behaviour_steps, seed=seed,
                     images=spec.images))  # fmt: skip
    finally:
        rec.close()
    calls, pairs = sample_calls(rec.calls, n_calls)
    part = partners(calls, pairs)
    refs = reference_outputs(model, calls, part, device, p_dtype)
    # the clean original against itself: what the computation alone changes (offload, kernels)
    w = guidance_scale(t.pipe) if t.pipe is not None else None
    repeat = call_errors(model, refs, calls, device, p_dtype, pairs, w)
    t.release()  # the denoiser ran by itself: back to offload before the pipeline runs
    base = collect_behaviour(t, spec)
    guided = bool(pairs) or any(_guided(a, k) for a, k in calls)
    rows = [{"noise": 0.0, **repeat, "guidance": repeat["guidance"] if guided else None,
             **_flat(compare_behaviour(base, base))}]  # fmt: skip
    clean = _Clean(model)  # not twice on the GPU; on disk when large
    gen = torch.Generator(device="cpu").manual_seed(seed)
    try:
        for level in levels:
            changed = total = 0.0
            compute = COMPUTE.get(level) if isinstance(level, str) else None
            orig = next(model.parameters()).dtype
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    if not p.is_floating_point() or p.numel() < 2:
                        continue
                    c = clean.get(k).float()
                    new = c if compute is not None else perturbed(c, level, gen)
                    p.copy_(new.to(p.dtype))
                    if compute is None:
                        changed += float(((p.float().cpu() - c) ** 2).sum())
                    else:  # the weights as the compute precision holds them
                        changed += float(((p.to(compute).float().cpu() - c) ** 2).sum())
                    total += float((c**2).sum())
            handles = _compute_in(model, compute, orig) if compute is not None else []
            try:
                row = {"noise": level, "weights": (changed / total) ** 0.5 if total else 0.0,
                       **call_errors(model, refs, calls, device, p_dtype, pairs, w)}  # fmt: skip
                t.release()
                row.update(_flat(compare_behaviour(base, collect_behaviour(t, spec))))
            finally:
                for h in handles:
                    h.remove()
                if compute is not None:
                    model.to(orig)
            rows.append(row)
            log.info(
                "noise floor: %s -> %s%s",
                level,
                {k: v for k, v in row.items() if k != "noise"},
                ram(),
            )
    finally:
        t.release()
        with torch.no_grad():
            for k, p in model.state_dict().items():
                p.copy_(clean.get(k))
        clean.close()
    return {
        "denoiser": name,
        "calls": len(calls),
        "guidance pairs": len(pairs),
        "seconds": round(time.time() - t0),
        "rows": rows,
        "behaviour": base,  # the clean original's, to compare runs (another dtype, sampler, size)
    }


FORMATS = ("fp16", "bf16", "q8_0", "q5_0", "q4_0")
# compute levels: the clean weights, the denoiser run in another precision (weights and
# activations), inside a pipeline that keeps its own precision around it
COMPUTE = {"fp16 compute": torch.float16, "bf16 compute": torch.bfloat16}


def _cast(x, dtype):
    if torch.is_tensor(x):
        return x.to(dtype) if x.is_floating_point() else x
    if isinstance(x, tuple):
        return tuple(_cast(v, dtype) for v in x)
    if isinstance(x, list):
        return [_cast(v, dtype) for v in x]
    if isinstance(x, dict):  # diffusers' outputs are dicts too: change them in place
        for k in list(x.keys()):
            x[k] = _cast(x[k], dtype)
        return x
    return x


def _compute_in(model, compute, back) -> list:
    """Run `model` in `compute` precision: its weights cast, its floating inputs cast on the way
    in and its outputs cast back to `back` on the way out. Returns the hooks to remove; cast the
    model back to `back` afterwards."""
    model.to(compute)
    pre = model.register_forward_pre_hook(
        lambda m, a, kw: (_cast(a, compute), _cast(dict(kw), compute)), with_kwargs=True
    )
    post = model.register_forward_hook(lambda m, a, out: _cast(out, back))
    return [pre, post]


def perturbed(c: torch.Tensor, level, gen) -> torch.Tensor:
    """A clean float tensor changed by one floor level: Gaussian noise of `level` times the
    tensor's standard deviation, or a weight format (`FORMATS`) rounded and read back. GGUF types
    are quantized as llama.cpp's gguf-py does, in blocks along the last axis of the tensor
    flattened to (rows, -1); tensors that do not split into blocks, and 1-D ones, stay as they
    are, as GGUF files keep norms and biases in float. K-quants (Q4_K, Q6_K) gguf-py cannot
    write, so they are not offered."""
    if isinstance(level, int | float):
        return c + float(level) * float(c.std()) * torch.randn(c.shape, generator=gen)
    if level in ("fp16", "bf16"):
        return c.to(torch.float16 if level == "fp16" else torch.bfloat16).float()
    if level not in FORMATS:
        raise ValueError(
            f"floor level {level!r}: a noise size or one of {FORMATS + tuple(COMPUTE)}"
        )
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, quants

    q = GGMLQuantizationType[level.upper()]
    block = GGML_QUANT_SIZES[q][0]
    if c.ndim < 2 or c[0].numel() % block:
        return c
    rows = c.reshape(c.shape[0], -1).numpy()
    back = quants.dequantize(quants.quantize(rows, q), q)
    return torch.from_numpy(back.reshape(c.shape).copy()).to(c.dtype)


class _Clean:
    """The denoiser's clean weights while the floor perturbs them: on the CPU, or, for a model
    over `on_disk` bytes, in temporary safetensors shards of about `shard` bytes read back tensor
    by tensor (FLUX.3 [klein]: an 11 GB transformer and a 9 GB text encoder already fill most of
    a Kaggle session's 30 GB of RAM; the shards keep at most one in RAM while saving)."""

    def __init__(self, model, on_disk: int = 2 * 1024**3, shard: int = 1024**3):
        import os
        import tempfile

        sd = model.state_dict()
        size = sum(v.numel() * v.element_size() for v in sd.values())
        self.dir = None
        self.where: dict[str, int] = {}
        self.files: list = []
        if size <= on_disk:
            self.ram = {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}
            return
        from safetensors import safe_open
        from safetensors.torch import save_file

        self.ram = None
        self.dir = tempfile.mkdtemp(prefix="doubler-clean-", dir=os.environ.get("TMPDIR"))
        part, n, seen = {}, 0, set()

        def flush():
            nonlocal part, n
            if part:
                path = os.path.join(self.dir, f"{len(self.files)}.safetensors")
                save_file(part, path)
                for k in part:
                    self.where[k] = len(self.files)
                self.files.append(path)
            part, n = {}, 0

        for k, v in sd.items():
            v = v.detach().to("cpu").contiguous()  # a view when offloaded, a copy from the GPU
            if v.data_ptr() in seen:  # tied weights
                v = v.clone()
            seen.add(v.data_ptr())
            part[k] = v
            n += v.numel() * v.element_size()
            if n >= shard:
                flush()
        flush()
        self.files = [safe_open(f, "pt") for f in self.files]

    def get(self, k: str) -> torch.Tensor:
        return self.ram[k] if self.ram is not None else self.files[self.where[k]].get_tensor(k)

    def close(self) -> None:
        import shutil

        self.files = []
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = None


def _flat(cmp: dict) -> dict:
    r = cmp.get("", {})
    out = {"agreement": r.get("agreement")}
    if "agreement seeds" in r:
        a = r["agreement seeds"]
        out["agreement mean"], out["agreement min"], out["agreement max"] = (
            a["mean"],
            a["min"],
            a["max"],
        )
    for k in ("prompt", "variety", "cfg"):
        if k in r and r[k].get("original"):
            out[k] = r[k]["double"] / r[k]["original"]
    return out


@torch.no_grad()
def drift(double_dir, source, spec=None, n_prompts: int = 8, n_calls: int = 48, device: str | None = None,
          dtype: str = "auto", offload: bool | str = False, variant: str | None = None, seed: int = 0) -> dict:  # fmt: skip
    """Per-call errors of a pipeline double's denoiser where it runs, against the original's.

    Distillation measures each call on the original's path: the original's latents, the
    original's text conditioning cut to the double's channels. In use the double runs on its own
    path: its own text encoders' conditioning and its own latents, which drift from the
    original's step by step. Both pipelines run the same prompts and seeds and their denoiser
    calls pair up in order (as in stage 2); for each pair, the double and the original get the
    same latents, each with its own conditioning. Returns, per path ("original's latents",
    "double's latents"), the mean output, prompt-contrast and guidance errors (on the scale of
    the distillation loss and `noise_floor`), and how far the double's latents are from the
    original's at each step of the first prompt (relative distance)."""
    from pathlib import Path

    from .calibrate.drive import Spec
    from .calibrate.stats import Target
    from .distil import (
        Recorder,
        _denoiser,
        _guided,
        _map,
        _nmse,
        _outputs,
        _swap,
        _take_cond,
        _to,
        prompts,
    )

    spec = spec or Spec()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    teacher = Target(source, dtype=dtype, device=device, offload=offload, variant=variant)
    student = Target(Path(double_dir), dtype="float32", device=device)
    name = _denoiser(student) if student.pipe is not None else None
    if name is None or teacher.pipe is None or name not in teacher.modules:
        raise ValueError("drift: two diffusion pipelines with the same denoiser are needed")
    run = Spec(prompts=tuple(prompts(n_prompts)), size=spec.size, height=spec.height, width=spec.width, steps=spec.behaviour_steps, seed=seed,
               images=spec.images)  # fmt: skip
    calls = {}
    for who, tgt in (("original", teacher), ("double", student)):
        rec = Recorder(tgt.modules[name], 4 * n_prompts * spec.behaviour_steps)
        try:
            torch.manual_seed(seed)
            tgt.drive(run)
        finally:
            rec.close()
        calls[who] = rec.calls
    n = min(len(calls["original"]), len(calls["double"]))
    pairs = list(zip(calls["original"][:n], calls["double"][:n], strict=True))
    per_run = max(1, n // n_prompts)  # one picture per prompt
    lat = []
    for (ta, _), (sa, _) in pairs[:per_run]:
        x, y = ta[0].float(), sa[0].float()
        lat.append(float((y - x).norm() / x.norm().clamp_min(1e-12)))
    if len(pairs) > n_calls:
        pairs = [pairs[round(i * (len(pairs) - 1) / (n_calls - 1))] for i in range(n_calls)]
    t_mod, s_mod = teacher.modules[name], student.modules[name]
    to_t, to_s = _to(device, next(t_mod.parameters()).dtype), _to(device, torch.float32)

    def first(y):
        return next(iter(_outputs(y).values())).float()

    def S(a, kw):
        return first(s_mod(*_map(a, to_s), **_map(kw, to_s)))

    def T(a, kw):
        return first(t_mod(*_map(a, to_t), **_map(kw, to_t)))

    def partner(i):  # the next call with other conditioning (another prompt)
        sk = pairs[i][1][1]
        for k in range(1, len(pairs)):
            j = (i + k) % len(pairs)
            if _swap(sk, pairs[j][1][1]) is not None:
                return j
        return None

    out = {}
    for path in ("original's latents", "double's latents"):
        e_out, e_con, e_gui = [], [], []
        for i, ((ta, tk), (sa, sk)) in enumerate(pairs):
            if path == "original's latents":
                a, s_kw, t_kw = ta, _take_cond(tk, sk), tk
            else:
                a, s_kw, t_kw = sa, sk, _take_cond(sk, tk)
            y, b = S(a, s_kw), T(a, t_kw)
            e_out.append(float(_nmse(y, b)))
            h = _guided(a, s_kw)
            if h:
                d, db = y[h:] - y[:h], b[h:] - b[:h]
                e_gui.append(float(((d - db) ** 2).mean() / (db**2).mean().clamp_min(1e-12)))
            j = partner(i)
            if j is not None:
                (_, tk2), (_, sk2) = pairs[j]
                y2, b2 = S(a, _take_cond(s_kw, sk2)), T(a, _take_cond(t_kw, tk2))
                d, db = y - y2, b - b2
                e_con.append(float(((d - db) ** 2).mean() / (db**2).mean().clamp_min(1e-12)))
        out[path] = {
            "output": sum(e_out) / len(e_out),
            "contrast output": sum(e_con) / len(e_con) if e_con else None,
            "guidance": sum(e_gui) / len(e_gui) if e_gui else None,
        }
    teacher.close()
    student.close()
    return {"denoiser": name, "calls": len(pairs), "latent distance": lat, "seconds": round(time.time() - t0),
            **out}  # fmt: skip


# ---------------------------------------------------------------- where two pipelines part


@torch.no_grad()
def trace(t, prompt: str, seed: int, spec) -> list[dict]:
    """One run of a pipeline (`Target` `t`), step by step: per denoiser call its latents
    (``x``), text conditioning (``text``), timestep (``t``) and output (``y``), and after each
    sampler step its latents (``after``), all as float32 on the CPU. For comparing two
    pipelines' runs from the same seed with `compare_traces`."""
    from .calibrate.behaviour import _steps_into
    from .distil import _denoiser, _latents_of, _outputs
    from .modular import is_modular
    from .seeding import float32_noise

    pipe = t.pipe
    model = t.modules[_denoiser(t)]
    calls, after = [], []

    def f32(v):
        return v.detach().float().cpu() if torch.is_tensor(v) else v

    def hook(m, a, kw, out):
        text = kw.get("encoder_hidden_states")
        ts = kw.get("timestep", a[1] if len(a) > 1 else None)  # SD's UNet takes it by position
        calls.append({"x": f32(_latents_of(a, kw)), "text": f32(text), "t": f32(ts),
                      "y": f32(next(iter(_outputs(out).values())))})  # fmt: skip

    h = model.register_forward_hook(hook, with_kwargs=True)
    kw = {"output": "latents"} if is_modular(pipe) else {"output_type": "latent"}
    try:
        with _steps_into(getattr(pipe, "scheduler", None), after), float32_noise():
            pipe(prompt=prompt, num_inference_steps=spec.behaviour_steps, height=spec.hw[0],
                 width=spec.hw[1], generator=torch.Generator().manual_seed(seed), **kw)  # fmt: skip
    finally:
        h.remove()
    steps = []
    for i, c in enumerate(calls):
        steps.append({**c, "after": after[i] if i < len(after) else None})
    return steps


def compare_traces(a: list[dict], b: list[dict]) -> list[dict]:
    """Per step of two traces: how far `b` is from `a` in each input and result, as the relative
    difference ||b - a|| / ||a|| (0: equal) and, for the text conditioning, per half of a guidance
    batch (unconditioned first, then conditioned). A step whose inputs agree and whose output does
    not is where the denoiser parts them; inputs that differ at step 0 point before it."""

    def rel(x, y):
        if x is None or y is None or not torch.is_tensor(x) or x.shape != y.shape:
            return None
        n = float(x.norm())
        return float((y - x).norm()) / n if n else float(y.norm())

    out = []
    for i, (p, q) in enumerate(zip(a, b, strict=False)):
        row = {"step": i, "timestep": rel(p["t"], q["t"]), "latents in": rel(p["x"], q["x"]),
               "output": rel(p["y"], q["y"]), "latents after": rel(p["after"], q["after"])}  # fmt: skip
        tp, tq = p["text"], q["text"]
        if (
            torch.is_tensor(tp)
            and torch.is_tensor(tq)
            and tp.shape == tq.shape
            and tp.shape[0] % 2 == 0
        ):
            h = tp.shape[0] // 2
            row["text unconditioned"], row["text conditioned"] = (
                rel(tp[:h], tq[:h]),
                rel(tp[h:], tq[h:]),
            )
        else:
            row["text"] = rel(tp, tq)
        out.append(row)
    return out


def first_departure(rows: list[dict], tol: float = 1e-3) -> str:
    """Where two traces (`compare_traces`) first part: the first step with any measure above
    `tol`, and the largest measure there (a 141 % noise difference, not a 0.1 % text one)."""
    for r in rows:
        over = {k: v for k, v in r.items() if k != "step" and isinstance(v, float) and v > tol}
        if over:
            k = max(over, key=over.get)
            return f"step {r['step']}: {k} {over[k]:.3g}"
    return f"none above {tol:.1%}"


@contextlib.contextmanager
def component_in(t, name: str, compute):
    """One component of a loaded pipeline (`t.modules[name]`) computed in `compute` precision for
    the duration, its outputs cast back to the precision it was loaded in."""
    m = t.modules[name]
    back = next(m.parameters()).dtype
    cls = m.__class__
    # pipelines take their working precision from a component's `dtype` (SD: the text encoder's):
    # keep reporting the loaded one, so that only this component's own computation changes
    m.__class__ = type(cls.__name__, (cls,), {"dtype": property(lambda self: back)})
    # casting rounds the weights for good: keep them, to put them back as they were
    kept = {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
    handles = _compute_in(m, compute, back)
    try:
        yield
    finally:
        for h in handles:
            h.remove()
        m.__class__ = cls
        m.to(back)
        with torch.no_grad():
            for k, v in m.state_dict().items():
                v.copy_(kept[k])


@contextlib.contextmanager
def latents_rounded(t, dtype):
    """The latents rounded to `dtype` after every sampler step, as a pipeline that keeps them in
    that precision would."""
    sch = t.pipe.scheduler
    step = sch.step
    own = vars(sch).get("step")  # an instance's own wrapper, if one is already in place

    def wrapped(*a, **k):
        out = step(*a, **k)
        if isinstance(out, tuple):
            return (out[0].to(dtype).to(out[0].dtype), *out[1:])
        out.prev_sample = out.prev_sample.to(dtype).to(out.prev_sample.dtype)
        return out

    sch.step = wrapped
    try:
        yield
    finally:
        if own is not None:
            sch.step = own
        else:
            del sch.step
