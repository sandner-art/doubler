"""L2, step 2: a short distillation of the inherited double against the original.

The original runs on inputs it produces itself, and the double learns to give the same outputs:

- **pipelines**: the original pipeline generates images for `PROMPTS` (8 steps); every call each
  component receives on the way (text encoders' token ids, the denoiser's latents, timesteps and
  text conditioning along the original's own trajectories) is recorded on the CPU and replayed
  to the original component and the double's. The double's denoiser gets the text conditioning
  cut to the channels its own text encoders produce (inherit.Widths: the same cut as its weights);
- **language models**: sequences sampled from the original (plus fixed sentences), with the KL
  divergence of the next-token distributions;
- **encoders**: procedural pictures (shifted, flipped, recoloured) and prompts.

The loss compares every output tensor and, where the model returns them, the hidden states of
the layers the double kept (layer ``j`` of the double against layer ``sel[j]`` of the original),
each on the channels the double kept, normalised by the original's variance. Nothing of the
original is written but the double's own weights.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from .calibrate.drive import PROMPTS, Spec
from .inherit import Widths, select, widths_of

log = logging.getLogger("doubler")

SUBJECTS = ("a lighthouse", "an old fisherman", "a bowl of ramen", "a tiny city with trains", "a red fox",
            "a glass teapot", "a mountain village", "a knight in armour", "a sailing ship", "a robot",
            "a cat on a windowsill", "a forest path", "a desert canyon", "a violin", "a space station",
            "a bicycle")  # fmt: skip
STYLES = ("photo, natural light", "oil painting", "isometric illustration", "pencil sketch", "watercolour",
          "studio product shot", "at night, neon lights", "low-poly 3D render")  # fmt: skip
SEEDS_TEXT = ("The", "In the beginning", "Water", "My favourite", "Scientists have", "Once upon a time",
              "The capital of", "To make bread,")  # fmt: skip
# conditioning a denoiser reads from text encoders: cut to the double's channels
COND = re.compile(r"encoder_hidden_states|pooled|text_embeds|prompt_embeds|context")
NOT_COND = re.compile(r"_ids$|mask|timestep|guidance|sample|^hidden_states$")


def prompts(n: int | Sequence[str], k: int = 1) -> list[str]:
    """`k * n` of doubler's own prompts (`n` a number), or the given prompts, `k` times over.

    Give your own to distil a double for a domain: it learns what the original does there
    (docs/method.md, section 5b: the trained shapes test bed)."""
    if not isinstance(n, int):
        return [str(x) for x in n] * k
    out = [f"{s}, {t}" for t in STYLES for s in SUBJECTS]
    return list(PROMPTS) + out[: max(0, k * n - len(PROMPTS))]


def _count(n: int | Sequence[str]) -> int:
    return n if isinstance(n, int) else len(n)


# --------------------------------------------------------------------------- tensors
def _map(x, fn, key=""):
    if torch.is_tensor(x):
        return fn(x, key)
    if isinstance(x, dict):
        return {k: _map(v, fn, k) for k, v in x.items()}
    if isinstance(x, tuple | list):
        return type(x)(_map(v, fn, key) for v in x)
    return x


def _cpu(x, key=""):
    return x.detach().to("cpu", copy=True)


def _to(device, dtype):
    def f(x, key=""):
        x = x.to(device)
        return x.to(dtype) if x.is_floating_point() else x

    return f


def _cut(W: Widths):
    """Text conditioning, cut to the channels the double's text encoders produce."""

    def f(x, key=""):
        if not x.is_floating_point() or x.ndim < 2 or not COND.search(key) or NOT_COND.search(key):
            return x
        n = x.shape[-1]
        m = W.target(n)
        if m is None or m >= n:
            return x
        idx, _ = W.pick(n, m)
        return x.index_select(-1, idx.to(x.device))

    return f


def _outputs(o) -> dict:
    """Named tensors of a module's output (ModelOutput, tuple or tensor), hidden states as a list."""
    if torch.is_tensor(o):
        return {"out": o}
    if hasattr(o, "to_tuple") or isinstance(o, dict):
        return {k: v for k, v in dict(o).items() if v is not None}
    if isinstance(o, tuple | list):
        return {f"out{i}": v for i, v in enumerate(o) if torch.is_tensor(v)}
    sample = getattr(o, "sample", None)
    return {"out": sample} if sample is not None else {}


def _restrict(t: torch.Tensor, s: torch.Tensor, W: Widths) -> torch.Tensor | None:
    """The original's tensor `t` on the double's entries (shape of `s`), or None."""
    if t.ndim != s.ndim:
        return None
    for d, (n, m) in enumerate(zip(t.shape, s.shape, strict=True)):
        if n != m:
            if m > n:
                return None
            idx, _ = W.pick(n, m)
            t = t.index_select(d, idx.to(t.device))
    return t


def _nmse(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Squared error relative to each channel's mean square in the original (channel: dim 1 of
    feature maps, the last dim otherwise), floored at 1 % of the median channel's. Language
    models' residual streams carry a few huge, nearly constant channels (max |x| ~ 16,000 in
    Qwen3); against one global variance they are all the loss sees and the small,
    prompt-dependent channels are lost (FLUX.2's first L2 double ignored its prompt); against
    their own variance, which is tiny, they dominate too. Relative to their size, a 1 % error is
    a 1 % error in every channel."""
    if t.ndim < 2:
        return F.mse_loss(s, t) / (t.pow(2).mean() + 1e-8)
    c = 1 if t.ndim == 4 else t.ndim - 1
    dims = [d for d in range(t.ndim) if d != c]
    ms = t.pow(2).mean(dim=dims, keepdim=True)
    floor = 0.01 * float(ms.flatten().median()) + 1e-8
    return ((s - t) ** 2 / ms.clamp_min(floor)).mean()


def _pairs(t_out, s_out, W: Widths, leading: bool = False, sels: list | None = None) -> list:
    """(name, original's tensor, double's tensor) for every output the two can be compared on:
    output tensors, and hidden states of the kept layers (the double's layer `j` against the
    original's `sel[j]`). The original's tensors are cut to the double's channels; logits are
    kept whole (same vocabulary)."""
    T, S = _outputs(t_out), _outputs(s_out)
    out = []
    for k, s in S.items():
        t = T.get(k)
        if t is None:
            continue
        pairs = []
        if isinstance(s, tuple | list) and isinstance(t, tuple | list):  # hidden states, attentions
            s = [x for x in s if torch.is_tensor(x)]
            t = [x for x in t if torch.is_tensor(x)]
            if not s or not t:
                continue
            if len(t) == len(s):
                idx = range(len(t))
            else:
                sel = next(
                    (x for x in sels or [] if len(x) == len(s) - 1 and max(x) < len(t) - 1), None
                )
                idx = [0] + [j + 1 for j in (sel or select(len(t) - 1, len(s) - 1, leading))]
            pairs = [(t[i], x) for i, x in zip(idx, s, strict=False)]
        elif torch.is_tensor(s) and torch.is_tensor(t):
            pairs = [(t, s)]
        for tt, ss in pairs:
            if not tt.is_floating_point():
                continue
            if not (k == "logits" and tt.shape == ss.shape):
                tt = _restrict(tt, ss, W)
                if tt is None:
                    continue
            out.append((k, tt.float(), ss.float()))
    return out


def match_loss(t_out, s_out, W: Widths, leading: bool = False,
               sels: list | None = None) -> tuple[torch.Tensor, int]:  # fmt: skip
    """Sum over output tensors (and kept hidden states) of the per-channel relative error, or KL
    for logits. `sels`: the layers inheritance kept, to pair the double's hidden states with."""
    total, n = None, 0
    for k, tt, ss in _pairs(t_out, s_out, W, leading, sels):
        if k == "logits" and tt.shape == ss.shape:
            loss = F.kl_div(F.log_softmax(ss, -1), F.log_softmax(tt, -1), log_target=True,
                            reduction="batchmean") / max(1, ss.shape[-2] if ss.ndim > 2 else 1)  # fmt: skip
        else:
            loss = _nmse(ss, tt)
        total = loss if total is None else total + loss
        n += 1
    return (total if total is not None else torch.zeros(())), n


def contrast_loss(t1, s1, t2, s2, W: Widths, leading: bool = False,
                  sels: list | None = None) -> tuple[torch.Tensor, int]:  # fmt: skip
    """How two calls differ, the double's against the original's: for every comparable output,
    the error of the double's difference relative to the original's difference.

    Two prompts on the same latents and timestep (a denoiser), or two prompts (a text encoder),
    differ by what the prompt changes, a small part of each output: the noise-prediction error
    can be low while that part is lost entirely (the first L2 doubles of SD 1.5, SDXL and FLUX.2
    ignored their prompt at a relative error of 0.28). This loss is that part, and nothing else."""
    total, n = None, 0
    a, b = _pairs(t1, s1, W, leading, sels), _pairs(t2, s2, W, leading, sels)
    for (ka, ta, sa), (kb, tb, sb) in zip(a, b, strict=False):
        if ka != kb or ka == "logits" or ta.shape != tb.shape or sa.shape != sb.shape:
            continue
        dt, ds = ta - tb, sa - sb
        ref = dt.pow(2).mean()
        if float(ref) <= 1e-12 * (float(ta.pow(2).mean()) + 1e-12):
            continue
        loss = (ds - dt).pow(2).mean() / ref
        total = loss if total is None else total + loss
        n += 1
    return (total if total is not None else torch.zeros(())), n


def _guided(args, kw: dict | None = None) -> int:
    """Half the batch of a classifier-free-guidance call (the latents twice: unconditioned, then
    conditioned), or 0. The latents are the first positional argument (UNets) or, for denoisers
    called with keywords only (FLUX, SD3 transformers), `hidden_states` or `sample`."""
    x = args[0] if isinstance(args, tuple | list) and args else None
    if x is None and kw:
        x = kw.get("hidden_states", kw.get("sample"))
    if not torch.is_tensor(x) or x.ndim < 2 or x.shape[0] < 2 or x.shape[0] % 2:
        return 0
    h = x.shape[0] // 2
    return h if torch.equal(x[:h], x[h:]) else 0


def _latents_of(args, kw: dict):
    x = args[0] if isinstance(args, tuple | list) and args else None
    if x is None and kw:
        x = kw.get("hidden_states", kw.get("sample"))
    return x if torch.is_tensor(x) else None


def _same(a, b) -> bool:
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (
            torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
        )
    return a == b


def guidance_pairs(calls: list) -> list[tuple[int, int]]:
    """Guidance run as separate calls, as diffusers' guiders do (FLUX.3 [klein] base's
    `ClassifierFreeGuidance`): consecutive calls with the same latents and timestep and other
    text conditioning, as ``(conditioned, unconditioned)`` index pairs.

    The unconditioned call of a pair is the one whose conditioning recurs in other pairs (the
    empty or negative prompt is the same for every prompt); where nothing recurs, the second, as
    diffusers' guiders order their passes (``pred_cond``, ``pred_uncond``)."""
    pairs, i = [], 0
    while i + 1 < len(calls):
        (a0, k0), (a1, k1) = calls[i], calls[i + 1]
        x0, x1 = _latents_of(a0, k0), _latents_of(a1, k1)
        if (
            x0 is not None
            and _same(x0, x1)
            and _same(k0.get("timestep"), k1.get("timestep"))
            and _swap(k0, k1) is not None
        ):
            pairs.append((i, i + 1))
            i += 2
        else:
            i += 1

    def recurs(j: int, own: tuple[int, int]) -> int:
        return sum(
            1 for p in pairs if p != own for q in p if _swap(calls[j][1], calls[q][1]) is None
        )

    out = []
    for p in pairs:
        c, u = p
        if recurs(c, p) > recurs(u, p):
            c, u = u, c
        out.append((c, u))
    return out


def guidance_loss(
    args,
    t_out,
    s_out,
    W: Widths,
    leading: bool = False,
    sels: list | None = None,
    kw: dict | None = None,
):
    """For a guidance call, the double's squared error on the guidance direction (conditioned
    minus unconditioned output) over the original's mean square, as a tensor (None for other
    calls): the scale of `floor.noise_floor`'s "guidance", where SD 1.5 keeps prompt agreement
    0.63 at 0.2 and 0.43 at 0.94."""
    h = _guided(args, kw)
    if not h:
        return None
    for _k, tt, ss in _pairs(t_out, s_out, W, leading, sels):
        if tt.ndim and tt.shape[0] == 2 * h and ss.shape == tt.shape:
            d, dt = ss[h:].float() - ss[:h].float(), tt[h:].float() - tt[:h].float()
            return ((d - dt) ** 2).mean() / (dt**2).mean().clamp_min(1e-12)
    return None


def _swap(kw: dict, other: dict) -> dict | None:
    """`kw` with its text conditioning taken from `other` (same shapes), or None if it has none."""
    out, swapped = dict(kw), False
    for k, v in kw.items():
        o = other.get(k)
        if isinstance(v, dict) and isinstance(o, dict):
            sub = _swap(v, o)
            if sub is not None:
                out[k], swapped = sub, True
        elif (
            torch.is_tensor(v)
            and torch.is_tensor(o)
            and COND.search(k)
            and not NOT_COND.search(k)
            and v.shape == o.shape
            and not torch.equal(v, o)
        ):
            out[k], swapped = o, True
    return out if swapped else None


BLOCK = re.compile(
    r"^(down_blocks|up_blocks)\.\d+$|^mid_block$|"
    r"^(transformer_blocks|single_transformer_blocks|joint_transformer_blocks|blocks)\.\d+$"
)


def block_pairs(t_mod, s_mod, sels: dict | None) -> list[tuple[str, str]]:
    """(double's block, original's block) of a denoiser: a UNet's levels (same names), a
    transformer's kept blocks (the double's `j` against the original's `sel[j]`)."""
    from transformers import PreTrainedModel

    if isinstance(s_mod, PreTrainedModel):  # encoders compare their hidden states already
        return []
    t_names = dict(t_mod.named_modules())
    out = []
    for name, _ in s_mod.named_modules():
        if not BLOCK.match(name):
            continue
        stack, _, j = name.rpartition(".")
        tname = f"{stack}.{sels[stack][int(j)]}" if j.isdigit() and stack in (sels or {}) else name
        if tname in t_names:
            out.append((name, tname))
    return out


class Taps:
    """Outputs of named blocks during one forward pass (tensors of tuples kept in order)."""

    def __init__(self, module, names: list[str]):
        mods = dict(module.named_modules())
        self.out: dict[str, list] = {}
        self.hs = [mods[n].register_forward_hook(self._hook(n)) for n in names if n in mods]

    def _hook(self, name):
        def h(mod, args, out):
            xs = out if isinstance(out, tuple | list) else (out,)
            ts = []
            for x in xs:
                if torch.is_tensor(x):
                    ts.append(x)
                elif isinstance(x, tuple | list):  # a UNet down block's residuals
                    continue
            self.out[name] = ts

        return h

    def close(self):
        for h in self.hs:
            h.remove()


def block_losses(tf: dict, sf: dict, pairs, W: Widths) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(original's block output cut to the double's channels, double's) for every block pair."""
    out = []
    for s_name, t_name in pairs:
        for tt, ss in zip(tf.get(t_name, []), sf.get(s_name, []), strict=False):
            if tt.is_floating_point() and ss.is_floating_point():
                r = _restrict(tt.float(), ss, W)
                if r is not None:
                    out.append((r, ss.float()))
    return out


def _same_shapes(a, b) -> bool:
    ta, tb = [], []
    _map(a, lambda x, k="": ta.append(tuple(x.shape)) or x)
    _map(b, lambda x, k="": tb.append(tuple(x.shape)) or x)
    return ta == tb


# --------------------------------------------------------------------------- data
class Recorder:
    """Calls (args, kwargs) a component receives, kept on the CPU."""

    def __init__(self, module, limit: int):
        self.calls, self.limit = [], limit
        self.h = module.register_forward_pre_hook(self.pre, with_kwargs=True)

    def pre(self, mod, args, kwargs):
        if len(self.calls) < self.limit:
            self.calls.append((_map(args, _cpu), _map(kwargs, _cpu)))

    def close(self):
        self.h.remove()


def _lm_calls(model, tok, device, n_seq: int, new: int, seed: int) -> list:
    from .calibrate.behaviour import TEXTS

    torch.manual_seed(seed)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    texts = list(TEXTS)
    starts = list(SEEDS_TEXT) + list(PROMPTS)
    per = max(1, n_seq // len(starts))
    for s in starts:
        x = tok(s, return_tensors="pt").to(device)
        y = model.generate(**x, do_sample=True, top_k=50, max_new_tokens=new, num_return_sequences=per,
                           pad_token_id=tok.pad_token_id)  # fmt: skip
        texts += tok.batch_decode(y, skip_special_tokens=True)
    tok.padding_side = "right"
    calls = []
    for i in range(0, len(texts), 8):
        enc = tok(
            texts[i : i + 8],
            padding=True,
            truncation=True,
            max_length=new + 16,
            return_tensors="pt",
        )
        calls.append(((), {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                           "output_hidden_states": True}))  # fmt: skip
    return calls


def _encoder_calls(m, tok, n: int | Sequence[str], seed: int) -> list:
    from .calibrate.behaviour import pictures
    from .calibrate.stats import _vision_only, is_dual

    g = torch.Generator().manual_seed(seed)
    calls = []
    vision = is_dual(m) or _vision_only(m)
    vis = getattr(m.config, "vision_config", None) or m.config
    size = getattr(vis, "image_size", 224)
    size = size[0] if isinstance(size, list | tuple) else size
    size = min(size, 224)  # DINOv2's config says 518; its position table interpolates
    base = pictures(size)
    texts = prompts(n, 8)
    for b in range(_count(n)):
        kw = {"output_hidden_states": True}
        if vision:
            px = base[torch.randint(0, len(base), (8,), generator=g)]
            px = torch.roll(
                px, (int(torch.randint(-size // 4, size // 4, (1,), generator=g)),) * 2, (-1, -2)
            )
            if b % 2:
                px = px.flip(-1)
            px = px * (0.6 + 0.8 * torch.rand(8, 3, 1, 1, generator=g)) + 0.2 * torch.randn(
                8, 3, 1, 1, generator=g
            )
            kw["pixel_values"] = px
        if tok is not None and not _vision_only(m):
            enc = tok([texts[(8 * b + i) % len(texts)] for i in range(8)], padding=True,
                      truncation=True, return_tensors="pt")  # fmt: skip
            kw["input_ids"], kw["attention_mask"] = enc["input_ids"], enc["attention_mask"]
        calls.append(((), kw))
    return calls


# --------------------------------------------------------------------------- training
def _train(
    name, t_mod, s_mod, calls, W, steps, lr, device, t_dtype, leading, log_, sels=None,
    contrast: float = 3.0, block_sels: dict | None = None, cond_W: Widths | None = None,
    blocks: bool = True, on_step=None, schedule: str = "cosine", guidance: float = 0.0,
) -> dict:  # fmt: skip
    s_mod.train()
    s_mod.requires_grad_(True)
    opt = torch.optim.AdamW(
        [p for p in s_mod.parameters() if p.is_floating_point()], lr=lr, weight_decay=0.0
    )
    sched = torch.optim.lr_scheduler.LambdaLR(  # "constant": checkpoints of a long run at one rate
        opt,
        lambda i: (
            min(1.0, (i + 1) / 20)
            * (1.0 if schedule == "constant" else 0.5 * (1 + math.cos(math.pi * i / steps)))
        ),
    )
    cut, to_t, to_s = _cut(cond_W or W), _to(device, t_dtype), _to(device, torch.float32)
    first = last = None
    t0 = time.time()
    from transformers import PreTrainedModel

    hidden = isinstance(s_mod, PreTrainedModel)  # its hidden states: the kept layers compared too
    lm = "CausalLM" in type(s_mod).__name__  # next-token KL: no contrast needed
    c_first = c_last = None

    pairs = block_pairs(t_mod, s_mod, block_sels) if blocks else []
    terms_first: dict = {}
    terms: dict = {}  # each part of the loss, smoothed: output, blocks, contrast of outputs, of blocks

    def note(k, v):
        v = float(v)
        terms_first.setdefault(k, v)
        terms[k] = v if k not in terms else 0.9 * terms[k] + 0.1 * v

    t_taps, s_taps = Taps(t_mod, [t for _, t in pairs]), Taps(s_mod, [s for s, _ in pairs])

    def run(args, kwargs):
        if hidden and kwargs.get("return_dict", True) is not False:
            kwargs = {**kwargs, "output_hidden_states": True}
        with torch.no_grad():
            t_out = t_mod(*_map(args, to_t), **_map(kwargs, to_t))
            tf = dict(t_taps.out)
        s_out = s_mod(*_map(_map(args, cut), to_s), **_map(_map(kwargs, cut), to_s))
        return t_out, s_out, block_losses(tf, dict(s_taps.out), pairs, W)

    for i in range(steps):
        args, kwargs = calls[i % len(calls)]
        t_out, s_out, feats = run(args, kwargs)
        loss, n = match_loss(t_out, s_out, W, leading, sels)
        if n == 0:
            return {"component": name, "skipped": "no comparable outputs"}
        loss = loss / n
        note("output", loss.detach())
        if not lm:
            gl = guidance_loss(args, t_out, s_out, W, leading, sels, kwargs)
            if gl is not None:
                note("guidance", gl.detach())
                if guidance:
                    loss = loss + guidance * gl
        if feats:  # every block of a denoiser, on the double's channels
            fl = sum(_nmse(ss, tt) for tt, ss in feats) / len(feats)
            note("blocks", fl.detach())
            loss = loss + fl
        if contrast and not lm and len(calls) > 1:
            j = (i * 7 + 1 + i // len(calls)) % len(calls)  # another call, varying with the epoch
            j = j if j != i % len(calls) else (j + 1) % len(calls)
            a2, k2 = calls[j]
            swapped = _swap(kwargs, k2)  # a denoiser: the same latents and timestep, another prompt
            if swapped is not None:
                a2, k2 = args, swapped
            if swapped is not None or _same_shapes((args, kwargs), (a2, k2)):
                t2, s2, feats2 = run(a2, k2)
                c, m = contrast_loss(t_out, s_out, t2, s2, W, leading, sels)
                if m:
                    note("contrast output", (c / m).detach())
                cb_sum, mb_sum = 0.0, 0
                for (ta, sa), (tb, sb) in zip(
                    feats, feats2, strict=False
                ):  # what the prompt changes, per block
                    if ta.shape == tb.shape and sa.shape == sb.shape:
                        cb, mb = contrast_loss(ta, sa, tb, sb, W)
                        c, m = c + cb, m + mb
                        cb_sum, mb_sum = cb_sum + float(cb.detach()), mb_sum + mb
                if mb_sum:
                    note("contrast blocks", cb_sum / mb_sum)
                if m:
                    c = c / m
                    loss = loss + contrast * c
                    cv = float(c.detach())
                    c_first = cv if c_first is None else c_first
                    c_last = cv if c_last is None else 0.9 * c_last + 0.1 * cv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s_mod.parameters(), 1.0)
        opt.step()
        sched.step()
        v = float(loss.detach())
        first = v if first is None else first
        last = v if last is None else 0.9 * last + 0.1 * v
        if on_step is not None:
            on_step(i + 1, {"loss": last, **terms})
    t_taps.close()
    s_taps.close()
    s_mod.eval()
    s_mod.requires_grad_(False)
    log_.info("L2: %s distilled: %d steps on %d calls, loss %.3g -> %.3g, contrast %s (%.0f s)", name or ".",
              steps, len(calls), first, last,
              f"{c_first:.3g} -> {c_last:.3g}" if c_first is not None else "-", time.time() - t0)  # fmt: skip
    return {"component": name or ".", "steps": steps, "calls": len(calls), "loss_first": first, "loss_last": last,
            "contrast_first": c_first, "contrast_last": c_last, "contrast": contrast, "lr": lr,
            "blocks": bool(pairs), "terms_first": terms_first, "terms_last": terms}  # fmt: skip


def _make_room(teacher, student, name, device) -> None:
    """Only what trains `name` on the GPU: the teacher's other components back to model offload
    (one called directly stays on the GPU until the pipeline's next component runs, and FLUX.2
    [klein]'s 8 GB transformer beside its 8 GB Qwen3 encoder ran a T4 out of memory), and the
    double's other components on the CPU (they are saved from there)."""
    import gc

    teacher.release()
    if str(device).startswith("cuda"):
        for other, m in student.modules.items():
            if other != name and hasattr(m, "to"):
                m.to("cpu")
        student.modules[name].to(device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def distil(double_dir, source, spec: Spec | None = None, steps: int | dict = 300, lr: float = 3e-4,
           device: str | None = None, dtype: str = "auto", offload: bool | str = False, n_prompts: int | Sequence[str] = 32,
           seed: int = 0, variant: str | None = None, contrast: float = 3.0, blocks: bool = True,
           checkpoints: Sequence[int] = (), schedule: str = "cosine", guidance: float = 0.0) -> list:  # fmt: skip
    """Distil a double (already inherited, inherit.py) from the original in `source` in place;
    `blocks=False` leaves out the denoiser's block features (outputs and their contrast only).

    `steps`: per component, a number or ``{component: steps, "*": the others}``. At each step in
    `checkpoints` the denoiser's training stops to save the whole double as it then is in
    ``_doubler/checkpoints/step-N`` (for a learning curve; `make` reports each)."""
    import json

    from .calibrate.fit import _save
    from .calibrate.stats import Target, _vision_only, is_dual

    double_dir = Path(double_dir)
    plan = json.loads((double_dir / "_doubler" / "plan.json").read_text())["plan"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = spec or Spec()
    t0 = time.time()
    torch.manual_seed(seed)
    teacher = Target(source, dtype=dtype, device=device, offload=offload, variant=variant)
    inh = double_dir / "_doubler" / "inheritance.json"
    inh = json.loads(inh.read_text()) if inh.is_file() else []
    layers = {c["component"]: list((c.get("layers") or {}).values()) for c in inh}
    stacks = {c["component"]: c.get("layers") or {} for c in inh}
    student = Target(double_dir, dtype="float32", device=device)
    from .inherit import _cfg

    configs = {
        n or ".": (_cfg(teacher.modules[n]), _cfg(m))
        for n, m in student.modules.items()
        if n in teacher.modules
    }
    W = widths_of(plan, configs)
    # the conditioning a denoiser reads is cut only as its text encoders are
    text = {k: v for k, v in configs.items() if k.startswith("text_encoder")}
    cond_W = widths_of(plan, text) if text else W
    taps = plan.get("taps") or {}
    out: list = []
    with torch.no_grad():
        if teacher.pipe is not None:
            recs = {
                n: Recorder(m, limit=4 * _count(n_prompts) * spec.behaviour_steps)
                for n, m in teacher.driven().items()
            }
            try:
                teacher.drive(Spec(prompts=tuple(prompts(n_prompts)), size=spec.size, height=spec.height, width=spec.width, steps=spec.behaviour_steps,
                                   seed=seed, images=spec.images))  # fmt: skip
            finally:
                for r in recs.values():
                    r.close()
            data = {n: r.calls for n, r in recs.items()}
        else:
            data = {}
            for n, m in teacher.driven().items():
                if "CausalLM" in type(m).__name__ and teacher.tokenizer is not None:
                    data[n] = _lm_calls(
                        m,
                        teacher.tokenizer,
                        device,
                        n_seq=16 * _count(n_prompts),
                        new=48,
                        seed=seed,
                    )
                elif is_dual(m) or _vision_only(m) or teacher.tokenizer is not None:
                    data[n] = _encoder_calls(m, teacher.tokenizer, n=n_prompts, seed=seed)
    log.info("L2: recorded the original's calls (%s) in %.0f s",
             ", ".join(f"{n or '.'}: {len(c)}" for n, c in data.items()), time.time() - t0)  # fmt: skip
    for n, calls in data.items():
        if n not in student.modules or not calls:
            out.append({"component": n or ".", "skipped": "no calls"})
            continue
        t_mod = teacher.modules[n]
        t_dtype = next(t_mod.parameters()).dtype
        k = n or "."
        n_steps = steps if isinstance(steps, int) else int(steps.get(k, steps.get("*", 300)))
        curve: list = []
        on_step = None
        if checkpoints and k in ("unet", "transformer"):
            on_step = _checkpointer(student, plan, double_dir, set(checkpoints), curve)
        _make_room(teacher, student, n, device)
        out.append(_train(n, t_mod, student.modules[n], calls, selected(W, double_dir, n), n_steps, lr, device, t_dtype,
                          k in taps, log, layers.get(k), contrast, stacks.get(k), cond_W, blocks, on_step,
                          schedule, guidance))  # fmt: skip
        s_mod = student.modules[n]
        s_mod.zero_grad(set_to_none=True)  # the gradients would stay on the GPU for the next component
        s_mod.requires_grad_(False)
        if curve:
            out[-1]["checkpoints"] = curve
    teacher.close()
    _save(student, plan, double_dir)
    log.info("L2: distilled in %.0f s", time.time() - t0)
    return out


# --------------------------------------------------------------------------- stage 2
def _take_cond(kw: dict, other: dict) -> dict:
    """`kw` with every text-conditioning tensor taken from `other`, whatever its width."""
    out = dict(kw)
    for k, v in kw.items():
        o = other.get(k)
        if isinstance(v, dict) and isinstance(o, dict):
            out[k] = _take_cond(v, o)
        elif (
            torch.is_tensor(v) and torch.is_tensor(o) and COND.search(k) and not NOT_COND.search(k)
        ):
            out[k] = o
    return out


def _checkpointer(student, plan: dict, double_dir: Path, at: set, curve: list):
    """A step callback that saves the whole double at the steps in `at` (distil checkpoints)."""
    import shutil

    from .calibrate.fit import _save

    def on_step(i: int, terms: dict) -> None:
        if i not in at:
            return
        ck = double_dir / "_doubler" / "checkpoints" / f"step-{i}"
        shutil.rmtree(ck, ignore_errors=True)
        shutil.copytree(
            double_dir,
            ck,
            ignore=lambda d, names: ["checkpoints"] if Path(d).name == "_doubler" else [],
        )
        _save(student, plan, ck, copy=True)
        curve.append(
            {
                "step": i,
                "path": str(ck.relative_to(double_dir)),
                **{k: float(v) for k, v in terms.items()},
            }
        )
        log.info("L2: checkpoint at step %d: %s", i, ck)

    return on_step


def selected(W: Widths, double_dir, name: str) -> Widths:
    """`W` with the channels `inherit` kept for component `name` (importance.py), if it chose."""
    import json
    from dataclasses import replace

    f = Path(double_dir) / "_doubler" / "selection.json"
    sel = (json.loads(f.read_text()) if f.is_file() else None) or {}
    c = sel.get(name or ".") or {}
    if not c.get("chosen") and not c.get("merged"):
        return W
    return replace(W, chosen={int(k): v for k, v in (c.get("chosen") or {}).items()},
                   merged={int(k): v for k, v in (c.get("merged") or {}).items()})  # fmt: skip


def _denoiser(target) -> str | None:
    from transformers import PreTrainedModel

    names = [n for n, m in target.driven().items() if not isinstance(m, PreTrainedModel)]
    return names[0] if len(names) == 1 else None


def refine(double_dir, source, spec: Spec | None = None, steps: int = 600, lr: float = 3e-4,
           device: str | None = None, dtype: str = "auto", offload: bool | str = False, n_prompts: int | Sequence[str] = 32,
           seed: int = 0, variant: str | None = None, contrast: float = 3.0) -> dict:  # fmt: skip
    """Stage 2 for pipelines: the double's denoiser learns on what its own pipeline feeds it.

    Stage 1 (`distil`) trains the denoiser on the original's text conditioning, cut to the
    double's channels; in use it gets its own text encoders' output, which can differ enough
    that the prompt is lost. Here the double's whole pipeline runs (its encoders, its latents
    along its own steps) and its calls are recorded; the original's denoiser gives the target
    for the same latents and timestep with the original's conditioning for the same prompt (the
    calls of both pipelines pair up in order: same prompts, seeds and steps). Only the denoiser
    learns: outputs, blocks and prompt contrast, as in stage 1."""
    import json

    from .calibrate.fit import _save
    from .calibrate.stats import Target
    from .inherit import _cfg

    double_dir = Path(double_dir)
    plan = json.loads((double_dir / "_doubler" / "plan.json").read_text())["plan"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = spec or Spec()
    t0 = time.time()
    torch.manual_seed(seed)
    teacher = Target(source, dtype=dtype, device=device, offload=offload, variant=variant)
    student = Target(double_dir, dtype="float32", device=device)
    if teacher.pipe is None or student.pipe is None:
        return {"skipped": "not a pipeline"}
    name = _denoiser(student)
    if name is None or name not in teacher.modules:
        return {"skipped": "no single denoiser"}
    configs = {
        n or ".": (_cfg(teacher.modules[n]), _cfg(m))
        for n, m in student.modules.items()
        if n in teacher.modules
    }
    W = selected(widths_of(plan, configs), double_dir, name)
    inh = double_dir / "_doubler" / "inheritance.json"
    stacks = {
        c["component"]: c.get("layers") or {}
        for c in (json.loads(inh.read_text()) if inh.is_file() else [])
    }
    run_spec = Spec(prompts=tuple(prompts(n_prompts)), size=spec.size, height=spec.height, width=spec.width, steps=spec.behaviour_steps, seed=seed,
                    images=spec.images)  # fmt: skip
    limit = 4 * _count(n_prompts) * spec.behaviour_steps
    calls = {}
    with torch.no_grad():
        for who, tgt in (("original", teacher), ("double", student)):
            rec = Recorder(tgt.modules[name], limit)
            try:
                tgt.drive(run_spec)
            finally:
                rec.close()
            calls[who] = rec.calls
    n = min(len(calls["original"]), len(calls["double"]))
    pairs_ = [(t, s) for t, s in zip(calls["original"][:n], calls["double"][:n], strict=True)
              if _take_cond(s[1], t[1]) is not None]  # fmt: skip
    log.info("L2 stage 2: %d calls of the double's pipeline paired with the original's (%.0f s)", len(pairs_),
             time.time() - t0)  # fmt: skip
    if not pairs_:
        return {"skipped": "no paired calls"}
    t_mod, s_mod = teacher.modules[name], student.modules[name]
    t_dtype = next(t_mod.parameters()).dtype
    to_t, to_s = _to(device, t_dtype), _to(device, torch.float32)
    blocks = block_pairs(t_mod, s_mod, stacks.get(name or "."))
    t_taps, s_taps = Taps(t_mod, [t for _, t in blocks]), Taps(s_mod, [s for s, _ in blocks])
    s_mod.train()
    s_mod.requires_grad_(True)
    opt = torch.optim.AdamW(
        [p for p in s_mod.parameters() if p.is_floating_point()], lr=lr, weight_decay=0.0
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 20) * 0.5 * (1 + math.cos(math.pi * i / steps))
    )

    def run(t_call, s_call):
        (s_args, s_kw), (_, t_kw) = s_call, t_call
        with torch.no_grad():
            t_out = t_mod(*_map(s_args, to_t), **_map(_take_cond(s_kw, t_kw), to_t))
            tf = dict(t_taps.out)
        s_out = s_mod(*_map(s_args, to_s), **_map(s_kw, to_s))
        return t_out, s_out, block_losses(tf, dict(s_taps.out), blocks, W)

    first = last = c_first = c_last = None
    for i in range(steps):
        t_call, s_call = pairs_[i % len(pairs_)]
        t_out, s_out, feats = run(t_call, s_call)
        loss, m = match_loss(t_out, s_out, W)
        if m == 0:
            break
        loss = loss / m
        if feats:
            loss = loss + sum(_nmse(ss, tt) for tt, ss in feats) / len(feats)
        if contrast and len(pairs_) > 1:
            j = (i * 7 + 1 + i // len(pairs_)) % len(pairs_)
            t_j, s_j = pairs_[j]
            # the same latents and timestep, another prompt's conditioning: the double's own
            # for the double, the original's for the original
            t2, s2, feats2 = run(
                (None, _take_cond(t_call[1], t_j[1])), (s_call[0], _take_cond(s_call[1], s_j[1]))
            )
            c, k = contrast_loss(t_out, s_out, t2, s2, W)
            for (ta, sa), (tb, sb) in zip(feats, feats2, strict=False):
                if ta.shape == tb.shape and sa.shape == sb.shape:
                    cb, kb = contrast_loss(ta, sa, tb, sb, W)
                    c, k = c + cb, k + kb
            if k:
                c = c / k
                loss = loss + contrast * c
                cv = float(c.detach())
                c_first = cv if c_first is None else c_first
                c_last = cv if c_last is None else 0.9 * c_last + 0.1 * cv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s_mod.parameters(), 1.0)
        opt.step()
        sched.step()
        v = float(loss.detach())
        first = v if first is None else first
        last = v if last is None else 0.9 * last + 0.1 * v
    t_taps.close()
    s_taps.close()
    s_mod.eval()
    s_mod.requires_grad_(False)
    teacher.close()
    _save(student, plan, double_dir)
    log.info("L2 stage 2: %s refined: %d steps on %d calls, loss %.3g -> %.3g, contrast %s (%.0f s)", name, steps,
             len(pairs_), first or 0, last or 0, f"{c_first:.3g} -> {c_last:.3g}" if c_first is not None else "-",
             time.time() - t0)  # fmt: skip
    return {"component": name, "steps": steps, "calls": len(pairs_), "loss_first": first, "loss_last": last,
            "contrast_first": c_first, "contrast_last": c_last, "contrast": contrast, "lr": lr}  # fmt: skip


def behaviour_score(report: dict) -> float | None:
    """One number for how a pipeline double behaves like its original, higher is better: prompt
    agreement (cosine) plus how near 1x its prompt spread and CFG response are (each at most 1;
    3 at best). None without behaviour checks."""
    import re as _re

    parts = []
    for c in report.get("checks", []):
        if c["id"] == "behaviour.agreement" and "final latents" in c["detail"]:
            m = _re.search(r"cosine (-?[0-9.]+)", c["detail"])
            if m:
                parts.append(float(m[1]))
        if c["id"] in ("behaviour.prompt", "behaviour.cfg"):
            m = _re.search(r"\(original [0-9.e+-]+, ([0-9.]+)x", c["detail"])
            if m and float(m[1]) > 0:
                r = float(m[1])
                parts.append(min(r, 1 / r))
    return sum(parts) if parts else None


def needs_refining(report: dict, agreement: float = 0.2, prompt: float = 0.25) -> str | None:
    """Why an L2 double of a pipeline should get stage 2 (`refine`), or None: its prompt effects
    do not agree with the original's, or its prompts move its output too little."""
    import re as _re

    why = []
    for c in report["checks"]:
        if c["id"] == "behaviour.agreement" and "final latents" in c["detail"]:
            m = _re.search(r"cosine (-?[0-9.]+)", c["detail"])
            if m and float(m[1]) < agreement:
                why.append(f"prompt agreement {float(m[1]):.2f} < {agreement}")
        if c["id"] == "behaviour.prompt":
            m = _re.search(r"\(original [0-9.e+-]+, ([0-9.]+)x", c["detail"])
            if m and float(m[1]) < prompt:
                why.append(f"prompt spread {float(m[1]):.2f}x < {prompt}x")
    return "; ".join(why) or None
