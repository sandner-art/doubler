"""Running a model the way an app does, on fixed calibration inputs.

The same driver runs the original (to collect statistics) and the double (to calibrate it and
to measure it in the report), so both see the same prompts, seeds, sizes and step counts.
Diffusers pipelines run end to end (latents out; the VAE is measured on its own, on
procedural images); transformers models run on the tokenized prompts and/or images.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass, field

import torch

from .probe import Capture, Recorder, primary_output, rms

PROMPTS = (
    "a lighthouse on a rocky coast at sunset, dramatic clouds",
    "portrait photo of an old fisherman, natural light, 85mm",
    "a bowl of ramen on a wooden table, top-down view",
    "an isometric illustration of a tiny city with trains",
)


@dataclass
class Spec:
    prompts: tuple[str, ...] = PROMPTS
    size: int = 256
    steps: int = 4
    seed: int = 0
    images: int = 4
    behaviour_steps: int = 8  # the behaviour run (settling needs more than the 4 above)
    extra: dict = field(default_factory=dict)
    height: int | None = None  # pipelines' picture size, when not `size` square
    width: int | None = None

    @property
    def hw(self) -> tuple[int, int]:
        """(height, width) of a pipeline's pictures: `height` and `width`, else `size`."""
        return (self.height or self.size, self.width or self.size)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prompts"] = list(self.prompts)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Spec:
        d = dict(d)
        d["prompts"] = tuple(d.get("prompts", PROMPTS))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def images(n: int, size: int) -> torch.Tensor:
    """Deterministic test pictures in [-1, 1]: gradients, stripes, a disc, colour blocks."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    pats = [
        torch.stack([x, y, -x * y]),
        torch.stack(
            [
                torch.sin(8 * math.pi * x),
                torch.cos(6 * math.pi * y),
                torch.sin(4 * math.pi * (x + y)),
            ]
        ),
        torch.stack(
            [(x**2 + y**2 < 0.4).float() * 2 - 1, 0.3 * x, (x**2 + y**2 < 0.15).float() - 0.5]
        ),
        torch.stack([torch.sign(x) * 0.8, torch.sign(y) * 0.6, torch.sign(x * y) * 0.4]),
    ]
    return torch.stack([pats[i % len(pats)] for i in range(n)]).clamp(-1, 1)


class Outputs:
    """Output scale of a component (RMS; std of logits), averaged over calls."""

    def __init__(self, module, name):
        self.module, self.name, self.vals, self.handle = module, name, [], None

    def __enter__(self):
        def hook(mod, args, out):
            t = primary_output(out)
            if t is not None and t.is_floating_point():
                logits = getattr(out, "logits", None) is t
                self.vals.append(float(t.detach().float().std()) if logits else rms(t))

        self.handle = self.module.register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def result(self) -> dict | None:
        if not self.vals:
            return None
        return {"scale": sum(self.vals) / len(self.vals), "calls": len(self.vals)}


def run_pipeline(pipe, spec: Spec) -> None:
    from ..modular import is_modular

    from ..seeding import float32_noise

    out = {"output": "latents"} if is_modular(pipe) else {"output_type": "latent"}
    for i, prompt in enumerate(spec.prompts):
        with float32_noise():
            pipe(prompt=prompt, num_inference_steps=spec.steps, height=spec.hw[0], width=spec.hw[1],
                 generator=torch.Generator().manual_seed(spec.seed + i), **out)  # fmt: skip


def run_text(model, tokenizer, spec: Spec, device) -> None:
    enc = tokenizer(list(spec.prompts), padding=True, truncation=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    if hasattr(model, "get_text_features") and hasattr(model, "get_image_features"):
        model.get_text_features(**enc)
        return
    model(**enc)


def run_vision(model, spec: Spec, size: int, channels: int, device, dtype) -> None:
    px = images(spec.images, size)
    if channels != 3:
        px = px[:, :1].repeat(1, channels, 1, 1)
    px = px.to(device, dtype)
    if hasattr(model, "get_image_features"):
        model.get_image_features(pixel_values=px)
    else:
        model(pixel_values=px)


def vae_stats(vae, spec: Spec, device, dtype) -> dict:
    """Per-channel mean / std of the latent means of procedural images, and the RMS of their
    reconstruction."""
    x = images(spec.images, spec.size).to(device, dtype)
    video = _is_video_vae(vae)
    if video:
        x = x.unsqueeze(2)
    with torch.no_grad():
        dist = vae.encode(x).latent_dist
        z = dist.mean
        dims = [d for d in range(z.ndim) if d != 1]
        mean = z.float().mean(dim=dims)
        std = z.float().std(dim=dims)
        rec = vae.decode(z).sample
    return {"latent_mean": mean.tolist(), "latent_std": std.tolist(), "decode_rms": rms(rec),
            "latent_channels": int(z.shape[1])}  # fmt: skip


def _is_video_vae(vae) -> bool:
    conv = getattr(getattr(vae, "encoder", None), "conv_in", None)
    w = getattr(conv, "weight", None)
    return w is not None and w.ndim == 5


@contextlib.contextmanager
def recording(modules: dict, record: bool = True, capture: dict | None = None):
    """Enter Recorders/Outputs for `modules` (name -> module) and Captures for `capture`."""
    with contextlib.ExitStack() as st:
        recs = {n: st.enter_context(Recorder(m)) for n, m in modules.items()} if record else {}
        outs = {n: st.enter_context(Outputs(m, n)) for n, m in modules.items()} if record else {}
        caps = {n: st.enter_context(Capture(m)) for n, m in (capture or {}).items()}
        yield recs, outs, caps
