"""Finding what to measure and what to scale in any model, by structure and names.

- **Stacks**: lists of repeated blocks (``model.layers``, ``encoder.block``,
  ``transformer_blocks``, ``single_transformer_blocks``...). A UNet's stack is its resolution
  levels in call order: down blocks, the mid block, up blocks.
- **Writers**: the modules inside a block whose output is added to the residual stream
  (attention and MLP output projections, a ResNet's second conv). Scaling them scales the
  block's contribution to the stream.
- **Streams**: joint blocks (FLUX, SD3, Qwen-Image) carry an image stream ``x`` and a text
  stream ``c``; writers whose names say ``context``, ``add_out`` or ``txt`` write ``c``.
- **Embedders**: the modules that produce a stack's input (token and position embeddings,
  patch and latent embedders, the context embedder).
- **Final**: the module that sets a model's output scale (an LM's final norm, a denoiser's
  ``proj_out`` / ``conv_out``).
"""

from __future__ import annotations

import re

import torch

WRITER = re.compile(
    r"(^|\.)(o_proj|out_proj|down_proj|fc2|o|wo|to_out(\.0)?|to_add_out|linear_out|proj_out|c_proj"
    r"|dense_4h_to_h|conv2|conv_shortcut|(down|up)samplers\.0\.conv|net\.2|mlp\.2|output\.dense)$"
)
CONTEXT = re.compile(r"(add_out|context|txt)")
EMBEDDER = re.compile(
    r"(^|\.)(embed_tokens|token_embedding|position_embedding|word_embeddings|shared|wte|wpe"
    r"|x_embedder|x_embedders\.\w+|img_in|conv_in|context_embedder|txt_in|patch_embed(\.proj)?"
    r"|patch_embedding|pos_embed\.proj|patch_embeddings\.projection)$"
)
FINAL_NORM = re.compile(
    r"(^|\.)(norm|final_layer_norm|final_layernorm|ln_f|post_layernorm|layernorm)$"
)
FINAL_OUT = re.compile(r"^(proj_out|conv_out|norm_out\.linear|final_layer\.linear)$")
STACK_SKIP = re.compile(r"(deepstack_merger|downsamplers|upsamplers|mode_blocks\.image_cond)")
PARAM_TYPES = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Embedding,
               torch.nn.LayerNorm, torch.nn.GroupNorm)  # fmt: skip


def is_unet(model) -> bool:
    return all(hasattr(model, a) for a in ("down_blocks", "up_blocks", "conv_in", "conv_out"))


def find_stacks(model) -> dict[str, list[torch.nn.Module]]:
    if is_unet(model):
        units = list(model.down_blocks)
        if getattr(model, "mid_block", None) is not None:
            units.append(model.mid_block)
        return {"levels": units + list(model.up_blocks)}
    found: dict[str, list] = {}
    for name, mod in model.named_modules():
        if (
            not isinstance(mod, torch.nn.ModuleList)
            or not len(mod)
            or len({type(x) for x in mod}) != 1
        ):
            continue
        if STACK_SKIP.search(name) or any(name.startswith(f + ".") for f in found):
            continue
        if writers(mod[0]):
            found[name] = list(mod)
    return found


def writers(block) -> dict[str, list[torch.nn.Module]]:
    """Residual writers of a block, by stream ('x' image/main, 'c' context)."""
    out: dict[str, list] = {"x": [], "c": []}
    for n, m in block.named_modules():
        if (
            n
            and WRITER.search(n)
            and isinstance(m, PARAM_TYPES)
            and getattr(m, "weight", None) is not None
        ):
            out["c" if CONTEXT.search(n) else "x"].append(m)
    return {k: v for k, v in out.items() if v}


def embedders(model, stack_name: str, stacks: dict) -> dict[str, list[torch.nn.Module]]:
    """Modules producing a stack's input: under the stack's parent, outside every stack."""
    if is_unet(model):
        return {"x": [model.conv_in]}
    inside = tuple(f"{s}." for s in stacks)
    scope = stack_name
    while scope:
        # the stack's parent first, then up one level at a time: DINOv2's and CLIP's embeddings
        # sit beside the `encoder` holding the stack; a dual tower stops at its own tower
        scope = scope.rsplit(".", 1)[0] if "." in scope else ""
        out: dict[str, list] = {"x": [], "c": []}
        for n, m in model.named_modules():
            if not n or n.startswith(inside) or (scope and not n.startswith(scope + ".")):
                continue
            rel = n[len(scope) + 1 :] if scope else n
            if EMBEDDER.search(rel) and getattr(m, "weight", None) is not None:
                # a context embedder writes the text stream; positional tables follow their stream
                out["c" if CONTEXT.search(rel) else "x"].append(m)
        if any(out.values()):
            return {k: v for k, v in out.items() if v}
    return {}


def final_module(model, stacks: dict) -> torch.nn.Module | None:
    """The module that sets the output scale: for transformers models, the first final norm
    registered after the (text) stack; for diffusers denoisers, proj_out / conv_out."""
    if _is_diffusers(model):
        for n, m in model.named_modules():
            if FINAL_OUT.match(n) and getattr(m, "weight", None) is not None:
                return m
        return None
    text = [s for s in stacks if not re.search(r"visual|vision", s)]
    if not text:
        return None
    stack = text[-1]
    seen = False
    for n, m in model.named_modules():
        if n == stack or n.startswith(stack + "."):
            seen = True
            continue
        if (
            seen
            and FINAL_NORM.search(n)
            and getattr(m, "weight", None) is not None
            and not any(n.startswith(s + ".") for s in stacks)
        ):
            return m
    return None


def _is_diffusers(model) -> bool:
    return type(model).__module__.startswith("diffusers")


# --------------------------------------------------------------------------- measuring
def tensors(x) -> list[torch.Tensor]:
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, tuple | list):
        return [t for t in x[:2] if torch.is_tensor(t) and t.is_floating_point()]
    return []


def stream_outputs(out, shapes: dict) -> list[tuple[str, torch.Tensor]]:
    """A block's outputs by stream: an output with the shape of an input belongs to that
    input's stream; else the first output is the main stream ('x', e.g. after a UNet level
    downsamples) and the rest (T5's position bias) are not streams."""
    outs = tensors(out)
    if (
        len(outs) == 2
        and tuple(outs[0].shape) == tuple(outs[1].shape)
        and len(set(shapes.values())) == 2
    ):
        return list(zip("xc", outs, strict=True))
    res = []
    for i, t in enumerate(outs):
        key = shapes.get(tuple(t.shape))
        if key is None and i == 0:
            key = "x"
        if key is not None and key not in {k for k, _ in res}:
            res.append((key, t))
    return res


def rms(t: torch.Tensor) -> float:
    return float(t.detach().float().pow(2).mean().sqrt())


def primary_output(out) -> torch.Tensor | None:
    for key in (
        "sample",
        "logits",
        "last_hidden_state",
        "image_embeds",
        "text_embeds",
        "pooler_output",
    ):
        v = getattr(out, key, None)
        if torch.is_tensor(v):
            return v
    if torch.is_tensor(out):
        return out
    if isinstance(out, tuple | list) and out and torch.is_tensor(out[0]):
        return out[0]
    return None


class Stop(Exception):
    """Raised by a hook to end a forward pass early."""


class Recorder:
    """Per-block output RMS and max |x| of every stack, per stream, averaged over calls."""

    def __init__(self, model):
        self.model = model
        self.stacks = find_stacks(model)
        self.handles = []
        self.sum: dict = {}
        self.cnt: dict = {}
        self.inputs: dict = {}
        self.order: list[str] = []
        self._shapes: dict = {}

    def __enter__(self):
        for sname, blocks in self.stacks.items():
            self.handles.append(
                blocks[0].register_forward_pre_hook(self._pre(sname), with_kwargs=True)
            )
            for j, b in enumerate(blocks):
                self.handles.append(b.register_forward_hook(self._post(sname, j)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _pre(self, sname):
        def hook(mod, args, kwargs):
            if sname not in self.order:
                self.order.append(sname)
            x = args[0] if args and torch.is_tensor(args[0]) else kwargs.get("hidden_states")
            c = kwargs.get("encoder_hidden_states")
            shapes = {}
            for key, t in (("x", x), ("c", c)):
                if torch.is_tensor(t) and t.is_floating_point():
                    self._acc(("in", sname, key), rms(t), float(t.detach().abs().max()))
                    shapes[tuple(t.shape)] = key
            self._shapes[sname] = shapes

        return hook

    def _post(self, sname, j):
        def hook(mod, args, out):
            for key, t in stream_outputs(out, self._shapes.get(sname, {})):
                self._acc(("out", sname, j, key), rms(t), float(t.detach().abs().max()))

        return hook

    def _acc(self, key, r, m):
        s = self.sum.setdefault(key, [0.0, 0.0])
        s[0] += r
        s[1] = max(s[1], m)
        self.cnt[key] = self.cnt.get(key, 0) + 1

    def profile(self) -> dict:
        prof = {}
        for sname, blocks in self.stacks.items():
            entry = {"n": len(blocks), "in": {}, "blocks": [{} for _ in blocks]}
            for key, (s, m) in self.sum.items():
                if key[1] != sname:
                    continue
                val = {"rms": s / self.cnt[key], "max": m}
                if key[0] == "in":
                    entry["in"][key[2]] = val
                else:
                    entry["blocks"][key[2]][key[3]] = val
            if any(entry["blocks"]):
                entry["order"] = self.order.index(sname) if sname in self.order else 0
                prof[sname] = entry
        return prof


class Capture:
    """Record the calls (args, kwargs) a component receives, to replay them."""

    def __init__(self, module, limit: int = 16):
        self.module, self.limit, self.calls, self.outputs = module, limit, [], []
        self.handle = None

    def __enter__(self):
        def pre(mod, args, kwargs):
            if len(self.calls) < self.limit:
                self.calls.append((_detach(args), _detach(kwargs)))

        self.handle = self.module.register_forward_pre_hook(pre, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def _detach(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: _detach(v) for k, v in x.items()}
    if isinstance(x, tuple | list):
        return type(x)(_detach(v) for v in x)
    return x
