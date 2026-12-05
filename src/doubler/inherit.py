"""L2, step 1: the double starts from the original's weights.

Every parameter of the double is a slice of the original parameter it corresponds to:

- **depth**: where a stack of layers is shorter, layer ``j`` of the double is layer ``sel[j]`` of
  the original, ``sel`` evenly spaced with the first and the last layer kept (deep middle layers
  change the residual stream least). Stacks a pipeline reads by index (FLUX.2's text encoder
  layers 9, 18, 27) keep their leading layers, so the indices still mean the same layers.
- **width**: a dimension of original size ``n`` and double size ``n'`` keeps
  ``{s * w + j : s < n / w, j < w'}`` for the width pair ``(w, w')`` of a config field it is made
  of: leading channels for a plain width (``n = w``), the leading channels of each part of a fused
  weight (``n = 3w`` for q, k and v; ``9w`` for FLUX.2's fused attention-and-MLP projection, whose
  output projection reads ``4w``, the same pattern). A width the pipeline wires from other
  components (SDXL's 2048 = 768 + 1280 of two text encoders; FLUX.2's 7680 = three layers of a
  2560-wide encoder) is cut part by part, so the channels the double's encoders still produce are
  the channels its denoiser reads. Head counts are cut whole heads (``r = 0``: head sizes, and
  with them RoPE, are kept at L2).

The same rule gives the channels of the original a double's output corresponds to (`kept`), which
distillation (distil.py) uses as targets. Parameters without a counterpart keep their random
initialisation and are listed.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

log = logging.getLogger("doubler")

# counts of layers, groups or positions: no channel widths
NOT_WIDTH = re.compile(
    r"(^|\.)(num_hidden_layers|num_layers|num_single_layers|n_layer|n_layers|depth|encoder_layers|"
    r"decoder_layers|layers_per_block|max_window_layers|norm_num_groups|num_groups|"
    r"max_position_embeddings|vocab_size|sample_size|layer_types)$"
)
HEAD_COUNT = (
    "num_attention_heads",
    "num_heads",
    "n_head",
    "num_key_value_heads",
    "encoder_attention_heads",
)
HEAD_SIZE = ("head_dim", "attention_head_dim", "d_kv", "kv_channels")


def _cfg(model) -> dict:
    c = model.config
    return dict(c) if isinstance(c, dict) else c.to_dict()


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


@dataclass
class Widths:
    """Width pairs (original, double) of every component, and the composite (wired) ones."""

    pairs: set = field(default_factory=set)
    composite: dict = field(default_factory=dict)  # (n, n') -> [(w, w', factor), ...] in order

    def add_configs(self, orig: dict, dbl: dict) -> None:
        fo, fd = _flat(orig), _flat(dbl)
        for k, a in fo.items():
            b = fd.get(k)
            if NOT_WIDTH.search(k) or isinstance(a, bool) or isinstance(b, bool):
                continue
            if isinstance(a, int) and isinstance(b, int) and 0 < b < a:
                self.pairs.add((a, b))
            elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
                self.pairs |= {(x, y) for x, y in zip(a, b, strict=True)
                               if isinstance(x, int) and isinstance(y, int) and 0 < y < x}  # fmt: skip
        # heads x head size, per config level: q/k/v widths when hidden != heads * head size
        for pre in {k.rsplit(".", 1)[0] + "." if "." in k else "" for k in fo}:
            size = next((pre + s for s in HEAD_SIZE if isinstance(fo.get(pre + s), int)), None)
            if size is None or not isinstance(fd.get(size), int):
                continue
            for cnt in HEAD_COUNT:
                a, b = fo.get(pre + cnt), fd.get(pre + cnt)
                if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool):
                    p = (a * fo[size], b * fd[size])
                    if 0 < p[1] < p[0]:
                        self.pairs.add(p)

    def target(self, n: int) -> int | None:
        """The double's size of a conditioning tensor the original's text encoders made, of size
        `n`: a wired width (cross_attention_dim...) or one of the encoders' own (a pooled
        projection); None when the double reads it whole. Build these Widths from the text
        encoders only (`distil`): a width that merely divides `n`, or another component's equal
        width (SD 1.5's safety checker), is no reason to cut an uncut encoder's output."""
        for a, b in self.composite:
            if a == n:
                return b
        exact = [w2 for w, w2 in self.pairs if w == n]
        return max(exact) if exact else None

    def pick(self, n: int, m: int) -> tuple[torch.Tensor, str]:
        """Indices of the original's ``n`` entries a double's ``m`` correspond to, and how."""
        if m >= n:
            return torch.arange(n), "kept"
        if (n, m) in self.composite:
            idx, off = [], 0
            for w, w2, f in self.composite[(n, m)]:
                idx.append(off + _strided(f * w, w, w2))
                off += f * w
            return torch.cat(idx), "wired"
        best = None
        for w, w2 in self.pairs:
            if n % w == 0 and m % w2 == 0 and n // w == m // w2 and (best is None or w > best[0]):
                best = (w, w2)
        if best is None:
            return torch.arange(m), "leading (no width pair)"
        return _strided(n, *best), "width" if best[0] == n else f"{n // best[0]} parts"


def _strided(n: int, w: int, w2: int) -> torch.Tensor:
    return (torch.arange(n // w)[:, None] * w + torch.arange(w2)[None]).flatten()


def widths_of(plan: dict, configs: dict[str, tuple[dict, dict]]) -> Widths:
    """Width pairs of all components; wired fields (plan changes with `terms`) as composites."""
    from .layout import Component
    from .rules import rule_for

    W = Widths()
    for o, d in configs.values():
        W.add_configs(o, d)
    dims = {}
    for name, (o, d) in configs.items():
        c = plan["components"][name]
        comp = Component(
            "" if name == "." else name, c["library"], c["class"], c.get("subfolder") or "", "model"
        )
        rule = rule_for(comp)
        try:
            dims[name] = (rule.dims(o, c["class"]), rule.dims(d, c["class"]))
        except Exception:  # noqa: BLE001 - a component without stack dims
            dims[name] = ({}, {})
    for name, c in plan["components"].items():
        for ch in c["changes"]:
            terms = ch.get("terms")
            if not terms or not isinstance(ch["original"], int):
                continue
            parts = []
            for comp, attr, f in terms:
                if comp == "@self":
                    if name not in configs:  # widths of the text encoders alone (distil)
                        parts = None
                        break
                    o, d = configs[name]
                    a, b = _flat(o).get(attr), _flat(d).get(attr)
                else:
                    a, b = (
                        dims.get(comp, ({}, {}))[0].get(attr),
                        dims.get(comp, ({}, {}))[1].get(attr),
                    )
                if not isinstance(a, int) or not isinstance(b, int):
                    parts = None
                    break
                parts.append((a, b, f))
            if (
                parts
                and sum(a * f for a, _, f in parts) == ch["original"]
                and sum(b * f for _, b, f in parts) == ch["double"]
            ):
                W.composite[(ch["original"], ch["double"])] = parts
    return W


# --------------------------------------------------------------------------- depth
JUMP = 1.0  # log2 of a block's RMS change that makes it a block to keep (2x up or down)


def select(n: int, m: int, leading: bool = False, scores: list[float] | None = None) -> list[int]:
    """Which of `n` layers the double's `m` are. First and last kept; with `scores` (each block's
    |log2| change of the residual stream's RMS, from the original's statistics) the blocks that
    change it most (> 2x: Qwen3's third layer, which makes its massive activation) come next;
    the rest evenly spaced."""
    if m >= n:
        return list(range(n))
    if leading:
        return list(range(m))
    if m == 1:
        return [0]
    keep = {0, n - 1}
    if scores is not None and len(scores) == n:
        for i in sorted(range(1, n - 1), key=lambda i: -scores[i]):
            if len(keep) >= m or scores[i] < JUMP:
                break
            keep.add(i)
    k = m - len(keep)
    for i in range(k):  # the rest evenly spaced between first and last
        t = round((i + 1) * (n - 1) / (k + 1))
        free = [j for j in range(n) if j not in keep]
        keep.add(min(free, key=lambda j: (abs(j - t), j)))
    return sorted(keep)


def block_scores(stats_entry: dict | None) -> dict[str, list[float]]:
    """Per stack (module path), each block's |log2| change of the residual stream's RMS."""
    out = {}
    for path, st in ((stats_entry or {}).get("stacks") or {}).items():
        prev = st.get("in") or {}
        sc = []
        for b in st["blocks"]:
            v = 0.0
            for k, x in b.items():
                a = (prev.get(k) or {}).get("rms")
                if (
                    a
                    and x.get("rms")
                    and a > 0
                    and x["rms"] > 0
                    and math.isfinite(a)
                    and math.isfinite(x["rms"])
                ):
                    v = max(v, abs(math.log2(x["rms"] / a)))
            sc.append(v)
            prev = b
        out[path] = sc
    return out


def module_map(orig: nn.Module, dbl: nn.Module, leading: bool = False,
               scores: dict[str, list[float]] | None = None) -> tuple[dict[str, str], dict[str, list[int]]]:  # fmt: skip
    """Double module path -> original module path, layers of shorter stacks selected; and the
    selection of each shortened stack (original path -> layers kept)."""
    out, sels = {"": ""}, {}

    def walk(o, d, op, dp):
        listy = isinstance(d, nn.ModuleList | nn.Sequential) and isinstance(
            o, nn.ModuleList | nn.Sequential
        )
        sel = select(len(o), len(d), leading, (scores or {}).get(op.rstrip("."))) if listy else None
        if listy and len(o) != len(d):
            sels[op.rstrip(".")] = sel
        for name, child in d.named_children():
            if listy and name.isdigit() and int(name) < len(sel):
                oname = str(sel[int(name)])
            else:
                oname = name
            ochild = o._modules.get(oname) if hasattr(o, "_modules") else None
            if ochild is None:
                continue
            dpath, opath = f"{dp}{name}", f"{op}{oname}"
            out[dpath] = opath
            walk(ochild, child, opath + ".", dpath + ".")

    walk(orig, dbl, "", "")
    return out, sels


# --------------------------------------------------------------------------- weights
def inherit_module(orig: nn.Module, dbl: nn.Module, W: Widths, leading: bool = False,
                   scores: dict[str, list[float]] | None = None) -> dict:  # fmt: skip
    """Copy slices of `orig`'s parameters and buffers into `dbl` in place."""
    mm, sels = module_map(orig, dbl, leading, scores)
    osd = dict(orig.state_dict())
    info = {"copied": 0, "sliced": 0, "unmatched": [], "how": {}, "layers": sels}
    with torch.no_grad():
        for name, t in dbl.state_dict().items():
            mod, _, leaf = name.rpartition(".")
            oname = None if mod not in mm else (f"{mm[mod]}.{leaf}" if mm[mod] else leaf)
            src = osd.get(oname) if oname is not None else None
            if src is None or src.ndim != t.ndim:
                info["unmatched"].append(name)
                continue
            for dim, (n, m) in enumerate(zip(src.shape, t.shape, strict=True)):
                if n != m:
                    idx, how = W.pick(n, m)
                    info["how"][how] = info["how"].get(how, 0) + 1
                    if m > n:  # the double is wider here: the original fills the leading part
                        src = torch.cat([src, t.narrow(dim, n, m - n).to(src.dtype)], dim)
                    else:
                        src = src.index_select(dim, idx.to(src.device))
            info["sliced" if tuple(src.shape) != tuple(osd[oname].shape) else "copied"] += 1
            t.copy_(src.to(t.dtype))
    return info


def _path(source, comp) -> Path:
    return Path(source) / comp.subfolder if comp.subfolder else Path(source)


def original_config(source: Path, comp) -> dict:
    """The original component's config with its defaults filled in, without its weights."""
    from .plan import resolve_class

    cls = resolve_class(comp.library, comp.class_name)
    if hasattr(cls, "load_config"):  # diffusers
        cfg = dict(cls.load_config(_path(source, comp)))
        return cfg | {k: v for k, v in cls.extract_init_dict(cfg)[0].items() if k not in cfg}
    return cls.config_class.from_pretrained(_path(source, comp)).to_dict()


def load_original(source: Path, comp, dtype: torch.dtype | str = "auto") -> nn.Module:
    """One component of the original, with its weights, on the CPU, in its stored dtype."""
    from .plan import resolve_class

    cls = resolve_class(comp.library, comp.class_name)
    path = _path(source, comp)
    variants = {
        p.name.split(".")[-2] for p in path.glob("*.*.safetensors") if p.name.count(".") >= 2
    }
    variants = {v for v in variants if not v.startswith("0") and "-of-" not in v}
    kw = {"torch_dtype": dtype}
    has_plain = any(p.name.count(".") == 1 for p in path.glob("*.safetensors")) or list(
        path.glob("*-of-*.safetensors")
    )
    if variants and not has_plain:
        kw["variant"] = sorted(variants)[0]
    return cls.from_pretrained(path, **kw)


def inherit(double_dir, source, stats: dict | None = None, log_to: list | None = None) -> list:
    """Replace a built double's weights by slices of the original's in `source` (a folder with
    the original's weights, as `collect` reads); with the original's `stats`, layers are chosen
    by how much they change the residual stream (`select`). Returns a log per component."""
    import json

    from .calibrate.fit import _save
    from .calibrate.stats import Target

    double_dir, source = Path(double_dir), Path(source)
    meta = json.loads((double_dir / "_doubler" / "plan.json").read_text())
    plan = meta["plan"]
    t0 = time.time()
    tgt = Target(double_dir, dtype="float32", device="cpu")
    comps = {name: tgt.layout.components[name] for name in tgt.modules}
    configs = {
        name or ".": (original_config(source, comps[name]), _cfg(m))
        for name, m in tgt.modules.items()
    }
    W = widths_of(plan, configs)
    taps = plan.get("taps") or {}
    log_ = log_to if log_to is not None else []
    for name, m in tgt.modules.items():  # one original component in memory at a time
        key = name or "."
        orig = load_original(source, comps[name])
        scores = block_scores(((stats or {}).get("components") or {}).get(key))
        info = inherit_module(orig, m, W, leading=key in taps, scores=scores)
        del orig
        info["unmatched"] = info["unmatched"][:20] + (
            [f"... {len(info['unmatched']) - 20} more"] if len(info["unmatched"]) > 20 else []
        )
        log_.append({"component": key, **info})
        log.info("L2: %s inherits %d tensors (%d sliced), %d without a counterpart", key,
                 info["copied"] + info["sliced"], info["sliced"], len(info["unmatched"]))  # fmt: skip
    _save(tgt, plan, double_dir)
    log.info("L2: weights inherited from %s in %.0f s", source, time.time() - t0)
    return log_
