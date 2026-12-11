"""Planning a double: shrunk configs for every model component, sized to a byte budget.

The planner never builds weights. It instantiates each candidate config on PyTorch's ``meta``
device to count bytes exactly, then searches the knobs:

1. start every component at the smallest structural double (``s = 0``, head size kept);
2. while over budget, halve the head size (``r += 1``) of the largest component that has
   attention heads, recording that RoPE/attention layouts changed;
3. while under budget, widen every component together (``s += 1``).
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field

from .edits import Change, Edit
from .layout import MODEL, Component, Layout, resolve_class
from .rules import Floors, Knobs, rule_for
from .sizes import DTYPE_BYTES, torch_dtype_name
from .snapshot import Snapshot
from .wiring import Wiring, find_taps, is_denoiser, is_wiring_source, order, sdxl_time_ids, wire

MAX_R = 4
MAX_S = 8


@dataclass
class ComponentPlan:
    name: str
    library: str
    class_name: str
    subfolder: str
    rule: str
    knobs: Knobs
    original: dict
    config: dict
    changes: list[Change]
    dtype: str
    dtype_source: str
    params: int = 0
    bytes: int = 0
    orig_params: int | None = None
    orig_dtypes: dict = field(default_factory=dict)
    statistics: list[str] = field(default_factory=list)  # tensors copied from the original

    def to_dict(self) -> dict:
        return {
            "class": self.class_name, "library": self.library, "subfolder": self.subfolder,
            "rule": self.rule, "knobs": vars(self.knobs), "dtype": self.dtype,
            "dtype_source": self.dtype_source, "params": self.params, "bytes": self.bytes,
            "original_params": self.orig_params, "original_dtypes": self.orig_dtypes,
            "statistics_copied": self.statistics, "changes": [c.to_dict() for c in self.changes],
        }  # fmt: skip


@dataclass
class Plan:
    source: str
    level: str
    budget: int
    layout: Layout
    wiring: Wiring
    components: dict[str, ComponentPlan]
    warnings: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(c.bytes for c in self.components.values())

    @property
    def changes(self) -> list[Change]:
        return [ch for c in self.components.values() for ch in c.changes]

    def to_dict(self) -> dict:
        return {
            "source": self.source, "level": self.level, "budget": self.budget,
            "total_bytes": self.total_bytes, "layout": self.layout.describe(),
            "taps": {n: {"indices": list(t.indices), "source": t.source} for n, t in self.wiring.taps.items()},
            "vocab": {n or ".": m.to_dict() for n, m in self.wiring.vocab.items()},
            "components": {n or ".": c.to_dict() for n, c in self.components.items()},
            "warnings": self.warnings + self.wiring.notes,
        }  # fmt: skip


# --------------------------------------------------------------------------- dtype and size
def component_dtype(snap: Snapshot, comp: Component, override: str | None) -> tuple[str, str]:
    if override and override != "auto":
        return torch_dtype_name(override), "requested"
    wi = snap.weights.get(comp.subfolder)
    if wi and wi.dtype:
        return torch_dtype_name(wi.dtype), "original weights (safetensors headers)"
    cfg = comp.config or {}
    for key in ("torch_dtype", "dtype"):
        v = cfg.get(key) or (cfg.get("text_config") or {}).get(key)
        if isinstance(v, str) and v != "auto":
            return torch_dtype_name(v), f"config.json ({key})"
    return "float32", "unknown (no weight headers, no dtype in config): float32"


def instantiate(comp: Component, cfg: dict, device: str = "meta"):
    import torch

    cls = resolve_class(comp.library, comp.class_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.device(device):
            if hasattr(cls, "from_config") and hasattr(cls, "config_name"):  # diffusers ModelMixin
                return cls.from_config(cfg)
            config = cls.config_class.from_dict(copy.deepcopy(cfg))  # from_dict edits nested dicts
            return cls._from_config(config) if hasattr(cls, "_from_config") else cls(config)


def state_bytes(model, dtype: str) -> tuple[int, int]:
    """(parameters, bytes on disk) of a model's state dict, floats cast to `dtype`."""
    size = DTYPE_BYTES[dtype]
    params = nbytes = 0
    for _, t in model.named_parameters():  # tied parameters are listed once
        params += t.numel()
        nbytes += t.numel() * (size if t.is_floating_point() else t.element_size())
    persistent = set(model.state_dict())
    for name, b in model.named_buffers():
        if name in persistent:
            nbytes += b.numel() * (size if b.is_floating_point() else b.element_size())
    return params, nbytes


# --------------------------------------------------------------------------- planning
def plan(snap: Snapshot, layout: Layout, budget: int, level: str = "L0", dtype: str | None = None,
         min_layers: int = 2, statistics: bool = True, vocab: int | None = None,
         focus: tuple[str, ...] | list[str] | None = None) -> Plan:  # fmt: skip
    if level not in ("L0", "L1", "L2"):
        raise ValueError(f"level {level}: L0 (shape), L1 (statistics) or L2 (behaviour)")
    wiring = find_taps(layout)
    for name in list(wiring.taps):
        if name not in layout.models:
            wiring.notes.append(f"taps for missing component {name!r} ignored")
            del wiring.taps[name]
    if vocab:
        from .calibrate.drive import PROMPTS
        from .vocab import plan_maps

        wiring.vocab = plan_maps(snap, layout, vocab, PROMPTS)
    names = order(layout)
    knobs = {n: Knobs(0, 0, min_layers, level == "L2") for n in names}
    p = _evaluate(snap, layout, wiring, knobs, dtype, budget, level)
    # 2. over budget: halve head sizes of the largest components first, while that helps
    exhausted: set[str] = set()
    # (L2 keeps head sizes: inherited heads, RoPE and attention scaling stay whole)
    while p.total_bytes > budget:
        if level == "L2":
            p.warnings.append(f"L2 keeps head sizes: the double ({p.total_bytes:,} B) exceeds the "
                              f"budget ({budget:,} B); raise the budget")  # fmt: skip
            break
        cands = [n for n in names if n not in exhausted and knobs[n].r < MAX_R
                 and rule_for(layout.models[n]).uses_r]  # fmt: skip
        if not cands:
            p.warnings.append(
                f"smallest double ({p.total_bytes:,} B) exceeds the budget ({budget:,} B)"
            )
            break
        big = max(cands, key=lambda n: p.components[n].bytes)
        k = knobs[big]
        trial = {**knobs, big: Knobs(k.s, k.r + 1, k.min_layers, k.whole_heads)}
        q = _evaluate(snap, layout, wiring, trial, dtype, budget, level)
        if q.components[big].bytes > 0.9 * p.components[big].bytes:  # embeddings dominate: no gain
            exhausted.add(big)
            continue
        knobs, p = trial, q
    # 3. under budget: the `focus` components first (a pipeline's denoiser, where its behaviour is
    # decided), each widened alone while the double stays within budget; then all the others
    # together with what is left (without `focus`, everything together)
    def widen(names_):
        nonlocal knobs, p
        while True:
            wider = {n: (Knobs(k.s + 1, k.r, k.min_layers, k.whole_heads) if n in names_ else k)
                     for n, k in knobs.items()}  # fmt: skip
            if any(wider[n].s > MAX_S for n in names_):
                return
            q = _evaluate(snap, layout, wiring, wider, dtype, budget, level)
            if q.total_bytes > budget or q.total_bytes == p.total_bytes:
                return
            knobs, p = wider, q

    first = [n for n in (focus or ()) if n in knobs]
    for name in first:
        widen({name})
    rest = {n for n in names if n not in first}
    if rest and p.total_bytes <= budget:
        widen(rest)
    if statistics:
        _statistics(snap, layout, p)
    return p


def _prior_wiring(snap: Snapshot) -> dict:
    """Wired fields' terms recorded by the source, when the source is itself a double."""
    doc = snap.json("_doubler/plan.json")
    out: dict = {}
    for name, cp in ((doc or {}).get("plan") or {}).get("components", {}).items():
        for ch in cp.get("changes", []):
            if ch.get("kind") == "wired" and ch.get("terms"):
                out.setdefault(name, {})[ch["field"].rsplit(".", 1)[-1]] = ch["terms"]
    return out


def _evaluate(snap, layout, wiring, knobs, dtype, budget, level) -> Plan:
    comps: dict[str, ComponentPlan] = {}
    notes: list[str] = []
    orig_dims, new_dims = {}, {}
    for name in order(layout):
        comp = layout.models[name]
        rule = rule_for(comp)
        e = Edit.of(name or ".", comp.config)
        floors = Floors()
        if name in wiring.taps:
            t = wiring.taps[name]
            floors = Floors(
                layers=t.depth, reason=f"pipeline reads hidden_states{list(t.indices)} ({t.source})"
            )
        floors = _sd3_floor(layout, name, new_dims, floors)
        rule.shrink(e, knobs[name], floors)
        if name in wiring.vocab:
            from .vocab import remap_config

            remap_config(e.cfg, wiring.vocab[name], e)
        if is_denoiser(name, comp.class_name) and orig_dims:
            prior = _prior_wiring(snap).get(name or ".", {})
            for fld, val, why, terms in wire(
                comp.config, orig_dims, new_dims, wiring.taps, prior, notes
            ):
                e.set(fld, val, "wired", why, terms)
            if comp.class_name.startswith("UNet"):
                atd = min(e.get("addition_time_embed_dim") or 16, 16 * 2 ** knobs[name].s)
                for fld, val, why, terms in sdxl_time_ids(comp.config, orig_dims, new_dims, atd):
                    e.set(fld, val, "wired" if terms else "width", why, terms)
        if is_wiring_source(layout, name):
            orig_dims[name] = rule.dims(comp.config, comp.class_name)
            new_dims[name] = rule.dims(e.cfg, comp.class_name)
        dt, dt_src = component_dtype(snap, comp, dtype)
        model = instantiate(comp, e.cfg)
        params, nbytes = state_bytes(model, dt)
        wi = snap.weights.get(comp.subfolder)
        comps[name] = ComponentPlan(
            name, comp.library, comp.class_name, comp.subfolder, rule.name, knobs[name],
            comp.config, e.cfg, e.changes, dt, dt_src, params, nbytes,
            wi.params if wi else None, dict(wi.params_by_dtype) if wi else {},
        )  # fmt: skip
    return Plan(snap.source, level, budget, layout, wiring, comps, warnings=notes)


def _sd3_floor(layout: Layout, name: str, new_dims: dict, floors: Floors) -> Floors:
    """SD3 pads CLIP-L + CLIP-G embeddings to T5's width, so T5 must be at least that wide."""
    pc = layout.pipeline_class or ""
    if pc.startswith("StableDiffusion3") and name == "text_encoder_3":
        need = sum(
            (new_dims.get(c) or {}).get("hidden") or 0 for c in ("text_encoder", "text_encoder_2")
        )
        return Floors(
            floors.layers, need, floors.reason or "SD3 pads CLIP embeddings to T5's width"
        )
    return floors


def _statistics(snap: Snapshot, layout: Layout, p: Plan) -> None:
    """Running statistics (batch-norm buffers) the double can take verbatim: same name, same shape."""
    for name, cp in p.components.items():
        wi = snap.weights.get(cp.subfolder)
        if not wi or layout.components[name].kind != MODEL:
            continue
        model = instantiate(layout.components[name], cp.config)
        for bname, buf in model.named_buffers():
            if not bname.endswith(("running_mean", "running_var")):
                continue
            t = wi.tensors.get(bname)
            if t and list(t[1]) == list(buf.shape):
                cp.statistics.append(bname)
