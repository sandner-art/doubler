"""Pipeline wiring: widths that tie a denoiser to its encoders, and layers pipelines read.

Two things couple the components of a pipeline:

1. **Read indices.** FLUX.2 stacks hidden states 10/20/30 of its Mistral encoder, FLUX.2 [klein]
   9/18/27 of Qwen3, FLUX.3 every 4th of 32 Qwen3-VL layers; SDXL and SD3 read CLIP's
   penultimate layer. A double's encoder must be at least as deep as the deepest index read.
   The indices are read from the pipeline's own defaults (its ``__call__`` signature or the
   modular blocks' inputs), so new pipelines are covered without a table.
2. **Widths.** ``cross_attention_dim``, ``joint_attention_dim``, ``pooled_projection_dim`` and
   friends equal some encoder width, a sum of them (SDXL: CLIP-L + CLIP-G), or a multiple
   (FLUX.2: 3 x the stacked layer width). The wiring finds which expression holds for the
   *original* configs and evaluates it on the double's, so the same relation holds afterwards.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

from .layout import Layout, resolve_class

DENOISER_NAMES = ("unet", "transformer", "transformer_2", "prior", "decoder", "denoiser")
WIRE_FIELDS = ("cross_attention_dim", "joint_attention_dim", "pooled_projection_dim",
               "encoder_hid_dim", "cap_feat_dim", "text_embed_dim", "context_dim",
               "caption_channels", "text_hidden_size", "text_dim", "encoder_dim")  # fmt: skip
TAP_ARGS = ("text_encoder_out_layers", "hidden_states_layers")


@dataclass
class Tap:
    component: str
    indices: tuple[int, ...]
    source: str  # where the indices came from

    @property
    def depth(self) -> int:
        return max(self.indices)


@dataclass
class Wiring:
    taps: dict[str, Tap] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    vocab: dict = field(default_factory=dict)  # encoder -> VocabMap (vocab.py)


def is_denoiser(name: str, class_name: str) -> bool:
    return (
        name in DENOISER_NAMES
        or class_name.startswith("UNet")
        or "Transformer" in class_name
        and (class_name.endswith(("2DModel", "3DModel", "Model")) and "Text" not in class_name)
    )


NOT_SOURCES = ("safety_checker", "feature_extractor", "watermarker")


def is_wiring_source(layout: Layout, name: str) -> bool:
    """Components whose widths a denoiser consumes: its text (and image) encoders.

    A safety checker carries a CLIP text tower of the same width as SD's text encoder, so it
    must not be mistaken for the encoder the UNet reads: when the budget narrows the real
    encoder, the UNet has to follow the encoder, not the checker."""
    comp = layout.models.get(name)
    if comp is None or comp.library == "diffusers" or is_denoiser(name, comp.class_name):
        return False
    if any(s in name for s in NOT_SOURCES):
        return False
    encoders = [n for n in layout.models if n.startswith(("text_encoder", "image_encoder"))]
    return name in encoders if encoders else True


def order(layout: Layout) -> list[str]:
    """Encoders and VAEs first (sorted), denoisers last: denoisers wire to the others."""
    models = layout.models
    first = sorted(n for n, c in models.items() if not is_denoiser(n, c.class_name))
    last = sorted(n for n, c in models.items() if is_denoiser(n, c.class_name))
    return first + last


def find_taps(layout: Layout) -> Wiring:
    w = Wiring()
    if layout.kind == "diffusers-pipeline" and layout.pipeline_class:
        try:
            cls = resolve_class("diffusers", layout.pipeline_class)
            params = inspect.signature(cls.__call__).parameters
            for arg in TAP_ARGS:
                if arg in params and isinstance(params[arg].default, tuple | list):
                    w.taps["text_encoder"] = Tap("text_encoder", tuple(params[arg].default),
                                                 f"{layout.pipeline_class}.__call__({arg}=...)")  # fmt: skip
        except (AttributeError, ImportError):
            w.notes.append(f"pipeline class {layout.pipeline_class} not found in this diffusers")
    elif layout.kind == "modular-pipeline" and layout.pipeline_class:
        default = _modular_default(layout.pipeline_class)
        if default:
            w.taps["text_encoder"] = Tap("text_encoder", tuple(default),
                                         f"{layout.pipeline_class} inputs (text_encoder_out_layers)")  # fmt: skip
    return w


def _modular_default(blocks_class: str):
    try:
        import diffusers

        blocks = getattr(diffusers, blocks_class)()
    except Exception:  # noqa: BLE001 - unknown blocks: no taps known
        return None
    seen = set()

    def walk(b):
        if id(b) in seen:
            return None
        seen.add(id(b))
        for p in getattr(b, "inputs", None) or []:
            if getattr(p, "name", None) in TAP_ARGS and isinstance(
                getattr(p, "default", None), tuple | list
            ):
                return p.default
        subs = getattr(b, "sub_blocks", None) or {}
        for sb in subs.values() if hasattr(subs, "values") else subs:
            if (found := walk(sb)) is not None:
                return found
        return None

    return walk(blocks)


# --------------------------------------------------------------------------- width expressions
def expressions(orig_dims: dict[str, dict], taps: dict[str, Tap]):
    """Candidate expressions over source widths, as (description, terms); a term is
    (component, width, factor) and an expression's value is the sum of factor x width."""
    srcs = sorted(orig_dims, key=lambda c: (not c.startswith("text_encoder"), c))
    out = []
    for c in srcs:
        if c in taps:
            m = len(taps[c].indices)
            out.append((f"{m} x {c}.hidden (stacked layers)", [(c, "hidden", m)]))
    for c in srcs:
        for attr in ("hidden", "pooled", "proj"):
            if isinstance(orig_dims[c].get(attr), int):
                out.append((f"{c}.{attr}", [(c, attr, 1)]))
    for attr in ("hidden", "pooled", "proj"):
        group = [c for c in srcs if isinstance(orig_dims[c].get(attr), int)]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                out.append((f"{a}.{attr} + {b}.{attr}", [(a, attr, 1), (b, attr, 1)]))
    return out


def evaluate(terms: list, dims: dict[str, dict], own: dict | None = None) -> int:
    total = 0
    for comp, attr, factor in terms:
        v = (own or {}).get(attr) if comp == "@self" else dims[comp][attr]
        total += factor * v
    return total


def wire(denoiser_cfg: dict, orig_dims: dict[str, dict], new_dims: dict[str, dict],
         taps: dict[str, Tap], prior: dict | None = None,
         notes: list | None = None) -> list[tuple[str, int, str, list]]:  # fmt: skip
    """Fields of a denoiser to set from its siblings: (field, value, reason, terms).

    `prior` maps fields to terms recorded when the source itself was made (a double of a
    double): those relations come from the real original and are reused as they are. When
    several expressions fit the original's value and disagree on the double, `notes` says so."""
    out = []
    prior = prior or {}
    exprs = expressions(orig_dims, taps)
    for fld in WIRE_FIELDS:
        v = denoiser_cfg.get(fld)
        if not isinstance(v, int) or isinstance(v, bool):
            continue
        if fld in prior and all(c == "@self" or c in new_dims for c, _, _ in prior[fld]):
            terms = [tuple(t) for t in prior[fld]]
            desc = " + ".join(f"{c}.{a}" if f == 1 else f"{f} x {c}.{a}" for c, a, f in terms)
            out.append(
                (
                    fld,
                    evaluate(terms, new_dims),
                    f"= {desc}, as recorded by the source double",
                    terms,
                )
            )
            continue
        # a pooled field takes pooled/projection widths first, any other field hidden widths
        # first: widths can coincide (in a double, SD3's T5 is as wide as both CLIPs together)
        pooled = "pool" in fld

        def rank(e, pooled=pooled):
            attrs = {a for _, a, _ in e[1]}
            hit = (pooled and attrs <= {"pooled", "proj"}) or (not pooled and attrs == {"hidden"})
            return 0 if hit else 1

        matches = []
        for desc, terms in sorted(exprs, key=rank):
            try:
                if evaluate(terms, orig_dims) == v:
                    matches.append((desc, terms))
            except (KeyError, TypeError):
                continue
        if not matches:
            continue
        desc, terms = matches[0]
        if notes is not None and len({evaluate(t, new_dims) for _, t in matches}) > 1:
            notes.append(f"ambiguous wiring of {fld} = {v}: " + ", ".join(d for d, _ in matches[:4])
                         + f"; chose {desc}")  # fmt: skip
        out.append((fld, evaluate(terms, new_dims), f"= {desc}, as in the original", terms))
    return out


def sdxl_time_ids(unet_cfg: dict, orig_dims: dict, new_dims: dict, new_atd: int):
    """SDXL-style added conditioning: projection_class_embeddings_input_dim =
    pooled text width + n_time_ids x addition_time_embed_dim, with n derived from the original."""
    pcei, atd = (
        unet_cfg.get("projection_class_embeddings_input_dim"),
        unet_cfg.get("addition_time_embed_dim"),
    )
    if not (isinstance(pcei, int) and isinstance(atd, int) and atd):
        return []
    # pooled embeddings come from a projecting encoder (SDXL: text_encoder_2) when there is one
    for c in sorted(orig_dims, key=lambda c: (not orig_dims[c].get("with_projection"), c)):
        p = orig_dims[c].get("proj") or orig_dims[c].get("pooled")
        if p and (pcei - p) % atd == 0 and 0 < (pcei - p) // atd <= 8:
            n = (pcei - p) // atd
            attr = "proj" if orig_dims[c].get("proj") else "pooled"
            terms = [(c, attr, 1), ("@self", "addition_time_embed_dim", n)]
            value = evaluate(terms, new_dims, {"addition_time_embed_dim": new_atd})
            return [
                ("addition_time_embed_dim", new_atd, "narrower micro-conditioning embedding", None),
                ("projection_class_embeddings_input_dim", value,
                 f"= {c} pooled + {n} time ids x addition_time_embed_dim, as in the original", terms),
            ]  # fmt: skip
    return []
