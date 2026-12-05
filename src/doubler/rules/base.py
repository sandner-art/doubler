"""The generic shrink rule for transformer stacks, which most families reuse.

A rule turns an original config into a double's config for given *knobs*:

- ``s``: width step. Attention heads (or key-value groups) and channel widths double per step;
  ``s = 0`` is the smallest double that still has every structural feature.
- ``r``: head-dimension halvings. ``r = 0`` keeps the original head size, and with it RoPE
  layouts (``axes_dims_rope``, ``mrope_section``) and attention scaling. A planner raises ``r``
  only when a component cannot fit its budget otherwise, and the change is recorded.
- ``min_layers``: the depth of every stack (2 by default, so per-layer loops, caches and
  first-layer-only parameters such as T5's relative bias all run), raised to *floors* where a
  pipeline reads a deeper layer.

Fields that define the interface (vocabulary, positions, patch sizes, channels in and out,
token ids, norms' epsilons, RoPE theta, activation functions) are never touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..edits import Edit, gqa, remap_taps, round_up, sample_pattern, scale_parts

HIDDEN = ("hidden_size", "d_model", "n_embd", "embed_dim", "dim", "width")
INTER = ("intermediate_size", "d_ff", "ffn_dim", "n_inner", "encoder_ffn_dim", "mlp_dim",
         "ffn_hidden_size")  # fmt: skip
HEADS = ("num_attention_heads", "num_heads", "n_head", "n_heads", "encoder_attention_heads")
KV = ("num_key_value_heads", "num_kv_heads", "multi_query_group_num")
HEAD_DIM = ("head_dim", "d_kv", "kv_channels")
LAYERS = ("num_hidden_layers", "num_layers", "n_layer", "n_layers", "depth", "encoder_layers")
EXTRA_LAYERS = ("num_decoder_layers", "decoder_layers")
# lists of layer indices whose outputs are read or that get special treatment
TAP_LISTS = ("deepstack_visual_indexes", "fullatt_block_indexes", "out_indices",
             "intermediate_layers_indices", "global_attn_indexes")  # fmt: skip
MOE_COUNT = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
MOE_TOPK = ("num_experts_per_tok", "moe_topk", "top_k")
MOE_WIDTH = ("moe_intermediate_size", "shared_expert_intermediate_size", "expert_intermediate_size")


@dataclass(frozen=True)
class Knobs:
    s: int = 0
    r: int = 0
    min_layers: int = 2
    whole_heads: bool = False  # L2: drop whole heads (and GroupNorm groups), keep their sizes


@dataclass
class Floors:
    layers: int = 0  # deepest layer a pipeline reads (hidden_states[k] needs k layers)
    hidden: int = 0  # minimum width (e.g. SD3 pads CLIP embeddings to T5's width)
    reason: str = ""
    extra: dict = field(default_factory=dict)


class Rule:
    """Base rule: shrink one config dict; `dims` reports widths siblings wire to."""

    name = "generic"
    uses_r = True  # whether halving head sizes (knob r) changes anything

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        shrink_stack(e, k, floors)
        for key in ("text_config", "vision_config", "audio_config", "encoder", "decoder"):
            if (sub := e.sub(key)) is not None:
                shrink_stack(sub, k, floors if key == "text_config" else Floors())

    def dims(self, cfg: dict, class_name: str) -> dict:
        t = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        hk = next((x for x in HIDDEN if t.get(x)), None)
        lk = next((x for x in LAYERS if t.get(x)), None)
        hidden = t.get(hk) if hk else None
        d = {"hidden": hidden, "layers": t.get(lk) if lk else None}
        proj = cfg.get("projection_dim") or t.get("projection_dim")
        d["proj"] = proj
        # only CLIP-like encoders have a pooled output (T5 and language models do not)
        pools = class_name.startswith(("CLIP", "Siglip", "ChineseCLIP", "AltCLIP"))
        d["pooled"] = proj if "WithProjection" in class_name else (hidden if pools else None)
        d["with_projection"] = "WithProjection" in class_name
        return d


def shrink_stack(e: Edit, k: Knobs, floors: Floors, base_heads: int = 2) -> dict:
    """Shrink one transformer stack in place. Returns the new {hidden, heads, head_dim, layers}."""
    out: dict = {}
    hk, nk, kvk, hdk, ik = (e.first(x) for x in (HIDDEN, HEADS, KV, HEAD_DIM, INTER))
    H, nh = (e.get(hk) if hk else None), (e.get(nk) if nk else None)
    if isinstance(H, int) and isinstance(nh, int) and nh > 0:
        hd = e.get(hdk) if hdk else H // nh
        coupled = nh * hd == H
        new_hd = hd
        if k.r and hd:
            new_hd = max(8, (hd >> k.r) // 2 * 2)
            if hdk:
                e.set(hdk, new_hd, "head_dim", f"head size halved {k.r}x to fit the budget")
            _scale_rope_sections(e, hd, new_hd)
        kv = e.get(kvk) if kvk else None
        target = (2**k.s) if kv else base_heads * 2**k.s
        heads, new_kv = gqa(nh, kv, target)
        new_H = heads * new_hd if coupled else round_up(heads * new_hd * H / (nh * hd), 8)
        while floors.hidden and new_H < floors.hidden and heads < nh:
            heads, new_kv = gqa(nh, kv, (new_kv or heads) * 2)
            new_H = heads * new_hd if coupled else round_up(heads * new_hd * H / (nh * hd), 8)
        if floors.hidden and new_H < floors.hidden and not coupled:
            new_H = round_up(floors.hidden, 8)
        e.set(nk, heads, "heads", "fewer attention heads")
        if kvk:
            e.set(kvk, new_kv, "heads", "fewer key-value heads, same grouping ratio")
        e.set(hk, min(new_H, H), "width", "narrower stack")
        if (
            hdk is None and not coupled
        ):  # keep the head size explicit when hidden no longer implies it
            e.set("head_dim", new_hd, "head_dim", "head size made explicit")
        if ik and isinstance(e.get(ik), int):
            e.set(
                ik,
                round_up(e.get(hk) * e.get(ik) / H, 8),
                "width",
                "MLP width, same ratio to hidden",
            )
        for mk in MOE_WIDTH:
            if isinstance(e.get(mk), int):
                e.set(
                    mk, round_up(e.get(hk) * e.get(mk) / H, 8), "width", "expert width, same ratio"
                )
        out.update(hidden=e.get(hk), heads=heads, head_dim=new_hd)
    _shrink_moe(e)
    out["layers"] = shrink_depth(e, k, floors)
    return out


def shrink_depth(e: Edit, k: Knobs, floors: Floors) -> int | None:
    lk = e.first(LAYERS)
    if lk is None or not isinstance(e.get(lk), int):
        return None
    n0 = e.get(lk)
    n = min(n0, max(k.min_layers, floors.layers))
    taps = {t: e.get(t) for t in TAP_LISTS if isinstance(e.get(t), list) and e.get(t)
            and all(isinstance(i, int) and 0 <= i < n0 for i in e.get(t))}  # fmt: skip
    for idx in taps.values():
        n = max(n, remap_taps(idx, n0, n)[1])
    why = floors.reason or "shallower stack"
    e.set(lk, n, "depth", why)
    for x in EXTRA_LAYERS:
        if isinstance(e.get(x), int) and e.get(x) == n0:
            e.set(x, n, "depth", why)
    for t, idx in taps.items():
        new = [min(n - 1, i * n // n0) for i in idx]
        e.set(t, new, "remapped", f"layer indices mapped to the {n}-layer stack")
    for key, val in list(e.cfg.items()):
        if key in TAP_LISTS or not isinstance(val, list) or len(val) != n0 or n0 == n:
            continue
        if all(isinstance(v, str | bool | int | float) or v is None for v in val):
            e.set(
                key,
                sample_pattern(val, n),
                "remapped",
                "per-layer pattern sampled to the new depth",
            )
    if isinstance(e.get("max_window_layers"), int):
        e.set("max_window_layers", min(n, round(e.get("max_window_layers") * n / n0)), "remapped",
              "sliding-window layers, same fraction of depth")  # fmt: skip
    return n


def _shrink_moe(e: Edit) -> None:
    ck = e.first(MOE_COUNT)
    if ck and isinstance(e.get(ck), int) and e.get(ck) > 4:
        e.set(ck, 4, "width", "fewer experts")
    tk = e.first(MOE_TOPK)
    if ck and tk and isinstance(e.get(tk), int) and e.get(tk) > e.get(ck):
        e.set(tk, e.get(ck), "width", "top-k bounded by the number of experts")


def _scale_rope_sections(e: Edit, hd: int, new_hd: int) -> None:
    """Multimodal RoPE sections sum to head_dim / 2: rescale them with the head size."""
    for key in ("rope_scaling", "rope_parameters"):
        rs = e.get(key)
        if isinstance(rs, dict) and isinstance(rs.get("mrope_section"), list):
            new = dict(rs)
            new["mrope_section"] = scale_parts(rs["mrope_section"], new_hd // 2, multiple=1)
            e.set(key, new, "head_dim", "mrope sections rescaled to the new head size")
