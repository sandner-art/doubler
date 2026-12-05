"""Rules for diffusers models: UNets, VAEs and diffusion transformers.

What a double of a diffusion model must keep, and why:

- the VAE's number of resolution levels: pipelines compute ``vae_scale_factor`` as
  ``2 ** (len(block_out_channels) - 1)`` (or from ``temperal_downsample``), so a VAE with fewer
  blocks silently changes every latent shape;
- latent channels, patch sizes and 2x2 packing; ``scaling_factor``, ``shift_factor``,
  ``latents_mean`` / ``latents_std`` and batch-norm statistics of the latent space;
- the transformer's head size, which RoPE layouts (``axes_dims_rope``) partition;
- ``sample_size`` and ``pos_embed_max_size``, which set default resolutions.

Widths that couple a denoiser to its text encoders (``cross_attention_dim``,
``joint_attention_dim``, ``pooled_projection_dim``...) are left alone here and set by the
pipeline wiring, which knows both sides.
"""

from __future__ import annotations

import re

from ..edits import Edit, indices_to_mask, pick_groups, round_up, sample_pattern, scale_parts
from .base import Floors, Knobs, Rule


def _scaled_channels(chs: list[int], base: int) -> list[int]:
    return [min(c, round_up(base * c / chs[0], 8)) for c in chs]


class UNet(Rule):
    name = "unet"
    uses_r = False

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        if k.whole_heads and self._whole_heads(e, k):
            self._depth(e)
            return
        boc = list(e.get("block_out_channels"))
        new = _scaled_channels(boc, 16 * 2**k.s)
        e.set("block_out_channels", new, "width", "narrower blocks, same number of levels")
        if isinstance(e.get("norm_num_groups"), int):
            e.set("norm_num_groups", pick_groups(e.get("norm_num_groups"), new), "width",
                  "GroupNorm groups that divide the new widths")  # fmt: skip
        self._depth(e)
        # heads: SD 1.x's `attention_head_dim` is a head *count*; keep counts where they divide
        hk = (
            "num_attention_heads"
            if e.get("num_attention_heads") is not None
            else "attention_head_dim"
        )
        heads = e.get(hk)
        per = heads if isinstance(heads, list) else [heads] * len(boc)
        if all(c % h == 0 and c // h >= 4 for c, h in zip(new, per, strict=True)):
            new_heads = heads
        else:
            hd = 8 * 2**k.s
            new_heads = [max(1, c // min(hd, c)) for c in new]
        e.set(hk, new_heads, "heads", "attention heads that divide the new widths")
        if isinstance(e.get("time_embedding_dim"), int):
            e.set("time_embedding_dim", new[0] * 4, "width", "time embedding, 4x the first block")

    @staticmethod
    def _depth(e: Edit) -> None:
        lpb = e.get("layers_per_block")
        e.set("layers_per_block", [1] * len(lpb) if isinstance(lpb, list) else 1, "depth",
              "one ResNet per block")  # fmt: skip
        for key in ("transformer_layers_per_block", "reverse_transformer_layers_per_block"):
            v = e.get(key)
            if v is not None:
                e.set(key, _ones_like(v), "depth", "one transformer layer per attention block")

    @staticmethod
    def _whole_heads(e: Edit, k: Knobs) -> bool:
        """L2: fewer heads of the original's size per level, and, where the levels allow one
        count, the original's GroupNorm groups whole, so the leading channels the double
        inherits are whole heads and whole groups (SD 1.5: 8 heads of 40, 80, 160 channels ->
        2 heads, [80, 160, 320, 320] channels, 8 of the 32 groups of 10, 20, 40). Narrowing every
        head instead (L0/L1) mixes pieces of the original's heads in each of the double's."""
        hk = (
            "num_attention_heads"
            if e.get("num_attention_heads") is not None
            else "attention_head_dim"
        )
        boc, heads = list(e.get("block_out_channels")), e.get(hk)
        per = heads if isinstance(heads, list) else [heads] * len(boc)
        if not all(
            isinstance(h, int) and h > 0 and c % h == 0 for c, h in zip(boc, per, strict=True)
        ):
            return False
        size = [c // h for c, h in zip(boc, per, strict=True)]
        # 1, 2, 4... heads at the widest level, the others in proportion: every step adds heads
        # until the original's (the planner widens while a step changes something)
        f = min(1.0, 2**k.s / max(per))
        new_h = [max(1, min(h, round(h * f))) for h in per]
        new = [h * z for h, z in zip(new_h, size, strict=True)]
        e.set("block_out_channels", new, "width", "fewer heads of the original's size per level")
        e.set(hk, new_h if isinstance(heads, list) else new_h[0], "heads",
              "fewer heads, each the original's size (L2)")  # fmt: skip
        g = e.get("norm_num_groups")
        if isinstance(g, int):
            gs = [c // g for c in boc] if all(c % g == 0 for c in boc) else None
            counts = {n // z for n, z in zip(new, gs, strict=True) if n % z == 0} if gs else set()
            whole = (
                gs is not None
                and len(counts) == 1
                and all(n % z == 0 for n, z in zip(new, gs, strict=True))
            )
            e.set("norm_num_groups", counts.pop() if whole else pick_groups(g, new), "width",
                  "the original's GroupNorm groups, whole" if whole else "GroupNorm groups that divide the new widths")  # fmt: skip
        if isinstance(e.get("time_embedding_dim"), int):
            e.set("time_embedding_dim", new[0] * 4, "width", "time embedding, 4x the first block")
        return True


def _ones_like(v):
    if isinstance(v, list):
        return [_ones_like(x) for x in v]
    return 1


class VAE(Rule):
    """AutoencoderKL, AutoencoderKLFlux2 and relatives: same levels, same latent space."""

    name = "vae"
    uses_r = False

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        all_chs = []
        for key in (
            "block_out_channels",
            "decoder_block_out_channels",
            "encoder_block_out_channels",
        ):
            if isinstance(e.get(key), list) and e.get(key):
                new = _scaled_channels(list(e.get(key)), 16 * 2**k.s)
                e.set(
                    key, new, "width", "narrower blocks, same number of levels (same scale factor)"
                )
                all_chs += new
        if isinstance(e.get("norm_num_groups"), int) and all_chs:
            e.set("norm_num_groups", pick_groups(e.get("norm_num_groups"), all_chs), "width",
                  "GroupNorm groups that divide the new widths")  # fmt: skip
        for key in ("layers_per_block", "num_res_blocks"):
            if isinstance(e.get(key), int):
                e.set(key, 1, "depth", "one ResNet per level")
        if isinstance(e.get("base_dim"), int):  # Wan / Qwen-Image VAEs
            e.set("base_dim", min(e.get("base_dim"), 16 * 2**k.s), "width",
                  "narrower base width, same dim_mult and downsampling")  # fmt: skip


class DiT(Rule):
    """Diffusion transformers (FLUX.1/2/3, SD3, Qwen-Image, and unknown ones by field names)."""

    name = "dit"
    HEADS = ("num_attention_heads", "n_heads", "num_heads")
    HEAD_DIM = ("attention_head_dim", "head_dim")
    WIDTH = ("dim", "hidden_size", "inner_dim")
    KV = ("n_kv_heads", "num_key_value_heads")

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        hk, hdk, wk, kvk = (
            e.first(self.HEADS),
            e.first(self.HEAD_DIM),
            e.first(self.WIDTH),
            e.first(self.KV),
        )
        if hk is None:
            return self._depth(e, k)
        nh = e.get(hk)
        hd = e.get(hdk) if hdk else e.get(wk) // nh
        new_hd = hd
        if k.r:
            new_hd = max(8, (hd >> k.r) // 2 * 2)
            if hdk:
                e.set(hdk, new_hd, "head_dim", f"head size halved {k.r}x to fit the budget")
            axes = e.get("axes_dims_rope") or e.get("axes_dims")
            if isinstance(axes, list | tuple) and sum(axes) == hd:
                key = "axes_dims_rope" if e.get("axes_dims_rope") else "axes_dims"
                e.set(key, scale_parts(list(axes), new_hd, 2), "head_dim",
                      "RoPE axes rescaled to the new head size")  # fmt: skip
        heads = min(nh, 2**k.s)
        if kvk and isinstance(e.get(kvk), int):
            ratio = max(1, nh // e.get(kvk))
            kv = max(1, min(e.get(kvk), 2**k.s))
            heads = kv * ratio
            e.set(kvk, kv, "heads", "fewer key-value heads, same grouping ratio")
        e.set(
            hk,
            heads,
            "heads",
            "fewer attention heads, same head size" if not k.r else "fewer attention heads",
        )
        if wk:
            e.set(wk, heads * new_hd, "width", "width = heads x head size")
        inner0, inner = nh * hd, heads * new_hd
        if e.get("caption_projection_dim") == inner0:  # SD3: captions projected to the inner width
            e.set("caption_projection_dim", inner, "width", "caption projection = inner width")
        n0 = {key: e.get(key) for key in _depth_keys(e)}
        self._depth(e, k, floors)
        # SD3.5: which layers use dual attention (a per-layer property, sampled with the depth)
        dal = e.get("dual_attention_layers")
        if isinstance(dal, list | tuple) and dal and n0.get("num_layers"):
            mask = sample_pattern(indices_to_mask(list(dal), n0["num_layers"]), e.get("num_layers"))
            e.set("dual_attention_layers", [i for i, m in enumerate(mask) if m], "remapped",
                  "dual-attention layers sampled to the new depth (both kinds kept)")  # fmt: skip

    def _depth(self, e: Edit, k: Knobs, floors: Floors | None = None) -> None:
        for key in _depth_keys(e):
            e.set(key, min(e.get(key), k.min_layers), "depth", "shallower stack")


def _depth_keys(e: Edit) -> list[str]:
    pat = re.compile(r"^(num|n)_(\w+_)?(layers|blocks)$|^depth$")
    return [k for k, v in e.cfg.items() if pat.match(k) and isinstance(v, int) and v > 0
            and k not in ("num_res_blocks",)]  # fmt: skip


VAE_CLASSES = re.compile(r"^(Asymmetric)?Autoencoder|VQModel|^ConsistencyDecoderVAE$")


def rule_for_diffusers(class_name: str, cfg: dict) -> Rule:
    if (
        class_name.startswith("UNet")
        or "block_out_channels" in cfg
        and "down_block_types" in cfg
        and ("cross_attention_dim" in cfg or "attention_head_dim" in cfg)
        and not VAE_CLASSES.search(class_name)
    ):
        return UNet()
    if VAE_CLASSES.search(class_name):
        return VAE()
    return DiT()
