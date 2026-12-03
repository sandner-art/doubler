"""Rules for transformers models: text encoders (CLIP, T5, Qwen, Mistral...), vision-language
models (Qwen2.5-VL, Qwen3-VL), image encoders (SigLIP, DINOv2/v3)."""

from __future__ import annotations

from ..edits import Edit, round_up
from .base import Floors, Knobs, Rule, shrink_stack


class CLIPLike(Rule):
    """CLIP / SigLIP: text and vision towers plus a shared projection.

    Pipelines read CLIP's penultimate hidden state (SDXL, SD3, clip skip), so the text tower
    keeps at least two layers; the projection stays equal to the hidden size where it was."""

    name = "clip"

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        towers = [(t, e.sub(t)) for t in ("text_config", "vision_config") if e.sub(t) is not None]
        if not towers:  # CLIPTextModel / CLIPVisionModel configs are the tower itself
            towers = [("", e)]
        widths = {}
        for name, sub in towers:
            h0 = sub.get("hidden_size")
            res = shrink_stack(sub, k, floors if name != "vision_config" else Floors())
            widths[name] = (h0, res.get("hidden"))
            _projection(sub, h0, res.get("hidden"))
        if e.sub("text_config") is not None and isinstance(e.get("projection_dim"), int):
            h0, h1 = widths.get("text_config", (None, None))
            _projection(e, h0, h1)


def _projection(e: Edit, h0: int | None, h1: int | None) -> None:
    p = e.get("projection_dim")
    if not (isinstance(p, int) and h0 and h1):
        return
    new = h1 if p == h0 else round_up(p * h1 / h0, 8)
    e.set("projection_dim", new, "width", "projection, same ratio to hidden")


class VisionLanguage(Rule):
    """Qwen2.5-VL / Qwen3-VL and similar: a language model, a vision tower whose output width
    must equal the language model's hidden size, deepstack/full-attention layer indices."""

    name = "vision-language"

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        text = e.sub("text_config") or e
        v = e.sub("vision_config")
        # deepstack features are added to the first len(indexes) language-model layers
        ds = v.get("deepstack_visual_indexes") if v is not None else None
        if isinstance(ds, list) and len(ds) > max(floors.layers, k.min_layers):
            floors = Floors(len(ds), floors.hidden, "deepstack features feed the first layers")
        res = shrink_stack(text, k, floors)
        if v is not None:
            shrink_stack(v, k, Floors())
            for key in ("out_hidden_size", "text_hidden_size"):
                if isinstance(v.get(key), int) and res.get("hidden"):
                    v.set(key, res["hidden"], "wired", "vision output width = language model width")


class DinoLike(Rule):
    """DINOv2 / DINOv3 and other backbones: `out_indices` / `out_features` follow the depth."""

    name = "backbone"

    def shrink(self, e: Edit, k: Knobs, floors: Floors) -> None:
        n0 = e.get("num_hidden_layers")
        super().shrink(e, k, floors)
        n = e.get("num_hidden_layers")
        if not (isinstance(n0, int) and isinstance(n, int)):
            return
        if isinstance(e.get("stage_names"), list):
            e.set("stage_names", ["stem"] + [f"stage{i}" for i in range(1, n + 1)], "depth",
                  "stage names follow the depth")  # fmt: skip
        feats = e.get("out_features")
        if isinstance(feats, list) and feats:
            idx = [int(f.removeprefix("stage")) for f in feats if f.startswith("stage")]
            new = sorted({max(1, min(n, round(i * n / n0))) for i in idx})
            e.set("out_features", [f"stage{i}" for i in new], "remapped",
                  "backbone outputs mapped to the new depth")  # fmt: skip
            if isinstance(e.get("out_indices"), list):
                e.set("out_indices", new, "remapped", "backbone outputs mapped to the new depth")


def rule_for_transformers(class_name: str, cfg: dict) -> Rule:
    mt = (cfg.get("model_type") or "").lower()
    if mt.startswith(("clip", "siglip", "chinese_clip", "altclip")) or class_name.startswith(
        ("CLIP", "Siglip", "StableDiffusionSafetyChecker")
    ):
        return CLIPLike()
    if (
        "vision_config" in cfg
        and ("text_config" in cfg or "hidden_size" in cfg)
        and mt not in ("clip", "siglip", "siglip2")
    ):
        return VisionLanguage()
    if mt.startswith("dinov") or "out_features" in cfg or "stage_names" in cfg:
        return DinoLike()
    return Rule()
