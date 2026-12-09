"""Running a modular pipeline (FLUX.3) from a folder, without the Hub.

A modular checkpoint's ``modular_model_index.json`` points each component at a Hub repo, so
``load_components`` would fetch the original's weights. Here the blocks are initialised from the
folder and the components are loaded from its subfolders and handed over with
``update_components``. Sub-blocks whose components the checkpoint does not ship (FLUX.3's
prompt upsampler) are dropped, and a text-only processor stands in when the real one cannot load
(Qwen3-VL's processor needs torchvision for its video part; text needs only the tokenizer and the
chat template).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import torch

from .layout import Layout, resolve_class


class TextProcessor:
    """A processor's text side: `.tokenizer` and `apply_chat_template`."""

    def __init__(self, tokenizer, chat_template: str | None):
        self.tokenizer = tokenizer
        self.chat_template = chat_template or getattr(tokenizer, "chat_template", None)

    def apply_chat_template(self, messages, **kw):
        kw.setdefault("chat_template", self.chat_template)
        return self.tokenizer.apply_chat_template(messages, **kw)

    def __call__(self, *a, **kw):
        return self.tokenizer(*a, **kw)


def processor(folder: Path):
    try:
        from transformers import AutoProcessor

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return AutoProcessor.from_pretrained(str(folder))
    except Exception:  # noqa: BLE001 - e.g. torchvision missing: fall back to text only
        from transformers import AutoTokenizer

        template = None
        if (folder / "chat_template.json").is_file():
            template = json.loads((folder / "chat_template.json").read_text())["chat_template"]
        elif (folder / "chat_template.jinja").is_file():
            template = (folder / "chat_template.jinja").read_text()
        return TextProcessor(AutoTokenizer.from_pretrained(str(folder)), template)


def blocks_for(layout: Layout):
    import diffusers

    idx = layout.index or {}
    absent = {k for k, v in idx.items() if isinstance(v, list) and v and v[0] is None}
    # entries that point at another repo, not shipped here (FLUX.3's prompt upsampler and its
    # processor: black-forest-labs/flux-3-image-klein-pup, 18.8 GB, not downloaded)
    absent |= {k for k, c in layout.components.items() if c.external}
    blocks = getattr(diffusers, layout.pipeline_class)()
    for name, sb in list((getattr(blocks, "sub_blocks", None) or {}).items()):
        need = {c.name for c in getattr(sb, "expected_components", [])}
        if need & absent:
            blocks.sub_blocks.pop(name)
    return blocks


def load(
    path: Path, layout: Layout, dtype: torch.dtype, device: str = "cpu", modules: dict | None = None
):
    """The modular pipeline of a folder, with its models (loaded here unless given)."""
    path = Path(path)
    pipe = blocks_for(layout).init_pipeline(str(path))
    comps = dict(modules or {})
    for name, comp in layout.models.items():
        if name in comps:
            continue
        cls = resolve_class(comp.library, comp.class_name)
        sub = {"subfolder": comp.subfolder}
        if comp.library == "diffusers":
            dt = torch.float32 if comp.class_name.startswith("Autoencoder") else dtype
            comps[name] = cls.from_pretrained(str(path), torch_dtype=dt, **sub).to(device)
        else:
            comps[name] = cls.from_pretrained(str(path), dtype=dtype, **sub).to(device)
    for name, comp in layout.components.items():
        if comp.external:  # another repo's, not in this folder: its sub-blocks are dropped
            continue
        if comp.kind in ("tokenizer", "processor") and name not in comps:
            comps[name] = processor(path / comp.subfolder if comp.subfolder else path)
    pipe.update_components(**comps)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    return pipe


def is_modular(pipe) -> bool:
    return type(pipe).__module__.startswith("diffusers.modular_pipelines")
