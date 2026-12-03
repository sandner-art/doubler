"""What a model folder is: a diffusers pipeline, a modular pipeline, one diffusers model, or a
transformers model; and which of its parts are models (to double), schedulers, tokenizers or
processors (to copy as they are)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field

from .snapshot import Snapshot

MODEL, SCHEDULER, TOKENIZER, PROCESSOR, OTHER = (
    "model",
    "scheduler",
    "tokenizer",
    "processor",
    "other",
)


@dataclass
class Component:
    name: str  # 'unet', 'text_encoder', or '' for a single-model repo
    library: (
        str  # 'diffusers', 'transformers', or a diffusers pipeline module like 'stable_diffusion'
    )
    class_name: str
    subfolder: str
    kind: str
    config: dict | None = None
    external: str | None = None  # a modular-index entry pointing at another repo

    @property
    def config_file(self) -> str:
        name = "scheduler_config.json" if self.kind == SCHEDULER else "config.json"
        return f"{self.subfolder}/{name}" if self.subfolder else name


@dataclass
class Layout:
    kind: (
        str  # 'diffusers-pipeline' | 'modular-pipeline' | 'diffusers-model' | 'transformers-model'
    )
    pipeline_class: str | None
    index_file: str | None
    index: dict | None
    components: dict[str, Component] = field(default_factory=dict)

    @property
    def models(self) -> dict[str, Component]:
        return {n: c for n, c in self.components.items() if c.kind == MODEL and not c.external}

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "pipeline_class": self.pipeline_class,
            "components": {
                n or ".": {"library": c.library, "class": c.class_name, "kind": c.kind,
                           "subfolder": c.subfolder, **({"external": c.external} if c.external else {})}
                for n, c in self.components.items()
            },
        }  # fmt: skip


def kind_of(library: str, class_name: str) -> str:
    if class_name.endswith("Scheduler") or class_name.endswith("SchedulerOutput"):
        return SCHEDULER
    if "Tokenizer" in class_name:
        return TOKENIZER
    if any(s in class_name for s in ("Processor", "FeatureExtractor")):
        return PROCESSOR
    if library in ("diffusers", "transformers") or library.isidentifier():
        return MODEL
    return OTHER


def resolve_class(library: str, class_name: str):
    if library in ("diffusers", "transformers"):
        return getattr(importlib.import_module(library), class_name)
    try:  # a pipeline-specific module, e.g. ['stable_diffusion', 'StableDiffusionSafetyChecker']
        return getattr(importlib.import_module(f"diffusers.pipelines.{library}"), class_name)
    except (ImportError, AttributeError):
        return getattr(importlib.import_module(library), class_name)


def detect(snap: Snapshot) -> Layout:
    if (idx := snap.json("model_index.json")) is not None:
        lay = Layout("diffusers-pipeline", idx.get("_class_name"), "model_index.json", idx)
        for name, entry in idx.items():
            if name.startswith("_") or not isinstance(entry, list) or entry[0] is None:
                continue
            lib, cls = entry[0], entry[1]
            lay.components[name] = _component(snap, name, lib, cls, name)
        return lay
    if (idx := snap.json("modular_model_index.json")) is not None:
        blocks = idx.get("_blocks_class_name") or idx.get("_class_name")
        lay = Layout("modular-pipeline", blocks, "modular_model_index.json", idx)
        for name, entry in idx.items():
            if name.startswith("_") or not isinstance(entry, list) or entry[0] is None:
                continue
            lib, cls = entry[0], entry[1]
            spec = entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else {}
            sub = spec.get("subfolder") or name
            comp = _component(snap, name, lib, cls, sub)
            if not (snap.root / sub).is_dir():
                comp.external = spec.get("pretrained_model_name_or_path") or "?"
            lay.components[name] = comp
        return lay
    cfg = snap.json("config.json")
    if cfg is None:
        raise ValueError(
            f"{snap.source}: no model_index.json, modular_model_index.json or config.json"
        )
    if "_class_name" in cfg:
        lay = Layout("diffusers-model", None, None, None)
        lay.components[""] = Component("", "diffusers", cfg["_class_name"], "", MODEL, cfg)
        return lay
    lay = Layout("transformers-model", None, None, None)
    lay.components[""] = Component("", "transformers", transformers_class(cfg), "", MODEL, cfg)
    return lay


def _component(snap: Snapshot, name: str, lib: str, cls: str, sub: str) -> Component:
    kind = kind_of(lib, cls)
    comp = Component(name, lib, cls, sub, kind)
    if kind in (MODEL, SCHEDULER):
        comp.config = snap.json(comp.config_file)
        if comp.config is None and kind == MODEL:
            comp.kind = OTHER  # nothing to double without a config (e.g. a missing safety checker)
    return comp


def transformers_class(cfg: dict) -> str:
    """The class a transformers config.json is meant for."""
    if cfg.get("architectures"):
        return cfg["architectures"][0]
    from transformers import AutoModel

    model_cls = AutoModel._model_mapping[_config_class(cfg)]
    return model_cls.__name__


def _config_class(cfg: dict):
    from transformers import AutoConfig

    return type(AutoConfig.for_model(cfg["model_type"]))
