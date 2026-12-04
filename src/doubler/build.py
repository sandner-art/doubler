"""Materialising a plan: random weights in the original dtype, original files copied verbatim."""

from __future__ import annotations

import json
import warnings
import zlib
from pathlib import Path

from . import __version__
from .layout import MODEL, SCHEDULER
from .plan import Plan, instantiate
from .sizes import fmt_params, fmt_size
from .snapshot import Snapshot, copy_file, replace_file

META_DIR = "_doubler"


def build(snap: Snapshot, plan: Plan, out: Path, seed: int = 0) -> Path:
    import torch

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    layout = plan.layout
    written: set[str] = set()
    for name, cp in plan.components.items():
        comp = layout.components[name]
        torch.manual_seed(seed + zlib.crc32(name.encode()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = instantiate(comp, cp.config, device="cpu")
            model.to(getattr(torch, cp.dtype))
            if cp.statistics:
                _copy_statistics(snap, comp.subfolder, model, cp.statistics)
            target = out / comp.subfolder if comp.subfolder else out
            model.save_pretrained(target, safe_serialization=True)
        cfg_rel = comp.config_file
        replace_file(out / cfg_rel, json.dumps(cp.config, indent=2) + "\n")
        written.add(cfg_rel)
        del model
    # everything else (tokenizers, schedulers, processors, chat templates, indices, licences)
    for rel in snap.copyable_files():
        if rel in written or rel == "README.md":
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        copy_file(snap.path(rel), dst)
    rewritten = _apply_vocab(snap, plan, out)
    _write_meta(snap, plan, out, rewritten)
    _write_card(snap, plan, out)
    return out


def _copy_statistics(snap: Snapshot, folder: str, model, names: list[str]) -> None:
    import torch

    tensors = snap.read_tensors(names, folder)
    bufs = dict(model.named_buffers())
    with torch.no_grad():
        for n, t in tensors.items():
            bufs[n].copy_(t.to(bufs[n].dtype))


def _apply_vocab(snap: Snapshot, plan: Plan, out: Path) -> dict[str, str]:
    """Rewrite tokenizers (and generation configs) under the plan's vocabulary maps; the
    originals are kept in _doubler/original. Returns rewritten file -> original sha256."""
    from .vocab import remap_config, write_tokenizer

    rewritten: dict[str, str] = {}
    for enc, m in plan.wiring.vocab.items():
        src = snap.root / m.folder if m.folder else snap.root
        dst = out / m.folder if m.folder else out
        keep = out / META_DIR / "original" / m.folder
        keep.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and ("token" in f.name or f.name in ("vocab.json", "merges.txt", "special_tokens_map.json")
                                or f.name.endswith((".model", ".tiktoken", ".jinja"))):  # fmt: skip
                copy_file(f, keep / f.name)
        for name in write_tokenizer(src, dst, m):
            base = name.removesuffix(" (removed)")
            rel = f"{m.folder}/{base}" if m.folder else base
            rewritten[rel] = sha256(src / base) if (src / base).is_file() else ""
        sub = plan.layout.models[enc].subfolder
        gen = out / sub / "generation_config.json" if sub else out / "generation_config.json"
        if gen.is_file() and snap.path(gen.relative_to(out).as_posix()).is_file():
            cfg = remap_config(json.loads(gen.read_text(encoding="utf-8")), m)
            replace_file(gen, json.dumps(cfg, indent=2) + "\n")
            rel = gen.relative_to(out).as_posix()
            rewritten[rel] = sha256(snap.path(rel))
    return rewritten


def _write_meta(snap: Snapshot, plan: Plan, out: Path, rewritten: dict | None = None) -> None:
    meta = out / META_DIR
    (meta / "original").mkdir(parents=True, exist_ok=True)
    for _name, comp in plan.layout.components.items():
        if comp.kind in (MODEL, SCHEDULER) and snap.path(comp.config_file).is_file():
            dst = meta / "original" / comp.config_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            copy_file(snap.path(comp.config_file), dst)
    for rel in ("README.md", plan.layout.index_file):
        if rel and snap.path(rel).is_file():
            copy_file(snap.path(rel), meta / "original" / rel)
    rewritten = rewritten or {}
    copied = {rel: sha256(snap.path(rel)) for rel in snap.copyable_files()
              if (out / rel).is_file() and rel != "README.md" and not _is_model_config(plan, rel)
              and rel not in rewritten}  # fmt: skip
    doc = {"doubler": __version__, "snapshot": snap.describe(), "plan": plan.to_dict(),
           "copied_files": copied, "rewritten_files": rewritten, "licence": licence_of(snap),
           "taken": taken(plan, snap)}  # fmt: skip
    replace_file(meta / "plan.json", json.dumps(doc, indent=2, default=str) + "\n")


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_model_config(plan: Plan, rel: str) -> bool:
    return any(plan.layout.components[n].config_file == rel for n in plan.components)


def licence_of(snap: Snapshot) -> dict:
    readme = snap.path("README.md")
    if not readme.is_file():
        return {}
    try:
        from huggingface_hub.repocard import metadata_load

        meta = metadata_load(readme) or {}
    except Exception:  # noqa: BLE001 - malformed cards happen
        return {}
    return {k: meta[k] for k in ("license", "license_name", "license_link") if k in meta}


LEVEL_NAMES = {"L0": "shape", "L1": "statistics", "L2": "behaviour"}


def taken(plan: Plan, snap: Snapshot) -> list[str]:
    items = ["configuration files", "tokenizer, processor and scheduler files (verbatim)"]
    if plan.wiring.vocab:
        items[1] = ("processor and scheduler files (verbatim); tokenizers with a vocabulary map ("
                    + ", ".join(f"{m.encoder or 'model'}: {m.size} of {m.old_size} tokens" for m in plan.wiring.vocab.values())
                    + ")")  # fmt: skip
    if plan.level == "L2":
        items.append(
            "the original's weights, sliced to the double's shapes (layers selected, channels and "
            "heads cut; _doubler/inheritance.json): an L2 double is a derivative of the original"
        )
    if plan.level in ("L1", "L2"):
        items.append(
            "activation statistics of the original (per-block RMS, output scales, latent "
            "mean/std; _doubler/stats.json), which the random weights are calibrated to"
        )
    stats = [
        f"{n or '.'}: {', '.join(cp.statistics)}"
        for n, cp in plan.components.items()
        if cp.statistics
    ]
    if stats:
        items.append("running statistics of the latent space (" + "; ".join(stats) + ")")
    return items


def _weights_line(level: str) -> str:
    if level == "L2":
        return ("and its weights are **slices of the original's** (selected layers, cut channels and "
                "heads), calibrated to its activation scales. It is a small model with some of the "
                "original's behaviour, measured in `fidelity.md`; it is no replacement for the original.")  # fmt: skip
    cal = " (calibrated to the original's activation scales)" if level == "L1" else ""
    return (
        f"but its weights are **random**{cal}. It is meant for tests and for research on code "
        "paths, not for generating anything."
    )


def _write_card(snap: Snapshot, plan: Plan, out: Path) -> None:
    lic = licence_of(snap)
    lib = "transformers" if plan.layout.kind == "transformers-model" else "diffusers"
    front = ["---", f"library_name: {lib}"]
    for k, v in lic.items():
        front.append(f"{k}: {v}")
    if not snap.is_local:
        front.append(f"base_model: {snap.source}")
    front += [
        "tags:",
        "- doubler",
        "- test-double",
        "- random-weights" if plan.level != "L2" else "- inherited-weights",
        f"- doubler-{plan.level}",
        "---",
    ]
    orig = sum(c.orig_params or 0 for c in plan.components.values())
    body = f"""
# Double of `{snap.source}` ({plan.level}: {LEVEL_NAMES[plan.level]})

A small **double** of [`{snap.source}`]: it loads with the same classes, takes the same inputs
and returns the same shapes, {_weights_line(plan.level)}

- Built with [doubler](https://github.com/sandner-art/doubler) {__version__}
  from `{snap.source}`{f" at `{snap.revision}`" if snap.revision else ""}.
- Size: {fmt_size(plan.total_bytes)}, {fmt_params(sum(c.params for c in plan.components.values()))} parameters
  (original: {fmt_params(orig) if orig else "unknown"} parameters).
- Taken from the original: {"; ".join(taken(plan, snap))}.{" No weights." if plan.level != "L2" else ""}
- Original licence: {lic.get("license_name") or lic.get("license") or "not stated in its model card"}.
  {"Its weights are slices of the original's: the original's licence applies to this double." if plan.level == "L2" else "The files copied verbatim carry their own terms; check them before you publish this double."}

What it keeps and what it does not is measured in [`fidelity.md`](fidelity.md); every config
change and its reason is in `{META_DIR}/plan.json`.
"""
    replace_file(out / "README.md", "\n".join(front) + "\n" + body)
