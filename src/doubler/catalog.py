"""Models by GRADIENT catalog id: repo locations, download patterns, variants and dtypes.

GRADIENT's ``config/model_catalog.yaml`` is the one place that says where each model lives and
which of its files a run needs (verified repo ids, ``allow_patterns`` that skip single-file
copies and unused precisions, the weight variant, the dtype, whether it is gated). doubler reads
it rather than keeping its own list:

    from doubler import catalog
    entry = catalog.get("flux2-klein-4b")              # from GRADIENT on GitHub, or a local path
    folder = catalog.fetch(entry, "/kaggle/temp/models")  # only the files the catalog lists
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

CATALOG_URL = (
    "https://raw.githubusercontent.com/sandner-art/GRADIENT/main/config/model_catalog.yaml"
)
# types doubler can double (diffusers pipelines and transformers models); LoRAs, GGUF files,
# ControlNets and single-file checkpoints are not models of their own
DOUBLABLE = ("diffusers", "transformers")


def load(source: str | os.PathLike | None = None) -> dict[str, dict]:
    """The catalog (GRADIENT's on GitHub by default, or a local file) as {id: entry}."""
    import yaml

    source = source or os.environ.get("GRADIENT_CATALOG") or CATALOG_URL
    if str(source).startswith(("http://", "https://")):
        from huggingface_hub import get_session

        r = get_session().get(str(source))
        r.raise_for_status()
        text = r.text
    else:
        text = Path(source).read_text(encoding="utf-8")
    doc = yaml.safe_load(text) or {}
    return {m["id"]: m for m in doc.get("models", []) if isinstance(m, dict) and m.get("id")}


def get(model_id: str, source=None) -> dict:
    cat = load(source)
    if model_id not in cat:
        near = [k for k in cat if model_id.split("-")[0] in k][:8]
        raise KeyError(
            f"{model_id!r} is not in the catalog"
            + (f"; did you mean {', '.join(near)}?" if near else "")
        )
    return cat[model_id]


def doublable(entry: dict) -> bool:
    return entry.get("type") in DOUBLABLE and not entry.get("files")


def fetch(entry: dict, root: str | os.PathLike, token: str | None = None) -> Path:
    """Download an entry's files (its allow/ignore patterns) to root/<id>; returns the folder."""
    from huggingface_hub import snapshot_download

    target = Path(root) / entry["id"]
    snapshot_download(
        entry["repo_id"], revision=entry.get("revision") or None, local_dir=str(target),
        allow_patterns=entry.get("allow_patterns") or None,
        ignore_patterns=entry.get("ignore_patterns") or None, token=token,
    )  # fmt: skip
    # the model card (licence) is small and useful even when the patterns leave it out
    with contextlib.suppress(Exception):
        snapshot_download(entry["repo_id"], revision=entry.get("revision") or None, local_dir=str(target),
                          allow_patterns=["README.md", "LICENSE*"], token=token)  # fmt: skip
    return target
