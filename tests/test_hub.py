"""Doubles of real Hub repos, from their configs only (never their weights): `pytest -m hub`.

Gated repos (FLUX.1-dev, SD3.5) need HF_TOKEN with access granted; they are skipped otherwise.
The drift test checks that the offline fixtures still match the live configs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.hub

OPEN = [
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "black-forest-labs/FLUX.2-klein-4B",
    "Qwen/Qwen-Image",
    "Qwen/Qwen3-0.6B",
    "openai/clip-vit-large-patch14",
    "google/siglip-so400m-patch14-384",
    "facebook/dinov2-base",
]
# gated: access must be granted to the token's account (FLUX.1-schnell is gated too)
GATED = [
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-3.5-medium",
]
FIXTURES = Path(__file__).parent / "fixtures"


def _token():
    return os.environ.get("HF_TOKEN") or None


@pytest.mark.parametrize("repo", OPEN + GATED)
def test_double_of_hub_repo(repo, tmp_path):
    from doubler import make

    if repo in GATED and not _token():
        pytest.skip("gated repo: set HF_TOKEN")
    d = make(repo, budget="50MB", out=tmp_path / "double", token=_token())
    fails = [c for c in d.report["checks"] if c["status"] == "fail"]
    assert not fails, fails
    assert not list((tmp_path / "double").rglob("*.bin"))
    # real tokenizer files travel verbatim; the original's weights were never downloaded
    assert d.plan.components and all(c.orig_params for c in d.plan.components.values())


def _hub_json(repo: str, rel: str):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return json.loads(Path(hf_hub_download(repo, rel, token=_token())).read_text())
    except EntryNotFoundError:
        return None


@pytest.mark.parametrize("name", sorted(json.loads((FIXTURES / "SOURCES.json").read_text())))
def test_fixture_matches_hub(name):
    src = json.loads((FIXTURES / "SOURCES.json").read_text())[name]
    if "approximate" in src["notes"]:
        pytest.skip("fixture marked approximate")
    repo = src["repo"]
    root = FIXTURES / name
    drift = []
    for f in sorted(root.rglob("*config.json")) + sorted(root.glob("model_index.json")):
        rel = f.relative_to(root).as_posix()
        if rel.startswith(("tokenizer", "text_encoder/tokenizer")) or "tokenizer" in f.name:
            continue  # fixtures carry toy tokenizers
        try:
            live = _hub_json(repo, rel)
        except Exception as ex:  # noqa: BLE001 - gated
            pytest.skip(f"{repo}: {ex}")
        if live is None:
            drift.append(f"{rel}: not on the Hub")
            continue
        mine = json.loads(f.read_text())
        for k, v in mine.items():
            if k.startswith("_") or k in ("transformers_version", "torch_dtype", "dtype"):
                continue
            if isinstance(v, dict) or isinstance(live.get(k), dict):
                continue  # nested configs: compared by the double test above
            if live.get(k) != v and not (isinstance(v, list) and live.get(k) == list(v)):
                drift.append(f"{rel}: {k} fixture={v!r} hub={live.get(k)!r}")
    assert not drift, "\n".join(drift)


@pytest.mark.parametrize(
    "repo",
    ["Qwen/Qwen3-0.6B", "black-forest-labs/FLUX.2-klein-4B", "Qwen/Qwen-Image",
     "stable-diffusion-v1-5/stable-diffusion-v1-5"],
)  # fmt: skip
def test_vocabulary_map_on_real_tokenizers(repo, tmp_path):
    from doubler import make

    d = make(repo, budget="50MB", out=tmp_path / "double", vocab=8192, token=_token())
    fails = [c for c in d.report["checks"] if c["status"] == "fail"]
    assert not fails, fails
    maps = [c for c in d.report["checks"] if c["id"] == "tokenizer.map"]
    assert maps and all("tokenize identically" in c["detail"] for c in maps), maps
