"""GRADIENT's catalog as the source of repo locations (a local copy of its schema here; the
real one is read from GitHub by default)."""

import textwrap

import pytest

from doubler import catalog

CAT = textwrap.dedent("""
    version: 1
    models:
      - id: sd15
        type: diffusers
        repo_id: stable-diffusion-v1-5/stable-diffusion-v1-5
        revision: main
        files: null
        allow_patterns: ["model_index.json", "*/config.json", "*.fp16.safetensors"]
        variant: fp16
        torch_dtype: float16
        gated: false
        size_gb: 2.74
      - id: lora-lcm-sd15
        type: lora
        repo_id: latent-consistency/lcm-lora-sdv1-5
        files: ["pytorch_lora_weights.safetensors"]
      - id: flux3-klein
        type: diffusers
        repo_id: black-forest-labs/flux-3-image-klein
        torch_dtype: bfloat16
        gated: true
""")


@pytest.fixture
def cat_file(tmp_path):
    p = tmp_path / "model_catalog.yaml"
    p.write_text(CAT)
    return p


def test_entries_by_id(cat_file):
    cat = catalog.load(cat_file)
    assert set(cat) == {"sd15", "lora-lcm-sd15", "flux3-klein"}
    e = catalog.get("sd15", cat_file)
    assert e["variant"] == "fp16" and e["allow_patterns"][-1] == "*.fp16.safetensors"


def test_only_models_are_doublable(cat_file):
    cat = catalog.load(cat_file)
    assert catalog.doublable(cat["sd15"]) and catalog.doublable(cat["flux3-klein"])
    assert not catalog.doublable(cat["lora-lcm-sd15"])


def test_unknown_id_suggests_near_ones(cat_file):
    with pytest.raises(KeyError, match="flux3-klein"):
        catalog.get("flux3", cat_file)


def test_env_points_at_a_catalog(cat_file, monkeypatch):
    monkeypatch.setenv("GRADIENT_CATALOG", str(cat_file))
    assert "sd15" in catalog.load()
