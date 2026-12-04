"""Built doubles: they load with the original classes, run, and their reports have no failures."""

import json

import pytest
import torch

from doubler.report import write_report

ALL = ["sd15", "sdxl", "sd35m", "flux1-dev", "flux2-klein", "flux3-klein", "qwen-image", "qwen3-0.6b",
       "clip-vit-l", "siglip-so400m", "dinov2-base"]  # fmt: skip


@pytest.mark.parametrize("name", ALL)
def test_double_has_no_failed_checks(built, name):
    d = built(name)
    fails = [c for c in d.report["checks"] if c["status"] == "fail"]
    assert not fails, fails
    run = [c for c in d.report["checks"] if c["id"] == "run"][0]
    assert run["status"] in ("pass", "skip"), run
    assert (d.path / "fidelity.md").is_file() and (d.path / "README.md").is_file()
    assert d.plan.total_bytes <= d.plan.budget


def test_tight_budget_double_still_runs(built):
    d = built("sd15", budget="20MB")
    run = [c for c in d.report["checks"] if c["id"] == "run"][0]
    assert run["status"] == "pass", run


def test_pipeline_images_have_the_original_shape(built):
    d = built("flux1-dev")
    run = [c for c in d.report["checks"] if c["id"] == "run"][0]
    assert "images (1, 128, 128, 3)" in run["detail"] and "bfloat16" in run["detail"]


def test_tokenizer_and_scheduler_files_are_verbatim(built, tmp_path):
    from conftest import fixture_path

    d = built("flux2-klein")
    src = fixture_path("flux2-klein")
    for rel in (
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "scheduler/scheduler_config.json",
        "model_index.json",
        "text_encoder/generation_config.json",
    ):
        assert (d.path / rel).read_bytes() == (src / rel).read_bytes(), rel


def test_weights_are_in_the_original_dtype(built):
    from safetensors import safe_open

    d = built("flux1-dev")
    with safe_open(str(d.path / "transformer/diffusion_pytorch_model.safetensors"), "pt") as f:
        dtypes = {f.get_slice(k).get_dtype() for k in f.keys()}  # noqa: SIM118 - not a dict
    assert dtypes == {"BF16"}


def test_vae_batch_norm_statistics_copied(built):
    from diffusers import AutoencoderKLFlux2

    d = built("flux2-klein")
    vae = AutoencoderKLFlux2.from_pretrained(str(d.path), subfolder="vae")
    mean = torch.linspace(-0.5, 0.5, 128).to(torch.bfloat16).float()  # stored in the double's bf16
    assert torch.equal(vae.bn.running_mean.float(), mean)
    check = [c for c in d.report["checks"] if c["id"] == "latent.statistics"][0]
    assert check["status"] == "pass"


def test_modular_index_kept_and_components_load(built):
    d = built("flux3-klein")
    run = [c for c in d.report["checks"] if c["id"] == "run"][0]
    assert run["status"] == "pass" and "without the Hub" in run["detail"], run
    idx = json.loads((d.path / "modular_model_index.json").read_text())
    assert idx["_blocks_class_name"] == "Flux3DistilledAutoBlocks"
    loads = [c for c in d.report["checks"] if c["id"] == "load"]
    assert {c["component"] for c in loads} == {"text_encoder", "transformer", "vae"}
    assert all(c["status"] == "pass" for c in loads)


def test_report_is_reproducible_from_the_folder_alone(built):
    d = built("sd15")
    again = write_report(d.path, run=False)
    assert again["summary"]["fail"] == 0
    assert any(c["id"] == "files.verbatim" and c["status"] == "pass" for c in again["checks"])


def test_tampered_file_is_caught(built, tmp_path):
    import shutil

    d = built("dinov2-base")
    copy = tmp_path / "copy"
    shutil.copytree(d.path, copy)
    (copy / "preprocessor_config.json").write_text("{}")
    rep = write_report(copy, run=False)
    bad = [c for c in rep["checks"] if c["id"] == "files.verbatim"][0]
    assert bad["status"] == "fail" and "preprocessor_config.json" in bad["detail"]


def test_language_model_double_generates(built):
    d = built("qwen3-0.6b")
    run = [c for c in d.report["checks"] if c["id"] == "run"][0]
    assert "vocab 151936" in run["detail"]
    assert json.loads((d.path / "generation_config.json").read_text())["eos_token_id"] == [
        151645,
        151643,
    ]


def test_cli_plan_and_make(tmp_path, capsys):
    from conftest import fixture_path

    from doubler.cli import main

    assert main(["plan", str(fixture_path("dinov2-base")), "--budget", "5MB"]) == 0
    assert "Dinov2Model" in capsys.readouterr().out
    out = tmp_path / "d"
    assert main(["make", str(fixture_path("dinov2-base")), "--budget", "5MB", "-o", str(out)]) == 0
    assert (out / "fidelity.json").is_file()


def test_gguf_export(built, tmp_path):
    gguf = pytest.importorskip("gguf")
    from doubler.gguf import export

    d = built("flux1-dev")
    path = export(d.path, "transformer", tmp_path / "t.gguf")
    r = gguf.GGUFReader(str(path))
    names = {t.name for t in r.tensors}
    assert "x_embedder.weight" in names
    assert bytes(r.fields["general.architecture"].parts[-1]).decode() == "flux"


def test_wiring_is_rechecked_from_the_double(built, tmp_path):
    import shutil

    d = built("sdxl")
    wired = [c for c in d.report["checks"] if c["id"] == "wiring"]
    assert len(wired) == 2 and all(c["status"] == "pass" for c in wired)
    copy = tmp_path / "copy"
    shutil.copytree(d.path, copy)
    cfg = json.loads((copy / "unet/config.json").read_text())
    cfg["cross_attention_dim"] += 8
    (copy / "unet/config.json").write_text(json.dumps(cfg))
    rep = write_report(copy, run=False)
    bad = [c for c in rep["checks"] if c["id"] == "wiring" and c["status"] == "fail"]
    assert bad and "cross_attention_dim" in bad[0]["detail"]


def test_load_dtype_follows_the_originals_config(tmp_path):
    """SDXL's text encoders: float32 weights under a config.json that says float16. With
    dtype="auto" transformers follows the config, for the original as for the double: no warning."""
    import json

    import torch
    import transformers as T

    from doubler import make

    src = tmp_path / "orig"
    cfg = T.CLIPTextConfig(hidden_size=64, intermediate_size=128, num_attention_heads=2,
                           num_hidden_layers=2, vocab_size=1000)  # fmt: skip
    T.CLIPTextModel(cfg).to(torch.float32).save_pretrained(src)
    c = json.loads((src / "config.json").read_text())
    c["torch_dtype"] = c["dtype"] = "float16"
    (src / "config.json").write_text(json.dumps(c))
    d = make(src, budget="1MB", out=tmp_path / "d")
    load = next(c for c in d.report["checks"] if c["id"] == "load")
    assert load["status"] == "pass" and "as the original" in load["detail"], load
