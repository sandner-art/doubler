"""Plans of every fixture: what a double must keep, without building it."""

import pytest
from conftest import fixture_path

from doubler import plan_double

ALL = ["sd15", "sdxl", "sd35m", "flux1-dev", "flux2-klein", "flux3-klein", "qwen-image", "qwen3-0.6b",
       "clip-vit-l", "siglip-so400m", "dinov2-base"]  # fmt: skip


def _plan(name, budget="50MB", **kw):
    return plan_double(fixture_path(name), budget=budget, **kw)[1]


@pytest.mark.parametrize("name", ALL)
def test_plans_fit_the_budget_and_declare_every_change(name):
    p = _plan(name)
    assert p.total_bytes <= p.budget, p.warnings
    for cp in p.components.values():
        assert cp.params > 0
        for ch in cp.changes:
            assert ch.reason and ch.kind
            # interface fields are never touched
            assert ch.field.rsplit(".", 1)[-1] not in (
                "vocab_size", "in_channels", "out_channels", "latent_channels", "patch_size",
                "sample_size", "max_position_embeddings", "image_size", "scaling_factor",
                "shift_factor", "latents_mean", "latents_std", "rope_theta", "bos_token_id",
                "eos_token_id", "pad_token_id", "image_token_id",
            ), ch  # fmt: skip


@pytest.mark.parametrize(
    "name", ["sd15", "sdxl", "sd35m", "flux1-dev", "flux2-klein", "flux3-klein"]
)
def test_vae_keeps_its_levels(name):
    p = _plan(name)
    orig, new = p.components["vae"].original, p.components["vae"].config
    assert len(new["block_out_channels"]) == len(
        orig["block_out_channels"]
    )  # same vae_scale_factor
    assert new["latent_channels"] == orig["latent_channels"]


def test_qwen_image_vae_keeps_temporal_downsampling():
    v = _plan("qwen-image").components["vae"].config
    assert v["temperal_downsample"] == [False, True, True] and v["z_dim"] == 16
    assert v["dim_mult"] == [1, 2, 4, 4]


def test_flux_wiring_and_rope():
    p = _plan("flux1-dev")
    t, clip, t5 = (
        p.components[n].config for n in ("transformer", "text_encoder", "text_encoder_2")
    )
    assert t["joint_attention_dim"] == t5["d_model"]
    assert t["pooled_projection_dim"] == clip["hidden_size"]
    assert t["attention_head_dim"] == 128 and t["axes_dims_rope"] == [16, 56, 56]
    assert t["num_layers"] == 2 and t["num_single_layers"] == 2
    assert p.components["transformer"].dtype == "bfloat16"
    assert clip["num_hidden_layers"] >= 2  # penultimate layer exists


def test_sdxl_wiring():
    p = _plan("sdxl")
    u, te, te2 = (p.components[n].config for n in ("unet", "text_encoder", "text_encoder_2"))
    assert u["cross_attention_dim"] == te["hidden_size"] + te2["hidden_size"]
    assert (
        u["projection_class_embeddings_input_dim"]
        == te2["projection_dim"] + 6 * u["addition_time_embed_dim"]
    )
    assert len(u["block_out_channels"]) == 3 and u["sample_size"] == 128


def test_sd3_wiring_and_dual_attention():
    p = _plan("sd35m")
    t, te, te2, t5 = (
        p.components[n].config
        for n in ("transformer", "text_encoder", "text_encoder_2", "text_encoder_3")
    )
    assert t5["d_model"] >= te["hidden_size"] + te2["hidden_size"]  # SD3 pads CLIP to T5 width
    assert t["joint_attention_dim"] == t5["d_model"]
    assert t["pooled_projection_dim"] == te["projection_dim"] + te2["projection_dim"]
    assert t["caption_projection_dim"] == t["num_attention_heads"] * t["attention_head_dim"]
    assert 0 < len(t["dual_attention_layers"]) < t["num_layers"]  # both kinds of layer kept


def test_flux2_klein_reads_layers_9_18_27():
    p = _plan("flux2-klein")
    te = p.components["text_encoder"].config
    assert te["num_hidden_layers"] >= 27
    assert p.wiring.taps["text_encoder"].indices == (9, 18, 27)
    t = p.components["transformer"].config
    assert t["joint_attention_dim"] == 3 * te["hidden_size"]
    assert te["num_attention_heads"] // te["num_key_value_heads"] == 4  # GQA ratio kept


def test_flux3_modular_reads_32_layers():
    p = _plan("flux3-klein")
    assert p.layout.kind == "modular-pipeline"
    te = p.components["text_encoder"].config
    assert te["text_config"]["num_hidden_layers"] >= 32
    assert (
        p.components["transformer"].config["joint_attention_dim"]
        == 8 * te["text_config"]["hidden_size"]
    )
    assert te["vision_config"]["out_hidden_size"] == te["text_config"]["hidden_size"]
    hd = te["text_config"]["head_dim"]
    # the published config is transformers 4.57's (rope_scaling); transformers 5 writes rope_parameters
    rope = te["text_config"].get("rope_parameters") or te["text_config"]["rope_scaling"]
    assert sum(rope["mrope_section"]) == hd // 2


def test_flux2_vae_statistics_are_planned_for_copying():
    p = _plan("flux2-klein")
    assert sorted(p.components["vae"].statistics) == ["bn.running_mean", "bn.running_var"]
    assert _plan("flux2-klein", statistics=False).components["vae"].statistics == []


def test_bigger_budget_gives_wider_doubles():
    small, big = _plan("flux1-dev", "30MB"), _plan("flux1-dev", "200MB")
    assert big.components["transformer"].knobs.s > small.components["transformer"].knobs.s
    assert big.total_bytes > small.total_bytes


def test_tight_budget_shrinks_head_size_and_says_so():
    p = _plan("flux1-dev", "12MB")
    changes = [c for c in p.changes if c.kind == "head_dim"]
    assert changes, "expected head sizes to be reduced"
    t = p.components["transformer"].config
    assert sum(t["axes_dims_rope"]) == t["attention_head_dim"]


def test_qwen3_lm_keeps_gqa_and_head_dim():
    c = _plan("qwen3-0.6b").components[""].config
    assert c["head_dim"] == 128 and c["num_attention_heads"] // c["num_key_value_heads"] == 2
    assert c["vocab_size"] == 151936 and c["tie_word_embeddings"] is True


def test_l2_unets_drop_whole_heads_and_groups():
    """SD 1.5's 8 heads per level (40, 80, 160 channels each) and 32 GroupNorm groups: an L2
    double keeps fewer heads of the same size and the original's first groups whole, so the
    leading channels it inherits are whole heads and whole groups."""
    from doubler.api import plan_double

    _, p = plan_double(fixture_path("sd15"), "L2", "600MB", min_layers=4)
    ch = {c.field: c.double for c in p.components["unet"].changes}
    assert ch["block_out_channels"] == [80, 160, 320, 320]
    assert ch["attention_head_dim"] == 2 and ch["norm_num_groups"] == 8
    _, p0 = plan_double(fixture_path("sd15"), "L0", "600MB", min_layers=4)
    assert "attention_head_dim" not in {c.field for c in p0.components["unet"].changes}


def test_l2_plans_keep_head_sizes():
    """L2 inherits heads whole: no head-size halving, a warning when that misses the budget."""
    p0, p2 = _plan("flux2-klein", level="L0"), _plan("flux2-klein", level="L2")
    assert any(c.knobs.r for c in p0.components.values())
    assert not any(c.knobs.r for c in p2.components.values())
    assert any("L2 keeps head sizes" in w for w in p2.warnings)
    with pytest.raises(ValueError):
        _plan("sd15", level="L3")


@pytest.mark.parametrize("budget", ["50MB", "30MB", "20MB"])
def test_sd15_unet_follows_the_text_encoder_not_the_safety_checker(budget):
    # the safety checker's CLIP text tower has the same width (768) as the text encoder in the
    # original; when the budget narrows the encoder, the UNet must follow the encoder
    p = _plan("sd15", budget)
    assert p.components["text_encoder"].knobs.r > 0 or budget == "50MB"
    u, te = p.components["unet"].config, p.components["text_encoder"].config
    assert u["cross_attention_dim"] == te["hidden_size"]


def test_focus_gives_the_denoiser_the_budget_first():
    src = fixture_path("flux2-klein")
    _, even = plan_double(src, "L2", "1.5GB", dtype="bfloat16", min_layers=8)
    _, focus = plan_double(src, "L2", "1.5GB", dtype="bfloat16", min_layers=8, focus=["transformer"])
    assert focus.total_bytes <= 1.5e9 and even.total_bytes <= 1.5e9
    t_even, t_focus = even.components["transformer"].params, focus.components["transformer"].params
    assert t_focus > 4 * t_even
    heads = {c.field: c.double for c in focus.components["transformer"].changes}
    assert heads["num_attention_heads"] == 8 and heads["num_single_layers"] == 8
    # without focus, nothing changes
    _, plain = plan_double(src, "L2", "1.5GB", dtype="bfloat16", min_layers=8, focus=None)
    assert plain.total_bytes == even.total_bytes
