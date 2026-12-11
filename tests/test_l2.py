"""L2: the original's weights, sliced (inherit.py), then distilled (distil.py)."""

import json

import pytest
import torch
from conftest import fixture_path
from synthetic import teacher

from doubler import make
from doubler.inherit import Widths, select


def test_depth_selection():
    assert select(28, 2) == [0, 27]
    assert select(12, 4) == [0, 4, 7, 11]
    assert select(2, 1) == [0]  # a UNet block's first resnet: the one that changes channels
    assert select(36, 27, leading=True) == list(range(27))  # layers a pipeline reads by index
    assert select(3, 5) == [0, 1, 2]


def test_layers_that_change_the_residual_stream_are_kept():
    """Qwen3 0.6B's real statistics: its third layer multiplies the residual stream's RMS by 160
    (a massive activation); evenly spaced layers would drop it."""
    from doubler.calibrate import load
    from doubler.inherit import block_scores

    st = load(fixture_path("real-stats") / "qwen3-0.6b.stats.json")
    scores = block_scores(st["components"]["."])["model.layers"]
    assert max(range(28), key=lambda i: scores[i]) == 2
    assert select(28, 4, scores=scores) == [0, 2, 14, 27]
    assert select(28, 4) == [0, 9, 18, 27]
    assert select(28, 4, scores=[0.0] * 28) == [0, 9, 18, 27]  # nothing jumps: evenly spaced


def test_distillation_loss_weighs_every_channel():
    """One huge, nearly constant channel (as in Qwen-type residual streams) must not drown the
    others: losing the small channels must cost far more than a 1 % error on the big one."""
    from doubler.distil import _nmse

    torch.manual_seed(0)
    t = torch.randn(4, 16, 8)
    t[..., 0] = 16000 + 0.5 * torch.randn(4, 16)
    lose_small = t.clone()
    lose_small[..., 1:] = 0
    big_off = t.clone()
    big_off[..., 0] *= 1.01
    assert _nmse(lose_small, t) > 1000 * _nmse(big_off, t)
    # one global variance cannot tell them apart: the small channels are invisible to it
    glob = lambda s: torch.nn.functional.mse_loss(s, t) / t.var()  # noqa: E731
    assert glob(lose_small) < glob(big_off)
    assert _nmse(t, t) == 0


def test_prompt_contrast():
    """The contrast loss sees what the prompt changes and nothing else: a double that matches the
    original's outputs up to a prompt-independent part scores 0; one that ignores the prompt
    scores 1 (all of the difference missed)."""
    from doubler.distil import Widths, _swap, contrast_loss

    W = Widths()
    torch.manual_seed(0)
    base, d = torch.randn(2, 4, 8, 8), 0.05 * torch.randn(2, 4, 8, 8)
    t1, t2 = base + d, base - d  # two prompts: a small difference on a large shared part
    good, _ = contrast_loss(t1, t1 + 3, t2, t2 + 3, W)
    deaf, _ = contrast_loss(t1, base, t2, base, W)
    assert float(good) < 1e-9 and float(deaf) == pytest.approx(1.0)
    # the swap keeps latents and timestep, takes the other call's text conditioning
    a = {
        "sample": torch.zeros(1),
        "timestep": torch.tensor(5),
        "encoder_hidden_states": torch.ones(2, 3, 4),
        "added_cond_kwargs": {"text_embeds": torch.ones(2, 6), "time_ids": torch.ones(2, 6)},
    }
    b = {
        "sample": torch.ones(1),
        "timestep": torch.tensor(9),
        "encoder_hidden_states": torch.zeros(2, 3, 4),
        "added_cond_kwargs": {"text_embeds": torch.zeros(2, 6), "time_ids": torch.zeros(2, 6)},
    }
    s = _swap(a, b)
    assert torch.equal(s["sample"], a["sample"]) and torch.equal(s["timestep"], a["timestep"])
    assert torch.equal(s["encoder_hidden_states"], b["encoder_hidden_states"])
    assert torch.equal(s["added_cond_kwargs"]["text_embeds"], b["added_cond_kwargs"]["text_embeds"])
    assert torch.equal(s["added_cond_kwargs"]["time_ids"], a["added_cond_kwargs"]["time_ids"])
    assert _swap({"input_ids": torch.ones(1, 3)}, {"input_ids": torch.zeros(1, 3)}) is None


def test_width_rules():
    W = Widths()
    W.pairs |= {(768, 128), (3072, 512), (2048, 256)}
    idx, how = W.pick(768, 128)
    assert idx.tolist() == list(range(128)) and how == "width"
    idx, how = W.pick(3 * 768, 3 * 128)  # fused q, k, v: the leading channels of each
    assert idx.tolist() == list(range(128)) + list(range(768, 896)) + list(range(1536, 1664))
    assert how == "3 parts, width"
    idx, _ = W.pick(2048, 256)  # heads x head size, a pair of its own: whole heads
    assert idx.tolist() == list(range(256))
    # FLUX.2's fused attention + SwiGLU projection (3w + 2 x 3w) and its output projection
    # (w + 3w): the MLP neurons both keep are the same ones
    W2 = Widths(pairs={(3072, 128)})
    fused, _ = W2.pick(9 * 3072, 9 * 128)
    out, _ = W2.pick(4 * 3072, 4 * 128)
    gate = [i - 3 * 3072 for i in fused.tolist() if 3 * 3072 <= i < 6 * 3072]
    up = [i - 6 * 3072 for i in fused.tolist() if i >= 6 * 3072]
    mlp_in = [i - 3072 for i in out.tolist() if i >= 3072]
    assert gate == up == mlp_in
    # SDXL: the UNet reads both text encoders, concatenated
    W3 = Widths(
        pairs={(768, 128), (1280, 160)}, composite={(2048, 288): [(768, 128, 1), (1280, 160, 1)]}
    )
    idx, how = W3.pick(2048, 288)
    assert how == "wired" and idx.tolist() == list(range(128)) + list(range(768, 928))
    assert W3.target(2048) == 288 and W3.target(768) == 128
    assert W3.target(1536) is None  # divisible by 768, but no width of that size


def test_an_l2_double_at_full_size_is_the_original(tmp_path):
    import transformers as T

    src = teacher(fixture_path("qwen3-0.6b"), tmp_path / "o")
    d = make(
        src,
        level="L2",
        budget="10GB",
        out=tmp_path / "d",
        min_layers=100,
        report=False,
        distil_steps=0,
    )
    a = T.AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    b = T.AutoModelForCausalLM.from_pretrained(d.path, dtype=torch.float32)
    x = torch.randint(0, 1000, (2, 9))
    with torch.no_grad():
        assert torch.equal(a(x).logits, b(x).logits)
    log = json.loads((d.path / "_doubler/inheritance.json").read_text())
    assert log[0]["unmatched"] == [] and log[0]["sliced"] == 0


def test_an_l2_unet_at_full_size_is_the_original(tmp_path):
    from diffusers import UNet2DConditionModel

    src = teacher(fixture_path("sd15"), tmp_path / "o")
    d = make(
        src,
        level="L2",
        budget="10GB",
        out=tmp_path / "d",
        min_layers=100,
        report=False,
        distil_steps=0,
    )
    a = UNet2DConditionModel.from_pretrained(src, subfolder="unet")
    b = UNet2DConditionModel.from_pretrained(d.path, subfolder="unet")
    x, c = torch.randn(1, 4, 16, 16), torch.randn(1, 7, a.config.cross_attention_dim)
    with torch.no_grad():
        assert torch.equal(a(x, 10, c).sample, b(x, 10, c).sample)


@pytest.mark.parametrize("name", ["sd15", "sdxl", "flux2-klein"])
def test_l2_pipelines_inherit_and_distil(name, tmp_path):
    """End to end on synthetic originals: inherited (narrower) weights, conditioning cut to the
    double's encoders' channels (SDXL: two encoders concatenated; FLUX.2: three layers of one),
    a few distillation steps per component, a report without failures outside behaviour."""
    from doubler.calibrate import Spec, collect

    # wide enough originals that L2, which keeps head sizes, can cut them (FLUX.2's 151k-token
    # text encoder keeps its synthetic original at the smallest widths: no cut, the run is tested)
    wide = {"sd15": "120MB", "sdxl": "150MB"}.get(name, "40MB")
    src = teacher(fixture_path(name), tmp_path / "o", budget=wide, min_layers=2)
    st = collect(src, Spec(prompts=("a red fox", "a lighthouse"), size=128, steps=2, images=2, behaviour_steps=2),
                 behaviour=True)  # fmt: skip
    d = make(
        src,
        level="L2",
        budget="6MB",
        out=tmp_path / "d",
        stats=st,
        distil_steps=4,
        distil_prompts=["a red circle", "a blue square"] if name == "sd15" else 2,  # own prompts
    )
    inh = json.loads((d.path / "_doubler/inheritance.json").read_text())
    if name != "flux2-klein":
        assert sum(c["sliced"] for c in inh) > 0, inh
        assert any("wired" in c["how"] or "parts" in str(c["how"]) for c in inh), inh
    dist = json.loads((d.path / "_doubler/distillation.json").read_text())
    trained = [c for c in dist if "steps" in c]
    assert {c["component"] for c in trained} >= {"text_encoder"}, dist
    assert all(c["loss_last"] == c["loss_last"] for c in trained), dist  # finite
    bad = [c for c in d.report["checks"] if c["status"] == "fail" and c["group"] != "behaviour"]
    assert not bad, bad
    assert any(
        c["group"] == "behaviour" and c["status"] in ("pass", "warn", "fail")
        for c in d.report["checks"]
    )
    if name == "sd15":
        # stage 2: the double's own pipeline runs, its denoiser learns on what that pipeline feeds it
        from doubler.api import refine

        d2 = refine(d.path, src, steps=4, prompts=2)
        r = json.loads((d.path / "_doubler/refinement.json").read_text())
        assert r["component"] == "unet" and r["calls"] > 0, r
        assert r["kept"] in ("stage 1", "stage 2") and not (d.path / "_doubler/stage1").exists(), r
        if r["kept"] == "stage 1":  # the report is stage 1's
            assert json.loads((d.path / "fidelity.json").read_text()) == d2.report
        assert r["loss_last"] == r["loss_last"], r  # finite
        assert not [
            c for c in d2.report["checks"] if c["status"] == "fail" and c["group"] != "behaviour"
        ]


def test_distillation_prompts_are_doublers_or_your_own():
    from doubler.distil import prompts

    assert len(set(prompts(40))) == 40  # doubler's own: the four behaviour prompts first
    assert prompts(["a red circle", "a cube"], 2) == ["a red circle", "a cube"] * 2


def test_behaviour_score_rewards_agreement_and_ratios_near_one():
    from doubler.distil import behaviour_score

    def report(agreement, spread, cfg):
        return {"checks": [
            {"id": "behaviour.agreement", "group": "behaviour",
             "detail": f"what each prompt changes in the final latents (8x8) agrees with the original: cosine {agreement}"},
            {"id": "behaviour.prompt", "group": "behaviour",
             "detail": f"prompts spread, relative to seeds: 0.1 (original 0.66, {spread}x)"},
            {"id": "behaviour.cfg", "group": "behaviour",
             "detail": f"guidance 1 moves the final latents: 0.1 (original 0.85, {cfg}x)"},
        ]}  # fmt: skip

    assert abs(behaviour_score(report(1.0, 1.0, 1.0)) - 3) < 1e-9
    assert behaviour_score(report(0.16, 0.16, 0.13)) > behaviour_score(report(0.09, 0.09, 0.08))
    assert abs(behaviour_score(report(0.0, 2.0, 0.5)) - 1.0) < 1e-9  # 2x too much as bad as half
    assert behaviour_score({"checks": []}) is None


def test_needs_refining_reads_the_behaviour_checks():
    from doubler.distil import needs_refining

    def report(agreement, spread):
        return {"checks": [
            {"id": "behaviour.agreement", "group": "behaviour",
             "detail": f"what each prompt changes in the final latents (8x8) agrees with the original: cosine {agreement}"},
            {"id": "behaviour.prompt", "group": "behaviour",
             "detail": f"prompts spread, relative to seeds: 0.1 (original 0.66, {spread}x)"},
        ]}  # fmt: skip

    assert needs_refining(report(0.8, 0.9)) is None
    assert needs_refining(report(-0.06, 0.9))
    assert needs_refining(report(0.8, 0.02))
    assert needs_refining({"checks": []}) is None  # no behaviour checks: nothing to judge


@pytest.mark.slow
def test_l2_keeps_what_a_trained_original_learned(tmp_path):
    """A small Qwen3 trained on a corpus (perplexity about 10 on the behaviour sentences): an L2
    double with half its layers keeps much of it; an L1 double, random, keeps none."""
    from synthetic import trained_lm

    from doubler.calibrate import Spec, collect

    src = trained_lm(fixture_path("qwen3-0.6b"), tmp_path / "o", steps=300)
    st = collect(src, Spec(size=128, steps=2), behaviour=True)
    res = {}
    for lvl, steps in (("L1", 0), ("L2", 0), ("L2", 150)):
        d = make(src, level=lvl, budget="22MB", out=tmp_path / f"{lvl}{steps}", min_layers=2, stats=st,
                 distil_steps=steps)  # fmt: skip
        c = {c["id"]: c["detail"] for c in d.report["checks"] if c["group"] == "behaviour"}
        res[(lvl, steps)] = float(c["behaviour.perplexity"].split()[1])
    assert res[("L1", 0)] > 1e4
    assert res[("L2", 0)] < 100 and res[("L2", 150)] < 0.6 * res[("L2", 0)], res


def test_unet_skips_are_cut_part_by_part():
    """An up-block resnet reads hidden state and skip side by side (SD 1.5: 1920 = 1280 + 640):
    each part keeps its own width's channels, not the leading ones of the sum."""
    from diffusers import UNet2DConditionModel

    from doubler.inherit import Widths, concat_parts, module_map

    kw = dict(sample_size=8, cross_attention_dim=32, attention_head_dim=2, norm_num_groups=8)
    o = UNet2DConditionModel(block_out_channels=(32, 64, 128, 128), layers_per_block=2, **kw)
    d = UNet2DConditionModel(block_out_channels=(16, 32, 64, 64), layers_per_block=1, **kw)
    mm, _ = module_map(o, d)
    parts = concat_parts(o, d, mm)
    # up block 1 (128 wide), its last resnet: 128 hidden + 64 skip; the double's last is resnet 1
    assert mm["up_blocks.1.resnets.1"] == "up_blocks.1.resnets.2"
    assert parts["up_blocks.1.resnets.1.conv1.weight"] == {1: [(128, 64), (64, 32)]}
    assert parts["up_blocks.3.resnets.0.norm1.weight"] == {0: [(64, 32), (32, 16)]}
    W = Widths()
    W.pairs |= {(32, 16), (64, 32), (128, 64)}
    from doubler.inherit import inherit_module

    info = inherit_module(o, d, W)
    assert info["how"].get("skip concatenation"), info["how"]
    w = d.up_blocks[1].resnets[1].conv1.weight
    ref = o.up_blocks[1].resnets[2].conv1.weight
    assert torch.equal(w[:, :64], ref[:64, :64]) and torch.equal(w[:, 64:], ref[:64, 128:160])


def test_folding_merged_channels_is_exact_for_duplicates():
    """Channels that are copies of each other fold without changing the function: made channels
    average, reading weights add."""
    from doubler.inherit import _merge, _role

    torch.manual_seed(0)
    a, b = torch.nn.Linear(4, 3), torch.nn.Linear(3, 5)
    big_a, big_b = torch.nn.Linear(4, 6), torch.nn.Linear(6, 5)
    with torch.no_grad():  # channels 0..2 and their copies 3..5, each read with half the weight
        big_a.weight[:] = torch.cat([a.weight, a.weight])
        big_a.bias[:] = torch.cat([a.bias, a.bias])
        big_b.weight[:] = torch.cat([b.weight, b.weight], 1) / 2
        big_b.bias[:] = b.bias
    x = torch.randn(7, 4)
    assert torch.allclose(big_b(big_a(x)), b(a(x)), atol=1e-6)
    cl = [[0, 3], [1, 4], [2, 5]]
    wa = _merge(big_a.weight.data, 0, cl, _role("a.weight", 2, 0))
    ba = _merge(big_a.bias.data, 0, cl, _role("a.bias", 1, 0))
    wb = _merge(big_b.weight.data, 1, cl, _role("b.weight", 2, 1))
    y = torch.nn.functional.linear(torch.nn.functional.linear(x, wa, ba), wb, big_b.bias)
    assert torch.allclose(y, b(a(x)), atol=1e-5)
    assert _role("attn1.to_q.weight", 2, 0) == "sum" and _role("attn1.to_k.weight", 2, 0) == "mean"


@pytest.mark.parametrize("init", ["importance", "fold"])
def test_l2_unet_heads_chosen_by_importance(init, tmp_path):
    from doubler.calibrate import Spec, collect

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    st = collect(src, Spec(prompts=("a red fox", "a lighthouse"), size=128, steps=2, images=2, behaviour_steps=2),
                 behaviour=True)  # fmt: skip
    d = make(src, level="L2", budget="6MB", out=tmp_path / "d", stats=st, distil_steps=2, distil_prompts=2,
             l2_init=init)  # fmt: skip
    sel = json.loads((d.path / "_doubler/selection.json").read_text())["unet"]
    key = "merged" if init == "fold" else "chosen"
    assert sel[key] and all(
        len(sel["scores"][w]) == int(w) // sel["units"][w][1] for w in sel["scores"]
    )
    inh = json.loads((d.path / "_doubler/inheritance.json").read_text())
    unet = next(c for c in inh if c["component"] == "unet")
    assert any(("folded" if init == "fold" else "chosen") in h for h in unet["how"]), unet["how"]
    assert not [
        c for c in d.report["checks"] if c["status"] == "fail" and c["group"] != "behaviour"
    ]


def test_l2_learning_curve_checkpoints(tmp_path):
    """Per-component steps; the denoiser saved and reported at each checkpoint."""
    from doubler.calibrate import Spec, collect

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    st = collect(src, Spec(prompts=("a red fox", "a lighthouse"), size=128, steps=2, images=2, behaviour_steps=2),
                 behaviour=True)  # fmt: skip
    d = make(src, level="L2", budget="6MB", out=tmp_path / "d", stats=st, distil_prompts=2,
             distil_steps={"unet": 4, "*": 2}, distil_checkpoints=[2, 4])  # fmt: skip
    log = json.loads((d.path / "_doubler/distillation.json").read_text())
    steps = {c["component"]: c["steps"] for c in log if "steps" in c}
    assert steps["unet"] == 4 and all(v == 2 for k, v in steps.items() if k != "unet"), steps
    curve = next(c for c in log if c["component"] == "unet")["checkpoints"]
    assert [c["step"] for c in curve] == [2, 4] and all(
        c["summary"] and c["behaviour"] for c in curve
    )
    for c in curve:
        ck = d.path / c["path"]
        assert (ck / "fidelity.json").is_file() and not (ck / "_doubler" / "checkpoints").exists()
    # the last checkpoint is the double itself
    import safetensors.torch as st_

    a = st_.load_file(next((d.path / "unet").glob("*.safetensors")))
    b = st_.load_file(next((d.path / curve[-1]["path"] / "unet").glob("*.safetensors")))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_noise_floor_rows_grow_with_the_noise(tmp_path):
    """The original against itself: no noise is perfect; more noise, larger per-call errors."""
    from doubler.calibrate import Spec
    from doubler.floor import noise_floor

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    spec = Spec(
        prompts=("a red fox", "a lighthouse", "a cube"),
        size=128,
        steps=2,
        images=2,
        behaviour_steps=2,
    )
    r = noise_floor(src, spec, levels=(0.01, 0.3), n_calls=6)
    clean, small, big = r["rows"]
    assert r["denoiser"] == "unet" and abs(clean["agreement"] - 1) < 1e-6 and clean["output"] == 0.0
    assert 0 < small["output"] < big["output"] and small["contrast output"] < big["contrast output"]
    assert small["guidance"] is not None and small["guidance"] < big["guidance"]


def test_training_logs_the_guidance_error_and_keeps_a_constant_rate(tmp_path):
    from doubler.calibrate import Spec, collect

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    st = collect(src, Spec(prompts=("a red fox", "a lighthouse"), size=128, steps=2, images=2, behaviour_steps=2),
                 behaviour=True)  # fmt: skip
    d = make(src, level="L2", budget="6MB", out=tmp_path / "d", stats=st, distil_prompts=2, distil_steps=3,
             distil_schedule="constant")  # fmt: skip
    u = next(
        c
        for c in json.loads((d.path / "_doubler/distillation.json").read_text())
        if c["component"] == "unet"
    )
    assert "guidance" in u["terms_last"] and u["terms_last"]["guidance"] >= 0


def test_drift_measures_a_double_where_it_runs(tmp_path):
    from doubler.calibrate import Spec, collect
    from doubler.floor import drift

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    spec = Spec(
        prompts=("a red fox", "a lighthouse"), size=128, steps=2, images=2, behaviour_steps=2
    )
    st = collect(src, spec, behaviour=True)
    d = make(src, level="L2", budget="6MB", out=tmp_path / "d", stats=st, distil_prompts=2, distil_steps=2,
             distil_guidance=1.0)  # fmt: skip
    r = drift(d.path, src, spec, n_prompts=3, n_calls=8)
    assert (
        r["denoiser"] == "unet"
        and r["latent distance"][0] == 0.0
        and len(r["latent distance"]) >= 2
    )
    for p in ("original's latents", "double's latents"):
        assert (
            r[p]["output"] > 0
            and r[p]["guidance"] is not None
            and r[p]["contrast output"] is not None
        )


@pytest.mark.parametrize("name", ["flux2-klein", "flux1-dev", "flux3-klein", "flux3-klein-base"])
def test_noise_floor_of_a_transformer_pipeline(name, tmp_path):
    """FLUX-type denoisers take their latents as keywords; the floor measures them all the same
    (guidance only where a call carries an unconditioned half)."""
    from doubler.calibrate import Spec
    from doubler.distil import _guided
    from doubler.floor import noise_floor

    x = torch.randn(2, 3, 4)
    assert (
        _guided((), {"hidden_states": torch.cat([x[:1], x[:1]])}) == 1
        and _guided((), {"hidden_states": x}) == 0
    )
    src = teacher(fixture_path(name), tmp_path / "o", budget="120MB", min_layers=2)
    spec = Spec(
        prompts=("a red fox", "a lighthouse", "a cube"),
        size=128,
        steps=2,
        images=2,
        behaviour_steps=2,
    )
    r = noise_floor(src, spec, levels=(0.3,), n_calls=6)
    clean, noisy = r["rows"]
    assert r["denoiser"] == "transformer" and abs(clean["agreement"] - 1) < 1e-6
    assert noisy["output"] > 0 and noisy["contrast output"] is not None
    # FLUX.3 [klein] base guides through a guider: two calls per step, paired
    guider = name == "flux3-klein-base"
    assert (r["guidance pairs"] > 0) == guider
    assert (noisy["guidance"] is not None) == guider
    if name.startswith("flux3"):  # modular: CFG response from the guider (FLUX.1 has its own)
        assert (noisy.get("cfg") is not None) == guider


def test_release_hands_components_back_to_model_offload():
    """A denoiser replayed by itself stays on the GPU under model offload; release() frees it
    before the pipeline runs again (FLUX.2 [klein] on a T4), and does nothing otherwise."""
    from types import SimpleNamespace

    from doubler.calibrate.stats import Target

    calls = []
    pipe = SimpleNamespace(maybe_free_model_hooks=lambda: calls.append("freed"))
    for offload, want in (("model", ["freed"]), (True, ["freed"]), (False, []), ("sequential", [])):
        calls.clear()
        t = Target.__new__(Target)
        t.pipe, t.offload = pipe, offload
        t.release()
        assert calls == want, offload


def test_modular_pipelines_offload_through_a_components_manager(monkeypatch, tmp_path):
    """Under offload on a GPU a modular pipeline (FLUX.3 [klein]) keeps its models on the CPU and
    registers every one with diffusers' ComponentsManager, which moves them as they run."""
    import diffusers

    import doubler.calibrate.stats as S

    seen = {}

    class FakeManager:
        def add(self, name, module, collection=None):
            seen.setdefault("added", []).append((name, next(module.parameters()).device.type))

        def enable_auto_cpu_offload(self, device=None, memory_reserve_margin=None):
            seen["enabled"] = (str(device), memory_reserve_margin)

    monkeypatch.setattr(S, "_is_cuda", lambda device: True)
    monkeypatch.setattr(diffusers, "ComponentsManager", FakeManager)
    src = teacher(fixture_path("flux3-klein"), tmp_path / "o", budget="120MB", min_layers=2)
    t = S.Target(src, device="cpu", offload="model")
    assert t.manager is not None and seen["enabled"] == ("cpu", "1GB")
    assert {n for n, _ in seen["added"]} == set(t.modules) and all(
        d == "cpu" for _, d in seen["added"]
    )
    plain = S.Target(src, device="cpu", offload=False)
    assert plain.manager is None


def test_modular_components_from_another_repo_are_left_out(tmp_path):
    """FLUX.3 [klein]'s published index points its prompt upsampler and that model's processor
    at another repo (-pup), which is not downloaded: the pipeline loads and runs without them."""
    from pathlib import Path

    from doubler.calibrate import Spec, collect

    src = Path(teacher(fixture_path("flux3-klein"), tmp_path / "o", budget="120MB", min_layers=2))
    idx_path = src / "modular_model_index.json"
    idx = json.loads(idx_path.read_text())
    for name, (lib, cls) in {"prompt_upsampler": ("transformers", "Qwen3VLForConditionalGeneration"),
                             "prompt_upsampler_processor": ("transformers", "Qwen3VLProcessor")}.items():  # fmt: skip
        idx[name] = [lib, cls, {"pretrained_model_name_or_path": "black-forest-labs/flux-3-image-klein-pup",
                                "revision": None, "subfolder": name, "type_hint": [lib, cls], "variant": None}]  # fmt: skip
    idx_path.write_text(json.dumps(idx, indent=2))
    assert not (src / "prompt_upsampler_processor").exists()
    st = collect(
        src,
        Spec(prompts=("a red fox",), size=128, steps=2, images=1, behaviour_steps=2),
        behaviour=True,
    )
    assert "transformer" in st["components"] and st.get("behaviour")


def test_close_frees_an_original_before_the_next_loads(monkeypatch, tmp_path):
    """Hooks and a ComponentsManager keep a dropped Target's models alive; close() frees them,
    so that the statistics' copy of FLUX.3 [klein] is gone before the noise floor loads its own."""
    import diffusers

    import doubler.calibrate.stats as S

    seen = []

    class FakeManager:
        def add(self, name, module, collection=None):
            pass

        def enable_auto_cpu_offload(self, device=None, memory_reserve_margin=None):
            pass

        def disable_auto_cpu_offload(self):
            seen.append("disabled")

    monkeypatch.setattr(S, "_is_cuda", lambda device: True)
    monkeypatch.setattr(diffusers, "ComponentsManager", FakeManager)
    src = teacher(fixture_path("flux3-klein"), tmp_path / "o", budget="120MB", min_layers=2)
    t = S.Target(src, device="cpu", offload="model")
    t.close()
    assert seen == ["disabled"] and t.modules == {} and t.pipe is None and t.manager is None
    t.close()  # twice is harmless


def test_statistics_and_noise_floor_share_one_original(tmp_path):
    """The notebook loads an original once for its statistics and noise floor (FLUX.3 [klein]
    twice does not fit a Kaggle session's RAM): the floor leaves a Target it was given open,
    with every weight back as it was, and closes only one it loaded itself."""
    from doubler.calibrate import Spec, collect
    from doubler.calibrate.stats import Target, ram
    from doubler.floor import noise_floor

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    spec = Spec(
        prompts=("a red fox", "a lighthouse"), size=128, steps=2, images=2, behaviour_steps=2
    )
    t = Target(src)
    before = {k: v.clone() for k, v in t.modules["unet"].state_dict().items()}
    collect(src, spec, target=t, behaviour=True)
    r = noise_floor(src, spec, levels=(0.1,), n_calls=4, target=t)
    assert len(r["rows"]) == 2 and r["rows"][1]["output"] > 0
    assert t.pipe is not None and "unet" in t.modules  # still open
    after = t.modules["unet"].state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    t.close()
    assert ram().startswith(", RAM ") and " of " in ram()


def test_a_guiders_separate_calls_pair_up_and_stay_together():
    """diffusers' guiders run the conditioned and the unconditioned pass as two calls with the
    same latents and timestep; the unconditioned one is the conditioning every pair shares."""
    from doubler.distil import guidance_pairs
    from doubler.floor import partners, sample_calls

    empty = torch.zeros(1, 4, 8)

    def call(x, t, e):
        return ((), {"hidden_states": x, "timestep": torch.tensor([t]), "encoder_hidden_states": e})

    calls = []
    for p in range(3):  # three prompts, two steps each, unconditioned pass first this time
        e = torch.full((1, 4, 8), float(p + 1))
        for t in (1.0, 0.5):
            x = torch.randn(1, 16, 8)
            calls += [call(x, t, empty), call(x, t, e)]
    pairs = guidance_pairs(calls)
    assert pairs == [(i + 1, i) for i in range(0, 12, 2)]  # (conditioned, unconditioned)
    picked, idx = sample_calls(calls, 6)
    assert len(picked) == 6 and len(idx) == 3
    assert all(
        torch.equal(picked[c][1]["hidden_states"], picked[u][1]["hidden_states"]) for c, u in idx
    )
    part = partners(picked, idx)
    uncond = {u for _, u in idx}
    assert all(part[u] is None for u in uncond)
    assert all(part[c] is not None and part[c] not in uncond for c, _ in idx)
    # one call per step (no guider): no pairs, partners as before
    single = [call(torch.randn(1, 16, 8), 1.0, torch.full((1, 4, 8), float(p))) for p in range(4)]
    assert guidance_pairs(single) == [] and partners(single, []) == [1, 2, 3, 0]


def test_behaviour_of_a_modular_pipeline_has_settle_and_cfg(tmp_path):
    """A modular pipeline has no step callback and no guidance_scale argument: the settle curve
    comes from its scheduler's steps, the CFG response from its guider's scale."""
    from doubler.calibrate import Spec
    from doubler.calibrate.behaviour import collect_behaviour
    from doubler.calibrate.stats import Target

    spec = Spec(prompts=("a red fox", "a cube"), size=64, steps=2, images=2, behaviour_steps=3)
    src = teacher(fixture_path("flux3-klein-base"), tmp_path / "o", budget="120MB", min_layers=2)
    t = Target(src)
    b = collect_behaviour(t, spec)
    assert len(b["settle"]) == 3 and b["settle"][-1] == 0.0
    assert b["cfg"]["guidance"] == 3.5 and t.pipe.guider.guidance_scale == 3.5
    assert "step" not in vars(t.pipe.scheduler)  # the wrapper is gone
    t.close()


def test_floor_levels_take_weight_formats():
    """A floor level is a noise size or a weight format; GGUF types round as llama.cpp does, in
    blocks along a tensor's rows, and leave 1-D tensors and tensors that do not split alone."""
    from doubler.floor import FORMATS, perturbed

    gen = torch.Generator().manual_seed(0)
    w = torch.randn(64, 128)
    err = {f: float((perturbed(w, f, gen) - w).norm() / w.norm()) for f in FORMATS}
    assert (
        0 < err["fp16"] < err["bf16"] < 0.01 and 0 < err["q8_0"] < err["q5_0"] < err["q4_0"] < 0.15
    )
    bias = torch.randn(128)
    assert torch.equal(
        perturbed(bias, "q4_0", gen), bias
    )  # 1-D: kept, as GGUF keeps norms and biases
    odd = torch.randn(8, 30)  # 30 does not split into blocks of 32
    assert torch.equal(perturbed(odd, "q8_0", gen), odd)
    conv = torch.randn(16, 8, 3, 3)  # rows of 72: not whole blocks of 32 either
    assert torch.equal(perturbed(conv, "q8_0", gen), conv)
    assert float((perturbed(w, 0.1, gen) - w).std()) == pytest.approx(0.1 * float(w.std()), rel=0.1)
    with pytest.raises(ValueError):
        perturbed(w, "q4_k", gen)


def test_branch_measures_of_a_guided_pair():
    """Imran's measures: errors the two passes share are passed once (alignment 1,
    amplification 1); errors they disagree on are multiplied by the scale."""
    from doubler.floor import _branch

    bu, bc = torch.randn(1000), torch.randn(1000)
    d = torch.randn(1000) * 0.01
    rho, amp, poll = _branch(bu + d, bc + d, bu, bc, 7.5)  # shared error
    assert rho == pytest.approx(1.0) and amp == pytest.approx(1.0, abs=1e-6)
    rho, amp, poll = _branch(bu + d, bc - d, bu, bc, 7.5)  # opposite errors
    assert rho == pytest.approx(-1.0) and amp == pytest.approx(14.0, rel=1e-6) and poll > 0


def test_packed_latents_pool_on_the_pictures_shape():
    """Packed tokens (FLUX) run row by row over the picture: a landscape or portrait picture's
    tokens go back on its own grid before pooling, not on a square one."""
    from doubler.calibrate.behaviour import _pool

    for rows, cols in ((4, 6), (6, 4), (8, 8)):
        grid = torch.randn(3, rows * 8, cols * 8)
        packed = grid.reshape(3, -1).T  # (seq, C), row by row
        assert torch.allclose(_pool(packed, rows / cols), _pool(grid[None]), atol=1e-6)


def test_noise_floor_of_a_landscape_and_a_portrait_picture(tmp_path):
    """`Spec.height` and `width` reach the floor's recorded calls and its behaviour runs."""
    from doubler.calibrate import Spec
    from doubler.floor import noise_floor

    src = teacher(fixture_path("flux2-klein"), tmp_path / "o", budget="120MB", min_layers=2)
    for h, w in ((64, 96), (96, 64)):
        spec = Spec(prompts=("a red fox", "a lighthouse"), size=64, height=h, width=w, steps=2,
                    images=2, behaviour_steps=2)  # fmt: skip
        assert spec.hw == (h, w)
        r = noise_floor(src, spec, levels=(0.1,), n_calls=4)
        clean, noisy = r["rows"]
        assert clean["agreement"] == pytest.approx(1.0) and noisy["output"] > 0
        assert r["behaviour"]["pool"][1:] == [8, 8]


@pytest.mark.parametrize("level", ["bf16 compute", "fp16 compute"])
def test_noise_floor_runs_the_denoiser_in_another_precision(tmp_path, level):
    """A compute level runs the clean denoiser in lower precision (weights and activations)
    inside the pipeline as loaded, and leaves the model as it was: dtype and every weight."""
    from doubler.calibrate import Spec
    from doubler.calibrate.stats import Target
    from doubler.floor import noise_floor

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    spec = Spec(
        prompts=("a red fox", "a lighthouse"), size=64, steps=2, images=2, behaviour_steps=2
    )
    t = Target(src)
    unet = t.modules["unet"]
    before = {k: v.clone() for k, v in unet.state_dict().items()}
    try:
        r = noise_floor(src, spec, levels=(level,), n_calls=4, target=t)
    except RuntimeError as ex:  # a CPU without half-precision kernels for some op
        if "Half" in str(ex):
            pytest.skip(str(ex)[:80])
        raise
    row = r["rows"][1]
    assert row["noise"] == level and 0 < row["weights"] < 0.01 and row["output"] > 0
    assert next(unet.parameters()).dtype == torch.float32
    assert all(torch.equal(before[k], v) for k, v in unet.state_dict().items())
    assert not unet._forward_pre_hooks and not unet._forward_hooks
    t.close()


def test_traces_of_two_pipelines_show_where_they_part(tmp_path):
    """A trace records each step's inputs and results; a repeat is identical; a component in
    another precision changes the text from step 0 on, rounded latents only after the first step;
    both leave the pipeline as it was (dtype, weights, class, scheduler)."""
    from doubler.calibrate import Spec
    from doubler.calibrate.stats import Target
    from doubler.floor import compare_traces, component_in, latents_rounded, trace

    src = teacher(fixture_path("sd15"), tmp_path / "o", budget="120MB", min_layers=2)
    spec = Spec(prompts=("a red fox",), size=64, steps=2, behaviour_steps=3)
    t = Target(src)
    te = t.modules["text_encoder"]
    before = {k: v.clone() for k, v in te.state_dict().items()}
    a = trace(t, "a red fox", 0, spec)
    assert set(a[0]) == {"x", "text", "t", "y", "after"} and a[0]["t"] is not None
    assert all(
        v == 0
        for r in compare_traces(a, trace(t, "a red fox", 0, spec))
        for k, v in r.items()
        if k != "step"
    )
    with component_in(t, "text_encoder", torch.bfloat16):
        assert te.dtype == torch.float32  # the pipeline keeps working in its own precision
        b = trace(t, "a red fox", 0, spec)
    rb = compare_traces(a, b)
    assert rb[0]["latents in"] == 0 and rb[0]["text conditioned"] > 0
    assert type(te).__name__ == "CLIPTextModel" and next(te.parameters()).dtype == torch.float32
    assert all(torch.equal(before[k], v) for k, v in te.state_dict().items())
    with latents_rounded(t, torch.float16):
        c = trace(t, "a red fox", 0, spec)
    rc = compare_traces(a, c)
    assert rc[0]["text conditioned"] == 0 and rc[0]["output"] == 0 and rc[1]["latents in"] > 0
    assert "step" not in vars(t.pipe.scheduler)
    t.close()


def test_float32_noise_draws_half_noise_in_float32():
    from diffusers.utils.torch_utils import randn_tensor

    from doubler.seeding import float32_noise

    def draw(dtype):
        return randn_tensor((1, 4, 8, 8), generator=torch.Generator().manual_seed(3), dtype=dtype)

    ref = draw(torch.float32)
    orig = torch.randn
    with float32_noise():
        with float32_noise():  # nests
            h = draw(torch.float16)
        b = draw(torch.bfloat16)
        unseeded = torch.randn(2, dtype=torch.float16)
    assert torch.randn is orig
    assert h.dtype == torch.float16 and b.dtype == torch.bfloat16 and unseeded.dtype == torch.float16
    assert torch.equal(h, ref.to(torch.float16)) and torch.equal(b, ref.to(torch.bfloat16))
    assert torch.equal(draw(torch.float32), ref)


def test_first_departure_names_the_largest():
    from doubler.floor import first_departure

    rows = [{"step": 0, "timestep": 0.0, "text unconditioned": 0.00106, "latents in": 1.41, "output": 1.4},
            {"step": 1, "latents in": 2.0}]  # fmt: skip
    assert first_departure(rows) == "step 0: latents in 1.41"
    assert first_departure([{"step": 0, "output": 1e-5}]) == "none above 0.1%"


def test_l2_report_gives_the_seed_mean_of_the_agreement():
    from doubler.report import Report

    rep = Report.__new__(Report)
    rep.checks, rep.plan = [], {"wiring": {}, "components": {}}
    rep.add = lambda group, cid, status, detail, comp=None: rep.checks.append((cid, detail))
    t = {"kind": "diffusion", "final": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
         "final_seeds": [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]],
         "settle": [1.0, 0.5, 0.0]}  # fmt: skip
    s = {"kind": "diffusion", "final": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
         "final_seeds": [[[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]],
         "settle": [1.0, 0.5, 0.0]}  # fmt: skip
    rep._behaviour_checks("L2", t, s)
    detail = dict(rep.checks)["behaviour.agreement"]
    assert "cosine 1.00 (seeds: mean 0.50, -0.50 to 1.00)" in detail, detail
