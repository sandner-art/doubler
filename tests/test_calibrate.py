"""L1: statistics of an original and calibration of a double against them.

The originals here are synthetic (tests/synthetic.py): doubles with weights that were given an
activation profile random initialisation does not produce. Calibrating a smaller double against
their statistics must recover the profile; an L0 double of the same original must not."""

import json

import pytest
from conftest import fixture_path
from synthetic import teacher

from doubler import make
from doubler.calibrate import Spec, collect, compare, load

SPEC = Spec(
    prompts=("a lighthouse on a rocky coast", "a bowl of ramen"), size=128, steps=2, images=2
)
FAMILIES = ["qwen3-0.6b", "clip-vit-l", "flux1-dev", "sd15", "flux2-klein", "flux3-klein"]


@pytest.fixture(scope="session")
def original(tmp_path_factory):
    cache = {}

    def get(name):
        if name not in cache:
            root = tmp_path_factory.mktemp(f"orig-{name.replace('.', '_')}")
            t = teacher(fixture_path(name), root / "original")
            stats = collect(t, SPEC)
            cache[name] = (t, stats)
        return cache[name]

    return get


@pytest.mark.parametrize("name", FAMILIES)
def test_l1_double_matches_the_original_statistics(original, name, tmp_path):
    src, stats = original(name)
    d = make(src, level="L1", budget="15MB", out=tmp_path / "l1", stats=stats)
    assert not [c for c in d.report["checks"] if c["status"] == "fail"], d.report["checks"]
    numerics = [c for c in d.report["checks"] if c["group"] == "numerics"]
    acts = [c for c in numerics if c["id"] == "activation.scale"]
    assert acts and all(c["status"] == "pass" for c in acts), acts
    for c in numerics:
        if c["id"] in ("output.scale", "latent.distribution"):
            assert c["status"] == "pass", c
    for comp, r in compare(stats, collect(d.path, SPEC)).items():
        if "max_log2" in r:
            assert r["max_log2"] < 0.75, (comp, r)
        if "latent_std_log2" in r:
            assert r["latent_std_log2"] < 0.1 and r["latent_mean_err"] < 0.1, (comp, r)
    assert (d.path / "_doubler" / "calibration.json").is_file()
    assert "activation statistics" in (d.path / "README.md").read_text()


def test_l0_double_shows_the_gap_that_l1_closes(original, tmp_path):
    src, stats = original("flux1-dev")
    l0 = make(src, level="L0", budget="15MB", out=tmp_path / "l0", stats=stats)
    t = [
        c
        for c in l0.report["checks"]
        if c["id"] == "activation.scale" and c["component"] == "transformer"
    ][0]
    assert t["status"] == "warn" and "L0 does not calibrate" in t["detail"]
    gap0 = compare(stats, collect(l0.path, SPEC))["transformer"]["max_log2"]
    l1 = make(src, level="L1", budget="15MB", out=tmp_path / "l1", stats=stats)
    gap1 = compare(stats, collect(l1.path, SPEC))["transformer"]["max_log2"]
    assert gap0 > 2 and gap1 < 0.2


def test_stats_hold_numbers_only(original, tmp_path):
    from doubler.calibrate import save

    _, stats = original("qwen3-0.6b")
    p = save(stats, tmp_path / "s.json")
    assert p.stat().st_size < 50_000
    s = load(p)
    assert s["kind"] == "doubler-stats" and s["spec"]["size"] == 128
    comp = s["components"]["."]
    assert comp["stacks"]["model.layers"]["n"] == 3 and comp["output"]["scale"] > 0
    with pytest.raises(ValueError):
        (tmp_path / "x.json").write_text("{}")
        load(tmp_path / "x.json")


def test_l1_needs_statistics(tmp_path):
    with pytest.raises(ValueError, match="statistics"):
        make(fixture_path("dinov2-base"), level="L1", out=tmp_path / "d")


def test_cli_stats_and_l1(original, tmp_path, capsys):
    from doubler.cli import main

    src, _ = original("clip-vit-l")
    out = tmp_path / "s.json"
    assert main(["stats", str(src), "-o", str(out), "--size", "64", "--steps", "1"]) == 0
    assert json.loads(out.read_text())["spec"]["size"] == 64
    assert main(["make", str(src), "--level", "L1", "--stats", str(out), "--budget", "10MB",
                 "-o", str(tmp_path / "d")]) == 0  # fmt: skip
    rep = json.loads((tmp_path / "d" / "fidelity.json").read_text())
    assert rep["level"] == "L1" and rep["summary"]["fail"] == 0


def test_double_of_a_double_keeps_the_original_wiring(original):
    from doubler import plan_double

    src, _ = original("flux1-dev")  # itself a double, with T5 and CLIP of equal width
    _, p = plan_double(src, budget="15MB")
    t5, clip = (p.components[n].config for n in ("text_encoder_2", "text_encoder"))
    t = p.components["transformer"].config
    assert (
        t["joint_attention_dim"] == t5["d_model"]
        and t["pooled_projection_dim"] == clip["hidden_size"]
    )
    assert any(
        "recorded by the source double" in c.reason for c in p.components["transformer"].changes
    )
