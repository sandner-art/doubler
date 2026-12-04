"""Behaviour measures (calibrate/behaviour.py): what L2 doubles will be judged by.

An original compared with itself must score perfectly; L0/L1 doubles get the numbers as INFO
(their weights are random: a baseline, not a verdict)."""

import math

import pytest
from conftest import fixture_path
from synthetic import teacher

from doubler import make
from doubler.calibrate import Spec, collect
from doubler.calibrate.behaviour import compare_behaviour

SPEC = Spec(
    prompts=("a lighthouse on a rocky coast", "a bowl of ramen", "an isometric city"),
    size=128,
    steps=2,
    images=2,
    behaviour_steps=4,
)


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    cache = {}

    def get(name):
        if name not in cache:
            src = teacher(fixture_path(name), tmp_path_factory.mktemp(name.replace(".", "_")) / "o")
            cache[name] = (src, collect(src, SPEC, behaviour=True))
        return cache[name]

    return get


@pytest.mark.parametrize("name", ["sd15", "qwen3-0.6b", "dinov2-base", "flux2-klein"])
def test_an_original_matches_itself(original, name):
    src, st = original(name)
    again = collect(src, SPEC, behaviour=True)["behaviour"]
    r = compare_behaviour(st["behaviour"], again)[""]
    if name in ("sd15", "flux2-klein"):
        assert r["agreement"] == pytest.approx(1, abs=1e-4)
        # one point per denoiser step: SD 1.5's PNDM takes steps + 1
        assert r["settle"]["max_diff"] == 0 and len(r["settle"]["original"]) >= SPEC.behaviour_steps
        assert r["variety"]["log2"] == 0 and r["prompt"]["log2"] == 0
        if (
            name == "sd15"
        ):  # CFG 7.5; FLUX.2 [klein] is guidance-distilled: guidance changes nothing
            assert r["cfg"]["log2"] == 0
        assert len(st["behaviour"]["final"]) == len(SPEC.prompts)
    elif name == "qwen3-0.6b":
        assert r["top1"] == 1 and r["nll"]["original"] == r["nll"]["double"]
        assert len(r["length"]["original"]) == 4
    else:
        assert r["images"] == pytest.approx(1)
    assert "behaviour:" in st["taken"]


@pytest.mark.parametrize("name", ["sd15", "qwen3-0.6b"])
def test_l1_doubles_report_behaviour_as_a_baseline(original, name, tmp_path):
    src, st = original(name)
    d = make(src, level="L1", budget="15MB", out=tmp_path / "l1", stats=st)
    beh = [c for c in d.report["checks"] if c["group"] == "behaviour"]
    ids = {c["id"] for c in beh}
    assert all(c["status"] == "info" for c in beh), beh
    assert all("baseline for L2" in c["detail"] for c in beh), beh
    if name == "sd15":
        assert {
            "behaviour.agreement",
            "behaviour.settle",
            "behaviour.cfg",
            "behaviour.variety",
        } <= ids
        ag = next(c for c in beh if c["id"] == "behaviour.agreement")
        # random weights: what the prompts change does not line up with the original's
        assert abs(float(ag["detail"].split("cosine ")[1].split(";")[0])) < 0.5, ag
    else:
        assert {"behaviour.perplexity", "behaviour.agreement", "generation.length"} <= ids


def test_without_a_behaviour_run_the_report_says_so(original, tmp_path):
    src, st = original("dinov2-base")
    st = {k: v for k, v in st.items() if k != "behaviour"}
    d = make(src, level="L1", budget="15MB", out=tmp_path / "l1", stats=st)
    (skip,) = [c for c in d.report["checks"] if c["id"] == "behaviour"]
    assert skip["status"] == "skip" and "no behaviour run" in skip["detail"]


def test_prompt_agreement_ignores_the_shared_noise():
    from doubler.calibrate.behaviour import _agreement

    noise = [[(i * 7919 % 13) - 6.0 for i in range(4 * 64)]] * 3
    t = [[n + (p + 1) * math.sin(i) for i, n in enumerate(noise[0])] for p in range(3)]
    s_same = [
        [n * 0.5 + 2 * (p + 1) * math.sin(i) for i, n in enumerate(noise[0])] for p in range(3)
    ]
    s_noise_only = [list(noise[0]) for _ in range(3)]
    assert _agreement(t, s_same) == pytest.approx(1, abs=1e-6)  # same prompt effects, any scale
    assert _agreement(t, s_noise_only) is None  # no prompt effect at all: nothing to compare
