"""L1 doubles against statistics of the real originals (tests/fixtures/real-stats).

The statistics were measured on Kaggle; the doubles here are made from the configs-only
fixtures of the same models. They must load, pass every check and bring each block's RMS within
the warning band of the original's, as the same doubles did on Kaggle (docs/method.md, section
5). The pipelines take minutes on a CPU, so they are marked slow and run in their own CI job:
`pytest -m slow`."""

import pytest
from conftest import fixture_path

from doubler import make
from doubler.calibrate import load

REAL = fixture_path("real-stats")
# on Kaggle (doubler 0.2.0.dev3): every L1 double passed; Qwen3's block RMS warned (2.39x, a
# 160x activation jump at its third block that two blocks cannot place)
QUICK = ["clip-vit-l", "dinov2-base", "qwen3-0.6b"]
PIPELINES = ["sd15", "sdxl", "flux2-klein"]


def _check(name, tmp_path):
    stats = load(REAL / f"{name}.stats.json")
    d = make(fixture_path(name), level="L1", budget="50MB", out=tmp_path / "l1", stats=stats)
    checks = d.report["checks"]
    assert not [c for c in checks if c["status"] == "fail"], [
        c for c in checks if c["status"] == "fail"
    ]
    acts = [c for c in checks if c["id"] == "activation.scale"]
    assert len(acts) == len(stats["components"]) - sum(
        "vae" in v for v in stats["components"].values()
    )
    assert all(c["status"] in ("pass", "warn") for c in acts), acts
    assert [c for c in checks if c["id"] == "config.effective"], (
        "the loaded configs were not checked"
    )
    assert d.plan.total_bytes <= 50e6 * 1.05, d.plan.total_bytes
    return checks


@pytest.mark.parametrize("name", QUICK)
def test_l1_against_real_statistics(name, tmp_path):
    checks = _check(name, tmp_path)
    if name != "qwen3-0.6b":
        assert all(c["status"] == "pass" for c in checks if c["id"] == "activation.scale"), checks


@pytest.mark.slow
@pytest.mark.parametrize("name", PIPELINES)
def test_l1_pipeline_against_real_statistics(name, tmp_path):
    checks = _check(name, tmp_path)
    for c in checks:
        if c["id"] in ("activation.scale", "output.scale", "latent.distribution"):
            assert c["status"] == "pass", c
