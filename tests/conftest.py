"""Offline by default: fixtures are configs-only snapshots in tests/fixtures (see build_fixtures.py).
Tests marked `hub` read configs (never weights) from the Hugging Face Hub: `pytest -m hub`."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def fixture_path(name: str) -> Path:
    p = FIXTURES / name
    if not p.is_dir():
        pytest.skip(f"fixture {name} missing: run python tests/fixtures/build_fixtures.py")
    return p


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Build a double once per session per (fixture, budget): built('flux1-dev')."""
    from doubler import make

    cache: dict = {}

    def get(name: str, budget: str = "50MB", **kw):
        key = (name, budget, tuple(sorted(kw.items())))
        if key not in cache:
            out = tmp_path_factory.mktemp(name.replace(".", "_")) / "double"
            cache[key] = make(fixture_path(name), budget=budget, out=out, **kw)
        return cache[key]

    return get
