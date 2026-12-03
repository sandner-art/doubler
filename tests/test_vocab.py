"""Vocabulary maps. Offline fixtures carry toy tokenizers, so these tests first give a fixture
copy a config that matches its toy vocabulary (rows and special-token ids), as a real repo's
does; the `hub` tests run the same on real tokenizers."""

import json
import shutil

import pytest
from conftest import fixture_path
from transformers import AutoTokenizer

from doubler import make, plan_double


def _matched(name, tmp_path, folder, enc):
    """A fixture copy whose encoder config indexes its own (toy) tokenizer."""
    src = tmp_path / f"{name}-src"
    shutil.copytree(fixture_path(name), src)
    tok = AutoTokenizer.from_pretrained(str(src / folder))
    cfgp = src / enc / "config.json" if enc else src / "config.json"
    cfg = json.loads(cfgp.read_text())
    t = cfg.get("text_config", cfg)
    t["vocab_size"] = len(tok)
    for k in ("bos_token_id", "pad_token_id"):
        if k in cfg:
            cfg[k] = tok.convert_tokens_to_ids("<|endoftext|>")
    if "eos_token_id" in cfg:
        cfg["eos_token_id"] = tok.convert_tokens_to_ids("<|im_end|>")
    cfgp.write_text(json.dumps(cfg))
    gen = cfgp.parent / "generation_config.json"
    if gen.is_file():
        g = json.loads(gen.read_text())
        g.update(bos_token_id=cfg.get("bos_token_id"), eos_token_id=[cfg["eos_token_id"], cfg["bos_token_id"]],
                 pad_token_id=cfg.get("bos_token_id"))  # fmt: skip
        gen.write_text(json.dumps(g))
    return src, tok


def test_language_model_with_a_vocabulary_map(tmp_path):
    src, tok = _matched("qwen3-0.6b", tmp_path, "", "")
    d = make(src, budget="20MB", out=tmp_path / "d", vocab=150)
    assert d.report["summary"]["fail"] == 0, [
        c for c in d.report["checks"] if c["status"] == "fail"
    ]
    m = [c for c in d.report["checks"] if c["id"] == "tokenizer.map"][0]
    assert m["status"] == "pass" and "tokenize identically" in m["detail"]
    cfg = json.loads((d.path / "config.json").read_text())
    new = AutoTokenizer.from_pretrained(str(d.path))
    assert cfg["vocab_size"] == len(new) < len(tok)
    # ids in the configs point at the same tokens as before
    assert new.convert_ids_to_tokens(cfg["eos_token_id"]) == "<|im_end|>"
    gen = json.loads((d.path / "generation_config.json").read_text())
    assert new.convert_ids_to_tokens(gen["eos_token_id"]) == ["<|im_end|>", "<|endoftext|>"]
    # the original tokenizer is kept for the report and for provenance
    assert (d.path / "_doubler/original/tokenizer.json").is_file()
    doc = json.loads((d.path / "_doubler/plan.json").read_text())
    assert (
        "tokenizer.json" in doc["rewritten_files"] and "tokenizer.json" not in doc["copied_files"]
    )
    assert any(c["kind"] == "vocab" for c in doc["plan"]["components"]["."]["changes"])


def test_pipeline_templates_tokenize_as_before(tmp_path):
    src, _ = _matched("flux2-klein", tmp_path, "tokenizer", "text_encoder")
    d = make(src, budget="20MB", out=tmp_path / "d", vocab=150)
    checks = {c["id"]: c for c in d.report["checks"]}
    assert checks["tokenizer.map"]["status"] == "pass", checks["tokenizer.map"]
    assert checks["run"]["status"] == "pass", checks["run"]
    corpus = d.plan.wiring.vocab["text_encoder"].corpus
    assert any("<|im_start|>" in s for s in corpus)  # the rendered chat template


def test_tokenizers_stay_verbatim_by_default(tmp_path):
    src, _ = _matched("qwen3-0.6b", tmp_path, "", "")
    _, p = plan_double(src, budget="20MB")
    assert not p.wiring.vocab


def test_vocab_larger_than_the_tokenizer_changes_nothing(tmp_path):
    src, tok = _matched("qwen3-0.6b", tmp_path, "", "")
    _, p = plan_double(src, budget="20MB", vocab=len(tok) + 10)
    assert not p.wiring.vocab


@pytest.mark.parametrize("rows", [120, 300])
def test_maps_are_closed_and_ordered(tmp_path, rows):
    from doubler.layout import detect
    from doubler.snapshot import Snapshot
    from doubler.vocab import plan_maps

    src, tok = _matched("qwen3-0.6b", tmp_path, "", "")
    snap = Snapshot.load(src)
    m = plan_maps(snap, detect(snap), rows)[""]
    olds = sorted(m.old_to_new)
    assert [m.old_to_new[o] for o in olds] == list(range(len(olds)))  # original order kept
    assert all(tok.convert_tokens_to_ids(t) in m.old_to_new for t in tok.all_special_tokens)


def test_read_only_sources_like_the_hub_cache(tmp_path):
    """Files in the Hugging Face cache are read-only; a double built from them must still be
    able to rewrite its tokenizers, configs and (L1) weights."""
    import os
    import stat

    matched, _ = _matched("qwen3-0.6b", tmp_path, "", "")
    src = make(matched, budget="20MB", out=tmp_path / "original", report=False).path  # real weights
    for p in src.rglob("*"):
        if p.is_file():
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    from doubler.calibrate import Spec, collect

    stats = collect(src, Spec(prompts=("a lighthouse",), size=64, steps=1, images=1))
    d = make(src, level="L1", budget="10MB", out=tmp_path / "d", vocab=150, stats=stats)
    assert d.report["summary"]["fail"] == 0, [
        c for c in d.report["checks"] if c["status"] == "fail"
    ]
    # every file of a double is writable by its owner (as root, writing would not tell)
    for p in d.path.rglob("*"):
        if p.is_file():
            assert p.stat().st_mode & stat.S_IWUSR, p
