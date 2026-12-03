import pytest

from doubler.edits import Edit, gqa, pick_groups, remap_taps, sample_pattern, scale_parts
from doubler.sizes import fmt_size, parse_size


def test_parse_size():
    assert parse_size("50MB") == 50_000_000
    assert parse_size("20MiB") == 20 * 2**20
    assert parse_size(1234) == 1234
    with pytest.raises(ValueError):
        parse_size("fifty")
    assert fmt_size(39_100_000) == "39.1 MB"


def test_edit_records_only_real_changes():
    e = Edit.of("unet", {"a": 1, "b": [1, 2], "nested": {"c": 3}})
    e.set("a", 1, "width", "same")
    e.set("b", (1, 2), "width", "same values as a tuple")
    e.set("a", 2, "width", "narrower")
    sub = e.sub("nested")
    sub.set("c", 4, "depth", "shallower")
    assert [(c.field, c.original, c.double) for c in e.changes] == [("a", 1, 2), ("nested.c", 3, 4)]
    assert e.cfg["nested"]["c"] == 4


def test_gqa_keeps_ratio():
    assert gqa(32, 8, 1) == (4, 1)
    assert gqa(16, 8, 2) == (4, 2)
    assert gqa(12, None, 2) == (2, None)
    assert gqa(28, 4, 1) == (7, 1)


def test_pick_groups_divides_everything():
    assert pick_groups(32, [16, 32, 64, 64]) == 8
    assert pick_groups(32, [128, 256]) == 32
    assert pick_groups(32, [24, 48]) == 8
    assert pick_groups(32, [6, 12]) == 2


def test_scale_parts_keeps_sum_and_parity():
    assert scale_parts([16, 56, 56], 32, 2) == [4, 14, 14]
    assert sum(scale_parts([32, 32, 32, 32], 16, 2)) == 16
    assert sum(scale_parts([24, 20, 20], 16, 1)) == 16


def test_sample_pattern_keeps_every_kind():
    pattern = ["sliding"] * 5 + ["full"]
    out = sample_pattern(pattern * 4, 2)
    assert set(out) == {"sliding", "full"}
    dual = [True] * 13 + [False] * 11
    assert set(sample_pattern(dual, 2)) == {True, False}


def test_remap_taps_distinct_and_leaves_untapped_layers():
    idx, n = remap_taps([7, 15, 23, 31], 32, 2)
    assert len(set(idx)) == 4 and n == 5 and 0 not in idx
    idx, n = remap_taps([5, 11, 17], 24, 2)
    assert len(set(idx)) == 3 and n > 3


def test_legacy_config_dict_twin_is_edited_too():
    """openai CLIP and SD1.5's safety checker carry `text_config_dict` / `vision_config_dict`,
    which transformers lets override `text_config` / `vision_config`: both must be edited, or
    the double loads at full size."""
    from transformers import CLIPConfig

    from doubler.edits import Edit

    cfg = {
        "model_type": "clip",
        "text_config": {"hidden_size": 768, "num_attention_heads": 12, "num_hidden_layers": 12},
        "text_config_dict": {
            "hidden_size": 768,
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
        },
        "vision_config": {"hidden_size": 1024, "num_attention_heads": 16, "num_hidden_layers": 24},
        "vision_config_dict": {
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
        },
    }
    e = Edit.of(".", cfg)
    e.sub("text_config").set("hidden_size", 384, "width", "narrower")
    e.sub("vision_config").set("num_hidden_layers", 2, "depth", "fewer")
    assert e.cfg["text_config_dict"]["hidden_size"] == 384
    assert e.cfg["vision_config_dict"]["num_hidden_layers"] == 2
    assert {c.field for c in e.changes} == {
        "text_config.hidden_size", "text_config_dict.hidden_size",
        "vision_config.num_hidden_layers", "vision_config_dict.num_hidden_layers",
    }  # fmt: skip
    loaded = CLIPConfig.from_dict(e.cfg)
    assert loaded.text_config.hidden_size == 384 and loaded.vision_config.num_hidden_layers == 2
    assert cfg["text_config_dict"]["hidden_size"] == 768  # the original is untouched


def test_effective_config_check():
    """Planned values must survive loading; keys a loader adds to a dict field do not count
    (transformers 5 puts rope_theta into Qwen2.5-VL's rope_scaling), a value it overrides does."""
    from types import SimpleNamespace

    from doubler.report import Report

    got = []
    fake = SimpleNamespace(add=lambda *a: got.append(a))
    loaded = SimpleNamespace(
        rope_scaling={"mrope_section": [1, 1, 2], "rope_type": "default", "rope_theta": 1e6},
        rope_wrong={"mrope_section": [16, 24, 24], "rope_type": "default"},
        text_config=SimpleNamespace(hidden_size=768),
    )
    changes = [
        {
            "field": "rope_scaling",
            "double": {"mrope_section": [1, 1, 2], "rope_type": "default", "type": "default"},
        },
        {"field": "rope_wrong", "double": {"mrope_section": [1, 1, 2], "type": "default"}},
        {"field": "text_config.hidden_size", "double": 256},
        {"field": "not_an_attribute", "double": 3},
    ]
    Report.check_effective_config(fake, ".", loaded, changes[:1])
    assert got[-1][2] == "pass", got[-1]
    Report.check_effective_config(fake, ".", loaded, changes)
    assert got[-1][2] == "fail" and "text_config.hidden_size = 768" in got[-1][3], got[-1]
    assert "rope_wrong" in got[-1][3] and "rope_scaling" not in got[-1][3]
