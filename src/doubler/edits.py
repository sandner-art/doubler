"""Recorded edits of config dicts, and the small integer helpers the shrink rules share.

Every change a rule makes goes through `Edit.set`, which records the field, the original value,
the new value, the kind of change and a reason. The fidelity report lists these, and treats any
config difference that is *not* recorded here as an error.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Any

# kinds of change, from least to most invasive
KINDS = ("width", "heads", "depth", "wired", "remapped", "head_dim", "statistics", "vocab")


@dataclass
class Change:
    component: str
    field: str
    original: Any
    double: Any
    kind: str
    reason: str
    # for wired fields: the value is sum(factor x width) over (component, width, factor) terms;
    # component "@self" names a field of the same config. The report re-evaluates them.
    terms: list | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["terms"] is None:
            del d["terms"]
        return d


@dataclass
class Edit:
    """A deep copy of a config dict whose changes are logged."""

    component: str
    cfg: dict
    changes: list[Change] = field(default_factory=list)
    prefix: str = ""
    # a legacy twin written alongside, e.g. CLIP's `text_config_dict`: transformers builds the
    # sub-config from it (defaults filled in) and lets it override `text_config`
    mirror: dict | None = None

    @classmethod
    def of(cls, component: str, cfg: dict) -> Edit:
        return cls(component, copy.deepcopy(cfg))

    def get(self, key: str, default: Any = None) -> Any:
        return self.cfg.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.cfg and self.cfg[key] is not None

    def first(self, keys: tuple[str, ...]) -> str | None:
        """The first of `keys` present (and not None) in this config."""
        return next((k for k in keys if k in self), None)

    def set(self, key: str, value: Any, kind: str, reason: str, terms: list | None = None) -> None:
        assert kind in KINDS, kind
        old = self.cfg.get(key)
        if _same(old, value):
            return
        self.cfg[key] = value
        self.changes.append(
            Change(self.component, self.prefix + key, old, value, kind, reason, terms)
        )
        if self.mirror is not None and not _same(self.mirror.get(key), value):
            twin = self.mirror.get(key)
            self.mirror[key] = copy.deepcopy(value)
            self.changes.append(
                Change(
                    self.component,
                    f"{self.prefix[:-1]}_dict.{key}",
                    twin,
                    value,
                    kind,
                    f"legacy twin of {self.prefix}{key}, which it would override",
                )  # fmt: skip
            )

    def sub(self, key: str) -> Edit | None:
        """An Edit of a nested dict (e.g. text_config) sharing this edit's change log."""
        if not isinstance(self.cfg.get(key), dict):
            return None
        twin = self.cfg.get(f"{key}_dict")
        return Edit(self.component, self.cfg[key], self.changes, f"{self.prefix}{key}.",
                    twin if isinstance(twin, dict) else None)  # fmt: skip


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b and type(a) is type(b) or (a == b and {type(a), type(b)} <= {int, float})


# --------------------------------------------------------------------------- integer helpers
def round_up(x: float, m: int) -> int:
    return max(m, int(math.ceil(x / m)) * m)


def gqa(heads: int, kv: int | None, target_kv: int) -> tuple[int, int | None]:
    """Cut attention heads, keeping the query/key-value grouping ratio."""
    if not kv:
        return max(1, min(heads, target_kv)), kv
    ratio = max(1, heads // kv)
    new_kv = max(1, min(kv, target_kv))
    return new_kv * ratio, new_kv


def pick_groups(orig: int, channels: list[int]) -> int:
    """GroupNorm groups that divide every channel count, at least 2 channels per group."""
    g = orig
    while g > 1 and not all(c % g == 0 and c // g >= 2 for c in channels):
        g //= 2
    return max(1, g)


def scale_parts(parts: list[int], total: int, multiple: int = 2) -> list[int]:
    """Scale integer parts (e.g. RoPE axes or mrope sections) to sum to `total`, each a
    multiple of `multiple` and at least `multiple`, keeping their proportions."""
    orig_total = sum(parts)
    out = [max(multiple, int(round(p * total / orig_total / multiple)) * multiple) for p in parts]
    # fix rounding drift on the largest part
    i = max(range(len(out)), key=lambda j: out[j])
    out[i] += total - sum(out)
    if out[i] < multiple or any(o % multiple for o in out):
        raise ValueError(f"cannot scale {parts} to {total} in multiples of {multiple}")
    return out


def sample_pattern(values: list, new_len: int) -> list:
    """Per-layer properties for a shallower stack: new layer j takes the value of the original
    layer at the centre of its segment. Every distinct value survives when new_len allows."""
    n = len(values)
    if new_len >= n:
        return list(values)
    out = [values[min(n - 1, int((j + 0.5) * n / new_len))] for j in range(new_len)]
    missing = [v for v in dict.fromkeys(values) if v not in out]
    for k, v in enumerate(missing):  # make room for kinds the sampling skipped
        pos = new_len - 1 - k
        if pos < 0 or out.count(out[pos]) < 2:
            break
        out[pos] = v
    return out


def indices_to_mask(idx: list[int], n: int) -> list[bool]:
    s = set(idx)
    return [i in s for i in range(n)]


def remap_taps(idx: list[int], orig_n: int, min_n: int) -> tuple[list[int], int]:
    """Tap points (layers whose outputs are read) for a shallower stack: proportional positions,
    all distinct, and some untapped layers kept if the original had any. Returns (indices, depth)."""
    want_free = orig_n > len(set(idx))
    for n in range(max(min_n, 1), orig_n + 1):
        new = [min(n - 1, i * n // orig_n) for i in idx]
        if len(set(new)) == len(set(idx)) and (not want_free or len(set(new)) < n):
            return new, n
    return list(idx), orig_n
