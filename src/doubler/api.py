"""The public entry points: `make` builds a double; `plan_double` only plans one."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .layout import detect
from .plan import Plan, plan
from .sizes import parse_size
from .snapshot import Snapshot

LEVELS = ("L0", "L1", "L2")
log = logging.getLogger("doubler")


@dataclass
class Double:
    path: Path
    plan: Plan
    report: dict | None

    def __repr__(self) -> str:
        s = (self.report or {}).get("summary", {})
        return f"Double({str(self.path)!r}, {self.plan.total_bytes:,} B, report={s})"


def quiet() -> None:
    """Silence progress bars and info logs of diffusers / transformers / huggingface_hub."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for mod in ("diffusers", "transformers"):
        try:
            lib = __import__(mod)
            lib.utils.logging.set_verbosity_error()
            lib.utils.logging.disable_progress_bar()
        except Exception:  # noqa: BLE001 - optional libraries
            pass


def plan_double(source: str | Path, level: str = "L0", budget: str | int = "50MB", *,
                dtype: str | None = None, revision: str | None = None,
                token: str | bool | None = None, min_layers: int = 2,
                statistics: bool = True, vocab: int | None = None) -> tuple[Snapshot, Plan]:  # fmt: skip
    """Read the original's configs (never its weights) and plan a double, without building it."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    quiet()
    snap = Snapshot.load(source, revision=revision, token=token)
    layout = detect(snap)
    return snap, plan(snap, layout, parse_size(budget), level, dtype, min_layers, statistics, vocab)


def make(source: str | Path, level: str = "L0", budget: str | int = "50MB",
         out: str | Path | None = None, *, stats=None, seed: int = 0, dtype: str | None = None,
         revision: str | None = None, token: str | bool | None = None, min_layers: int = 2,
         statistics: bool = True, vocab: int | None = None, report: bool = True,
         run: bool = True, device: str | None = None) -> Double:  # fmt: skip
    """Make a double of `source` (a Hub repo id or a local folder) in `out`.

    level:      'L0' (shape: configs, tokenizers, schedulers, layouts) or 'L1' (L0 calibrated
                to the original's activation statistics; needs `stats`). L2 is planned.
    budget:     total size of the double's weights, e.g. '50MB'.
    stats:      for L1: a stats file (or dict) from `doubler stats` / `collect` on the original.
                At L0 it is optional and only measured against in the report.
    dtype:      'auto' or None keeps the original's dtype (from its safetensors headers).
    min_layers: depth of every stack, raised where a pipeline reads deeper layers.
    statistics: copy batch-norm running statistics of latent spaces (a few hundred numbers,
                read by byte range, recorded in the report).
    vocab:      keep about this many tokens of each tokenizer whose vocabulary is larger
                (vocabulary map, see vocab.py); None keeps tokenizers verbatim.
    report:     write fidelity.json / fidelity.md; `run` also runs the double once.
    device:     where L1 calibration and the report's measurements run the double
                (default: CUDA when there is one); building is always on the CPU.
    """
    if level == "L1" and stats is None:
        raise ValueError("L1 needs the original's statistics: stats='<file from doubler stats>'")
    t0 = time.time()
    snap, p = plan_double(source, level, budget, dtype=dtype, revision=revision, token=token,
                          min_layers=min_layers, statistics=statistics, vocab=vocab)  # fmt: skip
    from .build import build

    log.info("%s: planned %s double of %s, %.1f MB (%.0f s)", level, p.layout.pipeline_class or p.layout.kind,
             source, p.total_bytes / 1e6, time.time() - t0)  # fmt: skip
    out = Path(out) if out else Path(_default_name(source, level))
    build(snap, p, out, seed=seed)
    log.info("%s: built %s (%.0f s)", level, out, time.time() - t0)
    if stats is not None:
        from .calibrate import load, save

        st = load(stats)
        save(st, out / "_doubler" / "stats.json")
        if level == "L1":
            import json

            from .calibrate import calibrate

            log_ = calibrate(out, st, device=device)
            from .snapshot import replace_file

            replace_file(out / "_doubler" / "calibration.json", json.dumps(log_, indent=1) + "\n")
    rep = None
    if report:
        from .report import write_report

        rep = write_report(out, snap=snap, run=run, device=device)
    return Double(out, p, rep)


def _default_name(source: str | Path, level: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(str(source)).name or str(source)).strip("-")
    return f"{base}-double-{level.lower()}"
