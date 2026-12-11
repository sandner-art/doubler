"""The public entry points: `make` builds a double; `plan_double` only plans one."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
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
    plan: Plan | None
    report: dict | None

    def __repr__(self) -> str:
        s = (self.report or {}).get("summary", {})
        size = f", {self.plan.total_bytes:,} B" if self.plan is not None else ""
        return f"Double({str(self.path)!r}{size}, report={s})"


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
                statistics: bool = True, vocab: int | None = None,
                focus: Sequence[str] | None = None) -> tuple[Snapshot, Plan]:  # fmt: skip
    """Read the original's configs (never its weights) and plan a double, without building it."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    quiet()
    snap = Snapshot.load(source, revision=revision, token=token)
    layout = detect(snap)
    return snap, plan(snap, layout, parse_size(budget), level, dtype, min_layers, statistics, vocab, focus)


INITS = ("first", "importance", "fold", "first-unaligned")


def make(source: str | Path, level: str = "L0", budget: str | int = "50MB",
         out: str | Path | None = None, *, stats=None, seed: int = 0, dtype: str | None = None,
         revision: str | None = None, token: str | bool | None = None, min_layers: int = 2,
         statistics: bool = True, vocab: int | None = None, report: bool = True,
         run: bool = True, device: str | None = None, distil_steps: int | dict = 300,
         distil_lr: float = 3e-4, distil_prompts: int | Sequence[str] = 32, teacher_dtype: str = "auto",
         variant: str | None = None, distil_contrast: float = 3.0, distil_blocks: bool = True,
         distil_checkpoints: Sequence[int] = (), distil_schedule: str = "cosine", distil_guidance: float = 0.0,
         offload: bool | str = False, l2_init: str = "first", focus: Sequence[str] | None = None) -> Double:  # fmt: skip
    """Make a double of `source` (a Hub repo id or a local folder) in `out`.

    level:      'L0' (shape: configs, tokenizers, schedulers, layouts), 'L1' (L0 calibrated
                to the original's activation statistics; needs `stats`) or 'L2' (the original's
                weights, sliced: `source` must be a local folder with them; inherit.py).
    budget:     total size of the double's weights, e.g. '50MB'.
    stats:      for L1: a stats file (or dict) from `doubler stats` / `collect` on the original.
                At L0 it is optional and only measured against in the report.
    dtype:      'auto' or None keeps the original's dtype (from its safetensors headers).
    min_layers: depth of every stack, raised where a pipeline reads deeper layers.
    focus:      components that get what is left of the budget once all are widened together
                (e.g. ["transformer"]: a pipeline's denoiser, where its behaviour is decided).
    statistics: copy batch-norm running statistics of latent spaces (a few hundred numbers,
                read by byte range, recorded in the report).
    vocab:      keep about this many tokens of each tokenizer whose vocabulary is larger
                (vocabulary map, see vocab.py); None keeps tokenizers verbatim.
    report:     write fidelity.json / fidelity.md; `run` also runs the double once.
    device:     where L1 calibration and the report's measurements run the double
                (default: CUDA when there is one); building is always on the CPU.
    distil_steps, distil_lr, distil_prompts: L2's distillation against the original (distil.py;
                0 steps skips it; `distil_prompts`: how many of doubler's prompts, or your
                own list); `variant` of the original's weight files (fp16...);
                `distil_contrast`: weight of the loss on what prompts change (distil.contrast_loss);
                `distil_blocks`: match the denoiser's block features too (distil.block_losses);
                `distil_steps` may be ``{component: steps, "*": others}``; `distil_checkpoints`:
                steps at which the denoiser's double is saved and reported (a learning curve,
                _doubler/checkpoints/step-N); `distil_schedule`: "cosine" (to zero at the last
                step) or "constant" (after 20 warm-up steps); `distil_guidance`: weight of a loss on
                the guidance direction of guidance calls (distil.guidance_loss; 0: logged only).
                `teacher_dtype` and `offload` load the original for it, as `collect` does.
    l2_init:    how an L2 denoiser starts (importance.py): 'first' keeps the leading heads of each
                width; 'importance' the heads whose removal changes the original's output most;
                'fold' those, with each dropped head merged into the kept head most like it;
                'first-unaligned' is 'first' with UNet skip concatenations cut as before
                0.3.0.dev7 (for comparison only).
    """
    if level == "L1" and stats is None:
        raise ValueError("L1 needs the original's statistics: stats='<file from doubler stats>'")
    if level == "L2" and not Path(str(source)).is_dir():
        raise ValueError("L2 starts from the original's weights: source must be a local folder with "
                         "them (doubler fetch, or huggingface_hub.snapshot_download)")  # fmt: skip
    t0 = time.time()
    snap, p = plan_double(source, level, budget, dtype=dtype, revision=revision, token=token,
                          min_layers=min_layers, statistics=statistics, vocab=vocab, focus=focus)  # fmt: skip
    from .build import build

    log.info("%s: planned %s double of %s, %.1f MB (%.0f s)", level, p.layout.pipeline_class or p.layout.kind,
             source, p.total_bytes / 1e6, time.time() - t0)  # fmt: skip
    out = Path(out) if out else Path(_default_name(source, level))
    build(snap, p, out, seed=seed)
    log.info("%s: built %s (%.0f s)", level, out, time.time() - t0)
    st = None
    if stats is not None:
        from .calibrate import load, save

        st = load(stats)
        save(st, out / "_doubler" / "stats.json")
    if level == "L2":
        import json

        from .inherit import inherit
        from .snapshot import replace_file

        if l2_init not in INITS:
            raise ValueError(f"l2_init: one of {', '.join(INITS)}, not {l2_init!r}")
        selection = None
        if l2_init in ("importance", "fold"):
            from .calibrate.drive import Spec
            from .importance import choose

            spec = Spec.from_dict(st["spec"]) if st is not None else Spec()
            selection = choose(out, source, spec, fold=l2_init == "fold", device=device, dtype=teacher_dtype,
                               offload=offload, variant=variant, seed=seed)  # fmt: skip
            replace_file(
                out / "_doubler" / "selection.json", json.dumps(selection, indent=1) + "\n"
            )
        inh = inherit(
            out, source, stats=st, selection=selection, skips=l2_init != "first-unaligned"
        )
        replace_file(out / "_doubler" / "inheritance.json", json.dumps(inh, indent=1) + "\n")
    # L2 keeps its blocks' inherited scales: L1's factors match full-width statistics, which a
    # subset of channels does not have (they made Qwen3's L2 double worse); its VAE latents
    # (channels not cut) are still matched to the original's
    if st is not None and level in ("L1", "L2"):
        import json

        from .calibrate import calibrate

        log_ = calibrate(out, st, device=device, vae_only=level == "L2")
        from .snapshot import replace_file

        replace_file(out / "_doubler" / "calibration.json", json.dumps(log_, indent=1) + "\n")
    if level == "L2" and distil_steps:
        import json

        from .calibrate.drive import Spec
        from .distil import distil
        from .snapshot import replace_file

        spec = Spec.from_dict(st["spec"]) if st is not None else Spec()
        d_log = distil(out, source, spec, steps=distil_steps, lr=distil_lr, device=device, dtype=teacher_dtype,
                       offload=offload, n_prompts=distil_prompts, seed=seed, variant=variant,
                       contrast=distil_contrast, blocks=distil_blocks, checkpoints=distil_checkpoints,
                       schedule=distil_schedule, guidance=distil_guidance)  # fmt: skip
        from .report import write_report as _write_report

        for c in d_log:  # each checkpoint gets its own report: a learning curve
            for ck in c.get("checkpoints", []):
                r = _write_report(out / ck["path"], run=run, device=device)
                ck["summary"] = r["summary"]
                ck["behaviour"] = {
                    x["id"]: x["detail"] for x in r["checks"] if x["group"] == "behaviour"
                }
        replace_file(out / "_doubler" / "distillation.json", json.dumps(d_log, indent=1) + "\n")
    rep = None
    if report:
        from .report import write_report

        rep = write_report(out, snap=snap, run=run, device=device)
    return Double(out, p, rep)


def _default_name(source: str | Path, level: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(str(source)).name or str(source)).strip("-")
    return f"{base}-double-{level.lower()}"


def refine(double_dir, source, *, steps: int = 600, lr: float = 3e-4, prompts: int | Sequence[str] = 32, contrast: float = 3.0,
           device: str | None = None, teacher_dtype: str = "auto", offload: bool | str = False,
           variant: str | None = None, run: bool = True, keep: str = "better") -> Double:  # fmt: skip
    """Stage 2 of an L2 double of a pipeline (distil.refine): its denoiser learns on what its own
    pipeline feeds it. Writes _doubler/refinement.json and a new fidelity report.

    keep="better" (default) keeps stage 1's denoiser and report when stage 2 behaves less like
    the original (`distil.behaviour_score`: on SD 1.5 and SDXL stage 2 lowered every measure);
    keep="last" keeps stage 2 whatever it did."""
    import json
    import shutil

    from .calibrate import load
    from .calibrate.drive import Spec
    from .distil import behaviour_score
    from .distil import refine as _refine
    from .report import write_report
    from .snapshot import replace_file

    out = Path(double_dir)
    st = out / "_doubler" / "stats.json"
    spec = Spec.from_dict(load(st)["spec"]) if st.is_file() else Spec()
    before = out / "fidelity.json"
    old = json.loads(before.read_text()) if before.is_file() else None
    saved = out / "_doubler" / "stage1"
    if keep == "better" and old is not None:
        shutil.rmtree(saved, ignore_errors=True)
        saved.mkdir(parents=True)
        for d in ("unet", "transformer"):
            if (out / d).is_dir():
                shutil.copytree(out / d, saved / d)
        for f in ("fidelity.json", "fidelity.md"):
            if (out / f).is_file():
                shutil.copy2(out / f, saved / f)
    r = _refine(out, source, spec, steps=steps, lr=lr, device=device, dtype=teacher_dtype, offload=offload,
                n_prompts=prompts, variant=variant, contrast=contrast)  # fmt: skip
    rep = write_report(out, run=run, device=device)
    s1, s2 = (behaviour_score(old) if old else None), behaviour_score(rep)
    r["score_stage1"], r["score_stage2"] = s1, s2
    if keep == "better" and saved.is_dir() and s1 is not None and s2 is not None and s2 < s1:
        for d in saved.iterdir():
            if d.is_dir():
                shutil.rmtree(out / d.name, ignore_errors=True)
                shutil.copytree(d, out / d.name)
            else:
                shutil.copy2(d, out / d.name)
        r["kept"] = "stage 1"
        rep = old
    else:
        r["kept"] = "stage 2"
    shutil.rmtree(saved, ignore_errors=True)
    replace_file(out / "_doubler" / "refinement.json", json.dumps(r, indent=1) + "\n")
    return Double(path=out, plan=None, report=rep)
