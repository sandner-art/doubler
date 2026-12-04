"""Command line: `doubler make`, `doubler plan`, `doubler report`, `doubler gguf`."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .sizes import fmt_params, fmt_size


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("source", help="Hub repo id (configs only are read) or a local model folder")
    p.add_argument("--level", default="L0", choices=["L0", "L1", "L2"])
    p.add_argument("--budget", default="50MB", help="total weight size, e.g. 20MB (default 50MB)")
    p.add_argument("--dtype", default="auto", help="auto (the original's) or e.g. float32")
    p.add_argument("--revision")
    p.add_argument("--token", help="Hub token (gated repos need one to read their configs)")
    p.add_argument("--min-layers", type=int, default=2, help="depth of every stack (default 2)")
    p.add_argument("--no-statistics", action="store_true", help="do not copy latent BN statistics")
    p.add_argument("--vocab", type=int, help="keep about N tokens per tokenizer (vocabulary map); "
                   "default: tokenizers verbatim")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="doubler", description="Small, measured doubles of models.")
    ap.add_argument("--version", action="version", version=f"doubler {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    mk = sub.add_parser("make", help="build a double and its fidelity report")
    _common(mk)
    mk.add_argument("-o", "--out", help="output folder (default: <name>-double-l0)")
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--no-report", action="store_true")
    mk.add_argument("--no-run", action="store_true", help="report without running the double")
    mk.add_argument("--stats", help="the original's statistics (doubler stats); required for L1")
    mk.add_argument(
        "--device", help="where L1 calibration and measurements run (default: cuda if any)"
    )

    pl = sub.add_parser("plan", help="show what a double would change, without building it")
    _common(pl)
    pl.add_argument("--json", action="store_true")

    rp = sub.add_parser("report", help="(re)write fidelity.json/.md for a double folder")
    rp.add_argument("path")
    rp.add_argument("--no-run", action="store_true")
    rp.add_argument("--stats", help="measure against the original's statistics (doubler stats)")
    rp.add_argument("--device", help="where measurements run (default: cuda if any)")

    st = sub.add_parser("stats", help="activation statistics of an original (needs its weights)")
    st.add_argument("source", help="Hub repo id or local folder, with weights")
    st.add_argument("-o", "--out", required=True, help="output .json")
    st.add_argument("--dtype", default="auto")
    st.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0...")
    st.add_argument(
        "--offload", choices=["none", "model", "sequential"], default="none",
        help="CPU offload for pipelines bigger than the GPU (model: per component; sequential: "
        "per layer, slowest, least memory)",
    )  # fmt: skip
    st.add_argument("--size", type=int, default=256, help="image size of the calibration runs")
    st.add_argument("--steps", type=int, default=4)
    st.add_argument("--no-behaviour", action="store_true",
                    help="activation statistics only; without the behaviour run (L2's measures)")  # fmt: skip
    st.add_argument("--variant", help="weight variant, e.g. fp16 (as in GRADIENT's catalog)")
    st.add_argument("--revision")
    st.add_argument("--token")

    fe = sub.add_parser("fetch", help="download a model's files by GRADIENT catalog id")
    fe.add_argument("model_id", help="catalog id, e.g. flux2-klein-4b")
    fe.add_argument("-o", "--out", required=True, help="folder; the model goes to OUT/<id>")
    fe.add_argument("--catalog", help="catalog file or URL (default: GRADIENT's on GitHub)")
    fe.add_argument("--token")

    gg = sub.add_parser("gguf", help="export one component of a double as GGUF")
    gg.add_argument("path")
    gg.add_argument("component", help="e.g. transformer")
    gg.add_argument("-o", "--out", required=True)
    gg.add_argument("--arch", help="architecture tag (default from the class)")
    gg.add_argument("--qtype", default="Q8_0", help="Q8_0, F16, BF16 or F32")

    a = ap.parse_args(argv)
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.cmd == "make":
        from .api import make

        d = make(a.source, a.level, a.budget, a.out, stats=a.stats, seed=a.seed, dtype=a.dtype, revision=a.revision,
                 token=a.token, min_layers=a.min_layers, statistics=not a.no_statistics,
                 vocab=a.vocab, report=not a.no_report, run=not a.no_run, device=a.device)  # fmt: skip
        print(f"double: {d.path} ({fmt_size(d.plan.total_bytes)})")
        if d.report:
            print("report:", d.report["summary"], "->", d.path / "fidelity.md")
            return 1 if d.report["summary"]["fail"] else 0
        return 0
    if a.cmd == "plan":
        from .api import plan_double

        _, p = plan_double(a.source, a.level, a.budget, dtype=a.dtype, revision=a.revision,
                           token=a.token, min_layers=a.min_layers, statistics=not a.no_statistics,
                           vocab=a.vocab)  # fmt: skip
        if a.json:
            print(json.dumps(p.to_dict(), indent=2, default=str))
            return 0
        print(f"{p.source}: {p.layout.kind} {p.layout.pipeline_class or ''}")
        for n, c in p.components.items():
            op = fmt_params(c.orig_params) if c.orig_params else "?"
            print(f"  {n or '.':16} {c.class_name:36} {c.dtype:9} {fmt_params(c.params):>8} (orig {op}) "
                  f"s={c.knobs.s} r={c.knobs.r}")  # fmt: skip
            for ch in c.changes:
                print(
                    f"      {ch.field:34} {str(ch.original)[:24]:>24} -> {str(ch.double)[:24]:24} {ch.kind}"
                )
        print(f"total {fmt_size(p.total_bytes)} / budget {fmt_size(p.budget)}")
        for w in p.warnings + p.wiring.notes:
            print("warning:", w)
        return 0
    if a.cmd == "report":
        from .report import write_report

        d = write_report(a.path, run=not a.no_run, stats=a.stats, device=a.device)
        print(d["summary"])
        return 1 if d["summary"]["fail"] else 0
    if a.cmd == "stats":
        from .calibrate import collect, save
        from .calibrate.drive import Spec

        st_ = collect(a.source, Spec(size=a.size, steps=a.steps), dtype=a.dtype, device=a.device,
                      offload=False if a.offload == "none" else a.offload, token=a.token, revision=a.revision,
                      variant=a.variant, behaviour=not a.no_behaviour)  # fmt: skip
        print(save(st_, a.out))
        return 0
    if a.cmd == "fetch":
        from . import catalog

        print(catalog.fetch(catalog.get(a.model_id, a.catalog), a.out, a.token))
        return 0
    if a.cmd == "gguf":
        from .gguf import export

        path = export(a.path, a.component, a.out, arch=a.arch, qtype=a.qtype)
        print(path)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
