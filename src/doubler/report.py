"""The fidelity report: which properties of the original a double keeps, measured.

Every check has a group (interface, layout, numerics, behaviour, licence), a status
(pass / fail / warn / skip / info) and a detail line. The report is computed from the double's
folder alone: the original configs are kept in ``_doubler/original`` and the hashes of every
file copied verbatim in ``_doubler/plan.json``, so a published double can be re-checked by
anyone. With the original's snapshot at hand (as in ``make``), BN statistics are compared too.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

from . import __version__
from .build import META_DIR, sha256
from .layout import SCHEDULER, TOKENIZER, detect, resolve_class
from .sizes import fmt_params, fmt_size, torch_dtype_name
from .snapshot import Snapshot, replace_file

PASS, FAIL, WARN, SKIP, INFO = "pass", "fail", "warn", "skip", "info"
log = logging.getLogger("doubler")


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


GROUPS = ("interface", "layout", "numerics", "behaviour", "licence")


@dataclass
class Check:
    group: str
    id: str
    status: str
    detail: str
    component: str = ""


class Report:
    def __init__(self, path: Path):
        self.path = Path(path)
        doc = json.loads((self.path / META_DIR / "plan.json").read_text(encoding="utf-8"))
        self.doc = doc
        self.plan = doc["plan"]
        self.checks: list[Check] = []
        self.double = Snapshot.load(self.path)
        self.layout = detect(self.double)
        self.orig_root = self.path / META_DIR / "original"
        self.run = True
        self.device = "cpu"

    def add(self, group, cid, status, detail, component=""):
        self.checks.append(Check(group, cid, status, detail, component))

    def orig_config(self, rel: str) -> dict | None:
        p = self.orig_root / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def comp_plan(self, name: str) -> dict:
        return self.plan["components"][name or "."]

    # ------------------------------------------------------------------ interface
    def check_configs(self) -> None:
        for name in self.layout.models:
            comp = self.layout.components[name]
            orig, new = self.orig_config(comp.config_file), comp.config
            declared = {c["field"] for c in self.comp_plan(name)["changes"]}
            diffs = _diff(orig or {}, new or {})
            undeclared = [
                d for d in diffs if not any(d == f or d.startswith(f + ".") for f in declared)
            ]
            kept = len(_flatten(orig or {})) - len(diffs)
            if undeclared:
                self.add("interface", "config.declared", FAIL,
                         f"undeclared config changes: {', '.join(undeclared[:8])}", name)  # fmt: skip
            else:
                self.add("interface", "config.declared", PASS,
                         f"{kept} fields kept, {len(diffs)} changed, each with a recorded reason", name)  # fmt: skip

    def check_plan_warnings(self) -> None:
        for w in self.plan.get("warnings", []):
            if w.startswith("ambiguous wiring"):
                self.add("interface", "wiring.ambiguous", WARN, w)

    def check_files(self) -> None:
        copied = self.doc.get("copied_files", {})
        bad = [
            rel
            for rel, h in copied.items()
            if not (self.path / rel).is_file() or sha256(self.path / rel) != h
        ]
        if bad:
            self.add(
                "interface",
                "files.verbatim",
                FAIL,
                f"differ from the original: {', '.join(bad[:8])}",
            )
        else:
            kinds = sorted({_file_kind(r) for r in copied})
            self.add("interface", "files.verbatim", PASS,
                     f"{len(copied)} files byte-identical to the original ({', '.join(kinds)})")  # fmt: skip

    def check_loads(self) -> dict:
        import torch

        loaded = {}
        for name in self.layout.models:
            comp = self.layout.components[name]
            cp = self.comp_plan(name)
            try:
                cls = resolve_class(comp.library, comp.class_name)
                kw = {"subfolder": comp.subfolder} if comp.subfolder else {}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = cls.from_pretrained(str(self.path), torch_dtype=getattr(torch, cp["dtype"]), **kw) \
                        if comp.library == "diffusers" else cls.from_pretrained(str(self.path), dtype="auto", **kw)  # fmt: skip
                loaded[name] = m
                dts = sorted({str(p.dtype).replace("torch.", "") for p in m.parameters()})
                orig_dt = _dominant(cp.get("original_dtypes"))
                note = f"loads as {comp.class_name}; weights {'/'.join(dts)}"
                status = PASS
                # transformers' dtype="auto" follows config.json before the weights: SDXL's text
                # encoders say float16 over float32 files, and the original loads as float16 too
                cfg = comp.config or {}
                asked = None if comp.library == "diffusers" else next(
                    (v for k in ("dtype", "torch_dtype")
                     for v in (cfg.get(k), (cfg.get("text_config") or {}).get(k))
                     if isinstance(v, str) and v != "auto"), None)  # fmt: skip
                if asked and orig_dt and torch_dtype_name(asked) != torch_dtype_name(orig_dt):
                    want = torch_dtype_name(asked)
                    if want in dts:
                        note += (f" (as the original: its config.json asks {want}, its weights are "
                                 f"{torch_dtype_name(orig_dt)})")  # fmt: skip
                    else:
                        status, note = (
                            WARN,
                            note + f" (the original loads as {want}: its config.json)",
                        )
                elif orig_dt and torch_dtype_name(orig_dt) not in dts:
                    status, note = WARN, note + f" (original {torch_dtype_name(orig_dt)})"
                elif not orig_dt:
                    note += f" (dtype from {cp['dtype_source']})"
                self.add("interface", "load", status, note, name)
                self.check_effective_config(name, m.config, cp["changes"])
            except Exception as ex:  # noqa: BLE001
                self.add("interface", "load", FAIL, f"{type(ex).__name__}: {ex}", name)
        return loaded

    def check_effective_config(self, name: str, config, changes: list[dict]) -> None:
        """The config the class actually builds from has the planned values. A legacy field
        that overrides the edited one (CLIP's `text_config_dict`) would leave the double at
        full size with every edit ignored."""
        from .edits import _same

        missing = object()
        wrong, seen = [], 0
        for ch in changes:
            obj = config
            for part in ch["field"].split("."):
                obj = (
                    obj.get(part, missing) if isinstance(obj, dict) else getattr(obj, part, missing)
                )
                if obj is missing:
                    break
            if obj is missing:
                continue
            seen += 1
            want = ch["double"]
            if isinstance(obj, dict) and isinstance(want, dict):
                # loading normalizes dict fields: transformers 5 adds rope_theta to rope_scaling
                # and may drop the legacy `type`; the keys both sides have must agree
                both = [k for k in want if k in obj]
                obj, want = {k: obj[k] for k in both}, {k: want[k] for k in both}
            if not _same(obj, want):
                wrong.append(f"{ch['field']} = {obj!r}, planned {ch['double']!r}")
        if not seen:
            return
        self.add("interface", "config.effective", FAIL if wrong else PASS,
                 (f"the loaded config differs from the plan: {'; '.join(wrong[:4])}"
                  + (f" (+{len(wrong) - 4} more)" if len(wrong) > 4 else "") if wrong else
                  f"the loaded config has the {seen} planned values"), name)  # fmt: skip

    def check_tokenizers(self, loaded: dict) -> None:
        from transformers import AutoTokenizer

        folders = [
            (n, c.subfolder) for n, c in self.layout.components.items() if c.kind == TOKENIZER
        ]
        if self.layout.kind == "transformers-model" and any(
            (self.path / f).is_file()
            for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
        ):
            folders.append(("", ""))
        if (
            self.layout.kind == "modular-pipeline"
            and (self.path / "text_encoder" / "tokenizer_config.json").is_file()
        ):
            folders.append(("tokenizer", "text_encoder"))
        text = "a lighthouse on a rocky coast at sunset, 1024 x 768"
        for name, sub in folders:
            try:
                tok = AutoTokenizer.from_pretrained(str(self.path / sub) if sub else str(self.path))
                ids = tok(text)["input_ids"]
                back = tok.decode(ids, skip_special_tokens=True)
                same = _norm(back) == _norm(text)
                vocab = self._embedding_rows(name, loaded)
                top = max(ids) if ids else 0
                detail = f"{type(tok).__name__}, {len(tok)} tokens; round trip {'exact' if same else 'lossy'}"
                status = PASS if same or "CLIP" in type(tok).__name__ else WARN
                if vocab is not None:
                    detail += f"; max id {top} < embedding rows {vocab}"
                    if top >= vocab or len(tok) > vocab:
                        status, detail = FAIL, detail.replace("<", "NOT <")
                if getattr(tok, "chat_template", None):
                    detail += "; chat template present"
                self.add("interface", "tokenizer", status, detail, name or ".")
            except Exception as ex:  # noqa: BLE001
                self.add("interface", "tokenizer", FAIL, f"{type(ex).__name__}: {ex}", name or ".")

    def check_vocab(self) -> None:
        """Remapped tokenizers: the keep corpus must tokenize into the original's token strings."""
        from transformers import AutoTokenizer

        general = ("Zebras graze near Kilimanjaro; quantum chromodynamics, onomatopoeia and "
                   "Brötchen mit Käse — 東京の夜景, 2026-12-03 at 21:59.")  # fmt: skip
        for enc, v in (self.plan.get("vocab") or {}).items():
            folder = v["folder"]
            try:
                orig = AutoTokenizer.from_pretrained(
                    str(self.orig_root / folder) if folder else str(self.orig_root)
                )
                new = AutoTokenizer.from_pretrained(
                    str(self.path / folder) if folder else str(self.path)
                )
                same = all(
                    orig.convert_ids_to_tokens(orig(t, add_special_tokens=False)["input_ids"])
                    == new.convert_ids_to_tokens(new(t, add_special_tokens=False)["input_ids"])
                    for t in v["corpus"]
                )
                lo = len(orig(general, add_special_tokens=False)["input_ids"])
                ln = len(new(general, add_special_tokens=False)["input_ids"])
                back = new.decode(
                    new(general, add_special_tokens=False)["input_ids"]
                ) == orig.decode(orig(general, add_special_tokens=False)["input_ids"])
                self.add("interface", "tokenizer.map", PASS if same and back else FAIL,
                         f"{v['rows']} of {v['original_rows']} rows kept; prompt templates, chat template and "
                         f"calibration prompts tokenize {'identically' if same else 'DIFFERENTLY'}; other text "
                         f"{'round-trips' if back else 'does NOT round-trip'} with {ln / max(lo, 1):.2f}x the tokens",
                         "" if enc == "." else enc)  # fmt: skip
            except Exception as ex:  # noqa: BLE001
                self.add(
                    "interface",
                    "tokenizer.map",
                    FAIL,
                    f"{type(ex).__name__}: {ex}",
                    "" if enc == "." else enc,
                )

    def _embedding_rows(self, tok_name: str, loaded: dict):
        enc = {"tokenizer": "text_encoder", "": ""}.get(
            tok_name, tok_name.replace("tokenizer", "text_encoder")
        )
        m = loaded.get(enc)
        if m is None or not hasattr(m, "get_input_embeddings"):
            return None
        try:
            return m.get_input_embeddings().weight.shape[0]
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------ layout
    def check_layout(self) -> None:
        for name in self.layout.models:
            comp = self.layout.components[name]
            orig, new = self.orig_config(comp.config_file) or {}, comp.config or {}
            if (
                "block_out_channels" in orig
                and comp.library == "diffusers"
                and "latent_channels" in orig
            ):
                a, b = _vae_scale(orig), _vae_scale(new)
                self.add(
                    "layout",
                    "vae.scale_factor",
                    PASS if a == b else FAIL,
                    f"{b} (original {a})",
                    name,
                )
            if "temperal_downsample" in orig:
                a, b = 2 ** len(orig["temperal_downsample"]), 2 ** len(new["temperal_downsample"])
                self.add(
                    "layout",
                    "vae.scale_factor",
                    PASS if a == b else FAIL,
                    f"{b} (original {a})",
                    name,
                )
            keys = [k for k in ("latent_channels", "z_dim", "scaling_factor", "shift_factor", "latents_mean",
                                "latents_std", "patch_size", "in_channels", "out_channels", "cond_in_channels",
                                "sample_size", "pos_embed_max_size", "guidance_embeds", "flow_map")
                    if k in orig]  # fmt: skip
            if keys:
                diff = [k for k in keys if orig.get(k) != new.get(k)]
                self.add("layout", "io.kept", FAIL if diff else PASS,
                         f"changed: {', '.join(diff)}" if diff else f"kept: {', '.join(keys)}", name)  # fmt: skip
            for rk in ("axes_dims_rope", "axes_dims"):
                if rk in orig:
                    same = list(orig[rk]) == list(new.get(rk, []))
                    self.add("layout", "rope", PASS if same else WARN,
                             f"{rk} {new.get(rk)}" + ("" if same else f" (original {orig[rk]}; head size reduced to fit the budget)"),
                             name)  # fmt: skip
            mro, mrn = _mrope(orig), _mrope(new)
            if mro:
                self.add("layout", "rope", PASS if mro == mrn else WARN,
                         f"mrope_section {mrn}" + ("" if mro == mrn else f" (original {mro}; head size reduced)"), name)  # fmt: skip
        for name, tap in self.plan.get("taps", {}).items():
            comp = self.layout.components.get(name)
            if comp is None or comp.config is None:
                continue
            depth = _layers(comp.config)
            ok = depth is not None and depth >= max(tap["indices"])
            self.add("layout", "taps", PASS if ok else FAIL,
                     f"reads hidden_states{tap['indices']}; double has {depth} layers ({tap['source']})", name)  # fmt: skip

    def check_wiring(self) -> None:
        """Every wired width, re-evaluated on the double's own encoder configs."""
        from .rules import rule_for
        from .wiring import evaluate

        for name, cp in self.plan["components"].items():
            name = "" if name == "." else name
            own = (
                (self.layout.components[name].config or {})
                if name in self.layout.components
                else {}
            )
            for ch in cp["changes"]:
                if not ch.get("terms"):
                    continue
                try:
                    dims = {}
                    for comp_name, _attr, _f in ch["terms"]:
                        if comp_name != "@self" and comp_name not in dims:
                            comp = self.layout.components[comp_name]
                            dims[comp_name] = rule_for(comp).dims(comp.config, comp.class_name)
                    want = evaluate([tuple(t) for t in ch["terms"]], dims, own)
                    have = own.get(ch["field"])
                    ok = have == want
                    self.add("layout", "wiring", PASS if ok else FAIL,
                             f"{ch['field']} = {have} {ch['reason'].removesuffix(', as in the original')}"
                             + ("" if ok else f" (expected {want})"), name)  # fmt: skip
                except Exception as ex:  # noqa: BLE001
                    self.add(
                        "layout", "wiring", FAIL, f"{ch['field']}: {type(ex).__name__}: {ex}", name
                    )

    def check_schedulers(self) -> None:
        for name, comp in self.layout.components.items():
            if comp.kind != SCHEDULER or comp.config is None:
                continue
            orig = self.orig_config(comp.config_file)
            try:
                cls = resolve_class(comp.library, comp.class_name)
                a, b = cls.from_config(orig), cls.from_config(comp.config)
                same = []
                for n in (4, 16, 28):
                    kw = {"mu": 1.0} if getattr(a.config, "use_dynamic_shifting", False) else {}
                    a.set_timesteps(n, **kw)
                    b.set_timesteps(n, **kw)
                    sa = getattr(a, "sigmas", None)
                    sb = getattr(b, "sigmas", None)
                    eq = (sa is None and sb is None) or (sa is not None and sb is not None and sa.shape == sb.shape
                                                         and bool((sa == sb).all()))  # fmt: skip
                    eq = eq and bool((a.timesteps == b.timesteps).all())
                    same.append(eq)
                self.add("layout", "scheduler.sigmas", PASS if all(same) else FAIL,
                         f"{comp.class_name}: timesteps and sigmas equal for 4/16/28 steps" if all(same)
                         else f"differ at {[n for n, s in zip((4, 16, 28), same, strict=True) if not s]} steps", name)  # fmt: skip
            except Exception as ex:  # noqa: BLE001
                self.add("layout", "scheduler.sigmas", FAIL, f"{type(ex).__name__}: {ex}", name)

    def check_statistics(self, loaded: dict, snap: Snapshot | None) -> None:
        for name, cp in self.plan["components"].items():
            stats = cp.get("statistics_copied") or []
            if not stats:
                continue
            name = "" if name == "." else name
            detail = f"{len(stats)} tensors copied verbatim: {', '.join(stats)}"
            if snap is not None and name in loaded:
                orig = snap.read_tensors(stats, self.layout.components[name].subfolder)
                bufs = dict(loaded[name].named_buffers())
                ok = all(bool((bufs[n].float().cpu() == orig[n].float().to(bufs[n].dtype).float()).all())
                         for n in orig)  # fmt: skip
                self.add(
                    "layout",
                    "latent.statistics",
                    PASS if ok else FAIL,
                    detail + ("" if ok else " (values differ)"),
                    name,
                )
            else:
                self.add("layout", "latent.statistics", INFO, detail + " (not re-read)", name)

    # ------------------------------------------------------------------ running it
    def check_run(self, run: bool) -> None:
        self.run = run
        if not run:
            self.add("interface", "run", SKIP, "not run (run=False)")
            return
        try:
            if self.layout.kind == "diffusers-pipeline":
                self.add("interface", "run", *self._run_pipeline())
            elif self.layout.kind == "transformers-model":
                self.add("interface", "run", *self._run_transformers())
            elif self.layout.kind == "modular-pipeline":
                self.add("interface", "run", *self._run_modular())
            else:
                self.add("interface", "run", SKIP, "single diffusers model: no generic inputs")
        except Exception as ex:  # noqa: BLE001
            tb = traceback.format_exc(limit=-2).strip().splitlines()[-1]
            self.add("interface", "run", FAIL, f"{type(ex).__name__}: {ex} [{tb}]")

    def _run_pipeline(self):
        import numpy as np
        import torch
        from diffusers import DiffusionPipeline

        dt = None
        for name in self.layout.models:
            if name in ("unet", "transformer"):
                dt = getattr(torch, self.comp_plan(name)["dtype"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe = DiffusionPipeline.from_pretrained(
                str(self.path), torch_dtype=dt or torch.float32
            )
        pipe.set_progress_bar_config(disable=True)
        orig_cls = (self.orig_config(self.layout.index_file) or {}).get("_class_name")
        if type(pipe).__name__ != orig_cls:
            return FAIL, f"loads as {type(pipe).__name__}, original {orig_cls}"
        size = 64 if "unet" in self.layout.models else 128
        out = pipe(prompt="a lighthouse on a rocky coast", num_inference_steps=2, height=size, width=size,
                   output_type="np", generator=torch.Generator().manual_seed(0))  # fmt: skip
        img = np.asarray(out.images)
        ok = img.shape == (1, size, size, 3) and bool(np.isfinite(img).all())
        return (PASS if ok else FAIL), (f"{type(pipe).__name__} runs (2 steps, {size}x{size}, {dt}): "
                                        f"images {tuple(img.shape)}, finite {bool(np.isfinite(img).all())}")  # fmt: skip

    def _run_modular(self):
        import numpy as np
        import torch

        from .modular import load

        dt = (
            getattr(torch, self.comp_plan("transformer")["dtype"])
            if "transformer" in self.layout.models
            else torch.float32
        )
        pipe = load(self.path, self.layout, dt)
        size = 128
        images = pipe(prompt="a lighthouse on a rocky coast", num_inference_steps=2, height=size, width=size,
                      generator=torch.Generator().manual_seed(0), output="images")  # fmt: skip
        arr = np.asarray(images[0])
        ok = arr.shape[:2] == (size, size) and bool(np.isfinite(arr).all())
        return (PASS if ok else FAIL), (f"{self.layout.pipeline_class} runs from the folder, without the Hub "
                                        f"(2 steps, {size}x{size}, {dt}): image {arr.shape}")  # fmt: skip

    def _run_transformers(self):
        import torch
        from transformers import AutoTokenizer

        comp = self.layout.components[""]
        cls = resolve_class("transformers", comp.class_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = cls.from_pretrained(str(self.path), dtype="auto").eval()
        cfg = comp.config
        vocab = cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size")
        has_tok = any(
            (self.path / f).is_file()
            for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "spiece.model")
        )
        tok = AutoTokenizer.from_pretrained(str(self.path)) if has_tok else None
        text = "Hello, double."
        if (
            tok is not None
            and hasattr(model, "generate")
            and ("CausalLM" in comp.class_name or "ConditionalGeneration" in comp.class_name)
        ):
            enc = tok(text, return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits
                gen = model.generate(**enc, max_new_tokens=4, do_sample=False)
            ok = logits.shape[-1] >= (vocab or 0) and gen.shape[0] == 1
            return (
                PASS if ok else FAIL
            ), f"logits {tuple(logits.shape)} (vocab {vocab}); generate -> {tuple(gen.shape)}"
        shapes = []
        dtype = next(model.parameters()).dtype
        vis = cfg.get("vision_config") or cfg
        img = vis.get("image_size") or 224
        img = img[0] if isinstance(img, list) else img
        ch = vis.get("num_channels") or 3
        pixels = torch.randn(1, ch, img, img, dtype=dtype)
        with torch.no_grad():
            if hasattr(model, "get_image_features") and hasattr(model, "get_text_features"):
                ids = (
                    tok(text, return_tensors="pt")["input_ids"]
                    if tok is not None
                    else torch.tensor([[1, 2, 3]])
                )
                t = model.get_text_features(input_ids=ids)
                v = model.get_image_features(pixel_values=pixels)
                t = getattr(t, "pooler_output", t)
                v = getattr(v, "pooler_output", v)
                shapes = [
                    f"text features {tuple(t.shape)}",
                    f"image features {tuple(v.shape)} ({img}x{img})",
                ]
            elif "pixel_values" in inspect.signature(model.forward).parameters:
                h = model(pixel_values=pixels).last_hidden_state
                shapes = [f"last_hidden_state {tuple(h.shape)} on a {img}x{img} image"]
            else:
                ids = (
                    tok(text, return_tensors="pt")["input_ids"]
                    if tok is not None
                    else torch.tensor([[1, 2, 3]])
                )
                h = model(input_ids=ids).last_hidden_state
                shapes = [f"last_hidden_state {tuple(h.shape)}"]
        return PASS, "forward: " + "; ".join(shapes)

    # ------------------------------------------------------------------ numerics, behaviour, licence
    def check_numerics(self) -> None:
        total = sum(c["bytes"] for c in self.plan["components"].values())
        orig = sum(c.get("original_params") or 0 for c in self.plan["components"].values())
        params = sum(c["params"] for c in self.plan["components"].values())
        budget = self.plan["budget"]
        self.add("numerics", "size", PASS if total <= budget else WARN,
                 f"{fmt_size(total)} ({fmt_params(params)} params) for a budget of {fmt_size(budget)}; "
                 f"original {fmt_params(orig) if orig else 'unknown'} params"
                 + (f" ({params / orig:.4%})" if orig else ""))  # fmt: skip
        stats_file = self.path / META_DIR / "stats.json"
        if not stats_file.is_file():
            self.add("numerics", "activation.scale", SKIP,
                     "per-block RMS ratio to the original: needs its statistics (doubler stats; L1)")  # fmt: skip
            self.add(
                "numerics",
                "fp16.overflow",
                SKIP,
                "fp16 overflow behaviour: needs the original's statistics",
            )
            return
        if not self.run:
            self.add(
                "numerics", "activation.scale", SKIP, "statistics present; not measured (run=False)"
            )
            return
        from .calibrate import collect, compare, load
        from .calibrate.drive import Spec

        teacher = load(stats_file)
        try:
            t0 = time.time()
            student = collect(self.path, Spec.from_dict(teacher["spec"]), device=self.device,
                              behaviour="behaviour" in teacher)  # fmt: skip
            self._behaviour = (teacher.get("behaviour"), student.get("behaviour"))
            log.info(
                "report: measured against the original's statistics (%.0f s)", time.time() - t0
            )
        except Exception as ex:  # noqa: BLE001
            self.add(
                "numerics",
                "activation.scale",
                FAIL,
                f"measuring the double failed: {type(ex).__name__}: {ex}",
            )
            return
        l1 = self.plan["level"] in ("L1", "L2")
        for name, entry in teacher["components"].items():
            if entry.get("nonfinite"):
                self.add("numerics", "statistics.overflow", WARN,
                         f"the original's statistics have inf/nan at {', '.join(entry['nonfinite'][:4])} "
                         f"(an fp16 run that overflowed?); those blocks were not calibration targets",
                         "" if name == "." else name)  # fmt: skip
        for name, r in compare(teacher, student).items():
            comp = "" if name == "." else name
            if "max_log2" in r:
                m = r["max_log2"]
                status = PASS if m <= 0.75 else (WARN if m <= 1.5 or not l1 else FAIL)
                self.add("numerics", "activation.scale", status,
                         f"block RMS / original's at the same depth: within {2 ** m:.2f}x over {r['blocks']} "
                         f"blocks (median {2 ** r['median_log2']:.2f}x)" + ("" if l1 else "; L0 does not calibrate"),
                         comp)  # fmt: skip
                t_over, s_over = r["fp16_teacher"], r["fp16_student"]
                same = bool(t_over) == bool(s_over)
                self.add("numerics", "fp16.overflow", PASS if same else WARN,
                         ("original exceeds the fp16 range at " + ", ".join(t_over[:4]) if t_over else
                          "original stays within the fp16 range")
                         + ("; so does the double" if same else "; the double does not"), comp)  # fmt: skip
            if "output_log2" in r:
                o = abs(r["output_log2"])
                self.add("numerics", "output.scale", PASS if o <= 0.5 else (WARN if not l1 or o <= 1 else FAIL),
                         f"output scale {2 ** r['output_log2']:.2f}x the original's", comp)  # fmt: skip
            if "latent_std_log2" in r:
                ok = r["latent_std_log2"] <= 0.5 and r["latent_mean_err"] <= 0.5
                self.add("numerics", "latent.distribution", PASS if ok else (FAIL if l1 else WARN),
                         f"latent std within {2 ** r['latent_std_log2']:.2f}x, means within "
                         f"{r['latent_mean_err']:.2f} std of the original's per channel; reconstruction "
                         f"scale {2 ** r['decode_log2']:.2f}x", comp)  # fmt: skip

    def l2_scales(self) -> None:
        """An L2 double keeps a subset of the original's channels and layers, with their own
        scales: activation and output scales measured against full-width statistics inform, but
        its verdict is behaviour. A failing scale is a warning there."""
        if self.plan["level"] != "L2":
            return
        for c in self.checks:
            if c.id in ("activation.scale", "output.scale") and c.status == FAIL:
                c.status = WARN
                c.detail += "; L2: a subset of the original's channels, judged by behaviour"

    def check_behaviour(self) -> None:
        lvl = self.plan["level"]
        t_b, s_b = getattr(self, "_behaviour", (None, None))
        if t_b is None or s_b is None:
            why = (
                "the original's statistics have no behaviour run (doubler stats, without --no-behaviour)"
                if (self.path / META_DIR / "stats.json").is_file()
                else "needs the original's statistics"
            )
            self.add("behaviour", "behaviour", SKIP, f"{why}; {lvl} doubles have random weights: no prompt "
                     "following, settling or CFG response (L2)")  # fmt: skip
            if any("CausalLM" in c["class"] or "ConditionalGeneration" in c["class"]
                   for c in self.plan["components"].values()):  # fmt: skip
                self.add("behaviour", "generation.length", INFO,
                         "random language models stop at once or never; generation_config.json kept verbatim")  # fmt: skip
        else:
            self._behaviour_checks(lvl, t_b, s_b)

    def _behaviour_checks(self, lvl: str, t_b: dict, s_b: dict) -> None:
        """L0/L1 keep no learned behaviour: their numbers are INFO, the baseline L2 must beat."""
        from .calibrate.behaviour import compare_behaviour

        l2 = lvl == "L2"
        base = "" if l2 else f"; {lvl}: random weights, a baseline for L2"
        vocab = bool((self.plan.get("wiring") or {}).get("vocab"))

        def judge(ok: bool, near: bool) -> str:
            return INFO if not l2 else (PASS if ok else (WARN if near else FAIL))

        for comp, r in compare_behaviour(t_b, s_b).items():
            # an L2 pipeline is judged on what it can keep (docs/method.md, "What L2 means for a
            # pipeline"): a sampler that settles, the original's seed spread, a prompt and CFG
            # response of about its size; where a prompt moves the picture (agreement) needs a
            # per-call error near 0.5 % (the noise floor) and is reported, not judged
            pipe = l2 and "settle" in r
            if "agreement" in r:
                a = r["agreement"]
                sd = r.get("agreement seeds")  # more seeds (Spec.extra["agreement_seeds"]): the first seed's
                seeds = (f" (seeds: mean {sd['mean']:.2f}, {sd['min']:.2f} to {sd['max']:.2f})"  # cosine, then all
                         if sd and sd.get("seeds", 1) > 1 else "")  # fmt: skip
                self.add("behaviour", "behaviour.agreement", INFO if pipe else judge(a >= 0.5, a >= 0.2),
                         f"what each prompt changes in the final latents (8x8) agrees with the original: cosine {a:.2f}"
                         + seeds
                         + ("; L2 pipelines: reported, not judged (it needs per-call errors near 0.5 %, the noise "
                            "floor)" if pipe else base), comp)  # fmt: skip
            if "settle" in r:
                st = r["settle"]
                curve = lambda c: " ".join(f"{v:.2f}" for v in c)  # noqa: E731
                d = list(st["double"])
                settles = len(d) >= 2 and d[0] >= 0.5 and max(d[-2:]) <= 0.1
                self.add("behaviour", "behaviour.settle",
                         (PASS if settles else FAIL) if pipe else judge(st["max_diff"] <= 0.15, st["max_diff"] <= 0.3),
                         f"distance to the final latents per step: {curve(st['double'])} "
                         f"(original {curve(st['original'])})"
                         + ("; L2 pipelines: judged on settling (far at the start, within 0.1 at the last two "
                            "steps), the path itself reported" if pipe else base), comp)  # fmt: skip
            for k, what in (("cfg", "guidance 1 moves the final latents"), ("variety", "seeds spread"),
                            ("prompt", "prompts spread, relative to seeds")):  # fmt: skip
                if k in r:
                    x = r[k]
                    lg = x["log2"]
                    if pipe and k in ("cfg", "prompt"):  # present and of about the original's size
                        status, note = (
                            (PASS if abs(lg) <= 2 else WARN if abs(lg) <= 3.3 else FAIL),
                            ("; L2 pipelines: within 4x of the original's passes, 10x warns"),
                        )
                    else:
                        status, note = judge(abs(lg) <= 0.5, abs(lg) <= 1), base
                    self.add("behaviour", f"behaviour.{k}", status,
                             f"{what}: {x['double']:.3g} (original {x['original']:.3g}, "
                             f"{2 ** lg:.2f}x)" + note, comp)  # fmt: skip
            if "nll" in r:
                n = r["nll"]
                note = "; tokens differ (vocabulary map): not comparable" if vocab else ""
                self.add("behaviour", "behaviour.perplexity",
                         INFO if vocab else judge(n["double"] - n["original"] <= 0.5, n["double"] - n["original"] <= 1.5),
                         f"perplexity {math.exp(min(n['double'], 50)):.3g} (original {math.exp(n['original']):.3g})"
                         + note + base, comp)  # fmt: skip
            if "top1" in r and not vocab:
                a = r["top1"]
                self.add("behaviour", "behaviour.agreement", judge(a >= 0.5, a >= 0.25),
                         f"next token agrees with the original's on {a:.0%} of positions" + base, comp)  # fmt: skip
            if "length" in r:
                ln = r["length"]
                mx = ln["max_new"]
                show = lambda v, mx=mx: ", ".join("-" if x > mx else str(x) for x in v)  # noqa: E731
                self.add("behaviour", "generation.length", INFO,
                         f"greedy answers stop after {show(ln['double'])} tokens (original {show(ln['original'])}; "
                         f"- = not within {mx})" + base, comp)  # fmt: skip
            for k in ("texts", "images"):
                if k in r:
                    c = r[k]
                    self.add("behaviour", "behaviour.similarity", judge(c >= 0.7, c >= 0.4),
                             f"similarity of the outputs for 8 {k} correlates with the original's: {c:.2f}"
                             + base, comp)  # fmt: skip

    def check_licence(self) -> None:
        lic = self.doc.get("licence") or {}
        name = lic.get("license_name") or lic.get("license") or "not stated in the model card"
        self.add(
            "licence",
            "licence",
            INFO,
            f"original licence: {name}; taken: {'; '.join(self.doc.get('taken', []))}",
        )

    # ------------------------------------------------------------------ output
    def to_dict(self) -> dict:
        counts = {
            s: sum(c.status == s for c in self.checks) for s in (PASS, FAIL, WARN, SKIP, INFO)
        }
        changes = [c for cp in self.plan["components"].values() for c in cp["changes"]]
        kinds: dict[str, int] = {}
        for c in changes:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        return {
            "doubler": __version__,
            "source": self.doc["snapshot"]["source"],
            "revision": self.doc["snapshot"].get("revision"),
            "level": self.plan["level"],
            "summary": counts,
            "changes_by_kind": kinds,
            "checks": [asdict(c) for c in self.checks],
        }


def write_report(path: str | Path, snap: Snapshot | None = None, run: bool = True, stats=None,
                 device: str | None = None) -> dict:  # fmt: skip
    """Write fidelity.json / fidelity.md. `stats` (a file or dict from `doubler stats` on the
    original) is kept in _doubler/stats.json and measured against, at any level."""
    from .api import quiet

    quiet()
    if stats is not None:
        from .calibrate import load, save

        save(load(stats), Path(path) / META_DIR / "stats.json")
    t0 = time.time()
    rep = Report(Path(path))
    rep.device = device or ("cuda" if _cuda() else "cpu")
    rep.check_configs()
    rep.check_plan_warnings()
    rep.check_files()
    loaded = rep.check_loads()
    rep.check_tokenizers(loaded)
    rep.check_vocab()
    rep.check_run(run)
    rep.check_layout()
    rep.check_wiring()
    rep.check_schedulers()
    rep.check_statistics(loaded, snap)
    rep.check_numerics()
    rep.l2_scales()
    rep.check_behaviour()
    rep.check_licence()
    d = rep.to_dict()
    log.info("report: %s (%.0f s)", d["summary"], time.time() - t0)
    replace_file(Path(path, "fidelity.json"), json.dumps(d, indent=2, default=str) + "\n")
    replace_file(Path(path, "fidelity.md"), to_markdown(d, rep.plan))
    return d


ICON = {PASS: "✅", FAIL: "❌", WARN: "⚠️", SKIP: "➖", INFO: "ℹ️"}


def to_markdown(d: dict, plan: dict) -> str:
    s = d["summary"]
    lines = [
        f"# Fidelity report: double of `{d['source']}` ({d['level']})", "",
        f"doubler {d['doubler']} · revision `{d.get('revision') or 'local'}` · "
        f"{s['pass']} pass · {s['fail']} fail · {s['warn']} warn · {s['skip']} not measured at this level", "",
    ]  # fmt: skip
    for g in GROUPS:
        rows = [c for c in d["checks"] if c["group"] == g]
        if not rows:
            continue
        lines += [
            f"## {g.capitalize()}",
            "",
            "| | check | component | detail |",
            "|---|---|---|---|",
        ]
        for c in rows:
            detail = str(c["detail"]).replace("|", "\\|")
            lines.append(
                f"| {ICON[c['status']]} | {c['id']} | {c['component'] or '·'} | {detail} |"
            )
        lines.append("")
    lines += ["## Config changes", "", "| component | field | original | double | kind | reason |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for name, cp in plan["components"].items():
        for c in cp["changes"]:
            lines.append(f"| {name} | `{c['field']}` | {_short(c['original'])} | {_short(c['double'])} | "
                         f"{c['kind']} | {c['reason']} |")  # fmt: skip
    lines += ["", "## Components", "", "| component | class | dtype | params | original params | knobs |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for name, cp in plan["components"].items():
        op = cp.get("original_params")
        k = cp["knobs"]
        lines.append(f"| {name} | {cp['class']} | {cp['dtype']} | {fmt_params(cp['params'])} | "
                     f"{fmt_params(op) if op else '?'} | s={k['s']} r={k['r']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- helpers
def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _diff(a: dict, b: dict) -> list[str]:
    fa, fb = _flatten(a), _flatten(b)
    out = []
    for k in sorted(set(fa) | set(fb)):
        if _jsonish(fa.get(k)) != _jsonish(fb.get(k)):
            out.append(k)
    return out


def _jsonish(v):
    if isinstance(v, tuple):
        return [_jsonish(x) for x in v]
    if isinstance(v, list):
        return [_jsonish(x) for x in v]
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    return v


def _vae_scale(cfg: dict) -> int:
    return 2 ** (len(cfg["block_out_channels"]) - 1)


def _mrope(cfg: dict):
    for c in (cfg, cfg.get("text_config") or {}):
        for key in ("rope_scaling", "rope_parameters"):
            if isinstance(c.get(key), dict) and "mrope_section" in c[key]:
                return list(c[key]["mrope_section"])
    return None


def _layers(cfg: dict):
    t = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    for k in ("num_hidden_layers", "num_layers", "n_layer"):
        if isinstance(t.get(k), int):
            return t[k]
    return None


def _dominant(d: dict | None):
    if not d:
        return None
    return max(d.items(), key=lambda kv: kv[1])[0]


def _norm(s: str) -> str:
    return " ".join(s.lower().replace(" ,", ",").split())


def _file_kind(rel: str) -> str:
    base = rel.rsplit("/", 1)[-1]
    if "scheduler" in rel:
        return "scheduler"
    if base == "generation_config.json":
        return "generation config"
    if (
        "token" in base
        or base in ("vocab.json", "merges.txt", "spiece.model")
        or base.endswith(".tiktoken")
    ):
        return "tokenizer"
    if "template" in base or base.endswith(".jinja"):
        return "chat template"
    if "processor" in base or "preprocessor" in base:
        return "processor"
    if "index" in base:
        return "index"
    if base.startswith("LICENSE"):
        return "licence"
    return "other"


def _short(v) -> str:
    s = json.dumps(v, default=str)
    return f"`{s if len(s) <= 40 else s[:37] + '...'}`"
