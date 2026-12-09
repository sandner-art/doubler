"""Statistics of a model with weights (`collect`), and how a double compares (`compare`).

`collect` is the only step that needs the original's weights. Run it where they fit (a Kaggle
GPU for the big ones); it writes a small JSON file of numbers: per block of every stack, the
RMS and max |x| of its output per stream; each component's output scale; a VAE's latent
mean/std per channel and reconstruction scale. Nothing else leaves the original.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import time
import warnings
from pathlib import Path

import torch

from .. import __version__
from ..layout import detect, resolve_class
from ..sizes import torch_dtype_name
from ..snapshot import Snapshot, replace_file
from .drive import Spec, recording, run_pipeline, run_text, run_vision, vae_stats

FP16_MAX = 65504.0
log = logging.getLogger("doubler")
SKIP = ("safety_checker",)


def is_vae(module) -> bool:
    return hasattr(module, "encode") and hasattr(module, "decode") and hasattr(module, "encoder")


def _is_cuda(device) -> bool:
    return torch.device(device).type == "cuda"


def _trim() -> None:
    """Hand freed memory back to the system. glibc keeps what a closed original's tensors used
    for the process (a test: all 0.6 GB of a 0.6 GB model), which the next model may or may not
    reuse; with FLUX.3 [klein]'s 21 GB in a 34 GB session there is no room to find out."""
    import ctypes
    import sys

    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def ram() -> str:
    """``", RAM 21.3 of 33.6 GB"``: the machine's memory in use, for log lines; empty where
    /proc/meminfo is missing."""
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        used = info["MemTotal"] - info["MemAvailable"]
        return f", RAM {used / 1024**3:.1f} of {info['MemTotal'] / 1024**3:.1f} GB"
    except Exception:  # noqa: BLE001 - not Linux, or a /proc we cannot read
        return ""


class Target:
    """A model folder or Hub repo with weights, loaded to be driven like an app drives it."""

    def __init__(self, source, dtype: str | None = None, device: str = "cpu", offload: bool | str = False,
                 token=None, revision=None, variant: str | None = None):  # fmt: skip
        from ..api import quiet

        quiet()
        warnings.filterwarnings(
            "ignore", message=".*torch_dtype.*deprecated", category=FutureWarning
        )
        self.source = str(source)
        self.snap = Snapshot.load(source, revision=revision, token=token)
        self.layout = detect(self.snap)
        self.device = device
        self.offload = offload
        self.dtype = getattr(
            torch, torch_dtype_name(dtype) if dtype and dtype != "auto" else self._dtype()
        )
        self.modules: dict[str, torch.nn.Module] = {}
        self.manager = None  # a modular pipeline's ComponentsManager, under offload
        self.pipe = self.tokenizer = None
        kind = self.layout.kind
        kw = {"token": token, "revision": revision} if not self.snap.is_local else {}
        if variant:
            kw["variant"] = variant
        if kind == "diffusers-pipeline":
            from diffusers import DiffusionPipeline

            self.pipe = DiffusionPipeline.from_pretrained(self.source, torch_dtype=self.dtype, **kw)
            self.pipe.set_progress_bar_config(disable=True)
            if offload in (True, "model"):
                self.pipe.enable_model_cpu_offload(device=device)
            elif offload == "sequential":
                self.pipe.enable_sequential_cpu_offload(device=device)
            else:
                self.pipe.to(device)
            for n in self.layout.models:
                m = getattr(self.pipe, n, None)
                if isinstance(m, torch.nn.Module):
                    self.modules[n] = m
        else:
            # a modular pipeline under offload: the models stay on the CPU and diffusers'
            # ComponentsManager moves each to the GPU when it runs, others back when it needs
            # the room (FLUX.3 [klein]: an 11 GB transformer and a 9 GB text encoder, a 14.5 GB T4)
            managed = kind == "modular-pipeline" and offload and _is_cuda(device)
            place = "cpu" if managed else device
            for n, comp in self.layout.models.items():
                cls = resolve_class(comp.library, comp.class_name)
                sub = {"subfolder": comp.subfolder} if comp.subfolder else {}
                if comp.library == "diffusers":
                    dt = torch.float32 if is_vae_class(comp.class_name) else self.dtype
                    m = cls.from_pretrained(self.source, torch_dtype=dt, **sub, **kw)
                else:
                    m = cls.from_pretrained(self.source, dtype=self.dtype, **sub, **kw)
                self.modules[n] = m.to(place).eval()
            self.tokenizer = self._tokenizer()
            if kind == "modular-pipeline":
                from ..modular import load as load_modular

                self.pipe = load_modular(
                    self.snap.root, self.layout, self.dtype, place, self.modules
                )
                if managed:
                    from diffusers import ComponentsManager

                    # every model, not only those diffusers loaded itself: the pipeline takes
                    # its execution device from its models' hooks
                    self.manager = ComponentsManager()
                    for n, m in self.modules.items():
                        self.manager.add(n or "model", m)
                    self.manager.enable_auto_cpu_offload(device=device, memory_reserve_margin="1GB")

    def _dtype(self) -> str:
        best = None
        for n, comp in self.layout.models.items():
            wi = self.snap.weights.get(comp.subfolder)
            if wi and wi.dtype and (best is None or n in ("transformer", "unet", "")):
                best = torch_dtype_name(wi.dtype)
        return best or "float32"

    def _tokenizer(self):
        from transformers import AutoTokenizer

        for sub in ("", "tokenizer", "text_encoder"):
            p = self.snap.root / sub
            if any(
                (p / f).is_file()
                for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "spiece.model")
            ):
                return AutoTokenizer.from_pretrained(str(p))
        return None

    # ------------------------------------------------------------------ driving
    def release(self) -> None:
        """Hand every component back to model offload after calling one directly.

        Model offload moves a component to the GPU when it runs and back only when the
        pipeline's next component runs. A component called by itself (a denoiser's recorded
        calls, replayed) stays on the GPU, and the pipeline's next run loads its text encoder
        beside it: FLUX.2 [klein]'s 8 GB transformer and 8 GB Qwen3 encoder do not fit a T4
        together. No-op without model offload."""
        if (
            getattr(self, "manager", None) is not None
        ):  # it moves models aside itself when another needs the room
            pass
        elif self.pipe is not None and self.offload in (True, "model"):
            free = getattr(self.pipe, "maybe_free_model_hooks", None)
            if free is not None:
                free()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def close(self) -> None:
        """Free this original's GPU memory now, not when Python gets round to it.

        Offload hooks, a ComponentsManager and the pipeline hold the models in reference cycles,
        so a dropped Target can keep, say, FLUX.3 [klein]'s 11 GB transformer on the GPU while
        the next Target loads its own copy beside it (a noise floor after the statistics)."""
        import gc

        mgr = getattr(self, "manager", None)
        if mgr is not None:
            with contextlib.suppress(Exception):  # best effort: the models are dropped below anyway
                mgr.disable_auto_cpu_offload()
            self.manager = None
        for m in list(getattr(self, "modules", {}).values()):
            try:
                if not any(p.device.type == "meta" for p in m.parameters()):
                    m.to("cpu")
            except Exception:  # noqa: BLE001 - sequential offload's hooks may refuse a move
                pass
        if getattr(self, "modules", None) is not None:
            self.modules.clear()
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _trim()

    def driven(self) -> dict[str, torch.nn.Module]:
        """Components the driver runs (not VAEs, not safety checkers, not undriven denoisers)."""
        out = {}
        for n, m in self.modules.items():
            if is_vae(m) or n in SKIP:
                continue
            out[n] = m
        return out

    def drive(self, spec: Spec) -> None:
        with torch.no_grad():
            if self.pipe is not None:
                run_pipeline(self.pipe, spec)
                return
            for _n, m in self.driven().items():
                if is_dual(m) or _vision_only(m):
                    vis = getattr(m.config, "vision_config", None) or m.config
                    size = getattr(vis, "image_size", 224)
                    size = size[0] if isinstance(size, list | tuple) else size
                    run_vision(
                        m, spec, size, getattr(vis, "num_channels", 3), self.device, self.dtype
                    )
                if self.tokenizer is not None and not _vision_only(m):
                    run_text(m, self.tokenizer, spec, self.device)  # text only, also for VL models

    def vaes(self) -> dict[str, torch.nn.Module]:
        return {n: m for n, m in self.modules.items() if is_vae(m)}


def is_vae_class(name: str) -> bool:
    return name.startswith(("Autoencoder", "AsymmetricAutoencoder", "VQModel"))


def is_dual(m) -> bool:
    """CLIP / SigLIP: two towers called through get_text_features / get_image_features."""
    return (
        hasattr(m, "get_text_features")
        and hasattr(m, "get_image_features")
        and hasattr(m, "text_model")
    )


def parts(m) -> list[tuple[str, torch.nn.Module]]:
    """What calibration captures and replays: the towers of a dual encoder, else the model."""
    if is_dual(m):
        return [(f"{a}.", getattr(m, a)) for a in ("text_model", "vision_model") if hasattr(m, a)]
    return [("", m)]


def _vision_only(m) -> bool:
    cfg = getattr(m, "config", None)
    return (
        cfg is not None
        and hasattr(cfg, "image_size")
        and not hasattr(cfg, "vocab_size")
        and not hasattr(cfg, "text_config")
    )


# --------------------------------------------------------------------------- collect
def collect(source, spec: Spec | None = None, dtype: str | None = None, device: str = "cpu",
            offload: bool | str = False, token=None, revision=None, target: Target | None = None,
            variant: str | None = None, behaviour: bool = False) -> dict:  # fmt: skip
    """Statistics of a model with weights; with `behaviour`, also what it does
    (calibrate/behaviour.py): the measures an L2 double is judged by."""
    spec = spec or Spec()
    t0 = time.time()
    own = target is None
    t = target or Target(source, dtype, device, offload, token, revision, variant)
    try:
        return _collect(t, spec, behaviour, t0, variant)
    finally:
        if own:
            t.close()


def _collect(t: Target, spec, behaviour: bool, t0: float, variant) -> dict:
    log.info("stats: %s loaded (%s, %s, %.0f s%s); %d prompts x %d steps at %d px", t.source,
             str(t.dtype).replace("torch.", ""), t.device, time.time() - t0, ram(), len(spec.prompts), spec.steps,
             spec.size)  # fmt: skip
    comps: dict[str, dict] = {}
    driven = t.driven()
    with recording(driven) as (recs, outs, _):
        t.drive(spec)
    log.info(
        "stats: %s driven (%.0f s%s)",
        ", ".join(n or "model" for n in driven),
        time.time() - t0,
        ram(),
    )
    for n, m in driven.items():
        comps[n or "."] = {
            "class": type(m).__name__,
            "stacks": recs[n].profile(),
            "output": outs[n].result(),
        }
    for n, vae in t.vaes().items():
        # VAEs run in float32, as diffusers does for those with force_upcast (SDXL's overflows
        # in fp16: all-NaN latents); not under sequential offload, whose hooks hold the weights
        dt0 = next(vae.parameters()).dtype
        up = dt0 != torch.float32 and t.offload != "sequential"
        if up:
            vae.to(torch.float32)
        try:
            vs = vae_stats(vae, spec, t.device, torch.float32 if up else dt0)
        finally:
            if up:
                vae.to(dt0)
        comps[n or "."] = {"class": type(vae).__name__, "vae": vs}
    mark_nonfinite(comps)
    from ..build import licence_of

    taken = "statistics only: per-block activation RMS and max |x|, output scales, latent mean/std"
    extra = {}
    if behaviour:
        from .behaviour import collect_behaviour

        extra["behaviour"] = collect_behaviour(t, spec)
        taken += ("; behaviour: settling, CFG response, seed and prompt spread, final latents pooled "
                  "to 8x8, next-token ids, answer lengths, similarity of outputs")  # fmt: skip
    return {
        "doubler": __version__, "kind": "doubler-stats", "source": t.source,
        "revision": t.snap.revision, "dtype": str(t.dtype).replace("torch.", ""), "device": str(t.device),
        "spec": spec.to_dict(), "licence": licence_of(t.snap),
        "taken": taken,
        "variant": variant,
        "components": comps,
        **extra,
    }  # fmt: skip


def _finite(v) -> bool:
    if isinstance(v, list | tuple):
        return all(_finite(x) for x in v)
    return v is None or (isinstance(v, int | float) and math.isfinite(v))


def mark_nonfinite(comps: dict) -> None:
    """List, per component, the blocks and VAE statistics with inf/nan (an fp16 run that
    overflowed): they are no calibration targets, and the report warns."""
    for entry in comps.values():
        bad = sorted({f"{sn}.{i}" for sn, st in (entry.get("stacks") or {}).items()
                      for i, b in enumerate(st["blocks"]) for v in b.values()
                      if not (math.isfinite(v["rms"]) and math.isfinite(v["max"]))})  # fmt: skip
        bad += [f"vae.{k}" for k, v in (entry.get("vae") or {}).items() if not _finite(v)]
        if bad:
            entry["nonfinite"] = bad


def vae_target(entry: dict) -> dict | None:
    """The VAE statistics of a component, if they are usable targets."""
    v = entry.get("vae")
    if v is None or any(b.startswith("vae.") for b in entry.get("nonfinite", [])):
        return None
    return v


def save(stats: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, json.dumps(stats, indent=1) + "\n")
    return path


def load(path_or_dict) -> dict:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    d = json.loads(Path(path_or_dict).read_text(encoding="utf-8"))
    if d.get("kind") != "doubler-stats":
        raise ValueError(f"{path_or_dict} is not a doubler stats file")
    mark_nonfinite(d["components"])  # files from before VAE statistics were checked
    return d


# --------------------------------------------------------------------------- compare
def target_at(blocks: list[dict], j: int, n: int, key: str) -> float | None:
    """Teacher RMS for student block j of n, by depth fraction (log-linear interpolation)."""
    pts = [
        ((i + 1) / len(blocks), b[key]["rms"])
        for i, b in enumerate(blocks)
        if key in b and math.isfinite(b[key]["rms"]) and b[key]["rms"] > 0
    ]
    if not pts:
        return None
    q = (j + 1) / n
    if q <= pts[0][0]:
        return pts[0][1]
    for (p0, r0), (p1, r1) in zip(pts, pts[1:], strict=False):
        if p0 <= q <= p1:
            w = (q - p0) / (p1 - p0) if p1 > p0 else 0
            return math.exp(math.log(r0) * (1 - w) + math.log(r1) * w)
    return pts[-1][1]


def compare(teacher: dict, student: dict) -> dict:
    """Per component: log2 ratios of block RMS (student / teacher at the same depth fraction),
    output scale ratio, latent statistics, fp16 overflow on both sides."""
    out = {}
    for name, T in teacher["components"].items():
        S = student["components"].get(name)
        if S is None:
            continue
        res: dict = {}
        if vae_target(T) is not None and "vae" in S:
            tm, ts = T["vae"]["latent_mean"], T["vae"]["latent_std"]
            sm, ss = S["vae"]["latent_mean"], S["vae"]["latent_std"]
            res["latent_mean_err"] = max(
                abs(a - b) / max(c, 1e-6) for a, b, c in zip(sm, tm, ts, strict=True)
            )
            res["latent_std_log2"] = max(
                abs(math.log2(max(a, 1e-9) / max(b, 1e-9))) for a, b in zip(ss, ts, strict=True)
            )
            res["decode_log2"] = math.log2(S["vae"]["decode_rms"] / T["vae"]["decode_rms"])
        ratios, t_over, s_over = [], [], []
        for sname, TS in (T.get("stacks") or {}).items():
            SS = (S.get("stacks") or {}).get(sname)
            if not SS:
                continue
            for j, blk in enumerate(SS["blocks"]):
                for key, v in blk.items():
                    t = target_at(TS["blocks"], j, SS["n"], key)
                    if t and v["rms"] > 0:
                        ratios.append(math.log2(v["rms"] / t))
            t_over += [
                f"{sname}.{i}"
                for i, b in enumerate(TS["blocks"])
                if any(x["max"] >= FP16_MAX for x in b.values())
            ]
            s_over += [
                f"{sname}.{i}"
                for i, b in enumerate(SS["blocks"])
                if any(x["max"] >= FP16_MAX for x in b.values())
            ]
        if ratios:
            a = sorted(abs(r) for r in ratios)
            res.update(blocks=len(ratios), max_log2=a[-1], median_log2=a[len(a) // 2],
                       mean_log2=sum(ratios) / len(ratios))  # fmt: skip
            res.update(fp16_teacher=t_over, fp16_student=s_over)
        if (T.get("output") or {}).get("scale") and (S.get("output") or {}).get("scale"):
            res["output_log2"] = math.log2(S["output"]["scale"] / T["output"]["scale"])
        if res:
            out[name] = res
    return out
