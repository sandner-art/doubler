"""Write the Kaggle notebooks in notebooks/ from one template: python scripts/kaggle_notebooks.py

- doubler_kaggle.ipynb: statistics, behaviour and L0/L1/L2 doubles of all the models below;
- doubler_kaggle_floor_512_wide.ipynb: SD 1.5's noise floor at 512 px at larger errors;
- doubler_kaggle_l2_512.ipynb: SD 1.5's L2 double at 512 px, with its noise floor;
- doubler_kaggle_l2_flux2.ipynb: an L2 double of FLUX.2 [klein] 4B, with its noise floor;
- doubler_kaggle_l2_rerun.ipynb: the SD 1.5 learning curve again, from matched noise (0.3.1.dev12);
- doubler_kaggle_l2_pipelines.ipynb: L2 doubles of the diffusion pipelines SD 1.5 and SDXL
  only (L0/L1 baselines come from the first notebook's runs), its own results file.

Each is a separate Kaggle notebook, so experiments keep their own names and versions; change a
notebook here and regenerate both, not by hand on Kaggle.
"""

import json
import re


def md(s):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": s.strip("\n").splitlines(keepends=True),
    }


def code(s):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": s.strip("\n").splitlines(keepends=True),
    }


cells = [
    md("""
# doubler on Kaggle: statistics, behaviour and L0/L1/L2 doubles of real originals\nRuns the originals where their weights fit (a Kaggle GPU) and, for each model:\n- collects its **statistics** (`doubler stats`: per-block activation RMS and max |x|, output scales, VAE latent mean/std) and its **behaviour** (`BEHAVIOUR`: settling, CFG response, seed and prompt spread, prompt effects on the final latents; perplexity, next tokens and answer lengths for language models; similarity of outputs for encoders);\n- with `MAKE_L2`, makes an **L2 double** while the weights are downloaded: the original's weights sliced to the double's shapes, calibrated, then distilled against the original (`L2_BUDGET`, `L2_MIN_LAYERS`, `L2_STEPS`). An L2 double is a derivative of the original: its licence applies;\n- with `MAKE_DOUBLES`, builds an **L0 and an L1 double** from the Hub configs (random weights; L1 calibrated to the statistics).\n\nEvery double gets a fidelity report: L0/L1 behaviour is the baseline, L2 behaviour is judged against the original's. Models are named by GRADIENT catalog id (`config/model_catalog.yaml` in GRADIENT: repo, files to download, variant, dtype, gating), or by Hub repo for models GRADIENT does not catalog (CLIP, Qwen3...).\n\nKaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. For gated models (SD 3.5, FLUX.1, FLUX.3) accept the licence on Hugging Face with your account and put your token in Add-ons → Secrets as `HF_TOKEN`. To run unattended: Save Version → Save & Run All. With L2 every model is downloaded (FLUX.2 [klein] 4B: about 16 GB, the slowest); statistics from an earlier run in the same session are reused.\n\nOutput, in `/kaggle/working`: `doubler-results.zip` with `stats/*.stats.json`, the doubles' reports and configs (`doubles/<id>-l0`, `-l1`, `-l2`, each with `fidelity.md`; L2 also `_doubler/inheritance.json` and `distillation.json`; weights too with `ZIP_WEIGHTS = True`) and `summary.md`. Send the zip (or `stats/` and `summary.md`) back."""),
    md("## 1 · Settings"),
    code("""
DOUBLER = "git+https://github.com/sandner-art/doubler"   # or ...@<tag or commit>

# GRADIENT catalog ids (pipelines) or Hub repos (transformers models), small to large.
MODELS = [
    "sd15",
    "openai/clip-vit-large-patch14",
    "facebook/dinov2-base",
    "Qwen/Qwen3-0.6B",
    "sdxl-base",
    "flux2-klein-4b",
    # gated: HF_TOKEN with access granted
    # "sd35-medium",
    # "flux3-klein",       # 20 GB, bf16 only (emulated on T4: slow)
    # "flux1-dev",         # 33 GB: sequential offload, RAM-bound
]
CATALOG = None          # None: GRADIENT's catalog on GitHub; or a path / URL
SIZE, STEPS = 256, 4    # calibration spec (images and steps of the statistics runs)
BUDGET = "50MB"         # size of each double
VOCAB = None            # e.g. 8192: vocabulary maps for LLM-encoded pipelines
MAKE_DOUBLES = True     # L0 + L1 doubles and their reports, next to the statistics
KEEP_DOWNLOADS = False  # delete each original after its statistics (disk)
EXTRA_PIP = []          # packages to upgrade with doubler, e.g. ["diffusers>=0.43"] (Kaggle's image
                        # keeps its own diffusers unless asked)
SAVE_CONFIGS = False    # copy each original's configs and tokenizer files (not its weights) into the
                        # results, as doubler's test fixtures are made
ZIP_WEIGHTS = False     # the zip holds statistics, reports and configs; True adds the doubles' weights
BEHAVIOUR = True        # also measure what each original does (settling, CFG, prompts, perplexity...)
RESULTS = "doubler-results"  # name of the zip and of the summary's heading
MAKE_L2 = True          # L2 doubles: the original's weights, sliced and distilled (needs the download)
L2_BUDGET = "300MB"     # an L2 double is a small model, not a test fixture: larger than L0/L1
L2_MIN_LAYERS = 4       # layers per stack (more keeps more behaviour)
L2_FOCUS = None         # components that get the budget first, e.g. ["transformer"] (the denoiser);
                        # None widens all components together
L2_STEPS = 600          # distillation steps per component (each with a second, prompt-swapped pass)
L2_REFINE = "auto"      # stage 2 for pipelines (the denoiser learns on its own pipeline's conditioning):
                        # "auto" when stage 1 leaves the prompt ignored, "always", or None
L2_REFINE_STEPS = 600
L2_INITS = ["first"]    # how each L2 UNet starts: "first" (leading heads), "importance" (heads that
                        # matter most), "fold" (those, the dropped heads merged in); one double each
L2_STEP0 = False        # also report each L2 double before distillation (its starting function)
L2_TE_STEPS = None      # distillation steps of the other components when not L2_STEPS (the
                        # denoiser always gets L2_STEPS)
L2_CHECKPOINTS = []     # denoiser steps at which the L2 double is saved and reported (a learning curve)
L2_SCHEDULE = "cosine"  # learning rate: "cosine" (to zero at the last step) or "constant"
NOISE_FLOOR = []        # noise sizes for the original's denoiser weights (doubler.floor): what per-call
                        # error the behaviour measures tolerate, e.g. [0.003, 0.01, 0.03, 0.1, 0.3]
DRIFT = False           # per-call errors of each L2 double (and its checkpoints) where it runs (floor.drift)
L2_FROM = ""            # a folder of earlier doubles to measure instead of making new ones: a notebook's
                        # output added with Add Input (searched for doubles/<id>-l2*), or "" for none
"""),
    md(
        "## 2 · Install doubler\nPyTorch comes with the Kaggle image; doubler brings diffusers and transformers new enough for FLUX.2/3 and Qwen-Image. Run this cell before anything imports them."
    ),
    code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", f"doubler[all] @ {DOUBLER}", *EXTRA_PIP], check=True)
import torch, diffusers, transformers, doubler
print("doubler", doubler.__version__, "| torch", torch.__version__, "| diffusers", diffusers.__version__,
      "| transformers", transformers.__version__)
"""),
    md("## 3 · Machine, token, folders"),
    code("""
import gc, json, os, shutil, time, traceback
from pathlib import Path

try:
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass
TOKEN = os.environ.get("HF_TOKEN") or None

WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd() / "doubler-work"
# downloads go to scratch space, never to /kaggle/working (20 GB, and saved with the version)
TEMP = next((p for p in (Path("/kaggle/temp"), Path("/tmp")) if Path("/kaggle").is_dir() and p.is_dir()),
            WORK / "temp") / "doubler"
for d in (WORK / "stats", WORK / "doubles", TEMP / "models"):
    d.mkdir(parents=True, exist_ok=True)

CUDA = torch.cuda.is_available()
CAP = torch.cuda.get_device_capability(0) if CUDA else (0, 0)
VRAM = torch.cuda.get_device_properties(0).total_memory / 1e9 if CUDA else 0
RAM = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
NATIVE_BF16 = CAP >= (8, 0)   # T4 (7.5) and P100 (6.0) emulate bf16: correct but slow
print(f"GPU {torch.cuda.get_device_name(0) if CUDA else 'none'} {VRAM:.0f} GB, compute {CAP}, RAM {RAM:.0f} GB, "
      f"native bf16 {NATIVE_BF16}, token {'yes' if TOKEN else 'no'}")
"""),
    md("""
## 4 · What to run, and how
For each model: where it comes from (catalog entry or Hub repo), its weight dtype and size, and from those the dtype and offload of the statistics run. Statistics are kept in **float32** whenever the model fits (exact, no fp16 overflow); bf16 models too big for that run in bf16. fp16 is never chosen on its own: an overflow would put inf in the statistics (doubler marks such blocks and does not calibrate to them).
"""),
    code("""
from doubler import catalog
from doubler.snapshot import Snapshot

CAT = catalog.load(CATALOG)
TRANSFORMERS_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "README.md", "LICENSE*"]

def resolve(name):
    if name in CAT:
        e = CAT[name]
        if not catalog.doublable(e):
            raise ValueError(f"{name}: catalog type {e.get('type')} is not a model doubler doubles")
        return dict(id=name, repo=e["repo_id"], revision=e.get("revision") or None, entry=e,
                    variant=e.get("variant"), dtype=e.get("torch_dtype") or "float32",
                    size_gb=float(e.get("size_gb") or 0), gated=bool(e.get("gated")))
    snap = Snapshot.load(name, token=TOKEN)          # configs + safetensors headers only
    params = sum(w.params for w in snap.weights.values())
    dt = max((w.dtype for w in snap.weights.values() if w.dtype), default="F32", key=str)
    nbytes = sum(w.params * (4 if w.dtype == "F32" else 2) for w in snap.weights.values())
    return dict(id=name.replace("/", "__"), repo=name, revision=None, entry=None, variant=None,
                dtype={"BF16": "bfloat16", "F16": "float16"}.get(dt, "float32"), size_gb=nbytes / 1e9, gated=False)

def how(m):
    size32 = m["size_gb"] * (1 if m["dtype"] == "float32" else 2)
    if size32 < min(0.8 * VRAM if CUDA else RAM, 0.6 * RAM):
        dtype, size = "float32", size32
    elif m["dtype"] == "bfloat16" or NATIVE_BF16:
        dtype, size = "bfloat16", m["size_gb"] * (1 if m["dtype"] != "float32" else 0.5)
    else:
        dtype, size = m["dtype"], m["size_gb"]       # an fp16 original stays fp16
    if not CUDA:
        return dtype, "none"
    offload = "none" if size < 0.8 * VRAM else ("model" if size * 0.6 < 0.8 * VRAM else "sequential")
    return dtype, offload

PLAN = []
for name in MODELS:
    try:
        m = resolve(name)
        m["stats_dtype"], m["offload"] = how(m)
        PLAN.append(m)
        print(f"{name:34} {m['repo']:46} {m['size_gb']:6.1f} GB {m['dtype']:9} -> stats in {m['stats_dtype']}, offload {m['offload']}"
              + ("  [gated]" if m["gated"] else ""))
    except Exception as ex:
        print(f"{name:34} skipped: {ex}")
"""),
    md(
        "## 5 · Statistics and L2 doubles (GPU)\nOne model at a time: download (only the files the catalog lists), run on the GPU, keep the statistics; with `MAKE_L2`, make the L2 double while the weights are here (it starts from them: sliced, then distilled against the original); delete the download. Progress lines show each step. A failure is logged and the next model runs."
    ),
    code('''
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
for noisy in ("httpx", "httpcore", "urllib3", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

from doubler import make
from doubler.api import refine
from doubler.calibrate import Spec, collect, load, save
from doubler.calibrate.stats import Target
from doubler.distil import needs_refining

SPEC = Spec(size=SIZE, steps=STEPS)
DEVICE = "cuda" if CUDA else "cpu"
LOG = {}

def stats_path(m):
    return WORK / "stats" / f"{m['id']}.stats.json"

def drift_targets(m):
    """L2 doubles of this model with weights: from L2_FROM, else those made here; with checkpoints."""
    roots = sorted(Path(L2_FROM).glob(f"**/doubles/{m['id']}-l2*")) if L2_FROM else \
        [double_dir(m, l2_tag(i)) for i in L2_INITS]
    out = []
    for r in roots:
        if not (r / "_doubler" / "plan.json").exists() or r.name.endswith("-step0"):
            continue
        cks = sorted((r / "_doubler" / "checkpoints").glob("step-*"), key=lambda c: int(c.name.split("-")[1]))
        out += [(f"{r.name} {c.name}", c) for c in cks] + [(r.name, r)]
    return [(n, d) for n, d in out if any(d.glob("*/*.safetensors"))]

def drift_line(r):
    f = lambda v: "?" if v is None else f"{v:.3g}"
    parts = [f"{p}: output {f(r[p]['output'])}, contrast {f(r[p]['contrast output'])}, guidance {f(r[p]['guidance'])}"
             for p in ("original's latents", "double's latents")]
    lat = " ".join(f"{x:.2f}" for x in r["latent distance"])
    return f"{r['double']}: " + "; ".join(parts) + f"; latents apart per step {lat}"

def floor_path(m):
    return WORK / "stats" / f"{m['id']}.floor.json"

def double_dir(m, level):
    return WORK / "doubles" / f"{m['id']}-{level.lower()}"

def not_passed(report):
    """Checks that warn or fail, and the behaviour measures (info for L0/L1: L2's baseline)."""
    return [f"{c['status']:4} {c['id']} {c['component'] or '.'}: {c['detail']}" for c in report["checks"]
            if c["status"] in ("fail", "warn") or (c["group"] == "behaviour" and c["status"] != "skip")]

def brief(beh):
    """Prompt agreement, prompt spread and CFG response from a report's behaviour checks."""
    import re
    get = lambda k, pat: (re.search(pat, beh.get(k, "")) or [None, "?"])[1]
    mean = get('behaviour.agreement', r'seeds: mean ([-0-9.]+)')
    return (f"agreement {get('behaviour.agreement', r'cosine ([-0-9.]+)')}"
            + (f" (seeds: mean {mean})" if mean != "?" else "") + ", "
            f"prompt {get('behaviour.prompt', r', ([0-9.]+x)')}, cfg {get('behaviour.cfg', r', ([0-9.]+x)')}")

def floor_line(row):
    f = lambda v, x="": "?" if v is None else f"{v:.3g}{x}"
    lv = row["noise"]
    head = f"noise {lv:g}" if isinstance(lv, (int, float)) else f"format {lv}"
    if row.get("weights") is not None:
        head += f" (weights {f(row['weights'])})"
    branch = ""
    if row.get("error alignment") is not None:  # Imran 2026: shared vs disagreeing branch error
        branch = (f", branch errors aligned {f(row['error alignment'])}, amplified {f(row.get('amplification'), 'x')}, "
                  f"pollution {f(row.get('pollution'))}")
    seeds = ""
    if row.get("agreement mean") is not None:
        seeds = f" (seeds: mean {f(row['agreement mean'])}, {f(row['agreement min'])} to {f(row['agreement max'])})"
    return (f"{head}: per call output {f(row['output'])}, contrast {f(row['contrast output'])}, "
            f"guidance {f(row['guidance'])}{branch} -> agreement {f(row.get('agreement'))}{seeds}, "
            f"prompt {f(row.get('prompt'), 'x')}, cfg {f(row.get('cfg'), 'x')}, variety {f(row.get('variety'), 'x')}")

def l2_tag(init):
    return "L2" if init == "first" else f"L2-{init}"

def show(m, level, rec, d, t0):
    rec[level] = {"summary": d.report["summary"], "seconds": round(time.time() - t0), "not_passed": not_passed(d.report)}
    extra = []
    f = d.path / "_doubler" / "distillation.json"
    if f.exists():  # the first step's loss is the starting function's error
        for x in json.loads(f.read_text()):
            if not x.get("steps"):
                continue
            extra.append(f"distilled {x['component']}: {x['steps']} steps, loss {x['loss_first']:.3g} -> {x['loss_last']:.3g}"
                         + "".join(f", {k} {v:.2f}" for k, v in (x.get("terms_last") or {}).items()))
            for ck in x.get("checkpoints", []):  # the learning curve
                extra.append(f"  step {ck['step']}: loss {ck['loss']:.3g}, {brief(ck.get('behaviour') or {})}")
    f = d.path / "_doubler" / "selection.json"
    if f.exists():
        extra += [f"selection {c}: kept heads {v.get('kept_units')}" for c, v in json.loads(f.read_text()).items()]
    rec[level]["not_passed"] = extra + rec[level]["not_passed"]
    print(f"=== {m['id']} {level}: {d.report['summary']} in {rec[level]['seconds']} s", flush=True)
    for line in rec[level]["not_passed"]:
        print("    " + line[:300])

def stats_ok(m):
    if not stats_path(m).exists():
        return False
    prev = load(stats_path(m))
    bad = {k: v["nonfinite"] for k, v in prev["components"].items() if v.get("nonfinite")}
    if BEHAVIOUR and "behaviour" not in prev:
        bad["behaviour"] = "not measured"
    if bad:
        print(f"=== {m['id']}: the earlier statistics lack {bad}; collecting again", flush=True)
    return not bad

for m in PLAN:
    t0, rec = time.time(), {"repo": m["repo"]}
    LOG[m["id"]] = rec
    have_stats = stats_ok(m)
    need_l2 = MAKE_L2 and not all((double_dir(m, l2_tag(i)) / "fidelity.json").exists() for i in L2_INITS)
    need_floor = bool(NOISE_FLOOR) and not floor_path(m).exists()
    need_drift = DRIFT and bool(L2_FROM) and bool(drift_targets(m))
    if DRIFT and L2_FROM and not need_drift:
        print(f"=== {m['id']}: no L2 double with weights under {L2_FROM} (Add Input: the notebook whose output has them)")
    if have_stats and not need_l2 and not need_floor and not need_drift:
        rec["stats"] = "ok (from an earlier run)"
        continue
    folder, tgt = None, None
    try:
        print(f"\\n=== {m['id']}: downloading", flush=True)
        if m["entry"] is not None:
            folder = catalog.fetch(m["entry"], TEMP / "models", TOKEN)
        elif Path(m["repo"]).is_dir():
            folder = Path(m["repo"])                 # a local folder with weights
        else:
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(m["repo"], allow_patterns=TRANSFORMERS_FILES, token=TOKEN,
                                            local_dir=str(TEMP / "models" / m["id"])))
        rec["download_s"] = round(time.time() - t0)
        offload = False if m["offload"] == "none" else m["offload"]
        if have_stats:
            rec["stats"] = "ok (from an earlier run)"
        else:
            print(f"=== {m['id']}: statistics in {m['stats_dtype']}, offload {m['offload']}", flush=True)
            if SAVE_CONFIGS:  # configs, tokenizers, indexes: everything but weights
                cfg_out = WORK / "configs" / m["id"]
                for f in folder.rglob("*"):
                    if f.is_file() and f.suffix in (".json", ".txt", ".model", ".jinja", ".tiktoken") \
                            and not f.name.endswith(".index.json") and f.stat().st_size < 50_000_000:
                        dst = cfg_out / f.relative_to(folder)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst)
                print(f"=== {m['id']}: configs saved to {cfg_out}", flush=True)
            if need_floor:  # one copy of the original for statistics and floor (FLUX.3: 21 GB of 34)
                tgt = Target(folder, m["stats_dtype"], DEVICE, offload, variant=m["variant"])
            st = collect(folder, SPEC, dtype=m["stats_dtype"], device=DEVICE, offload=offload,
                         variant=m["variant"], behaviour=BEHAVIOUR, target=tgt)
            st["source"], st["revision"] = m["repo"], m["revision"]
            save(st, stats_path(m))
            rec["stats_s"] = round(time.time() - t0) - rec["download_s"]
            rec["nonfinite"] = {k: v["nonfinite"] for k, v in st["components"].items() if v.get("nonfinite")}
            rec["stats"] = "ok"
        if need_floor:
            from doubler.floor import noise_floor
            print(f"=== {m['id']}: noise floor {NOISE_FLOOR}", flush=True)
            try:
                fl = noise_floor(folder, SPEC, levels=NOISE_FLOOR, dtype=m["stats_dtype"], device=DEVICE,
                                 offload=offload, variant=m["variant"], target=tgt)
                floor_path(m).write_text(json.dumps(fl, indent=1))
                rec["floor"] = fl["rows"]
                for row in fl["rows"]:
                    print("    " + floor_line(row), flush=True)
            except Exception as ex:
                rec["floor_error"] = f"{type(ex).__name__}: {ex}"
                traceback.print_exc()
            finally:
                if tgt is not None:
                    tgt.close()
                    tgt = None
        for init in L2_INITS if need_l2 else []:
            tag = l2_tag(init)
            if (double_dir(m, tag) / "fidelity.json").exists():
                continue
            for steps in ([0] if L2_STEP0 else []) + [L2_STEPS]:
                t1 = time.time()
                label = f"{tag} step 0" if steps == 0 else tag
                out = double_dir(m, tag + ("-step0" if steps == 0 else ""))
                shutil.rmtree(out, ignore_errors=True)
                print(f"\\n=== {m['id']}: {label} double ({L2_BUDGET}, {L2_MIN_LAYERS} layers per stack, "
                      f"start {init!r}, {steps} distillation steps)", flush=True)
                try:
                    d = make(folder, level="L2", budget=L2_BUDGET, out=out, stats=str(stats_path(m)), device=DEVICE,
                             min_layers=L2_MIN_LAYERS, teacher_dtype=m["stats_dtype"],
                             distil_steps=steps if not (steps and L2_TE_STEPS) else
                             {"unet": steps, "transformer": steps, "*": L2_TE_STEPS},
                             distil_checkpoints=L2_CHECKPOINTS if steps else [], distil_schedule=L2_SCHEDULE,
                             offload=offload, variant=m["variant"], l2_init=init, focus=L2_FOCUS)
                    show(m, label, rec, d, t1)
                    why = needs_refining(d.report) if L2_REFINE == "auto" else ("always" if L2_REFINE else None)
                    if steps and why:
                        rec[f"{label} stage 1"] = rec.pop(label)
                        print(f"\\n=== {m['id']}: {label} stage 2, the denoiser on its own pipeline's conditioning ({why})", flush=True)
                        t2 = time.time()
                        d = refine(out, folder, steps=L2_REFINE_STEPS, device=DEVICE, teacher_dtype=m["stats_dtype"],
                                   offload=offload, variant=m["variant"])
                        show(m, label, rec, d, t2)
                except Exception as ex:
                    rec[label] = {"error": f"{type(ex).__name__}: {ex}"}
                    traceback.print_exc()
                finally:
                    gc.collect()
                    if CUDA:
                        torch.cuda.empty_cache()
        if DRIFT:
            from doubler.floor import drift
            for label, dd in drift_targets(m):
                print(f"=== {m['id']}: drift of {label}", flush=True)
                try:
                    r = drift(dd, folder, SPEC, dtype=m["stats_dtype"], device=DEVICE, offload=offload,
                              variant=m["variant"])
                    r["double"] = label
                    rec.setdefault("drift", []).append(r)
                    print("    " + drift_line(r), flush=True)
                except Exception as ex:
                    rec.setdefault("drift", []).append({"double": label, "error": f"{type(ex).__name__}: {ex}"})
                    traceback.print_exc()
                finally:
                    gc.collect()
                    if CUDA:
                        torch.cuda.empty_cache()
            if rec.get("drift"):
                (WORK / "stats" / f"{m['id']}.drift.json").write_text(json.dumps(rec["drift"], indent=1))
    except Exception as ex:
        rec["error"] = f"stats: {type(ex).__name__}: {ex}"
        traceback.print_exc()
    finally:
        if tgt is not None:  # statistics failed before the floor
            tgt.close()
        if folder is not None and not KEEP_DOWNLOADS and str(folder).startswith(str(TEMP)):
            shutil.rmtree(folder, ignore_errors=True)
        gc.collect()
        if CUDA:
            torch.cuda.empty_cache()
    print(f"=== {m['id']}: {json.dumps({k: v for k, v in rec.items() if not k.startswith('L2')})}", flush=True)
'''),
    md(
        "## 6 · Doubles (GPU when there is one)\nAn L0 and an L1 double of each model with statistics, configs read from the Hub. Calibration and the report's measurements run on the GPU. Checks that do not pass are printed. With `MAKE_DOUBLES = False` this is skipped: the statistics are enough, doubles can be built anywhere (`doubler make --level L1 --stats ...`)."
    ),
    code("""
for m in PLAN if MAKE_DOUBLES else []:
    rec = LOG[m["id"]]
    if not stats_path(m).exists():
        continue
    for level in ("L0", "L1"):
        t0 = time.time()
        out = WORK / "doubles" / f"{m['id']}-{level.lower()}"
        shutil.rmtree(out, ignore_errors=True)
        print(f"\\n=== {m['id']}: {level} double", flush=True)
        try:
            d = make(m["repo"], level=level, budget=BUDGET, out=out, stats=str(stats_path(m)),
                     revision=m["revision"], token=TOKEN, vocab=VOCAB, device=DEVICE)
            show(m, level, rec, d, t0)
        except Exception as ex:
            rec[level] = {"error": f"{type(ex).__name__}: {ex}"}
            traceback.print_exc()
        finally:
            gc.collect()
            if CUDA:
                torch.cuda.empty_cache()
"""),
    md("## 7 · Summary and export"),
    code("""
lines = [f"# doubler on real originals ({RESULTS})", "",
         f"doubler {doubler.__version__}, diffusers {diffusers.__version__}, transformers {transformers.__version__}, "
         f"GPU {torch.cuda.get_device_name(0) if CUDA else 'cpu'}, spec {SIZE}px/{STEPS} steps, budget {BUDGET}", ""]
for mid, rec in LOG.items():
    lines.append(f"## {mid} ({rec['repo']})")
    if "error" in rec:
        lines.append(f"- error: `{rec['error']}`")
    if rec.get("stats_s") is not None:
        lines.append(f"- statistics: {rec.get('stats')} ({rec.get('download_s')} s download, {rec['stats_s']} s run)")
    if rec.get("floor"):
        lines.append("- noise floor (the original's denoiser with noise in its weights, against itself):")
        lines += [f"  - {floor_line(r)}" for r in rec["floor"]]
    if rec.get("floor_error"):
        lines.append(f"- noise floor: error `{rec['floor_error']}`")
    if rec.get("drift"):
        lines.append("- drift (per-call errors on the original's latents and on the double's own, each with its own conditioning):")
        lines += [f"  - {r['double']}: error `{r['error']}`" if "error" in r else f"  - {drift_line(r)}" for r in rec["drift"]]
    for lv in [k for k, v in rec.items() if k.startswith("L") and isinstance(v, dict)]:
        if lv in rec and "error" in rec[lv]:
            lines.append(f"- {lv}: error `{rec[lv]['error']}`")
        elif lv in rec:
            lines.append(f"- {lv}: {rec[lv]['summary']} in {rec[lv]['seconds']} s")
            lines += [f"  - {x}" for x in rec[lv]["not_passed"]]
    if rec.get("nonfinite"):
        lines.append(f"- inf/nan in the statistics: {rec['nonfinite']}")
    lines.append("")
(WORK / "summary.md").write_text("\\n".join(lines))
(WORK / "log.json").write_text(json.dumps(LOG, indent=1))
print("\\n".join(lines))

import zipfile
zip_path = WORK / f"{RESULTS}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in [WORK / "summary.md", WORK / "log.json", *sorted((WORK / "stats").glob("*.json")),
              *sorted(p for p in (WORK / "doubles").rglob("*")
                      if p.is_file() and (ZIP_WEIGHTS or p.suffix not in (".safetensors", ".bin", ".gguf"))),
              *sorted(p for p in (WORK / "configs").rglob("*") if p.is_file())]:
        z.write(p, p.relative_to(WORK))
print(zip_path, f"{zip_path.stat().st_size / 1e6:.0f} MB")
# a download link while the session runs; in a saved version the zip is in the Output tab
import os
from IPython.display import FileLink, display
display(FileLink(os.path.relpath(zip_path)))

"""),
]


def write(cells, path):
    # nbformat 4.5 wants an id per cell (Kaggle's papermill warns without); stable ones, so a
    # regenerated notebook differs only where its cells do
    cells = [{**c, "id": f"cell-{i:02d}"} for i, c in enumerate(cells)]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path)


def variant(cells, intro, replace):
    """A copy of `cells` with another introduction and settings."""
    out = [md(intro)]
    for c in cells[1:]:
        src = "".join(c["source"])
        for old, new in replace:
            src = src.replace(old, new)
        out.append({**c, "source": src.splitlines(keepends=True)})
    return out


write(cells, "notebooks/doubler_kaggle.ipynb")

L2_PIPELINES = """
# doubler on Kaggle: L2 doubles of diffusion pipelines (SD 1.5, SDXL)
The L2 experiment on the two UNet pipelines: each original is downloaded, its statistics and behaviour are collected, and its **L2 double** is made while the weights are here: the original's weights sliced to the double's shapes (800 MB: half of SD 1.5's UNet width, 2/5 of SDXL's and its text encoders whole or nearly), then distilled against the original for 3000 steps, with the prompt contrast (each step also replays the call with another prompt's conditioning, and the double learns what the prompt changes). When the double still ignores its prompts, **stage 2** runs (`L2_REFINE = "auto"`): the double's own pipeline runs and its UNet learns the original's output on what that pipeline feeds it; the summary shows both stages. The fidelity report judges behaviour against the original's: prompt agreement, prompt spread, CFG response, settling, seed spread. An L2 double is a derivative of the original: its licence applies.

No L0/L1 doubles here (`MAKE_DOUBLES = False`): their baselines come from `doubler_kaggle.ipynb`. FLUX.2 [klein] 4B is left out on purpose: it gets a run of its own once the UNet pipelines show the method works.

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On; `HF_TOKEN` in Add-ons → Secrets if you add gated models. To run unattended: Save Version → Save & Run All. About 2 hours.

Output, in `/kaggle/working`: `doubler-l2-pipelines.zip` with `stats/*.stats.json`, the L2 doubles' reports and configs (`doubles/<id>-l2`: `fidelity.md`, `_doubler/inheritance.json`, `distillation.json`, `refinement.json`) and `summary.md`. Send the zip back.
"""
l2_models = """MODELS = [
    "sd15",
    "sdxl-base",
    # left out on purpose (about 2.5 hours for its L2 double on a T4): a run of its own
    # "flux2-klein-4b",
]"""
full_models = "".join(cells[2]["source"]).split("MODELS = [", 1)[1].split("]", 1)[0]
write(
    variant(
        cells,
        L2_PIPELINES,
        [
            ("MODELS = [" + full_models + "]", l2_models),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-l2-pipelines"'),
            # the fourth run (300 MB, 600 steps) kept a quarter of the UNets' width and ignored the
            # prompts; on the trained test bed half the width and 3000 steps follow them
            ('L2_BUDGET = "300MB"    ', 'L2_BUDGET = "800MB"    '),
            ("L2_STEPS = 600         ", "L2_STEPS = 3000        "),
        ],
    ),
    "notebooks/doubler_kaggle_l2_pipelines.ipynb",
)

L2_INIT = """
# doubler on Kaggle: how an L2 UNet should start (SD 1.5)
One question, one model: does an L2 double of SD 1.5 whose UNet keeps the heads that matter (`importance`), or keeps them and merges the dropped heads into them (`fold`), start closer to the original than one that keeps the leading heads (`first`), and does the difference survive distillation?

For each start, the double (800 MB: SD 1.5's UNet at half its width, 4 of 8 heads per level) is made twice: **step 0** (inherited weights only, reported as they are) and after **1000 distillation steps** per component. No stage 2, so the starts are compared on equal terms. `first-unaligned` is `first` as doubler built it before 0.3.0.dev7, when 7 of SD 1.5's 12 up-block resnets read the wrong channels of their skip connections: it measures what that fix is worth.

`importance` scores each of the 8 heads of each UNet width (320, 640, 1280) on the original: the channels the head makes are zeroed everywhere, and the change of the original's noise prediction and of what the prompt changes is measured on 24 recorded calls (`doubler/importance.py`). The double keeps the 4 that matter most.

What to compare (summary): the behaviour checks (prompt agreement, prompt spread, CFG response) at step 0 and after 1000 steps, and each run's first distillation loss (the starting function's error against the original, relative per channel).

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 1.5 hours.

Output, in `/kaggle/working`: `doubler-l2-init.zip` with the statistics, the eight doubles' reports and configs (`doubles/sd15-l2*`: `fidelity.md`, `_doubler/selection.json`, `inheritance.json`, `distillation.json`) and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        L2_INIT,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-l2-init"'),
            ('L2_BUDGET = "300MB"    ', 'L2_BUDGET = "800MB"    '),
            ("L2_STEPS = 600         ", "L2_STEPS = 1000        "),
            ('L2_REFINE = "auto"      ', "L2_REFINE = None        "),
            (
                'L2_INITS = ["first"]    ',
                'L2_INITS = ["first-unaligned", "first", "importance", "fold"]\n                        ',
            ),
            ("L2_STEP0 = False        ", "L2_STEP0 = True         "),
        ],
    ),
    "notebooks/doubler_kaggle_l2_init.ipynb",
)

L2_LONG = """
# doubler on Kaggle: the L2 UNet's learning curve (SD 1.5)
One question, one model: does an L2 double of SD 1.5 (800 MB: the UNet at half its width) learn to follow its prompts if it trains long enough, or does it level off?

So far, 1000 and 3000 distillation steps took its prompt agreement only to 0.15–0.18 (the original: 1.0), while its text encoder learned in 1000 steps; on the trained shapes test bed, 3000 steps were enough. Here the text encoder trains for 1000 steps and the UNet for **15000**, and the whole double is saved and reported at steps 1000, 3000, 6000, 10000 and 15000. The summary lists, per checkpoint, the loss and its parts (output, blocks, what prompts change at the output and at the blocks) and the behaviour checks (prompt agreement, prompt spread, CFG response). No stage 2.

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 3.5 hours.

Output, in `/kaggle/working`: `doubler-l2-long.zip` with the statistics, the double's and each checkpoint's reports and configs (`doubles/sd15-l2`, `doubles/sd15-l2/_doubler/checkpoints/step-N`) and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        L2_LONG,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-l2-long"'),
            ('L2_BUDGET = "300MB"    ', 'L2_BUDGET = "800MB"    '),
            ("L2_STEPS = 600         ", "L2_STEPS = 15000       "),
            ('L2_REFINE = "auto"      ', "L2_REFINE = None        "),
            ("L2_TE_STEPS = None      ", "L2_TE_STEPS = 1000      "),
            (
                "L2_CHECKPOINTS = []     ",
                "L2_CHECKPOINTS = [1000, 3000, 6000, 10000, 15000]\n                        ",
            ),
        ],
    ),
    "notebooks/doubler_kaggle_l2_long.ipynb",
)

L2_RERUN = """
# doubler on Kaggle: the L2 UNet's learning curve again, from matched noise (SD 1.5)
The learning curve of `doubler_kaggle_l2_long.ipynb`, run again with doubler 0.3.1.dev12. That run reported prompt agreement 0.10 at every checkpoint up to 15000 steps, but it measured two different starting noises: an SD 1.5 double keeps the original's float16, the original's statistics were taken in float32, and on Kaggle's torch 2.11 a float16 draw from a seed is other noise than the float32 draw (the float16 diagnosis). From 0.3.1.dev12 every seeded draw is made in float32 and cast, so the double and its original start from one noise. The first cell after the install checks that on this machine.

The same double (800 MB: the UNet at half its width; text encoder 1000 steps, UNet 15000), saved and reported at steps 1000, 3000, 6000, 10000 and 15000, no stage 2. Agreement is now averaged over **3 seeds** per prompt (the floor matrix's measure), so it can be read against the noise floor at 256 px: Q8_0 weights keep 0.86, noise of 0.6 % per call keeps about 0.63, 6.6 % about 0.43. The summary lists, per checkpoint, the loss and its parts and the behaviour checks (prompt agreement, prompt spread, CFG response).

Needs doubler 0.3.1.dev12 on GitHub (patches 0047 and 0048 pushed), or set `DOUBLER` to a commit that has them.

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 4 hours.

Output, in `/kaggle/working`: `doubler-l2-rerun.zip` with the statistics, the double's and each checkpoint's reports and configs (`doubles/sd15-l2`, `doubles/sd15-l2/_doubler/checkpoints/step-N`) and `summary.md`. Send the zip back.
"""
NOISE_CHECK = """
# the run's premise: a seed starts float16 and float32 pipelines from one noise (doubler 0.3.1.dev12)
from diffusers.utils.torch_utils import randn_tensor
from doubler.seeding import float32_noise
_draw = lambda dt: randn_tensor((1, 4, 32, 32), generator=torch.Generator().manual_seed(0), dtype=dt).float()
with float32_noise():
    _a, _h = _draw(torch.float32), _draw(torch.float16)
_raw = float((_draw(torch.float16) - _a).norm() / _a.norm())
_fixed = float((_h - _a).norm() / _a.norm())
print(f"seeded float16 noise against float32: {_raw:.4f} as torch draws it, {_fixed:.4f} as doubler draws it")
assert _fixed < 1e-2, "doubler does not draw seeded noise in float32: install 0.3.1.dev12 or later"
"""
write(
    variant(
        cells,
        L2_RERUN,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-l2-rerun"'),
            ('L2_BUDGET = "300MB"    ', 'L2_BUDGET = "800MB"    '),
            ("L2_STEPS = 600         ", "L2_STEPS = 15000       "),
            ('L2_REFINE = "auto"      ', "L2_REFINE = None        "),
            ("L2_TE_STEPS = None      ", "L2_TE_STEPS = 1000      "),
            (
                "L2_CHECKPOINTS = []     ",
                "L2_CHECKPOINTS = [1000, 3000, 6000, 10000, 15000]\n                        ",
            ),
            ("SPEC = Spec(size=SIZE, steps=STEPS)", 'SPEC = Spec(size=SIZE, steps=STEPS, extra={"agreement_seeds": 3})'),
            ('"| transformers", transformers.__version__)', '"| transformers", transformers.__version__)\n' + NOISE_CHECK.rstrip("\n")),
        ],
    ),
    "notebooks/doubler_kaggle_l2_rerun.ipynb",
)

L2_512 = """
# doubler on Kaggle: SD 1.5's L2 double at its trained size (512 px)
At 256 px, SD 1.5's half-width L2 double reached prompt agreement 0.33 after 15000 steps, about what noise of its per-call error leaves there (`doubler_kaggle_l2_rerun.ipynb`). At 512 px, SD 1.5's trained size, the same noise costs far less (floor matrix: noise 0.03 keeps 0.87 at 512 px, 0.63 at 256 px). Does a double trained and measured at 512 px keep correspondingly more?

The same double (800 MB: the UNet at half its width; text encoder 1000 steps), with its statistics, recorded calls and behaviour at **512 px**, the UNet distilled for **6000 steps** (each step is about four times the work of one at 256 px) and reported at steps 1000, 3000 and 6000. The original's **noise floor** at 512 px (noise 0.01, 0.03, 0.1) is measured in the same run, so the double's per-call errors can be read against it. Agreement over 3 seeds per prompt; seeded noise in float32 (doubler 0.3.1.dev12 or later, checked after the install).

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 4 to 5 hours.

Output, in `/kaggle/working`: `doubler-l2-512.zip` with the statistics and floor (`stats/sd15.stats.json`, `stats/sd15.floor.json`), the double's and each checkpoint's reports and configs, and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        L2_512,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n]'),
            ("SIZE, STEPS = 256, 4 ", "SIZE, STEPS = 512, 4 "),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-l2-512"'),
            ('L2_BUDGET = "300MB"    ', 'L2_BUDGET = "800MB"    '),
            ("L2_STEPS = 600         ", "L2_STEPS = 6000        "),
            ('L2_REFINE = "auto"      ', "L2_REFINE = None        "),
            ("L2_TE_STEPS = None      ", "L2_TE_STEPS = 1000      "),
            ("L2_CHECKPOINTS = []     ", "L2_CHECKPOINTS = [1000, 3000, 6000]"),
            ("NOISE_FLOOR = []        ", "NOISE_FLOOR = [0.01, 0.03, 0.1]"),
            ("SPEC = Spec(size=SIZE, steps=STEPS)", 'SPEC = Spec(size=SIZE, steps=STEPS, extra={"agreement_seeds": 3})'),
            ('"| transformers", transformers.__version__)', '"| transformers", transformers.__version__)\n' + NOISE_CHECK.rstrip("\n")),
        ],
    ),
    "notebooks/doubler_kaggle_l2_512.ipynb",
)

L2_FLUX2 = """
# doubler on Kaggle: an L2 double of FLUX.2 [klein] 4B, against its noise floor
FLUX.2 [klein] keeps its prompt behaviour at per-call errors that cost SD 1.5 most of it. Its noise floor (first run of this notebook, 11 December 2026; 256 px, seed 0): per-call output error 0.15 % keeps prompt agreement 0.997, 0.8 % keeps 0.985, 6.8 % keeps 0.92, 48 % keeps 0.46. SD 1.5 at 256 px keeps 0.20 at 6.2 %. An L2 double of SD 1.5 keeps about what noise of its per-call error leaves. Does an L2 double of FLUX.2 [klein] do the same, and so keep far more?

The first run ran out of GPU memory when the text encoder's training began: model offload had left the 8 GB transformer on the GPU beside the 8 GB Qwen3 encoder. doubler 0.3.1.dev14 hands every other component back to offload, and moves the double's other components to the CPU, before each component trains.

The double: 1.5 GB, its budget given to the transformer first (`L2_FOCUS`): 8 of 24 heads, 5 of 5 double and 8 of 20 single blocks (`L2_MIN_LAYERS = 8`), 0.27 B of 3.9 B parameters; the text encoder (Qwen3 4B, 27 layers, which FLUX.2 reads at three depths) at its narrowest. Text encoder 1000 steps, transformer **6000 steps**, reported at steps 1000, 3000 and 6000. No noise floor this time (measured above). 256 px, agreement for seed 0 and over 3 seeds; seeded noise in float32 (checked after the install).

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. The T4 has no native bf16, so FLUX.2 runs slowly: statistics and recording take about 35 minutes before training starts, the training probably 2 to 5 hours; the log times each checkpoint. To run unattended: Save Version → Save & Run All.

Output, in `/kaggle/working`: `doubler-l2-flux2.zip` with the statistics, the double's and each checkpoint's reports and configs (`doubles/flux2-klein-4b-l2`), the distillation record (`_doubler/distillation.json`) and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        L2_FLUX2,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "flux2-klein-4b",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-l2-flux2"'),
            ('L2_BUDGET = "300MB"    ', 'L2_BUDGET = "1.5GB"    '),
            ("L2_MIN_LAYERS = 4       ", "L2_MIN_LAYERS = 8       "),
            ("L2_FOCUS = None         ", 'L2_FOCUS = ["transformer"]'),
            ("L2_STEPS = 600         ", "L2_STEPS = 6000        "),
            ('L2_REFINE = "auto"      ', "L2_REFINE = None        "),
            ("L2_TE_STEPS = None      ", "L2_TE_STEPS = 1000      "),
            ("L2_CHECKPOINTS = []     ", "L2_CHECKPOINTS = [1000, 3000, 6000]"),
            ("SPEC = Spec(size=SIZE, steps=STEPS)", 'SPEC = Spec(size=SIZE, steps=STEPS, extra={"agreement_seeds": 3})'),
            ('"| transformers", transformers.__version__)', '"| transformers", transformers.__version__)\n' + NOISE_CHECK.rstrip("\n")),
        ],
    ),
    "notebooks/doubler_kaggle_l2_flux2.ipynb",
)

FLOOR_512_WIDE = """
# doubler on Kaggle: SD 1.5's noise floor at 512 px, at larger errors
SD 1.5's L2 double at 512 px reached prompt agreement 0.42 (seed 0) after 6000 steps, with per-call errors (output 6.3 %, prompt contrast 0.75, guidance 0.96) above the largest that the 512 px noise floor has measured (noise 0.1: output 3.4 %, contrast 0.76, guidance 0.75, agreement 0.79). Where noise of the double's errors would leave the agreement is not yet known. This notebook extends the floor: Gaussian noise of 15 %, 20 %, 30 % and 50 % of each UNet tensor's spread, at 512 px, agreement for seed 0 and over 3 seeds, the same prompts, steps and sampler as `doubler_kaggle_l2_512.ipynb`. No doubles are made.

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 20 minutes.

Output, in `/kaggle/working`: `doubler-floor-512-wide.zip` with `stats/sd15.floor.json` and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        FLOOR_512_WIDE,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n]'),
            ("SIZE, STEPS = 256, 4 ", "SIZE, STEPS = 512, 4 "),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ("MAKE_L2 = True ", "MAKE_L2 = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-floor-512-wide"'),
            ("NOISE_FLOOR = []        ", "NOISE_FLOOR = [0.15, 0.2, 0.3, 0.5]"),
            ("SPEC = Spec(size=SIZE, steps=STEPS)", 'SPEC = Spec(size=SIZE, steps=STEPS, extra={"agreement_seeds": 3})'),
            ('"| transformers", transformers.__version__)', '"| transformers", transformers.__version__)\n' + NOISE_CHECK.rstrip("\n")),
        ],
    ),
    "notebooks/doubler_kaggle_floor_512_wide.ipynb",
)

FLOOR = """
# doubler on Kaggle: how much per-call error the behaviour measures tolerate (SD 1.5, SDXL)
An L2 double of SD 1.5 distilled for 15000 steps matched each of the original's UNet calls to 3 % and what a prompt changes in a call to 0.57 (relative squared error); its prompt agreement stayed at 0.10. Is that a double that has not learned enough, or does an error of a few per cent per call already wipe out the prompt's effect on the picture (classifier-free guidance multiplies the conditioned part of the prediction by 7.5, and the sampler compounds it)?

This notebook asks the original itself: its UNet's weights get Gaussian noise of 0.3 % to 30 % of each tensor's spread, and for each size the summary lists the per-call errors on the scale of the distillation losses (output, prompt contrast, guidance direction) and the behaviour measures of the noisy original against the clean one (prompt agreement, prompt spread, CFG response, seed spread). Whatever per-call error gives agreement 0.5 here is what a double has to reach. No doubles are made.

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 30 minutes.

Output, in `/kaggle/working`: `doubler-floor.zip` with `stats/<id>.stats.json`, `stats/<id>.floor.json` and `summary.md`. Send the zip or the summary back.
"""
write(
    variant(
        cells,
        FLOOR,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n    "sdxl-base",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ("MAKE_L2 = True ", "MAKE_L2 = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-floor"'),
            (
                "NOISE_FLOOR = []        ",
                "NOISE_FLOOR = [0.003, 0.01, 0.03, 0.1, 0.3]\n                        ",
            ),
        ],
    ),
    "notebooks/doubler_kaggle_floor.ipynb",
)

DRIFT_NB = """
# doubler on Kaggle: where the L2 double of SD 1.5 goes wrong (drift)
The 15000-step L2 double of SD 1.5 (`doubler_kaggle_l2_long`) matched each of the original's UNet calls to 3 % in training. The noise floor (`doubler_kaggle_floor`) says that errors of that size, spread like noise, would leave prompt agreement near 0.5; the double has 0.10. Training measures each call on the original's path: the original's latents and the original's text conditioning. In use the double runs on its own: its own text encoder (cut to 512 of 768 wide, 4 of 12 layers) and its own latents, which drift from the original's step by step.

This notebook measures the double, and each of its checkpoints, where it runs (`doubler.floor.drift`): per-call errors (output, prompt contrast, guidance direction) on the **original's latents with the double's own conditioning**, then on **the double's own latents**, and how far the double's latents are from the original's at each step. If the first are already far above the training errors, the text encoder is what loses the prompt; if only the second, it is the drift. Nothing is trained.

**Before running:** Add Input (right panel) → Your Work → the notebook that made the double (`doubler_kaggle_l2_long`), so that its output, with the weights, is under `/kaggle/input`. Without it the notebook stops with a note.

Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All (or run all in an interactive session). About 20 minutes.

Output, in `/kaggle/working`: `doubler-drift.zip` with `stats/sd15.drift.json` and `summary.md`. Send the summary back.
"""
write(
    variant(
        cells,
        DRIFT_NB,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ("MAKE_L2 = True ", "MAKE_L2 = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-drift"'),
            ("DRIFT = False ", "DRIFT = True  "),
            ('L2_FROM = ""  ', 'L2_FROM = "/kaggle/input"'),
        ],
    ),
    "notebooks/doubler_kaggle_drift.ipynb",
)

FLOOR_FLUX = """
# doubler on Kaggle: the noise floor of a FLUX pipeline (FLUX.2 [klein] 4B)
SD 1.5 loses where a prompt moves its picture because classifier-free guidance multiplies a small difference, the conditioned minus the unconditioned prediction, by 7.5, and a double never learns that difference precisely enough (`doubler_kaggle_floor`, `doubler_kaggle_drift`). A FLUX-type transformer may run without that step (guidance-distilled models take the guidance strength as an input and make one conditioned call per step), so its prompt direction may survive much larger per-call errors.

This notebook asks FLUX.2 [klein] 4B the same question as SD 1.5 and SDXL: its transformer's weights get Gaussian noise of 0.3 % to 30 % of each tensor's spread, and for each size the summary lists the per-call errors (output, prompt contrast, and guidance, which stays empty if the pipeline makes no unconditioned calls) next to the behaviour measures of the noisy original against the clean one. Compare the agreement column with SD 1.5's (0.63 at 0.6 % output error, 0.43 at 6.6 %). No doubles are made.

The model is 16 GB in bfloat16 (transformer and its Qwen3 text encoder): it runs with model offload and needs most of Kaggle's 30 GB of RAM. Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All (or run all in an interactive session). About an hour.

Output, in `/kaggle/working`: `doubler-floor-flux.zip` with `stats/flux2-klein-4b.stats.json`, `stats/flux2-klein-4b.floor.json` and `summary.md`. Send the summary back.
"""
write(
    variant(
        cells,
        FLOOR_FLUX,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "flux2-klein-4b",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ("MAKE_L2 = True ", "MAKE_L2 = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-floor-flux"'),
            (
                "NOISE_FLOOR = []        ",
                "NOISE_FLOOR = [0.003, 0.01, 0.03, 0.1, 0.3]\n                        ",
            ),
        ],
    ),
    "notebooks/doubler_kaggle_floor_flux.ipynb",
)

FLOOR_FLUX3 = """
# doubler on Kaggle: the noise floor of FLUX.3 [klein] (distilled and base)
FLUX.2 [klein] 4B, which makes no unconditioned calls, keeps where a prompt moves its picture at ten times the per-call error SD 1.5 and SDXL can bear (`doubler_kaggle_floor_flux`): classifier-free guidance is what multiplies a double's errors. FLUX.3 [klein] comes in two forms with one architecture: the distilled model and the undistilled **base**. If the base runs classifier-free guidance and the distilled model does not, the pair is a controlled test of that finding: same weights' layout, guidance or not.

For each, the original's transformer gets Gaussian noise of 0.3 % to 30 % of each tensor's spread, and the summary lists the per-call errors (output, prompt contrast, and guidance, empty if the pipeline makes no unconditioned calls in one batch) next to the behaviour measures of the noisy original against the clean one. The real configs and tokenizer files are saved too (`configs/`), so that doubler's FLUX.3 test fixtures, made from class defaults, can be replaced by the published ones. No doubles are made.

**Before running:** accept the FLUX Kommunity License on the model's Hugging Face page with your account, and put your token in Add-ons → Secrets as `HF_TOKEN`. Each model is about 20 GB in bfloat16 (an 11 GB transformer and a Qwen3-VL-4B text encoder): it runs with model offload, its clean weights are kept on disk, and the T4 emulates bfloat16, so each floor takes 1.5 to 2 hours. Kaggle: Settings → Accelerator → GPU T4 x2 (or P100), Internet → On. To run unattended: Save Version → Save & Run All. About 4 hours.

Output, in `/kaggle/working`: `doubler-floor-flux3.zip` with the statistics and floors (`stats/`), the configs (`configs/`) and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        FLOOR_FLUX3,
        [
            (
                "MODELS = [" + full_models + "]",
                'MODELS = [\n    "flux3-klein",\n    "flux3-klein-base",\n]',
            ),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ("MAKE_L2 = True ", "MAKE_L2 = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-floor-flux3"'),
            (
                "NOISE_FLOOR = []        ",
                "NOISE_FLOOR = [0.003, 0.01, 0.03, 0.1, 0.3]\n                        ",
            ),
            (
                "EXTRA_PIP = []          ",
                'EXTRA_PIP = ["diffusers>=0.43"]\n                        ',
            ),
            ("SAVE_CONFIGS = False    ", "SAVE_CONFIGS = True     "),
        ],
    ),
    "notebooks/doubler_kaggle_floor_flux3.ipynb",
)

FLOOR_FLUX3_BASE = """
# doubler on Kaggle: the guidance error of FLUX.3 [klein] base
The first FLUX.3 floor (`doubler_kaggle_floor_flux3`, 0.3.1.dev6) found that guidance costs behaviour within one architecture: at 6.6 % output error per call the base kept 0.67 of its prompt agreement, the distilled model 0.83. It could not measure the base's **guidance error**: diffusers' guider runs the conditioned and the unconditioned pass as two transformer calls, and doubler then looked for guidance only inside one batch. From 0.3.1.dev7 the floor pairs a guider's calls (same latents and timestep, consecutive), measures the prompt contrast on conditioned calls only, measures the clean row against itself, and the behaviour of a modular pipeline has a settle curve and a CFG response.

This notebook runs only the base: statistics, behaviour and the noise floor of 0.3 % to 30 % of each tensor's spread. The summary's floor lines should show a guidance value and a `cfg` ratio, no longer `?`. No doubles are made.

**Before running:** the FLUX Kommunity License accepted on the model's Hugging Face page, and your token in Add-ons → Secrets as `HF_TOKEN` (attached to this notebook). Kaggle: Settings → Accelerator → GPU T4 x2, Internet → On. To run unattended: Save Version → Save & Run All. About 1 hour (the first run: 47 minutes for the base's floor).

Output, in `/kaggle/working`: `doubler-floor-flux3-base.zip` with the statistics and floor (`stats/`) and `summary.md`. Send the zip back.
"""
write(
    variant(
        cells,
        FLOOR_FLUX3_BASE,
        [
            ("MODELS = [" + full_models + "]", 'MODELS = [\n    "flux3-klein-base",\n]'),
            ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
            ("MAKE_L2 = True ", "MAKE_L2 = False"),
            ('RESULTS = "doubler-results"', 'RESULTS = "doubler-floor-flux3-base"'),
            (
                "NOISE_FLOOR = []        ",
                "NOISE_FLOOR = [0.003, 0.01, 0.03, 0.1, 0.3]\n                        ",
            ),
            (
                "EXTRA_PIP = []          ",
                'EXTRA_PIP = ["diffusers>=0.43"]\n                        ',
            ),
        ],
    ),
    "notebooks/doubler_kaggle_floor_flux3_base.ipynb",
)

# ---------------------------------------------------------------- the floor matrix
FLOOR_MATRIX = """
# doubler on Kaggle: the floor matrix (size, sampler, precision and weight formats)
The noise floors so far measured each model once, at 256 px, in its own sampler and precision. They found that SD 1.5 and SDXL lose prompt agreement at per-call errors FLUX-type transformers survive, guided or not, but ran SD at 256 px, below its trained size. This notebook runs **one model under several conditions** and puts each on the same measures:

- **size**: SD 1.5 at 256 and at 512 px (its trained size);
- **shape**: SD 1.5 at 512×768 and 768×512 (landscape and portrait, off its square training shape at about the pixels of 640 px square);
- **sampler**: SD 1.5's PNDM against Euler, at 512 px;
- **precision**: SD 1.5 computed in float32 and in float16 (the two clean runs are compared with each other);
- **weight formats** next to Gaussian noise: fp16 and bf16 weights, and GGUF's Q8_0 and Q4_0 (quantized as llama.cpp does), each with its relative weight change, so that a format lands on the noise curve of the same model;
- FLUX.2 [klein] 4B with the same formats, for the transformer side.

Every row has the per-call errors (output, prompt contrast, guidance) and, for guided calls, the three branch measures of Imran (NeurIPS 2026 AXIOM workshop): how aligned the two passes' errors are, how much the guidance scale amplifies the guided error, and the pollution; then the behaviour against the clean run, with prompt agreement over `SEEDS` seeds.

Kaggle: Settings → Accelerator → GPU T4 x2, Internet → On. To run unattended: Save Version → Save & Run All. About 3.5 hours (SD 1.5 entries 10 to 25 minutes each; FLUX.2 [klein] about 1.5 hours). Entries run in the order of `MATRIX`; edit it to drop or add one.

Output, in `/kaggle/working`: `doubler-floor-matrix.zip` with each entry's floor (`stats/*.floor.json`) and `summary.md`. Send the zip back.
"""
_i5 = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("## 5"))
_src5 = "".join(cells[_i5 + 1]["source"])
_floor_line = _src5[_src5.index("def floor_line") : _src5.index("def l2_tag")]
matrix_cells = variant(
    cells[:_i5],
    FLOOR_MATRIX,
    [
        ("MODELS = [" + full_models + "]", 'MODELS = [\n    "sd15",\n    "flux2-klein-4b",\n]'),
        ("MAKE_DOUBLES = True ", "MAKE_DOUBLES = False"),
        ("MAKE_L2 = True ", "MAKE_L2 = False"),
        ('RESULTS = "doubler-results"', 'RESULTS = "doubler-floor-matrix"'),
    ],
) + [
    md(
        "## 5 · The matrix\nEach entry: a model, a size, a precision, a sampler, and the floor's levels (noise sizes and weight formats). One download per model; one load per entry."
    ),
    code(
        """
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
for noisy in ("httpx", "httpcore", "urllib3", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

from doubler.calibrate import Spec
from doubler.calibrate.behaviour import compare_behaviour
from doubler.calibrate.stats import Target
from doubler.floor import noise_floor

SEEDS = 3                      # prompt agreement over this many seeds (the first is the earlier floors' seed)
NOISE = [0.01, 0.03, 0.1]      # Gaussian noise, relative to each tensor's spread
FORMATS = ["fp16", "bf16", "q8_0", "q4_0"]
MATRIX = [
    {"model": "sd15", "size": 256, "dtype": "float32", "levels": NOISE + FORMATS},
    {"model": "sd15", "size": 512, "dtype": "float32", "levels": NOISE + FORMATS},
    {"model": "sd15", "size": 512, "dtype": "float32", "scheduler": "EulerDiscreteScheduler", "levels": NOISE},
    {"model": "sd15", "size": 512, "dtype": "float16", "levels": [0.03]},   # its clean run against float32's
    # off SD 1.5's square training shape, at about 640 px square's pixels: landscape and portrait
    {"model": "sd15", "height": 512, "width": 768, "dtype": "float32", "levels": NOISE + ["q4_0"]},
    {"model": "sd15", "height": 768, "width": 512, "dtype": "float32", "levels": NOISE + ["q4_0"]},
    {"model": "flux2-klein-4b", "size": 256, "dtype": "bfloat16", "levels": [0.03, "q8_0", "q4_0"]},
    # {"model": "sdxl-base", "size": 1024, "dtype": "float16", "levels": [0.03, "q8_0", "q4_0"]},   # about 2 hours
]
DEVICE = "cuda" if CUDA else "cpu"
LOG = {}

"""
        + _floor_line
        + """
def shape(e):
    return (e.get("height") or e["size"], e.get("width") or e["size"])

def tag(e):
    h, w = shape(e)
    px = f"{h}px" if h == w else f"{h}x{w}px"
    return f"{e['model']}-{px}-{e['dtype']}" + (f"-{e['scheduler']}" if e.get("scheduler") else "")

BASES = {}
for m in PLAN:
    entries = [e for e in MATRIX if e["model"] == m["id"]]
    if not entries:
        continue
    folder = None
    try:
        print(f"\\n=== {m['id']}: downloading", flush=True)
        if m["entry"] is not None:
            folder = catalog.fetch(m["entry"], TEMP / "models", TOKEN)
        else:                                        # a local folder with weights (a dry run)
            folder = Path(m["repo"])
        for e in entries:
            t0, name = time.time(), tag(e)
            rec = LOG.setdefault(name, {"repo": m["repo"], "entry": e})
            tgt = None
            try:
                print(f"=== {name}: {e['levels']}", flush=True)
                tgt = Target(folder, e["dtype"], DEVICE, e.get("offload", m["offload"]), variant=m["variant"])
                if e.get("scheduler"):
                    tgt.pipe.scheduler = getattr(diffusers, e["scheduler"]).from_config(tgt.pipe.scheduler.config)
                h, w = shape(e)
                spec = Spec(size=min(h, w), height=h, width=w, steps=STEPS, extra={"agreement_seeds": SEEDS})
                fl = noise_floor(folder, spec, levels=e["levels"], device=DEVICE, target=tgt)
                (WORK / "stats").mkdir(parents=True, exist_ok=True)
                (WORK / "stats" / f"{name}.floor.json").write_text(json.dumps(fl, indent=1, default=str))
                rec["floor"], rec["seconds"] = fl["rows"], round(time.time() - t0)
                BASES[name] = fl["behaviour"]
                for r in fl["rows"]:
                    print("    " + floor_line(r), flush=True)
            except Exception as ex:
                rec["error"] = f"{type(ex).__name__}: {ex}"
                traceback.print_exc()
            finally:
                if tgt is not None:
                    tgt.close()
    except Exception as ex:
        LOG.setdefault(m["id"], {"repo": m["repo"]})["error"] = f"{type(ex).__name__}: {ex}"
        traceback.print_exc()
    finally:
        if folder is not None and not KEEP_DOWNLOADS and str(folder).startswith(str(TEMP)):
            shutil.rmtree(folder, ignore_errors=True)

# runs that differ in one condition only: their clean behaviours against each other (pictures of
# one shape: prompt effects pooled from pictures of different shapes do not line up)
PAIRS = []
for a in MATRIX:
    for b in MATRIX:
        ka, kb = tag(a), tag(b)
        cond = lambda e: (e["model"], shape(e), e["dtype"], e.get("scheduler"))
        same = sum(x == y for x, y in zip(cond(a), cond(b)))
        sa, sb = shape(a), shape(b)
        if (ka < kb and same == 3 and a["model"] == b["model"] and sa[0] * sb[1] == sa[1] * sb[0]
                and ka in BASES and kb in BASES):
            c = compare_behaviour(BASES[ka], BASES[kb]).get("", {})
            PAIRS.append((ka, kb, c.get("agreement"), (c.get("agreement seeds") or {}).get("mean")))
"""
    ),
    md("## 6 · Summary and export"),
    code("""
lines = [f"# doubler on real originals ({RESULTS})", "",
         f"doubler {doubler.__version__}, diffusers {diffusers.__version__}, transformers {transformers.__version__}, "
         f"GPU {torch.cuda.get_device_name(0) if CUDA else 'cpu'}, {STEPS} statistics steps, agreement over {SEEDS} seeds", ""]
for name, rec in LOG.items():
    lines.append(f"## {name} ({rec['repo']})")
    if "error" in rec:
        lines.append(f"- error: `{rec['error']}`")
    if rec.get("floor"):
        lines.append(f"- floor ({rec['seconds']} s): levels against the clean run of this entry")
        lines += [f"  - {floor_line(r)}" for r in rec["floor"]]
    lines.append("")
if PAIRS:
    lines.append("## Conditions against each other (clean runs)")
    f = lambda v: "?" if v is None else f"{v:.3g}"
    lines += [f"- {a} vs {b}: agreement {f(g)} (seeds: mean {f(s)})" for a, b, g, s in PAIRS]
    lines.append("")
(WORK / "summary.md").write_text("\\n".join(lines))
(WORK / "log.json").write_text(json.dumps(LOG, indent=1, default=str))
print("\\n".join(lines))

import zipfile
zip_path = WORK / f"{RESULTS}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in [WORK / "summary.md", WORK / "log.json", *sorted((WORK / "stats").glob("*.json"))]:
        z.write(p, p.relative_to(WORK))
print(zip_path, f"{zip_path.stat().st_size / 1e6:.0f} MB")
import os
from IPython.display import FileLink, display
display(FileLink(os.path.relpath(zip_path)))
"""),
]
write(matrix_cells, "notebooks/doubler_kaggle_floor_matrix.ipynb")

# ---------------------------------------------------------------- precision
FLOOR_PRECISION = """
# doubler on Kaggle: precision on the floor (float16 and bfloat16 compute, small weight errors)
The floor matrix left two things open for SD 1.5 at its trained 512 px. **float16**: its floor matched float32's, yet the two clean runs agreed only 0.05 on where the prompts move the picture, though they start from the same noise. **Q8_0 and bf16 weights** fell below the smallest noise level, so whether they too land on the noise curve was untested.

This notebook runs SD 1.5 at 512 px in float32 with:
- **compute levels**: the denoiser's weights and activations in float16 (`fp16 compute`) or bfloat16 (`bf16 compute`) inside the float32 pipeline, against the float32 run, call by call and in behaviour;
- **weight levels** at small errors: fp16 and bf16 weights computed in float32, GGUF Q8_0 and Q5_0, beside Gaussian noise of 0.1 % to 1 %;

and the **whole pipeline in float16** once more, its clean run compared with float32's. If `fp16 compute` keeps agreement near 1 while the float16 pipeline does not, the difference lies outside the denoiser (text encoder, latents or scheduler in float16).

Kaggle: Settings → Accelerator → GPU T4 x2, Internet → On. To run unattended: Save Version → Save & Run All. About 40 minutes (bfloat16 is emulated on a T4, so its level is the slowest).

Output, in `/kaggle/working`: `doubler-floor-precision.zip` with the floors (`stats/*.floor.json`) and `summary.md`. Send the zip back.
"""
precision_cells = variant(
    matrix_cells,
    FLOOR_PRECISION,
    [
        ('RESULTS = "doubler-floor-matrix"', 'RESULTS = "doubler-floor-precision"'),
        ('MODELS = [\n    "sd15",\n    "flux2-klein-4b",\n]', 'MODELS = [\n    "sd15",\n]'),
    ],
)
_new_matrix = """NOISE = [0.001, 0.003, 0.01]   # Gaussian noise, relative to each tensor's spread
MATRIX = [
    # the denoiser in lower precision inside a float32 pipeline; weight formats at small errors
    {"model": "sd15", "size": 512, "dtype": "float32",
     "levels": NOISE + ["fp16 compute", "bf16 compute", "fp16", "bf16", "q8_0", "q5_0"]},
    # the whole pipeline in float16: its clean run against float32's (0.05 in the floor matrix)
    {"model": "sd15", "size": 512, "dtype": "float16", "levels": [0.003]},
]
"""
for _c in precision_cells:
    _src = "".join(_c["source"])
    if "MATRIX = [" in _src:
        _src = re.sub(r"NOISE = \[.*?\n", "", _src, count=1)
        _src = _src.replace('FORMATS = ["fp16", "bf16", "q8_0", "q4_0"]\n', "")
        _src = re.sub(r"MATRIX = \[.*?\n\]\n", lambda m: _new_matrix, _src, count=1, flags=re.S)
        _c["source"] = _src.splitlines(keepends=True)
write(precision_cells, "notebooks/doubler_kaggle_floor_precision.ipynb")

# ---------------------------------------------------------------- float16 diagnosis
FP16_DIAGNOSIS = """
# doubler on Kaggle: where SD 1.5's float16 and float32 pipelines part
From the same seed and prompts, SD 1.5's float16 pipeline makes other pictures than its float32 one (final latents' cosine -0.06 to 0.24; prompt agreement 0.05, twice), though the denoiser computed in float16 keeps 0.999 of float32's behaviour and the starting noise is the same. Something outside the denoiser parts them.

This notebook runs SD 1.5 at 512 px (PNDM, 8 steps) in eight ways, each with a **trace** of one prompt (per step: the latents going in, the text conditioning, the timestep, the UNet's output, the latents after the step) and its behaviour over 3 seeds:
- float32; float16;
- float32 with only the **text encoder** in float16, with the **latents** rounded to float16 after every step, with only the **UNet** in float16;
- float16 with only the text encoder in float32, with only the UNet in float32.

Each is compared with float32 and with float16: the trace says at which step and in which input it first departs, the agreement how much that changes where the prompts move the picture. The hybrid that agrees with float16 where float32 does not names the cause.

Kaggle: Settings → Accelerator → GPU T4 x2, Internet → On. To run unattended: Save Version → Save & Run All. About 15 minutes.

Output, in `/kaggle/working`: `doubler-fp16-diagnosis.zip` with the comparisons (`diagnosis.json`) and `summary.md`. Send the zip back.
"""
_i5m = next(i for i, c in enumerate(matrix_cells) if "".join(c["source"]).startswith("## 5"))
diag_cells = variant(
    matrix_cells[:_i5m],
    FP16_DIAGNOSIS,
    [
        ('RESULTS = "doubler-floor-matrix"', 'RESULTS = "doubler-fp16-diagnosis"'),
        ('MODELS = [\n    "sd15",\n    "flux2-klein-4b",\n]', 'MODELS = [\n    "sd15",\n]'),
    ],
) + [
    md(
        "## 5 · Eight runs, traced\nOne load in float32, one in float16; the hybrids change one component's precision for the run and put it back exactly."
    ),
    code("""
import logging
from contextlib import nullcontext
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
for noisy in ("httpx", "httpcore", "urllib3", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

from doubler.calibrate import Spec
from doubler.calibrate.behaviour import collect_behaviour, compare_behaviour
from doubler.calibrate.stats import Target
from doubler.floor import compare_traces, component_in, latents_rounded, trace

SEEDS = 3
DEVICE = "cuda" if CUDA else "cpu"
spec = Spec(size=512, steps=STEPS, extra={"agreement_seeds": SEEDS})
PROMPT, SEED = spec.prompts[0], spec.seed
RUNS, TRACES, LOG = {}, {}, {}

def run(name, t, ctx):
    t0 = time.time()
    try:
        with ctx:
            TRACES[name] = trace(t, PROMPT, SEED, spec)
            RUNS[name] = collect_behaviour(t, spec)
        print(f"=== {name}: {time.time() - t0:.0f} s", flush=True)
    except Exception as ex:
        LOG[name] = f"{type(ex).__name__}: {ex}"
        traceback.print_exc()

m = PLAN[0]
folder = catalog.fetch(m["entry"], TEMP / "models", TOKEN) if m["entry"] is not None else Path(m["repo"])
t = Target(folder, "float32", DEVICE, "none", variant=m["variant"])
run("float32", t, nullcontext())
run("float32, text encoder in float16", t, component_in(t, "text_encoder", torch.float16))
run("float32, latents rounded to float16", t, latents_rounded(t, torch.float16))
run("float32, UNet in float16", t, component_in(t, "unet", torch.float16))
t.close()
t = Target(folder, "float16", DEVICE, "none", variant=m["variant"])
run("float16", t, nullcontext())
run("float16, text encoder in float32", t, component_in(t, "text_encoder", torch.float32))
run("float16, UNet in float32", t, component_in(t, "unet", torch.float32))
t.close()

def agree(a, b):
    c = compare_behaviour(RUNS[a], RUNS[b]).get("", {})
    return c.get("agreement"), (c.get("agreement seeds") or {}).get("mean")

from doubler.floor import first_departure

DIAG = {}
for ref in ("float32", "float16"):
    for name in RUNS:
        if name == ref or ref not in RUNS:
            continue
        rows = compare_traces(TRACES[ref], TRACES[name])
        g, gm = agree(ref, name)
        DIAG[f"{name} vs {ref}"] = {"agreement": g, "agreement mean": gm, "first departure": first_departure(rows),
                                    "steps": rows}
        print(f"{name} vs {ref}: agreement {g:.3g} (seeds {gm:.3g}); first departure {first_departure(rows)}")
"""),
    md("## 6 · Summary and export"),
    code("""
f = lambda v: "?" if v is None else f"{v:.3g}"
lines = [f"# doubler on real originals ({RESULTS})", "",
         f"doubler {doubler.__version__}, diffusers {diffusers.__version__}, transformers {transformers.__version__}, "
         f"GPU {torch.cuda.get_device_name(0) if CUDA else 'cpu'}, SD 1.5 at 512 px, {spec.behaviour_steps} steps, "
         f"agreement over {SEEDS} seeds, trace of {PROMPT!r}", ""]
for k, v in LOG.items():
    lines.append(f"- error in {k}: `{v}`")
for k, d in DIAG.items():
    lines.append(f"## {k}")
    lines.append(f"- agreement {f(d['agreement'])} (seeds: mean {f(d['agreement mean'])}); first departure: {d['first departure']}")
    for r in d["steps"]:
        lines.append("  - " + ", ".join(f"{a} {f(b) if isinstance(b, float) else b}" for a, b in r.items()))
    lines.append("")
(WORK / "summary.md").write_text("\\n".join(lines))
(WORK / "diagnosis.json").write_text(json.dumps({"diagnosis": DIAG, "errors": LOG}, indent=1, default=str))
print("\\n".join(lines))

import zipfile
zip_path = WORK / f"{RESULTS}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in (WORK / "summary.md", WORK / "diagnosis.json"):
        z.write(p, p.relative_to(WORK))
print(zip_path, f"{zip_path.stat().st_size / 1e6:.1f} MB")
import os
from IPython.display import FileLink, display
display(FileLink(os.path.relpath(zip_path)))
"""),
]
write(diag_cells, "notebooks/doubler_kaggle_fp16_diagnosis.ipynb")
