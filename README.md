# doubler

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24986750.svg)](https://doi.org/10.5281/zenodo.24986750)
[![PyPI](https://img.shields.io/pypi/v/doubler)](https://pypi.org/project/doubler/)

**Small, measured doubles of diffusion and language models.**

A *double* is a small random-weight model that behaves like its original wherever code can
tell: it loads with the same classes (`from_pretrained`, the same pipeline, tokenizer and
processor), takes the same inputs, returns the same shapes, and keeps the layouts real models
have and tiny test models lose: VAE scale factors, latent channels and statistics, the layers a
pipeline reads, tokenizers and chat templates, schedulers, dtypes, RoPE layouts. Each double
comes with a **fidelity report** that says, check by check, what it keeps and what it does not.

```console
$ doubler make black-forest-labs/FLUX.2-klein-4B --budget 50MB -o flux2-klein-double
double: flux2-klein-double (35.0 MB)
report: {'pass': 18, 'fail': 0, 'warn': 0, 'skip': 3, 'info': 2} -> flux2-klein-double/fidelity.md
```

Only the original's configs, tokenizer files and safetensors *headers* are read; its weights
are never downloaded.

## Why

Hand-written tiny models (`hf-internal-testing/tiny-random-*`, an app's own test builders) keep
code paths. Apps break, and research gets interesting, on what they drop:

- a tiny VAE with two levels instead of four changes `vae_scale_factor` from 8 to 2, so shape
  code tested on it breaks on the real model;
- FLUX.2 [klein] stacks hidden states 9/18/27 of its Qwen3 encoder and FLUX.3 every 4th of 32;
  a 2-layer test encoder cannot run those pipelines;
- pipelines run DiTs in bf16 even on CPU; fp32 test models hide mixed-dtype bugs;
- word-level test tokenizers lose special tokens, chat templates and `enable_thinking`.

## Install

```bash
pip install "doubler[all]"
```

The development version: `pip install "doubler[all] @ git+https://github.com/sandner-art/doubler"`.

Python ≥ 3.11, PyTorch, diffusers ≥ 0.36, transformers ≥ 4.57 (tested with diffusers 0.43,
transformers 5.25, torch 2.15).

## Use

```bash
doubler plan  stabilityai/stable-diffusion-xl-base-1.0           # what would change, and why
doubler make  stabilityai/stable-diffusion-xl-base-1.0 -o sdxl-double --budget 50MB
doubler make  ./my-local-model -o my-double --dtype auto --min-layers 2
doubler make  Qwen/Qwen-Image -o qwen-image-double --vocab 8192   # real tokenizer, 8192 rows
doubler report sdxl-double                                       # re-check a double
doubler gguf  flux-double transformer -o flux-double.gguf        # GGUF of one component
```

```python
from doubler import make

d = make("Qwen/Qwen-Image", level="L0", budget="50MB", out="qwen-image-double")
print(d.report["summary"])          # {'pass': 16, 'fail': 0, 'warn': 1, ...}

from diffusers import DiffusionPipeline
pipe = DiffusionPipeline.from_pretrained("qwen-image-double", torch_dtype="bfloat16")
image = pipe("a lighthouse", num_inference_steps=2, height=128, width=128).images[0]
```

Gated repos need a token to read their configs (`--token` or `HF_TOKEN`).

### L1: calibrated to the original's statistics

L1 needs one run of the original, where its weights fit, and L2 its weights. The Kaggle
notebooks do both on a Kaggle GPU: [`notebooks/doubler_kaggle.ipynb`](notebooks/doubler_kaggle.ipynb)
collects statistics and behaviour and makes L0, L1 and L2 doubles of a list of models;
[`notebooks/doubler_kaggle_l2_pipelines.ipynb`](notebooks/doubler_kaggle_l2_pipelines.ipynb) is
the L2 experiment on SD 1.5 and SDXL alone, with its own results file. Both are written by
`scripts/kaggle_notebooks.py` from one template: change them there, not on Kaggle. Models are
named by **GRADIENT catalog id** (GRADIENT's `config/model_catalog.yaml` says where each model
lives and which files to download) or by Hub repo; each notebook downloads them, runs them on
the GPU, builds the doubles with their reports, and zips it all. By hand:

```bash
doubler fetch flux2-klein-4b -o models                 # the files GRADIENT's catalog lists
doubler stats models/flux2-klein-4b -o klein.stats.json --device cuda --dtype float32 --offload model
doubler make  black-forest-labs/FLUX.2-klein-4B --level L1 --stats klein.stats.json -o klein-l1
doubler report klein-l0 --stats klein.stats.json       # how far an L0 double is from the original
```

The statistics are a few kB of numbers; the double is calibrated from them anywhere, without the
weights. Every block's output RMS, every component's output scale and the VAE's latent mean/std
then match the original's, and the report measures it. On six real originals (SD 1.5, SDXL,
FLUX.2 [klein] 4B, CLIP ViT-L/14, DINOv2, Qwen3 0.6B; statistics on a Kaggle T4) every L1 double
of 50 MB or less passes every check, with block RMS within 1.03× of the original's (Qwen3 2.39×,
FLUX.2's text encoder 1.62×) where L0 doubles are 4× to 500× off; see
[docs/method.md](docs/method.md#5-l1-statistics-implemented).
Statistics are best taken in float32 (T4 and P100 GPUs have no native bf16, and an fp16 run
can overflow; doubler marks inf/nan blocks and does not calibrate to them).

## Fidelity levels

| Level | Weights | Keeps | Status |
|---|---|---|---|
| **L0 shape** | random | classes, interface configs, tokenizer and chat template, scheduler, latent layout and statistics, read layers, dtype | **implemented** |
| **L1 statistics** | random, calibrated | L0 + per-block activation scale, output scale (logit temperature), latent mean/std | **implemented** |
| **L2 behaviour** | the original's, sliced (layers selected, channels and heads cut), then distilled against it | L1 + measured behaviour: language models and encoders (next tokens, perplexity, output similarity); pipelines: text encoders, settling, seed spread, prompt and CFG response of about the original's size, but not where a prompt moves the picture | **implemented** |

Behaviour is measured: `doubler stats` records how the original settles, responds to CFG,
spreads over seeds and prompts (diffusion), its perplexity and answer lengths (language models)
or the similarity structure of its outputs (encoders), and every report compares the double
with it. L0/L1 doubles show the baseline; L2 doubles are judged by it. An L2 double needs the
original's weights in a local folder, and it is a derivative of the original (its licence
applies). On a small language model trained here, a 2-of-4-layer L2 double keeps a perplexity
of 4.7 where the original has 2.6 and an L1 double 300,000
([docs/method.md](docs/method.md#5b-behaviour-measures-and-l2)). For diffusion pipelines, what an
L2 double keeps and what it cannot (where a prompt moves the picture, which needs per-call
errors near 0.5 %, measured with `doubler.floor`) is in
[What L2 means for a pipeline](docs/method.md#what-l2-means-for-a-pipeline-030).

```python
make("path/to/original-with-weights", level="L2", budget="300MB", stats="original.stats.json",
     min_layers=4, distil_steps=300)
```

How each level is built and measured: [docs/method.md](docs/method.md).

## What an L0 double keeps

- **Interface.** Every config field that defines inputs and outputs is kept (vocabulary,
  positions, token ids, channels, patch and sample sizes, epsilons, RoPE theta...). Widths,
  heads and depths shrink; every change is recorded with a reason, and the report fails on any
  config difference that is not.
- **Layout.** VAE levels (so the scale factor), latent channels, `scaling_factor`,
  `shift_factor`, `latents_mean/std`, 2×2 patchify; batch-norm running statistics of latent
  spaces (FLUX.2/3) copied verbatim by byte range; head sizes and RoPE axes (unless the budget
  forces smaller heads, which the report flags); GQA ratios; per-layer patterns (SD3.5 dual
  attention, sliding/full attention) sampled so every kind survives.
- **Wiring.** Encoders keep every layer a pipeline reads (read from the pipeline's defaults);
  denoiser widths that couple to encoders (`cross_attention_dim`, `joint_attention_dim`,
  `pooled_projection_dim`, SDXL's micro-conditioning) are re-derived from the same relation
  that holds in the original.
- **Files.** Tokenizers, chat templates, processors, scheduler configs, generation configs,
  model and modular indices: byte-identical copies. Weights in the original dtype.
- **Vocabulary map (optional, `--vocab N`).** Keeps the real tokenizer's specials, alphabet,
  the pipeline's own prompt templates and chat template, and the N most frequent pieces,
  renumbered; token ids in configs follow. Templates tokenize exactly as before, other text
  round-trips in shorter pieces, and LLM-encoded pipelines get room for real head sizes.

Not kept at L0: anything learned, and activation scales (an L0 double's blocks can be 40×
off the original's; L1 fixes that). Images are noise, language models stop at once or never.

## Tested families

Offline fixtures (configs-only snapshots, `tests/fixtures`) and, in CI, the live Hub repos:

| Family | Pipeline / class | Double (50 MB budget) |
|---|---|---|
| SD 1.5 | `StableDiffusionPipeline` (with safety checker) | 39 MB, runs |
| SDXL | `StableDiffusionXLPipeline` | 36 MB, runs |
| SD 3.5 medium | `StableDiffusion3Pipeline` | 36 MB, runs |
| FLUX.1 [dev] | `FluxPipeline` | 28 MB, runs (bf16) |
| FLUX.2 [klein] 4B | `Flux2KleinPipeline` | 35 MB, runs; encoder keeps 27 layers |
| FLUX.3 [klein] | modular (`Flux3DistilledAutoBlocks`) | 40 MB, runs from the folder (no Hub); encoder keeps 32 layers |
| Qwen-Image | `QwenImagePipeline` | 42 MB, runs |
| Qwen3 | `Qwen3ForCausalLM` | 40 MB, generates |
| CLIP ViT-L/14, SigLIP so400m, DINOv2 | `CLIPModel`, `SiglipModel`, `Dinov2Model` | 24–29 MB, forward |

Other models go through generic rules (field names) and usually work; the report says when they don't.

## Licences

The code is Apache-2.0. A double contains the original's configs and tokenizer files and, by
default, a few hundred latent-statistics values; the model card of every double states the
original's licence and exactly what was taken. Check those terms before you publish a double.

## Development

```bash
pip install -e ".[dev]"
python tests/fixtures/build_fixtures.py   # regenerate fixtures (deterministic)
pytest                                    # offline, ~30 s on CPU
pytest -m hub                             # real repos: configs and headers only
scripts/gradient_compat.sh ../gradient    # GRADIENT's test suite on L0 doubles
```

First GRADIENT run on doubles: 333 pass, 24 fail, all explained in
[docs/gradient-compat.md](docs/gradient-compat.md) (among them: SD 1.5's real PNDM scheduler
makes steps + 1 UNet calls; tiling is shift-equivariant only at the UNet's total stride; tests
hard-coded to the tiny VAE scale factor; a FLUX.3 GGUF path that never ran on 8-wide layers).

An example report: [docs/examples/flux2-klein-fidelity.md](docs/examples/flux2-klein-fidelity.md).

## Cite

Daniel Sandner, *doubler: small, measured doubles of diffusion and language models*.
Zenodo, [doi:10.5281/zenodo.24986750](https://doi.org/10.5281/zenodo.24986750) (all versions;
each release has its own DOI on that page). `CITATION.cff` has the details, and GitHub's
"Cite this repository" button formats them.
