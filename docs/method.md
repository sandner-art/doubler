# Method: structure-preserving doubles

This note is the research side of doubler: what a double is, how each fidelity level is built,
how fidelity is measured, and what is still open. The code implements L0, L1, the behaviour
measures and a first version of L2, and the report measures all of them.

## 1. The problem

Test models today are *tiny random* models (`hf-internal-testing/tiny-random-*`, hand-written
builders in app test suites). They keep code paths, and lose most of what makes an app break
on the real model or makes a research question interesting:

| Property | Typical tiny model | Real model | What breaks |
|---|---|---|---|
| VAE levels | 1–2 | 4 (scale factor 8) | every latent shape; packing; previews |
| Text encoder depth | 1–2 layers | 24–36 | pipelines that read layer 9/18/27 or stack 8 layers |
| Tokenizer | word-level toy | BPE / SentencePiece, chat template | special tokens, `enable_thinking`, 77-token limits |
| Weight dtype | fp32 | bf16 / fp16 | mixed-dtype bugs (fp32 latents vs a bf16 model) |
| Head size | 4–8 | 64–128 | RoPE layouts (`axes_dims_rope`, `mrope_section`) |
| Scheduler | defaults | dynamic shifting, flow sigmas | step counts, sigma schedules |
| Statistics | none | latent mean/std, BN running stats | normalisation, previews, round trips |

A **double** keeps these by construction and *says so*: every double carries a fidelity report.

## 2. Fidelity levels

| Level | Weights | Keeps | Needs | Licence of what is taken |
|---|---|---|---|---|
| **L0 shape** | random | classes, interface configs, tokenizer and chat template, scheduler, latent layout, read layers, dtype | configs + safetensors headers | configs/tokenizers only (+ optional BN statistics) |
| **L1 statistics** | random, calibrated | L0 + per-layer activation scale, norm statistics, latent mean/std, logit temperature | forward passes of the original on a few inputs | statistics only |
| **L2 behaviour** | derived from the original | L1 + rough behaviour (prompt following, settling, CFG response) | the original's weights, a GPU | the original's |

## 3. L0: config shrinking (implemented)

### 3.1 Inputs, without weights

A snapshot holds the original's non-weight files (`*.json`, tokenizer files, chat templates,
model card). Weights are only *described*, from safetensors headers fetched by HTTP range
request: dtype per tensor and parameter counts. The few tensors a double may copy (batch-norm
running statistics of a latent space: 2 × 128 numbers for FLUX.2) are read by byte range too.

### 3.2 Rules: what each field is

Every config field falls in one of five classes:

- **interface** (kept): vocabulary, positions, token ids, channels in/out, latent channels,
  patch and sample sizes, epsilons, RoPE theta, activation functions, scaling/shift factors,
  latent mean/std, `guidance_embeds`, `flow_map`...
- **width** (narrowed): hidden sizes, MLP widths (same ratio), conv channels (same ratios
  across levels), projection widths (equal to hidden where they were);
- **heads** (fewer): attention heads, keeping the GQA ratio and, by default, the head size;
- **depth** (shallower): to `min_layers` (2) per stack, raised to *floors*;
- **wired** (set from siblings): widths that couple components.

Per-layer properties survive shallower stacks: layer-type patterns (sliding/full attention,
SD3.5's dual-attention layers) are *sampled* (new layer *j* takes the original layer at the
centre of its segment, and every kind present in the original is kept); *tap lists*
(Qwen3-VL deepstack indices, Qwen2.5-VL full-attention blocks, backbone `out_indices`) are
remapped proportionally, kept distinct, and leave untapped layers where the original had any.

Generic rules work on field *names* (`hidden_size`/`d_model`/`n_embd`, `num_attention_heads`/
`num_heads`, `num_key_value_heads`, `head_dim`/`d_kv`, `num_hidden_layers`/`num_layers`/`depth`,
`num_*_layers`...), recursing into `text_config` / `vision_config`. Family rules add what names
cannot tell: UNet head counts that must divide channels, GroupNorm groups that divide every
width, VAE levels that set the scale factor, DiT inner widths and caption projections, CLIP
projections, vision-language output widths.

### 3.3 Wiring: constraints between components

- **Read layers ("taps").** The double's encoder must be at least as deep as the deepest
  hidden state a pipeline reads. The indices are read from the pipeline's own defaults
  (`__call__` signature, or the modular blocks' input defaults), so new pipelines need no table:
  FLUX.2 (10, 20, 30), FLUX.2 [klein] (9, 18, 27), FLUX.3 (4, 8, ..., 32).
- **Widths.** For each coupling field of a denoiser (`cross_attention_dim`, `joint_attention_dim`,
  `pooled_projection_dim`, `cap_feat_dim`...), the wiring finds which expression over the
  encoders' widths holds in the *original* (one encoder's hidden or pooled width, a sum of two,
  *m* × the stacked layer width) and evaluates it on the double's widths. SDXL's micro-conditioning
  (`projection_class_embeddings_input_dim = pooled + n × addition_time_embed_dim`) solves for *n*
  from the original. SD3 pads CLIP embeddings to T5's width, which becomes a floor for T5.

### 3.4 Budget search

Every candidate config is instantiated on PyTorch's `meta` device to count bytes exactly
(parameters plus persistent buffers, e.g. SD3's 384² positional table), in the original dtype.

1. Start each component at `s = 0` (smallest widths), `r = 0` (head size kept).
2. While over budget: halve the head size (`r += 1`) of the largest component where that helps
   (≥ 10 % smaller); RoPE sections are rescaled and the report flags it.
3. While under budget: widen everything together (`s += 1`).

Vocabulary embeddings are the floor: a double keeps the real tokenizer and therefore every
embedding row (Qwen: 151 936 rows), unless a vocabulary map is asked for (3.5).

### 3.5 Vocabulary maps (optional)

With the real tokenizer every embedding row stays (Qwen: 151 936), and for pipelines with
language-model encoders the rows take most of a small budget, forcing tiny head sizes.
`--vocab N` keeps a *closed* subset of about N tokens instead: every special and added token,
every id a config names, the base alphabet (bytes, single characters, CLIP's end-of-word
symbols) so any text still tokenizes, every token (with its merge ancestry) of a *keep
corpus* (the pipeline's prompt templates read from its source, the rendered chat template,
the calibration prompts, some English), then the most frequent pieces (BPE merges by rank,
unigram pieces by score). Kept tokens are renumbered in their original order; `vocab_size`
and every token-id field of the configs and generation config follow the map (changes of kind
`vocab`). For the keep corpus the new tokenizer yields exactly the original token strings
(BPE: every merge it applies is kept; unigram: the original best segmentation is still there
and still best); other text round-trips exactly in more, shorter pieces. The report checks
both and keeps the original tokenizer in `_doubler/original` to compare against.

On real tokenizers with N = 8192 (Qwen2.5, CLIP, T5): templates tokenize identically, other
text takes 1.2–1.4× the tokens, and at 50 MB the Qwen-Image text encoder keeps head size 64
instead of 8, FLUX.1's components double in width.

### 3.6 Output

The double is written in the original layout (diffusers / modular / transformers folders),
weights as safetensors in the original dtype, configs in the original's JSON structure with
only the recorded edits, every other file copied verbatim. `_doubler/` keeps the original
configs, the plan (every change with its reason) and the hashes of every copied file, so the
report can be recomputed from the double alone.

## 4. The fidelity report

Groups and checks in v1:

- **Interface**: every config difference is a recorded change; copied files are byte-identical;
  each component loads with the original class; weights in the original dtype; tokenizers load,
  round-trip, and every id fits the embedding; the pipeline runs (2 steps) and returns the
  original's output shape.
- **Layout**: VAE scale factor; latent channels, scaling/shift factors, latent mean/std, patch
  and sample sizes; RoPE layout; read layers exist; scheduler timesteps and sigmas equal for
  4/16/28 steps; BN statistics equal to the original's.
- **Numerics**: size against the original's parameter count; with the original's statistics
  (`_doubler/stats.json`, required at L1, optional at L0), the double is driven on the same
  spec and compared: block RMS at the same depth fraction, output scale, latent
  distribution, whether activations exceed the fp16 range on either side.
- **Behaviour** (L2): for diffusion, GRADIENT's model profile compared card to card (stable CFG
  range, enough steps, settle time, seed variety, guidance map); for language models,
  perplexity and agreement with the teacher on a calibration set.
- **Licence**: the original's licence and what was taken.

## 5. L1: statistics (implemented)

L1 splits into a step that needs the original's weights and a step that does not.

**`doubler stats` (with weights, e.g. on a Kaggle GPU).** The original runs the way an app runs
it, on a fixed *calibration spec* (4 prompts, 256 px, 4 steps, 4 procedural images, fixed
seeds): diffusers pipelines end to end, transformers models on the tokenized prompts and/or
images. Hooks record, for every stack of repeated blocks and every block in it, the output RMS
and max |x| per stream (image stream `x`, text stream `c` of joint blocks), the RMS of the first
block's inputs, each component's output scale (logits: std), and for VAEs the per-channel
mean/std of the latents of the procedural images and the RMS of their reconstruction. The
result is a JSON file of numbers (a few kB per component); nothing else leaves the original.

**Calibration (no weights).** The L0 double runs the same spec. Each component's calls are
captured while the double runs, so calibration sees the inputs the component sees in use (its
own calibrated text embeddings, its own latents), then replayed:

1. *Inputs.* The embedders feeding the first stack (token and position embeddings, latent and
   context embedders, `conv_in`) are scaled so the first block's input RMS matches.
2. *Blocks.* For block *j* of *n*, the target is the original's block output RMS at the same
   depth fraction (*j+1*)/*n*, interpolated in log space. One factor per stream multiplies the
   block's *residual writers* (attention and MLP output projections, a ResNet's `conv2` and
   shortcut, samplers), found by name; a 1-D search (grid, then golden section, over
   e^-10..e^10) sets it. In pre-norm blocks the output RMS is monotonic in that factor.
3. *Output.* The final module (an LM's final norm, a denoiser's `proj_out` / `conv_out`)
   matches the output scale: logits std (so sampling temperature is the original's), noise
   prediction RMS.
4. *Denoisers* are fitted twice: their inputs depend on their outputs (the latent trajectory),
   so calls are re-captured after the first fit.
5. *VAEs.* A per-channel affine map on the layer producing the latent moments (`quant_conv`,
   else `encoder.conv_out`) gives the latents the original's per-channel mean and std exactly
   (it is linear); the decoder's `conv_out` matches the reconstruction scale.

Blocks are found structurally (lists of same-class modules that contain residual writers; a
UNet's resolution levels), streams by matching output shapes to input shapes, writers and
embedders by module names, so the same code calibrates CLIP, T5, Qwen2.5/3(-VL), DINOv2,
SigLIP, UNets, FLUX.1/2/3, SD3 and Qwen-Image.

**Validation on synthetic originals.** No original's weights are reachable from the build
machine, so the method is checked against *synthetic* originals: doubles with weights whose
activation profile was deliberately distorted (embeddings ×3, residual writers ×0.5·1.25^j at
block *j*, text stream ×2, final module ×4, VAE latents ×5 + 0.7). Each was made 150 MB with
4+ layers per stack; its statistics collected; a 30 MB double made at L0 and at L1. Worst
block, as |log2(double RMS / original RMS)| at the same depth fraction (0 = equal, 1 = 2×):

| Original | Component | Block outputs | L0 worst block | L1 worst block | L0 output | L1 output |
|---|---|---|---|---|---|---|
| Qwen3 (LM) | model | 2 | 2.14 | 0.00 | -4.59 | -0.00 |
| CLIP ViT-L/14 | model | 4 | 0.69 | 0.00 | – | – |
| SigLIP so400m | model | 2 | 0.13 | 0.00 | – | – |
| DINOv2 | model | 2 | 0.48 | 0.00 | -2.00 | -0.00 |
| SD 1.5 | text encoder | 2 | 0.68 | 0.00 | -2.00 | -0.00 |
| SD 1.5 | UNet | 9 | 5.34 | 0.60 | -1.85 | -0.02 |
| SD 1.5 | VAE latents (std) | – | 3.44 | 0.00 | – | – |
| SDXL | text encoder | 2 | 0.63 | 0.00 | -2.00 | -0.00 |
| SDXL | text encoder 2 | 2 | 0.43 | 0.00 | -2.00 | -0.00 |
| SDXL | UNet | 7 | 3.15 | 0.06 | -1.60 | +0.00 |
| SDXL | VAE latents (std) | – | 3.44 | 0.00 | – | – |
| SD 3.5 medium | text encoder | 2 | 0.71 | 0.00 | -2.00 | -0.00 |
| SD 3.5 medium | text encoder 2 | 2 | 0.39 | 0.00 | -2.00 | +0.00 |
| SD 3.5 medium | T5 | 2 | 1.29 | 0.00 | -2.00 | +0.00 |
| SD 3.5 medium | transformer | 3 | 3.50 | 0.03 | -0.85 | +0.00 |
| SD 3.5 medium | VAE latents (std) | – | 2.32 | 0.01 | – | – |
| FLUX.1 [dev] | text encoder | 2 | 0.63 | 0.00 | -2.00 | -0.00 |
| FLUX.1 [dev] | text encoder 2 | 2 | 1.05 | 0.00 | -2.00 | -0.00 |
| FLUX.1 [dev] | transformer | 8 | 5.30 | 0.01 | -1.08 | +0.04 |
| FLUX.1 [dev] | VAE latents (std) | – | 2.98 | 0.01 | – | – |
| FLUX.2 [klein] | text encoder | 27 | 7.99 | 0.15 | -4.58 | +0.00 |
| FLUX.2 [klein] | transformer | 6 | 5.46 | 0.00 | -0.02 | -0.00 |
| FLUX.2 [klein] | VAE latents (std) | – | 2.32 | 0.01 | – | – |
| FLUX.3 [klein] (modular) | text encoder | 32 | 9.76 | 0.28 | -4.59 | +0.01 |
| FLUX.3 [klein] (modular) | transformer | 8 | 8.30 | 0.07 | -0.04 | +0.03 |
| FLUX.3 [klein] (modular) | VAE latents (std) | – | 2.32 | 0.00 | – | – |
| Qwen-Image | text encoder | 2 | 1.55 | 0.00 | -2.50 | -0.00 |
| Qwen-Image | transformer | 4 | 1.78 | 0.00 | -0.01 | -0.00 |
| Qwen-Image | VAE latents (std) | – | 2.32 | 0.00 | – | – |

Output columns are log2(double / original) of the output scale (logits std, noise-prediction or
last-hidden-state RMS); `–` where the driver does not see the output (CLIP/SigLIP towers are
called through `get_*_features`). Modular pipelines (FLUX.3) run from the double's folder
through `doubler.modular`, which loads the components locally instead of from the index's Hub
repos.

**Validation on real originals** (2026-12-04). The same comparison against statistics of the
real models, collected with `notebooks/doubler_kaggle.ipynb` on a Kaggle Tesla T4 (4 prompts x
4 steps at 256 px; doubler 0.2.0.dev3). Doubles of 50 MB at most, built from the Hub configs;
worst block and output as the ratio double / original (1.00× = equal):

| Original | Size of the double | Component | L0 worst block | L1 worst block | L0 output | L1 output |
|---|---|---|---|---|---|---|
| SD 1.5 | 39.1 MB | text encoder (2 blocks) | 8.47× | 1.00× | 0.97× | 1.00× |
|  |  | UNet (9 blocks) | 16.98× | 1.01× | 0.45× | 1.00× |
|  |  | VAE latents (std) | 46.78× | 1.00× | – | – |
| CLIP ViT-L/14 | 29.1 MB | model (4 blocks) | 22.03× | 1.00× | – | – |
| DINOv2 base | 29.2 MB | model (2 blocks) | 4.17× | 1.00× | 0.55× | 1.00× |
| Qwen3 0.6B | 39.9 MB | model (2 blocks) | 1138.72× | 2.39× | 0.08× | 1.00× |
| SDXL base | 48.6 MB | text encoder (2 blocks) | 9.39× | 1.00× | 0.98× | 1.00× |
|  |  | text encoder 2 (2 blocks) | 1.15× | 1.00× | 0.95× | 1.00× |
|  |  | UNet (7 blocks) | 22.37× | 1.02× | 0.56× | 1.00× |
|  |  | VAE latents (std) | 57.80× | 1.00× | – | – |
| FLUX.2 [klein] 4B | 35.0 MB | text encoder (27 blocks) | 211.11× | 1.62× | 0.05× | 1.00× |
|  |  | transformer (6 blocks) | 504.35× | 1.03× | 0.48× | 1.00× |
|  |  | VAE latents (std) | 15.07× | 1.00× | – | – |

Every L1 double passes every check. The one warning is Qwen3 (2.39×): its residual stream
jumps about 160× at the third of 28 blocks (max |x| ≈ 7,200), and two blocks at
depth fractions 1/2 and 1 cannot place a jump that sits at 3/28; FLUX.2's text encoder (Qwen3
4B) shows the same profile, at 1.62× with 27 blocks kept for the pipeline's read layers.
Statistics took 8 s (CLIP) to 167 s (FLUX.2 with model offload), calibration 2 s (encoders) to
140 s (SD 1.5: two UNet rounds of 16 calls). The statistics are in `tests/fixtures/real-stats`;
`tests/test_real_stats.py` repeats these doubles from the configs-only fixtures offline.

**Not kept by L1.** Anything learned (L2); the distribution *within* a block (only its output
scale); generation lengths (a calibrated logit scale gives the original's sampling
temperature, but the EOS probability stays random).

## 5b. Behaviour measures and L2

What a model *does*, measured so that a 50 MB double and its 12 GB original are comparable
(`doubler stats` collects it by default, `--no-behaviour` skips it; `calibrate/behaviour.py`):

| Model | Measure | How |
|---|---|---|
| diffusion pipeline | settle | per step, distance of the latents to the last step's, divided by that distance after the first step (8 steps) |
| | cfg | relative move of the final latents when guidance drops from the default to 1 |
| | variety | mean distance between the final latents of three seeds of one prompt, relative to their norm |
| | prompt | the same across prompts (one seed), divided by variety: how much the prompt matters |
| | agreement | cosine between the original's and the double's *prompt effects*: each prompt's final latents, pooled to 8x8, minus their mean over the prompts. The prompts share a seed, so the initial noise, which random weights keep, cancels |
| language model | perplexity | per-token NLL of four fixed sentences |
| | agreement | share of positions where the next-token argmax matches the original's |
| | length | tokens until EOS of greedy answers to the prompts (chat template, 128 at most) |
| encoder | similarity | correlation between the original's and the double's cosine matrices of the outputs for 8 texts and/or 8 pictures |

The report shows them for every double whose statistics include a behaviour run: as INFO for
L0 and L1 (random weights: the baseline L2 has to beat), PASS / WARN / FAIL for L2 (for a
pipeline, see "What L2 means for a pipeline" below). On a
synthetic FLUX.1 original, an L1 double's prompt agreement is -0.01 (random), while its CFG
response (1.12x), seed spread (1.06x) and prompt spread (0.93x) are close to the original's:
those follow from the scales L1 calibrates, agreement does not.

### L2: inherited weights and distillation (implemented)

`make(folder, level="L2", ...)`, with `folder` holding the original's weights.

**1. Inheritance** (`inherit.py`). The planner keeps head sizes at L2 (`r = 0`), so RoPE and
attention scaling stay whole, and every parameter of the double is a slice of the original's:

- *depth*: the double's layer `j` is the original's layer `sel[j]`: the first and the last,
  then the layers that change the residual stream's RMS more than 2x in the original's
  statistics (each block's `|log2(rms_out / rms_in)|`), then evenly spaced ones. Qwen3 0.6B's
  third layer multiplies the stream's RMS by 160 (its massive activation): 4 of its 28 layers
  are `[0, 2, 14, 27]`, not `[0, 9, 18, 27]`. Stacks a pipeline reads by index keep their
  leading layers; a UNet block's single resnet is its first (the one that changes channels);
- *width*: a dimension of original size `n` and double size `n'` keeps `{s·w + j : s < n/w,
  j < w'}` for the width pair `(w, w')` of a config field it is made of. This one rule covers a
  plain width (leading channels), fused weights (q, k, v: the leading channels of each part;
  FLUX.2's fused attention + SwiGLU projection, 9w, whose output projection reads 4w: the MLP
  neurons the gate, the up and the down projection keep are the same) and whole heads (`heads ×
  head size` is a pair of its own);
- *wired widths*, which the planner derives from other components (`terms` in plan.json:
  SDXL's 2048 = 768 + 1280 of two text encoders, FLUX.2's 7680 = three layers of a 2560-wide
  encoder), are cut part by part, so the channels the double's text encoders still produce are
  the ones its denoiser reads.

An L2 double planned at the original's own size is the original, bit for bit (a test, for a
language model and a UNet).

Of L1's calibration only the VAE's part follows (latent affine, decoder scale: latent channels
are not cut, so the original's latent statistics still apply); the blocks keep their inherited
scales, since L1's factors match full-width statistics, which a subset of channels does not
have (on Qwen3 they made the double worse). The report shows an L2 double's
activation and output scales, as warnings at most; its verdict is behaviour.

**2. Distillation** (`distil.py`, `distil_steps`, 300 by default). The original runs on inputs
it produces itself; each component of the double learns its counterpart's outputs:

- pipelines: the original generates images for 32 prompts (8 steps), every call each component
  receives is recorded on the CPU (text encoders' token ids; the denoiser's latents, timesteps
  and text conditioning, along the original's own trajectories) and replayed to both; the
  double's denoiser gets the conditioning cut to its encoders' channels;
- language models: sequences sampled from the original, next-token KL divergence;
- encoders: procedural pictures (shifted, flipped, recoloured) and prompts.

The loss sums, over output tensors and the hidden states of the kept layers (the double's
layer `j` against the original's `sel[j]`, on the kept channels), the squared error relative to
each channel's mean square in the original (floored at 1 % of the median channel's; KL for
logits). Language models' residual streams carry a few huge, nearly constant channels (max
|x| ~ 16,000 in Qwen3 4B, FLUX.2's text encoder): against one global variance they were all the
loss saw, and FLUX.2's first L2 double ignored its prompt (prompt spread 0.002 of the
original's); against their own variance, which is tiny, they dominate as well. AdamW,
learning rate 3e-4 with warm-up and cosine decay.

**UNets drop whole heads.** L0/L1 narrow a UNet's channels and keep its head count (SD 1.5's
`attention_head_dim` is a count, 8 per level), which at L2 cut every inherited head into pieces:
the double's 8 heads of 8 channels each took parts of the original's 40-channel heads, and its
attention patterns meant nothing. At L2 a UNet keeps fewer heads of the original's size per
level and, where the levels allow one count, the original's GroupNorm groups whole (SD 1.5 at
300 MB: 2 heads per level, [80, 160, 320, 320] channels, 8 of its 32 groups of 10, 20 and 40
channels; SDXL: [1, 2, 4] heads of 64), so the leading channels it inherits are whole heads and
whole groups.

**Blocks too.** A denoiser's blocks (a UNet's levels; a transformer's kept blocks against the
original's `sel[j]`) are compared as well, on the double's channels, with their own prompt
contrast: the output alone is a long way from cross-attention.

**Prompt contrast.** What a prompt changes is a small part of a denoiser's output and of a text
encoder's: the noise prediction can be matched to a relative error of 0.28 while that part is
lost entirely, and then the double ignores its prompt (the second Kaggle run: SD 1.5, SDXL
and FLUX.2 [klein] L2 doubles with prompt spreads of 0.02x, 0.00x and 0.00x of the
original's). So each step also replays the call with another prompt's text conditioning on the
same latents and timestep (a denoiser) or another prompt (a text encoder), and the loss adds,
weighted 3 (`distil_contrast`), the error of the double's difference between the two outputs
relative to the original's difference. On a synthetic SD 1.5 (its L2 double at 8 MB):

| Distillation | Prompt agreement | Prompt spread | CFG response |
|---|---|---|---|
| no contrast, 80 steps | -0.12 | 0.06x | 0.18x |
| contrast 1, 80 steps | 0.11 | 0.18x | 0.69x |
| contrast 3, 80 steps | 0.22 | 0.19x | 0.73x |
| contrast 1, 240 steps | 0.34 | 0.44x | 0.93x |
| contrast 3, 240 steps | 0.45 | 0.47x | 0.97x |

**First results** (a 4-layer Qwen3 trained on a small corpus here, its doubles with 2 layers):

| Double | Perplexity on the behaviour sentences | Next token agrees with the original's |
|---|---|---|
| original | 2.59 | 100 % |
| L1 (random weights, calibrated) | 306,000 | 0 % |
| L2, inherited, no distillation | 14.9 | 44 % |
| L2, inherited + 150 distillation steps | 4.72 | 80 % |

With 0.3.0.dev2's layer choice, loss and no calibration, the same kind of double of a
smaller trained Qwen3 (original perplexity 10.5) reaches 48.9 inherited and 19.2 after 150
steps (25 % and 52 % agreement), as with 0.3.0.dev1 (54.8 and 18.3): that model has no massive
activations or huge channels for the changes to matter.

**On real originals** (Kaggle T4, 2026-12-04, doubler 0.3.0.dev1; 300 MB, 4 layers per
stack, 300 steps): DINOv2-base's L2 double reproduces the similarity structure of its outputs
at 0.95 (L1 0.35, L0 0.41); Qwen3 0.6B's reached perplexity 490 (original 14.9) and 15 %
next-token agreement, and FLUX.2 [klein]'s ignored its prompt; SD 1.5, SDXL and CLIP stopped
before distillation (a variant-only download, a list of texts too short). Those runs led to the
layer choice from statistics, the loss above and no calibration (0.3.0.dev2). With them (second
run, 0.3.0.dev2): DINOv2 0.98; CLIP ViT-L/14 0.86 for pictures and 0.51 for texts (L1 0.67 and
0.17); Qwen3 0.6B perplexity 211 and 26 % agreement (from 490 and 15 %); the three diffusion
pipelines distilled to low errors (SD 1.5: text encoder 0.23, UNet 0.28) and still ignored their
prompts, which led to the prompt contrast (0.3.0.dev3). With it (third run, SD 1.5 and SDXL,
600 steps) the text encoders learned what prompts change (contrast error 0.86 -> 0.14 and
0.81 -> 0.09) and the UNets did not (1.08 -> 0.98, 1.07 -> 1.00: their output did not move with
the prompt); prompt spread stayed at 0.02x and 0.01x. That led to whole heads and the blocks'
loss (0.3.0.dev4).

**A trained test bed for pipelines.** The synthetic pipelines above have random weights: their
prompt effects are noise, and a double can only agree with noise. `tests/synthetic.trained_sd`
trains an SD-shaped pipeline (104 MB) to draw coloured shapes on coloured backgrounds from
prompts such as "a red circle on a blue background" (DDPM, 1500 steps, 10 % empty prompts for
classifier-free guidance). Its prompt spread is 0.66 and its CFG response 0.89. Its doubles
(prompt agreement: cosine of what each prompt changes in the pooled final latents, the
double's against the original's; spreads relative to the original's):

| Double | Prompt agreement | Prompt spread | CFG response |
|---|---|---|---|
| L1 (random weights, calibrated) | -0.07 | 2.75x | — |
| L2 87 MB (UNet 4 of 8 heads, text encoder whole), inherited | -0.15 | 0.85x | 0.78x |
| the same, stage 1 (300 steps) | 0.00 | 0.37x | 0.81x |
| the same, + stage 2 (300 steps, lr 1e-4) | 0.07 | 0.43x | 0.84x |
| the same, + stage 2 (600 steps, lr 3e-4) | 0.08 | 0.48x | 0.85x |
| L2 33 MB (UNet 1 head per level, text encoder 128 wide), inherited | -0.09 | 0.06x | 0.24x |
| the same, stage 1 (300 steps) | -0.06 | 0.09x | 0.32x |

An L2 double distilled without cutting (the original's size) stays at 1.00 / 1.00x / 1.00x, so
the losses come from the cut, not from the training. Halving the UNet's heads keeps a prompt
response of about the original's size that points elsewhere; cutting the text encoder as well
loses the response. Stage 1 lowers the double's errors and, here, its prompt spread.

**Stage 2** (`refine`, `doubler.api.refine`): stage 1 trains the denoiser on the original's
text conditioning cut to the double's channels; in use it gets its own text encoders' output.
Stage 2 runs the double's whole pipeline, records its denoiser's calls and pairs them in order
with the original's (same prompts, seeds and steps); the target is the original's denoiser on
the double's latents and timestep with the original's conditioning. Only the denoiser learns
(outputs, blocks, prompt contrast). The Kaggle notebooks run it when stage 1 leaves prompt
agreement under 0.2 or prompt spread under 0.25x (`distil.needs_refining`, `L2_REFINE = "auto"`)
and report both stages. On the test bed it helps a little (table above); the prompt agreement
stays far from the original's.

**Prompts the original knows, and more steps.** The table above distils and measures with
doubler's generic prompts ("a lighthouse on a rocky coast..."), which the shapes model never
saw: its response to them is idiosyncratic. With its own kind of prompts (20 shape prompts for
distillation, 4 others for the behaviour measures; the original's prompt spread on these is
0.81; `make(distil_prompts=[...])`):

| Double | Prompt agreement | Prompt spread | CFG response |
|---|---|---|---|
| L2 87 MB, inherited | -0.07 | 0.54x | 0.76x |
| the same, stage 1 (300 steps) | 0.19 | 0.13x | 0.81x |
| the same, stage 1 (3000 steps) | **0.46** | 0.65x | 0.84x |
| the same, + stage 2 (600 steps) | **0.44** | **1.07x** | **0.94x** |
| L2 33 MB, stage 1 (3000 steps) | 0.21 | 0.08x | 0.19x |
| the same, + stage 2 (600 steps) | 0.20 | 0.11x | 0.29x |

Steps matter most: 300 steps lower the errors and the prompt spread with them, 3000 recover
both, and stage 2 then brings the spread and CFG response back to the original's. Width matters
next: at an eighth of the UNet's width and half the text encoder's, 3000 steps and stage 2 leave
the double nearly deaf to its prompts. A loss on the guidance direction (conditioned minus
unconditioned output of each guidance call, weighted as the contrast) was tried at 33 MB: its
error fell from 1.03 to 0.23 on the training calls and the double's CFG response stayed at
0.13x; at 87 MB and 300 steps it lowered the CFG response from 0.81x to 0.29x. It was dropped.

**Fourth Kaggle run** (0.3.0.dev5, 2026-12-05; 300 MB at float16: SD 1.5's UNet at a quarter of
its width, 2 heads of 8 per level, text encoder 256 of 768 wide, 4 of 12 layers; SDXL's UNet at
a fifth; 600 steps, then stage 2 for 600). The UNets barely learned (stage 1 loss 5.0 -> 3.7,
prompt contrast 0.99 -> 0.90 and 1.00 -> 0.88), the text encoders did (contrast 0.87 -> 0.25,
0.81 -> 0.09, 0.84 -> 0.14). Stage 2 helped a little:

| Double | Prompt agreement | Prompt spread | CFG response |
|---|---|---|---|
| SD 1.5, stage 1 | 0.11 | 0.05x | 0.07x |
| SD 1.5, + stage 2 | 0.09 | 0.09x | 0.11x |
| SDXL, stage 1 | -0.05 | 0.02x | 0.03x |
| SDXL, + stage 2 | 0.04 | 0.12x | 0.08x |

This is the 33 MB row of the test bed: too narrow and too few steps. For scale, BK-SDM (Kim et
al., 2023, arXiv:2305.15798) removes residual and attention blocks from SD 1.x's UNet but keeps
its width; its smallest model, BK-SDM-Tiny, keeps 0.50 B of the 1.04 B parameters and is
distilled on 0.22 M image-text pairs on one A100. A quarter-width UNet keeps about 1/16 of its
parameters. The next run uses 800 MB (SD 1.5's UNet at half its
width, SDXL's at 2/5 with its text encoders whole or nearly) and 3000 steps.

**How a UNet double starts** (0.3.0.dev7). Three changes to where an L2 UNet's weights come
from, compared on the trained shapes test bed and, with `notebooks/doubler_kaggle_l2_init.ipynb`,
on SD 1.5.

- *Skip connections, fixed.* An up-block resnet reads its hidden state and a skip from the down
  path side by side (SD 1.5: 1920 = 1280 + 640). Doubler cut that input as one width: its
  leading channels, or equal parts. At reduced width 7 of SD 1.5's 12 up resnets read the
  original channels of the wrong tensor (`inherit.concat_parts` now cuts each part as its own
  width; `l2_init="first-unaligned"` rebuilds the old way for comparison).
- *Heads chosen by importance* (`l2_init="importance"`, `importance.py`). Every width keeps one
  set of channels shared by all its tensors; the units of choice are heads (SD 1.5: 8 per
  width, of 40, 80, 160 channels). Each head is scored on the original: what makes its channels
  is zeroed, and the change of the noise prediction and of the prompt's effect on 24 recorded
  calls is measured (LAPTOP-Diff's one-shot output loss, applied to heads). The most important
  half is kept.
- *Dropped heads folded in* (`l2_init="fold"`). Each dropped head is merged into the kept head
  whose weights are most like it, channel by channel: made channels averaged, read channels
  added, attention queries added (`inherit._merge`; exact for duplicated channels, tested).

Test bed, its own kind of prompts (as above); agreement / spread / CFG:

| Start | 87 MB, step 0 | 87 MB, 1000 steps (first loss) | 33 MB, step 0 | 33 MB, 1000 steps |
|---|---|---|---|---|
| first-unaligned (before) | -0.07 / 0.54x / 0.76x | 0.39 / 0.29x / 0.77x (6.95) | -0.05 / 0.06x / 0.24x | 0.02 / 0.07x / 0.31x |
| first (skips fixed) | 0.02 / 0.57x / 0.86x | **0.42** / 0.35x / 0.71x (6.62) | -0.03 / 0.08x / 0.33x | **0.18** / 0.09x / 0.48x |
| importance | 0.01 / 0.48x / 0.90x | 0.31 / 0.31x / 0.73x (**5.32**) | 0.04 / 0.07x / 0.22x | 0.01 / 0.06x / 0.14x |
| fold | 0.05 / **0.64x / 0.96x** | 0.40 / 0.35x / 0.76x (6.83) | -0.00 / **0.29x / 0.60x** | 0.02 / 0.10x / **0.57x** |

The skip fix helps, most at the narrow width (agreement 0.02 -> 0.18 after 1000 steps).
Choosing heads by importance lowers the starting error (5.32 against 6.62) and does not carry
over: after 1000 steps it is the worst start. Folding gives the best step-0 prompt spread and
CFG response, keeps the best CFG response after training at 33 MB, and does not raise the prompt
agreement. On this test bed, with 8 heads per width and 4 test prompts, the measures are noisy;
the SD 1.5 notebook asks the same question with a real model. Neither selection is the default.

On SD 1.5 (fifth and sixth Kaggle runs, 2026-12-06, 800 MB: the UNet at half its width, the
text encoder 512 of 768 wide, 4 of 12 layers), agreement / spread / CFG and the UNet's loss:

| Start | Step 0 | Step 0 loss | 1000 steps | last loss |
|---|---|---|---|---|
| first-unaligned (before) | -0.03 / 0.06x / 0.11x | 5.22 | **0.18** / 0.09x / 0.09x | 3.51 |
| first (skips fixed) | -0.06 / 0.07x / 0.13x | **4.09** | 0.15 / 0.08x / 0.08x | 3.49 |
| importance | 0.00 / 0.13x / 0.22x | 4.18 | 0.15 / 0.08x / 0.09x | 3.49 |
| fold | -0.01 / **0.25x / 0.39x** | 4.48 | 0.13 / 0.07x / 0.07x | 3.57 |
| first-unaligned, 3000 steps (run 5) | | | 0.16 / 0.16x / 0.13x | 3.06 |
| the same + stage 2 | | | 0.09 / 0.09x / 0.08x | |

- The skip fix lowers the starting error by a fifth (5.22 -> 4.09); after 1000 steps the four
  starts end within 0.05 of each other in agreement and at the same loss.
- Every start's prompt response points nowhere at step 0 (agreement -0.06 to 0.00). Folding's
  larger spread and CFG response are a larger response in the wrong direction; distillation
  shrinks it (0.25x -> 0.07x), as the loss should, and builds the right one slowly.
- One head removed from the original, at one width, moves its output by about as much as the
  output itself (scores 2.9 to 6.1, `selection.json`): every tensor of a width shares the
  channels, so a head's channels are also an eighth of the residual stream at every block of
  that width. Every head is critical, and choosing among them changes little.
- The UNet learns slowly: its prompt contrast error falls from 0.91 to 0.86 in 1000 steps (0.77
  after 3000), while the text encoder's falls from 0.86 to 0.11. Stage 2 lowered every measure
  on both SD 1.5 and SDXL (run 5); it should not run without checking that it helped.

So the start is not what holds the UNet back; the training is.

**The loss, part by part** (0.3.0.dev8: `distillation.json` keeps each part's first and last
value, `terms_first`, `terms_last`). On the test bed at 87 MB, 1000 steps:

| Loss | output | blocks | prompt contrast, output | prompt contrast, blocks | agreement / spread / CFG |
|---|---|---|---|---|---|
| all parts (default) | 1.12 -> 0.12 | 1.18 -> 0.17 | 1.07 -> **0.66** | 1.48 -> 0.17 | **0.42** / 0.35x / 0.71x |
| no block features | 1.12 -> 0.25 | | 1.07 -> 0.58 | | 0.35 / 0.13x / 0.90x |
| no block features, contrast x10 | 1.12 -> 0.47 | | 1.07 -> 0.58 | | 0.31 / 0.10x / 0.94x |

What the prompt changes in the output is the part learned slowest. Weighting it ten times as
much, or leaving the block features out so that it is not averaged with a dozen block terms,
does not make it learn faster, and the block features help the agreement: they stay.
`notebooks/doubler_kaggle_l2_long.ipynb` asks whether SD 1.5's half-width UNet gets there with
more steps: 15000, with the double saved and reported at 1000, 3000, 6000, 10000 and 15000
(`make(distil_checkpoints=...)`; `distil_steps={"unet": 15000, "*": 1000}`).

**The learning curve** (seventh Kaggle run, 2026-12-07; SD 1.5 at 800 MB, the text encoder
1000 steps, the UNet 15000, cosine learning rate from 3e-4 to 0; 2.8 hours on a T4):

| UNet step | output error | prompt contrast, output | prompt contrast, blocks | agreement | spread | CFG |
|---|---|---|---|---|---|---|
| 1000 | 0.23 | 0.99 | 0.91 | 0.12 | 0.13x | 0.11x |
| 3000 | 0.16 | 0.97 | 0.83 | 0.07 | 0.10x | 0.09x |
| 6000 | 0.08 | 0.82 | 0.74 | 0.12 | 0.29x | 0.24x |
| 10000 | 0.06 | 0.62 | 0.63 | 0.11 | 0.32x | 0.32x |
| 15000 | 0.03 | 0.57 | 0.64 | 0.10 | 0.42x | 0.48x |

Its agreement column compared different starting noise (section 5b, the float16 diagnosis) and
is void; the rerun below replaces it.

**The learning curve from matched noise** (Kaggle, 2026-12-11, 0.3.1.dev12,
`doubler_kaggle_l2_rerun.ipynb`; the same recipe, 2.8 hours on a T4). Agreement is the first
seed's: the report ran 3 seeds but gave only the first until 0.3.1.dev14, and the checkpoints'
weights were not kept, so the double's mean over seeds is not known. "Predicted" is the first
seed's agreement that noise of the checkpoint's per-call errors (on its training calls) leaves in
the SD 1.5 floor at 256 px (floor matrix: 0.73, 0.65 and 0.20 at output errors 0.06 %, 0.55 % and
6.2 %), interpolated in log error by output / prompt contrast / guidance error; ">" marks an error
beyond the floor's largest, where its last row is shown:

| UNet step | output | prompt contrast | guidance | agreement | predicted | spread | CFG |
|---|---|---|---|---|---|---|---|
| 1000 | 0.21 | 0.99 | 1.00 | 0.06 | 0.20> / 0.20 / 0.20 | 0.09x | 0.08x |
| 3000 | 0.15 | 0.96 | 1.00 | 0.13 | 0.20> / 0.21 / 0.20 | 0.16x | 0.14x |
| 6000 | 0.08 | 0.81 | 0.97 | 0.12 | 0.20> / 0.25 / 0.21 | 0.28x | 0.25x |
| 10000 | 0.06 | 0.64 | 0.94 | 0.33 | 0.21 / 0.31 / 0.22 | 0.53x | 0.57x |
| 15000 | 0.03 | 0.57 | 0.74 | 0.33 | 0.31 / 0.34 / 0.28 | 0.61x | 0.64x |

Training repeats itself: every loss part matches the first run's to 0.02. Measured from one
noise, the double does learn where its prompts move the picture, in part: agreement stays near
0.1 to 6000 steps, then rises to 0.33 at 10000 and stays there as the learning rate falls to
zero (output error 6 % to 3 %, guidance error 0.94 to 0.74 in that span). At 15000 steps it
sits on the noise curve: noise of its per-call errors leaves 0.28 to 0.34, it has 0.33. Up to
6000 steps its errors are beyond what the floor measured. One seed's agreement scatters (the
floor's three seeds at 256 px span 0.07 to 0.20 at noise 0.1), so "on the curve" is all these
numbers carry. Drift's larger errors on the double's own latents (20 % at 15000, the first run)
predict less than it reaches; agreement seems to follow the errors on the original's path more
than on its own.

**The double at 512 px** (Kaggle, 2026-12-11, 0.3.1.dev13, `doubler_kaggle_l2_512.ipynb`, 4.2
hours; the same double and recipe with its statistics, recorded calls and behaviour at 512 px,
6000 UNet steps; agreement the first seed's). The run measured the 512 px floor again: it
repeats the floor matrix's to the last digit (output 0.03 %, 0.25 %, 3.4 % at noise 0.01, 0.03,
0.1; agreement 0.98, 0.91, 0.79).

| UNet step | output | prompt contrast | guidance | agreement | spread | CFG |
|---|---|---|---|---|---|---|
| 1000 | 0.19 | 0.99 | 1.00 | 0.08 | 0.15x | 0.17x |
| 3000 | 0.13 | 0.98 | 1.05 | 0.25 | 0.35x | 0.34x |
| 6000 | 0.06 | 0.75 | 0.96 | 0.42 | 0.44x | 0.48x |

At the same step and about the same per-call errors the 512 px double keeps far more than the
256 px one (6000 steps: 0.42 against 0.12, output error 6.3 % against 7.7 %), as the floor
suggests: the same noise costs SD 1.5 far less at its trained size. Whether the double sits on
the 512 px curve is not known yet: its errors are above the largest the floor has measured
(`doubler_kaggle_floor_512_wide.ipynb` extends it).

**FLUX.2 [klein]'s floor with seeds** (Kaggle, 2026-12-11, 0.3.1.dev13, from
`doubler_kaggle_l2_flux2.ipynb`; 256 px, agreement of the first seed and mean over 3):
noise 0.01, 0.03, 0.1, 0.3 give per-call output error 0.15 %, 0.81 %, 6.8 %, 48 % and agreement
0.997 (0.995), 0.985 (0.986), 0.92 (0.87), 0.46 (0.50). At 6 to 7 % per call SD 1.5 at 256 px
keeps 0.20 (mean 0.12) and FLUX.2 [klein] 0.92 (0.87); the first seed's agreement falls
to 0.5 at about 1.2 % per call in SD 1.5 at 256 px and about 41 % in FLUX.2 [klein] (log-linear
between the floor's rows), some 30 times the error. Its L2 double ran out of GPU memory when the text
encoder's training began (the original's transformer, left on the GPU by model offload, beside
its text encoder); 0.3.1.dev14 makes room before each component trains.

Per call the double keeps learning: its output error falls to 3 %, its error on what a prompt
changes from 0.99 to 0.57 and still falling when the learning rate reached zero; its prompt
spread and CFG response grow fourfold. Its prompt agreement does not move (but see below: it was
measured from other starting noise than the original's). The prompt's effect
is a small part of each prediction, classifier-free guidance multiplies it by 7.5 and the sampler
compounds it over 8 PNDM steps (the original's own trajectory at 256 px oscillates: distance to
its end 0.85 at step 5, 0.81 at step 7), so a few per cent per call may be far too much.

**The noise floor** (`doubler.floor.noise_floor`, 0.3.0.dev9) asks the original: its denoiser's
weights get Gaussian noise of a given size relative to each tensor's spread, and for each size
it reports the per-call errors on the distillation loss's scale (`output`, `contrast output`,
and `guidance`: the error on the conditioned-minus-unconditioned output that guidance scales)
and the behaviour of the noisy original against the clean one. The trained shapes test bed:

| Noise | output | prompt contrast | guidance | agreement | spread | CFG |
|---|---|---|---|---|---|---|
| 0.003 | 0.000 | 0.000 | 0.001 | 1.00 | 1.01x | 1.01x |
| 0.01 | 0.000 | 0.003 | 0.012 | 0.99 | 1.00x | 0.99x |
| 0.03 | 0.005 | 0.029 | 0.13 | 0.91 | 1.06x | 1.06x |
| 0.1 | 0.048 | 0.41 | 1.85 | 0.41 | 1.05x | 1.06x |
| 0.3 | 0.49 | 5.4 | 47 | 0.20 | 1.48x | 0.97x |

The guidance direction is the fragile part: at 5 % output error its error is 1.85, four times
the prompt contrast's.

SD 1.5 and SDXL (eighth Kaggle run, 2026-12-07, an interactive session; 256 px, 8 PNDM steps
for SD 1.5):

| Noise | SD 1.5: output / contrast / guidance | agreement | SDXL: output / contrast / guidance | agreement |
|---|---|---|---|---|
| 0.003 | 0.00006 / 0.0015 / 0.002 | 0.87 | 0.00004 / 0.011 / 0.003 | 0.97 |
| 0.01 | 0.0006 / 0.018 / 0.022 | 0.78 | 0.0005 / 0.020 / 0.016 | 0.82 |
| 0.03 | 0.0057 / 0.14 / 0.21 | 0.63 | 0.0040 / 0.11 / 0.12 | 0.69 |
| 0.1 | 0.066 / 0.95 / 0.94 | 0.43 | 0.045 / 0.60 / 0.82 | 0.19 |
| 0.3 | 0.52 / 3.2 / 3.6 | 0.03 | 0.26 / 2.4 / 2.2 | -0.07 |

Agreement is a sensitive measure: errors far below anything a double reaches already cost a
tenth of it (SD 1.5: 0.87 at 0.006 % output error), and it falls slowly over two decades of
error before it collapses. The 15000-step double of SD 1.5 (output 0.03, contrast 0.57 in
training) sits between the 0.03 and 0.1 rows, where noise of the same size leaves agreement
0.43 to 0.63 (one seed; the floor matrix has 0.65 and 0.20 for its first seed, 0.63 and 0.12 over 3). Its first report gave
0.10, from other starting noise than the original's (the float16 diagnosis); measured from one
noise, it has 0.33 (the learning curve from matched noise, above), on the noise curve. Drift
(below) finds its errors 4.5 % per call on the original's latents and 20 % on its own.

**FLUX.2 [klein] 4B** (tenth Kaggle run, 2026-12-09; bfloat16 with model offload on a T4, 54
minutes for the floor; 256 px, flow-matching Euler): the pipeline makes no unconditioned calls
(the guidance column stays empty), so there is no guidance scale to multiply an error.

| Noise | output | prompt contrast | agreement | spread |
|---|---|---|---|---|
| 0.003 | 0.0006 | 0.055 | 1.00 | 1.00x |
| 0.01 | 0.0014 | 0.082 | 1.00 | 1.00x |
| 0.03 | 0.0074 | 0.23 | 0.98 | 1.00x |
| 0.1 | 0.066 | 0.75 | 0.91 | 0.98x |
| 0.3 | 0.47 | 1.98 | 0.59 | 0.79x |

At the same per-call output error the three pipelines keep, as prompt agreement:

| Output error per call | SD 1.5 | SDXL | FLUX.2 [klein] |
|---|---|---|---|
| ~0.6 % | 0.63 | 0.69 | **0.98** |
| ~6.6 % | 0.43 | 0.19 | **0.91** |
| ~50 % | 0.03 | -0.07 | **0.59** |

Without classifier-free guidance, where a prompt moves the picture survives errors ten times
larger. This is the mechanism behind SD's L2 doubles losing it (they reached 4.5 % per call on
the original's latents, where FLUX.2 [klein]'s own noise keeps 0.91), and the reason to expect
more of an L2 double of a guidance-distilled transformer.

**FLUX.3 [klein] and its base** (Kaggle, 2026-12-10, 0.3.1.dev6; bfloat16 with a
ComponentsManager offloading on a T4, 256 px, 8 steps; 36 and 47 minutes for the floors). One
architecture (the 5.6B `Flux3Transformer2DModel`, the Qwen3-VL-4B encoder), two trainings: the
distilled model makes one call per step and no guidance, the base runs a `ClassifierFreeGuidance`
guider at 3.5.

| Noise | distilled: output / contrast | agreement | base: output | agreement |
|---|---|---|---|---|
| 0.003 | 0.00018 / 0.026 | 1.00 | 0.00008 | 1.00 |
| 0.01 | 0.00068 / 0.036 | 0.99 | 0.00022 | 0.99 |
| 0.03 | 0.0045 / 0.11 | 0.98 | 0.00099 | 0.99 |
| 0.1 | 0.046 / 0.70 | 0.93 | 0.0094 | 0.91 |
| 0.3 | 0.37 / 6.5 | 0.31 | 0.11 | 0.61 |

At the same per-call output error (interpolated on a log scale between rows):

| Output error per call | SD 1.5 | SDXL | FLUX.2 [klein] | FLUX.3 [klein] | FLUX.3 [klein] base |
|---|---|---|---|---|---|
| ~0.6 % | 0.63 | 0.69 | 0.98 | 0.98 | 0.92 |
| ~6.6 % | 0.43 | 0.19 | 0.91 | 0.83 | 0.67 |

Guidance costs behaviour within one architecture: at 6.6 % per call the guided base keeps 0.67
of its agreement, the distilled model 0.83. The cost is far smaller than SD's (0.43, 0.19), so
guidance at 3.5 does not explain all of the UNets' fragility; their scales (7.5 and 5.0) amplify
more, and the architecture and its training may account for the rest. Per weight-noise size the
base is the more robust one (0.61 against 0.31 at 0.3): its per-call error is four to five times
smaller for the same noise. For a double, judged per call, the distilled model is the easier
original; for a quantization, which sets the size of the weight error, the base holds up as
well or better.

Two measurements are missing for the base, and its contrast column is left out. Its guider
runs the conditioned and the unconditioned pass as two transformer calls (conditioned first,
then the empty prompt's, the same for every prompt), while 0.3.1.dev6 found guidance only in a
call whose batch holds the latents twice (`distil._guided`, as SD's pipelines call their
UNets): the guidance column stayed empty. The modular pipeline's `__call__` has no
`guidance_scale` or step callback, so the behaviour has no CFG response and no settle curve
for either model. And the prompt contrast swapped in the next sampled call's conditioning,
which for the base was as often the empty prompt as another prompt: its contrast column mixes
the prompt contrast with the guidance direction, and does not compare with the distilled
model's (its floor of about 0.1 at the smallest noise is not explained).

0.3.1.dev7 measures them: `distil.guidance_pairs` pairs a guider's calls (consecutive, same
latents and timestep, other conditioning; the unconditioned one is the conditioning that
recurs across pairs), the floor samples pairs whole and measures guidance on them, the prompt
contrast pairs conditioned calls only, and the clean row is the clean original measured against
itself rather than set to zero. A modular pipeline's behaviour takes its settle curve from the
scheduler's steps and its CFG response from the guider's scale.
`doubler_kaggle_floor_flux3_base.ipynb` reruns the base.

**The base again, with its guidance error** (Kaggle, 2026-12-10, 0.3.1.dev7, 75 minutes; 12
guider pairs among the 24 sampled calls). The clean original against itself: 0 on every
per-call error, and the behaviour repeats the first run's to the last digit, so the floor is
deterministic on this setup.

| Noise | output | prompt contrast | guidance | agreement | spread | CFG |
|---|---|---|---|---|---|---|
| 0.003 | 0.00009 | 0.036 | 0.045 | 1.00 | 1.00x | 1.00x |
| 0.01 | 0.00025 | 0.055 | 0.071 | 0.99 | 1.00x | 1.00x |
| 0.03 | 0.0011 | 0.098 | 0.11 | 0.99 | 1.00x | 1.00x |
| 0.1 | 0.010 | 0.28 | 0.33 | 0.91 | 1.03x | 1.02x |
| 0.3 | 0.12 | 2.3 | 2.4 | 0.61 | 0.85x | 0.68x |

Its CFG response is 0.94 (dropping guidance from 3.5 to 1 moves the final latents by 94 % of
their spread), its settle curve 1.00, 0.97, 0.94, 0.89, 0.82, 0.71, 0.50, 0 over 8 steps. The
prompt contrast, now on conditioned calls only, has a floor near 0.03 like the distilled
model's (0.026): it no longer differs between the two.

At the same guidance error (interpolated on a log scale):

| Guidance error | SD 1.5 | SDXL | FLUX.3 [klein] base |
|---|---|---|---|
| 0.12 | 0.67 | 0.69 | 0.98 |
| 0.3 | 0.58 | 0.45 | 0.91 |
| 0.9 | 0.44 | 0.17 | 0.76 |
| 2.2 | 0.18 | -0.07 | 0.62 |

The guidance direction is as fragile in the base as in the UNets, or more: at noise 0.1 its
error is 32 times the output error (SD 1.5: 14, SDXL: 18). But the same guidance error costs
the base far less behaviour, and its lower scale does not account for it: SD 1.5's guidance
error of 0.21 at 7.5, scaled to 3.5 (4.6 times the squared error, 0.97), leaves the base about
0.75 of its agreement against SD's 0.63, and SD 1.5 loses 0.13 of its agreement (0.87) already
at 0.002. The UNet pipelines carry any error further: how their sampler (PNDM, 8 steps, an
epsilon prediction) and their UNet turn an error into a different picture, more than the
guidance scale. They also ran at 256 px, a half and a quarter of the sizes they were trained
at, where the transformers sit closer to theirs; a floor of SD 1.5 at 512 px would separate
the two.

**Against published work.** Imran (NeurIPS 2026 AXIOM workshop, "Why classifier-free guidance
is fragile under quantization") writes a guided prediction's error as the unconditioned pass's
error plus the scale times the difference of the two passes' errors: error the passes share goes
through once, error they disagree on is multiplied. Under 4-bit SVDQuant (W4A4) the passes' errors
are poorly aligned on SDXL, PixArt-Σ and SANA-1.6B (cosine 0.40 to 0.52) though their outputs
agree almost perfectly, so the guided error is 4.0 to 4.9 times the unconditioned one at the
models' default scales, and the errors disagree 17 to 82 times more than the outputs ("pollution",
SDXL the most). Noise injected only where the passes disagree does 3.4 to 6.7 times the LPIPS
damage of the same noise in both. That is the mechanism behind doubler's guidance column: the
passes' outputs differ little, so the relative guidance error is large. The paper measures guided
models only, at 1024 px and 20 steps, by LPIPS, ImageReward and CLIP (ImageReward barely moves
where LPIPS rises), not prompt agreement, flow transformers or a guidance-distilled model. From
0.3.1.dev8 the floor reports its three measures (`error alignment`, `amplification`, `pollution`)
for every guided pair, and takes weight formats as levels (fp16, bf16 and GGUF's Q8_0, Q5_0 and
Q4_0, rounded as llama.cpp does), so that quantized weights and Gaussian noise land on one scale;
`doubler_kaggle_floor_matrix.ipynb` runs SD 1.5 at 256 and 512 px, at 512x768 and 768x512
(landscape and portrait, off its square training shape at about the pixels of 640 px square),
with PNDM and Euler, in float32 and float16, with those formats, and FLUX.2 [klein] with the
formats.

**The floor matrix** (Kaggle, 2026-12-11, 0.3.1.dev9, 2 h 17 min; agreement over 3 seeds, its
mean given). One model under one condition at a time, weight formats on the same scale as noise.

| SD 1.5 | noise 0.01 | 0.03 | 0.1 | bf16 | Q8_0 | Q4_0 |
|---|---|---|---|---|---|---|
| 256 px, PNDM | 0.78 | 0.63 | 0.12 | 0.93 | 0.86 | 0.26 |
| 512 px, PNDM | 0.96 | 0.87 | 0.70 | 0.99 | 0.97 | 0.78 |
| 512 px, Euler | 1.00 | 0.97 | 0.80 | | | |
| 512x768 (landscape) | 0.98 | 0.92 | 0.68 | | | 0.81 |
| 768x512 (portrait) | 0.98 | 0.90 | 0.67 | | | 0.80 |
| 512 px, float16 compute | | 0.86 | | | | |

FLUX.2 [klein] 4B at 256 px: 0.98 at noise 0.03, 1.00 with Q8_0, 0.95 with Q4_0 (per-call output
error 0.030, against SD 1.5's 0.012 at 512 px for its 0.78).

- **Size is most of SD's fragility.** At its trained 512 px, SD 1.5 keeps 0.97 of its agreement
  with Q8_0 weights and 0.99 with bf16; at 256 px, 0.86 and 0.93. Per-call errors halve at 512 px
  for the same noise, and at the same per-call error 512 px still keeps more (0.87 at 0.25 %,
  against about 0.69 at 256 px, interpolated). The earlier 256 px floors overstated SD's
  fragility; the gap to the transformers stays (FLUX.2 [klein] at 256 px: 0.95 with Q4_0).
- **The sampler carries errors.** Euler keeps 0.97 where PNDM keeps 0.87 (noise 0.03), with
  slightly larger per-call errors; PNDM's multistep extrapolation passes an error on. At noise
  0.1 Euler's seeds collapse (variety 0.61x).
- **Shape does not matter.** Landscape and portrait agree with each other within their seed
  ranges and with square 512 px; portraits are not more fragile.
- **Per-call output error predicts behaviour whatever its source.** Each Q4_0 lands on its own
  entry's noise curve, read off at its per-call output error: 0.26 against 0.24 predicted
  (256 px), 0.78 against 0.77 (512 px), 0.81 against 0.79 and 0.80 against 0.77 (landscape,
  portrait), all within the seed ranges. By guidance error the prediction is worse (0.72 to
  0.74 for 0.78 to 0.81). By weight change it fails: Q4_0 moves the weights as much as noise
  0.1 (9 % against 10 %) but gives a third of its per-call error. Q8_0 and bf16 fall below the
  smallest noise level, so their predictions are open. Research question 7 holds for one model
  and weight-only Q4_0: the floor predicts a quantization's cost from recorded calls.
- **Branch errors under weight changes are well aligned**: 0.80 to 0.99 (Imran's W4A4: 0.40 to
  0.52), so amplification stays 1.3 to 3.6x (theirs 4.0 to 4.9x); smaller errors are less aligned
  (bf16 and Q8_0: 0.80 to 0.95, amplified 2.2 to 3.6x), and pollution is 7 to 17 (theirs: 17 to 82).
- **float16 compute.** See the precision run and the diagnosis below.

**Precision on the floor** (Kaggle, 2026-12-11, 0.3.1.dev10, 25 min; SD 1.5 at 512 px, PNDM, float32
pipeline; agreement over 3 seeds, mean and range; prediction read off the noise curve, this run's
noise rows with the floor matrix's 0.03 and 0.1, by per-call output error):

| Level | per-call output | guidance | aligned | amplified | agreement | predicted |
|---|---|---|---|---|---|---|
| noise 0.001 | 2.9e-6 | 1.0e-4 | 0.97 | 1.7x | 0.996 (0.995 to 0.997) | |
| noise 0.003 | 2.6e-5 | 9.2e-4 | 0.97 | 1.7x | 0.986 (0.968 to 0.995) | |
| noise 0.01 | 3.2e-4 | 9.1e-3 | 0.98 | 1.5x | 0.959 (0.914 to 0.985) | |
| fp16 compute | 5.7e-7 | 9.7e-4 | 0.57 | 6.6x | 0.999 (0.997 to 0.999) | above 0.996 |
| bf16 compute | 3.5e-5 | 0.058 | 0.50 | 7.0x | 0.978 (0.957 to 0.988) | 0.983 |
| bf16 weights | 6.3e-6 | 3.2e-4 | 0.95 | 2.3x | 0.994 (0.992 to 0.996) | 0.992 |
| Q8_0 | 4.3e-5 | 2.0e-3 | 0.94 | 2.5x | 0.970 (0.944 to 0.986) | 0.981 |
| Q5_0 | 2.7e-3 | 0.11 | 0.94 | 2.4x | 0.883 (0.852 to 0.906) | 0.862 |

- **Per-call output error predicts behaviour across all these sources**: Gaussian noise, GGUF
  weights and lower-precision computation each land on one curve within their seed ranges.
  Guidance error does not: bf16 compute's guidance error (0.058) predicts 0.88 where 0.98 is
  measured. With the floor matrix's Q4_0 rows this answers research question 7 for SD 1.5: a
  quant report can predict behaviour from a few recorded calls by their output error.
- **Rounding activations misaligns the two passes' errors** (0.50 to 0.57, amplified 6.6 to
  7.0x), as Imran found under W4A4 quantization (0.40 to 0.52); rounding only the weights leaves
  them aligned (0.94 to 0.98). The misalignment did not cost agreement beyond what the output
  error predicts: at these error sizes, alignment and amplification do not decide behaviour.
- **The denoiser in float16** keeps 0.999 of the agreement inside the float32 pipeline.

**Where the float16 and float32 pipelines part** (Kaggle, 2026-12-11, 0.3.1.dev11; SD 1.5 at
512 px, `doubler_kaggle_fp16_diagnosis.ipynb`, traced step by step with `floor.trace`). The float16
pipeline's clean run had agreed 0.05 with float32's in two runs. The traces show why: at step 0
the latents going in differ by 1.41 (relative), the value of two independent draws of the same
size, while the text conditioning differs by 0.1 %. The two pipelines start from different noise.
diffusers' `randn_tensor` draws the starting latents on the CPU in the pipeline's precision, and
on Kaggle's torch 2.11 a float16 (or bfloat16) draw from a seed is not the float32 draw rounded:
1.41 and 1.40 apart, checked on torch 2.11.0 (CPU); on torch 2.15 the same draws are 0.0002 apart. Up to torch 2.11 the CPU's half-precision normal
draw takes the low 11 (float16) or 8 (bfloat16) bits of each random word, other bits than the
float32 draw; PyTorch changed it in 2.12 (PR #175988) to draw in float32 and cast.
A check of the starting noise on torch 2.15 had missed it.

Within one pipeline, every precision hybrid keeps the behaviour (agreement over 3 seeds):

| Hybrid | first difference | latents after 8 steps | agreement |
|---|---|---|---|
| float32, text encoder in float16 | text 0.1 % | 0.7 % | 1.00 (0.999) |
| float32, latents rounded to float16 | latents 0.02 % after step 0 | 0.3 % | 1.00 (1.00) |
| float32, UNet in float16 | output 0.04 % at step 0 | 3.7 % | 0.999 (0.999) |
| float16, text encoder in float32 | text 0.1 % | 4.7 % | 0.999 (0.998) |
| float16, UNet in float32 | output 0.04 % at step 0 | 6.3 % | 0.998 (0.999) |

Precision costs SD 1.5 nothing measurable; the starting noise is what differs. The traces also
show the sampler carrying an error: the UNet in float16 changes its step-0 output by 0.04 %, and
after 8 PNDM steps the latents differ by 3.7 %. The floor matrix's and the precision run's float16
comparisons with float32 (0.05) measured different starting noise, not precision.

The same mismatch reached the SD 1.5 doubles. A double keeps its original's precision (float16
for SD 1.5), and its report runs it so, while the notebooks measured SD 1.5's statistics in
float32: every SD 1.5 double on Kaggle (torch 2.11) started its behaviour runs from other noise
than its original. Its prompt agreement of about 0.1, which did not move over 15000 steps in
the learning curve above, is the agreement of two different starting noises (0.05, over seeds
0.13), not the double's; the rerun from one noise measures 0.33 at 10000 and 15000 steps.
SD 1.5's spread, CFG response and settle curve compare each run with
itself and stand; so does drift, which runs both in float32. SDXL (statistics in float16, as
its doubles) and FLUX (bfloat16 on both sides) were measured from one noise. From 0.3.1.dev12
doubler draws seeded noise in float32 and casts it (`doubler.seeding.float32_noise`), so a seed
means one starting noise in every precision.

This revises the account of SD's L2 failure in this section: guidance multiplies the error the
sampler then carries, but a guided transformer keeps where its prompt moves the picture at
errors that SD 1.5 and SDXL do not survive. The settle judging of L2 pipelines (latents within
0.1 of their end at the last two steps) fits SD's samplers, not a flow-matching model at 8 steps
that settles only at its last step (0.50 before it), and needs a per-family threshold.

RAM stayed under 21 GB of 31.3 with each original loaded once for statistics and floor.

**Where it runs** (`doubler.floor.drift`, 0.3.0.dev10): both pipelines run the same prompts
and seeds, their denoiser calls pair up in order, and each pair is measured twice: on the
original's latents (each model with its own text conditioning) and on the double's own
latents; with how far apart the latents are at each step. The trained shapes test bed, 87 MB,
1000 steps: output error 0.12 on the original's latents, 0.23 on its own; guidance 1.97 and
1.85; the latents 0.64 of the original's norm apart after the first step and 2.7 after the
last. `notebooks/doubler_kaggle_drift.ipynb` measures the 15000-step SD 1.5 double and its
checkpoints from that run's output (Add Input).

**A loss on the guidance direction** (`make(distil_guidance=w)`, on the noise floor's scale,
`distil.guidance_loss`), test bed, 87 MB, 1000 steps:

| Weight | agreement / spread / CFG | output | guidance | latents apart at the end |
|---|---|---|---|---|
| 0 | **0.42** / 0.35x / 0.71x | **0.12** | 2.10 | 2.7 |
| 3 | 0.33 / 0.23x / 0.34x | 0.41 | 0.68 | 3.2 |
| 10 | 0.26 / 0.17x / 0.35x | 0.79 | 0.68 | 4.5 |

It moves the error from the guidance direction to the rest of the output, and agreement falls:
at this width and number of steps the double's error is redistributed, not reduced. The loss is
off by default (`distil_guidance=0`; the guidance error is still logged). `notebooks/doubler_kaggle_floor.ipynb` measures the same on SD 1.5 and
SDXL (half an hour); distillation now logs the guidance error too (`terms_last["guidance"]`),
so a double's per-call errors can be read against the floor's. A long run can keep its learning
rate (`make(distil_schedule="constant")`) so that its checkpoints are comparable.

Stage 2 now keeps stage 1's denoiser and report when it behaves less like the original
(`refine(keep="better")`, `distil.behaviour_score`: prompt agreement plus how near 1x the
prompt spread and CFG response are).

**Drift of SD 1.5's 15000-step double** (ninth Kaggle run, 2026-12-08, from the long run's
output; `doubler_kaggle_drift.ipynb`):

| Checkpoint | original's latents, own conditioning: output / contrast / guidance | own latents: output / contrast / guidance | latents apart at the end |
|---|---|---|---|
| 1000 | 0.195 / 1.04 / 1.03 | 0.200 / 1.03 / 1.02 | 0.76 |
| 3000 | 0.152 / 1.00 / 1.01 | 0.256 / 1.00 / 1.00 | 0.73 |
| 6000 | 0.114 / 1.01 / 1.07 | 0.347 / 1.02 / 1.06 | 0.73 |
| 10000 | 0.066 / 0.90 / 0.98 | 0.255 / 1.01 / 1.09 | 0.67 |
| 15000 | **0.045** / 0.85 / **1.01** | 0.195 / 1.01 / 1.15 | 0.56 |

Its own text encoder costs a little (prompt contrast 0.57 in training, 0.85 with its own
conditioning), its own latents more (output error 0.045 -> 0.195, contrast to 1.0). The guidance
direction is never learned: its error stays at 1.0 at every checkpoint while everything else
improves fourfold. The noise floor says it survives only near 0.5 % output error per call
(guidance 0.2, agreement 0.63); the double is at 4.5 % on the original's latents and 20 % on
its own.

### What L2 means for a pipeline (0.3.0)

An L2 double of a diffusion pipeline at a fraction of the original's size, distilled for
T4-hours, keeps the original's interface, layout and latent statistics (L0, L1), its VAE and its
text encoders' outputs closely (prompt contrast 0.11 after 1000 steps), a sampler that settles,
the original's seed spread, and a prompt and CFG response that grows with training (SD 1.5,
15000 steps from one noise: 0.61x and 0.64x). It keeps *where* a prompt moves the picture only
as far as its per-call error allows: that rides on the guidance direction, the small difference
between the conditioned and unconditioned prediction that classifier-free guidance multiplies by
its scale and the sampler compounds. SD 1.5's half-width double reaches agreement 0.33 in 15000
steps, where noise of the same per-call error leaves 0.20 to 0.26; agreement near 0.6 needs
errors about ten times smaller at 256 px (a guided transformer, FLUX.3 [klein] base, keeps it
at far larger guidance errors, section 5b; SD 1.5 at 512 px keeps far more at the same noise). The report judges an L2 pipeline on what it keeps:

| Check | L2 pipeline |
|---|---|
| settle | PASS when the double's latents start far from their end (>= 0.5) and are within 0.1 at the last two steps; the path is reported next to the original's |
| variety (seed spread) | PASS within 1.4x, WARN within 2x (as before) |
| prompt spread, CFG response | PASS within 4x of the original's, WARN within 10x, FAIL beyond |
| prompt agreement | INFO, with the noise floor as the reference |

Language models and encoders are judged as before (perplexity, next-token agreement, output
similarity): there an L2 double does keep behaviour (DINOv2 0.98, CLIP 0.86 images,
section 5b).

What this supports: tests of a tool's pipeline plumbing on a real layout (shapes, schedulers,
step counts, latent statistics), of prompt syntax and encoding (the text encoders are close),
of guidance, seed and prompt *sensitivity* (each moves the picture by about the original's
amount), and of anything that reads the VAE's latents. What it does not: tests that a prompt
produces the *right* change (a style, an object, a LoRA's effect on content): those need the
original or a much larger double.

**A research branch: faster rather than smaller.** Every published compression of SD that keeps
prompt following removes blocks and keeps the width (BK-SDM, KOALA, SSD-1B, LAPTOP-Diff), at
hundreds of A100-hours. Doubler's tools measure what such a double keeps: a UNet at full width
with fewer blocks starts much nearer the original per call, and the noise floor and drift say
how near it has to get. That is a question of making models faster, for the paper, not of test
doubles. Further levers measured or proposed: layers chosen by output loss (LAPTOP-Diff); the
mid block dropped first; random conditioning (arXiv:2504.02011) with a large prompt pool;
teacher outputs cached and mixed precision, so that a T4 trains only the double.

**Other architectures.** FLUX-type transformers are measured the same way (`floor`, `drift`
and distillation take a `transformer` denoiser). Two things differ, both open until measured: a
guidance-distilled model (FLUX.1-dev's embedded guidance) runs one conditioned call per step,
with no unconditioned half for a scale to amplify, so the mechanism that loses SD's prompts
does not apply in that form (measured since: FLUX.2 and FLUX.3 [klein], and FLUX.3 [klein]
base with guidance, keep where a prompt moves the picture at errors SD does not survive,
section 5b); and their text encoders are large language models (FLUX.2
[klein]: Qwen3), which an L2 double cuts at its peril (a Qwen3 0.6B L2 double kept 26 % of its
next tokens, section 5b). The noise floor of one such pipeline is the cheap first measurement.

**Licence.** An L2 double carries slices of the original's weights: it is a derivative, under
the original's licence (the model card says so; L0/L1 doubles carry none).

## 6. Research questions

Status after 0.3.1.dev12 (2026-12-11). Answered:

- **What survives at L2, and in what order?** (formerly question 2.) For UNet pipelines at
  about a sixth of the UNet's parameters: interface, layout and latent statistics (L0, L1),
  then the text encoders' outputs, settling and seed spread, then the size of the prompt and
  CFG response (grows with training: 0.42x and 0.48x after 15000 steps); where a prompt moves
  the picture did not survive in SDXL's quarter-width doubles; SD 1.5's half-width double keeps
  a third of it after 15000 steps (agreement 0.33, measured from one noise with 0.3.1.dev12),
  as much as noise of its per-call error leaves. For language models and encoders, behaviour survives in
  part (Qwen3 0.6B: perplexity 211, 26 % next tokens; DINOv2 0.98, CLIP 0.86 on images).
- **Does an L2 UNet's start matter?** No, after 1000 steps: leading heads, heads chosen by
  importance and folded heads end within 0.05 of each other (section 5b). Every head is
  critical, because a head's channels are also a share of the residual stream at every block.
  Fixing the cut of UNet skip connections lowered the starting error by a fifth.
- **More steps, or a limit?** The UNet keeps learning per call (15000 steps: output error 3 %),
  and late in training on the guidance direction too (training calls: 1.0 to 6000 steps, 0.74
  at 15000; drift on the original's path, 1.0). Its agreement, from one noise: about 0.1 to 6000
  steps, 0.33 at 10000 and 15000 (the first run's 0.10 throughout compared different noise).
- **What per-call error does behaviour tolerate?** The noise floor (`doubler.floor`): SD 1.5
  keeps agreement 0.63 at 0.6 % output error and 0.43 at 6.6 %; SDXL 0.69 and 0.19. Agreement is
  very sensitive (0.87 at 0.006 %).
- **Where does a double go wrong?** Drift: SD 1.5's double is 4.5 % off per call on the
  original's latents with its own conditioning and 20 % on its own latents; a loss on the
  guidance direction moves the error instead of reducing it.

Open:

1. **FLUX-type transformers.** A pipeline without classifier-free guidance keeps where a
   prompt moves the picture at ten times the per-call error (FLUX.2 [klein] 4B: agreement 0.91
   at 6.6 %, section 5b; answered for the noise floor). Open: does an L2 double of its
   transformer get there? Its Qwen3 text encoder is 8 GB of the 16, and the planner widens all
   components together (at 2 GB: the text encoder half wide, the transformer a sixth wide with 8
   of 25 blocks); the experiment wants the text encoder whole and the budget on the
   transformer, and a T4 holds the original's 8 GB transformer beside a student only if the
   student is small or the original's outputs are recorded first.
   FLUX.3 [klein] comes distilled (no guidance, 16 steps) and as an undistilled base with
   classifier-free guidance: the noise floor of the pair (section 5b) says guidance costs
   behaviour within one architecture (agreement 0.67 against 0.83 at 6.6 % per call), but far
   less than SD's UNets lose. The base's guidance error (0.3.1.dev7) is as large as SD's at the
   same noise, but costs it far less: agreement 0.76 at a guidance error of 0.9, against 0.44
   (SD 1.5) and 0.17 (SDXL). SD's fragility is in how its UNet and sampler carry an error, not
   only in its guidance scale. The floor matrix (section 5b) finds most of SD 1.5's fragility in
   its size: at its trained 512 px it keeps 0.97 with Q8_0 weights (256 px: 0.86), and Euler
   keeps more than PNDM; the gap to the transformers stays. Precision costs nothing measurable
   (float16 text encoder, UNet or latents: agreement 0.998 to 1.0); on torch 2.11 a float16
   pipeline starts from other noise than a float32 one from the same seed, which made them look
   apart. Open: drift and distillation's guidance loss still find guidance only within one batch.
2. **Faster rather than smaller** (the paper's research branch). A UNet at full width with
   fewer blocks (BK-SDM, LAPTOP-Diff): how near does it start per call, and how far does it get
   in T4-hours, measured against the noise floor?
3. **Statistics that only emerge at scale** (formerly question 3). Massive activations and
   outlier channels sit at fixed positions and act like biases: can L1 plant the original's
   per-channel max profile (from its statistics) at the original's channels, so that
   quantizers and fp16 overflow handling can be tested on a double? And is "same output RMS at
   the same depth fraction" the right L1 target, or the residual stream's growth curve?
4. **Vocabulary maps** (implemented, `--vocab N`, section 3.5): which `N` keeps the most
   behaviour per byte at L2, where real embedding rows are copied for kept tokens.
5. **Taps vs depth.** Remapping read indices (e.g. FLUX.3's 8 of 32 layers to 8 of 8) would
   shrink encoders 4x, at the cost of passing non-default indices to the pipeline.
6. **A smoother agreement measure.** Prompt agreement uses one seed and the final latents of an
   8-step sampler at 256 px, where SD 1.5's own path oscillates; more seeds or the sampler's
   predicted clean latents per step may make it a graded measure rather than a near-binary one.
   `Spec.extra["agreement_seeds"]` (0.3.1.dev8) adds seeds; the floor matrix runs three.
7. **Does per-call error predict behaviour whatever its source?** Gaussian weight noise, weight
   formats (GGUF Q8_0 to Q4_0) and an L2 double's error, at the same per-call output and
   guidance error: if they land on one curve, the noise floor predicts a quantization's cost from
   seconds of recorded calls (the floor matrix's formats; GRADIENT's quant report). For SD 1.5
   they do, by per-call output error and within the seed ranges, for Q4_0, Q5_0, Q8_0, bf16
   weights and float16 and bfloat16 compute (section 5b); guidance error predicts worse. An L2
   double's error lands on the same curve too, or a little above it, by its errors on its
   training calls (SD 1.5, half width, five checkpoints). Other models are still to place.

## 7. Prior art

- HF tiny-random models and `utils/create_dummy_models.py` in transformers: built from model
  *tester* configs, not from the real model's config; code paths only.
- Hand-made scripts (e.g. `stas/tiny-random-llama-2`): real config, shrunk by hand, vocabulary
  cut by editing `tokenizer.json`.
- `shibatch/random_models` (HF dataset): real-config-derived tiny Llama-family models for format and
  loader conformance, with provenance per case and GGUF variants; synthetic 128-token
  vocabularies; no diffusion models; no fidelity report.
- NVIDIA Minitron (Muralidharan et al., 2024; Sreenivas et al., 2024): activation-based
  importance for heads, neurons, embedding channels and layers, then distillation.
- BK-SDM (Kim et al., 2023/2024): block-removed, feature-distilled Stable Diffusion UNets.
- Segmind SSD-1B / Vega: progressive block removal of SDXL with distillation.
- Imran (NeurIPS 2026 AXIOM workshop), "Why classifier-free guidance is fragile under
  quantization": the guided error as shared plus scale times disagreeing branch error; under
  W4A4 SVDQuant, branch errors aligned 0.40 to 0.52 and 4.0 to 4.9x amplification on SDXL,
  PixArt-Σ and SANA (section 5b). Related: DSAQuant (arXiv 2609.04031) and Diff4Diff (arXiv
  2611.36272, with an error analysis on FLUX.2 [klein] 4B Base) write the same decomposition
  and quantize around it; Al Shafi and Suma (arXiv 2607.08241) calibrate on the guidance gap.
- Freepik FLUX.1 Lite (2024): removes middle MMDiT blocks of FLUX.1-dev, fine-tunes the
  neighbours; early and late blocks matter most.

Related work as of December 2026 (a review of the area; papers read through extracts unless
marked, numbers to be checked against the papers before they are quoted):

- **Guidance and quantization.** Imran (read in full) measures one quantizer (W4A4 SVDQuant) on a
  UNet (SDXL) and two DiTs (PixArt-Σ, SANA-1.6B), each at 1024 px and its default guidance
  scale, and scores image damage (LPIPS); its causal test injects noise at the guidance combine
  point, not into weights. No flow transformer, no guidance-distilled model, no matched-error
  comparison across families, no prompt-agreement measure. Diff4Diff (Bich et al. 2026,
  arXiv 2611.36272) quantizes the mean and the difference of the two branches instead of each;
  on FLUX.2 [klein] 4B Base (the guided sibling of the FLUX.2 [klein] doubler measured) the
  measured gain falls well short of its local prediction once errors propagate. Al Shafi and
  Suma (arXiv 2607.08241) find, on a small class-conditional UNet, that calibrating on the
  guidance gap can match it almost exactly and still give the worst samples: the gap's
  fidelity does not predict quality, as doubler's guidance error predicts agreement worse than
  output error. DSAQuant (arXiv 2609.04031) turns guidance off in the last steps of quantized
  video models. PTQD (He et al. 2023, arXiv 2305.10657) splits quantization noise into a part
  correlated with the output and a rest, and corrects both across steps.
- **Families and formats.** Qua²SeDiMo (Mills et al., AAAI 2025, arXiv 2412.14628): under uniform
  4-bit weights SD 1.5 and SDXL collapse while PixArt-α and DiT-XL/2 hold; ResNet blocks and the
  timestep embedding are the sensitive parts. SVDQuant (Li et al., ICLR 2025, arXiv 2411.05007)
  reports weight-only 4-bit costing FLUX.1-dev and -schnell little and SDXL more; MixDQ (Zhao et
  al., ECCV 2024, arXiv 2405.17873) that a fidelity measure (SQNR) misses changes of what the
  picture shows. No systematic evaluation of GGUF formats on image models, and no study of
  sensitivity against resolution, aspect ratio or sampler for one model, was found.
  Mechanisms that fit doubler's size and sampler findings: exposure bias magnified at low
  resolution (NoiseShift, arXiv 2510.02307), UNet weights adverse away from the trained
  resolution (Cross-Resolution Diffusion via pruning, arXiv 2604.05524), and quantization noise
  hurting higher-order and multistep solvers more (Sampling-Aware Quantization, arXiv
  2505.02242). Flat minima make diffusion models robust to weight quantization (Lee et al.,
  arXiv 2503.11078; small unconditional models).
- **Pruning and distillation, 2025–2026.** MMDiT compression mostly removes depth, middle blocks
  first (HierarchicalPrune, arXiv 2508.04663; FastFLUX, arXiv 2506.10035; and others). Composition
  goes first: two objects, counting, attribute binding and position fall while single objects and
  CLIP score barely move. No paper relates a student's per-call error to its text alignment, or
  compares it with noise of the same per-call error. DASH (Al Shafi, arXiv 2606.00798; CIFAR,
  class-conditional) finds that distilling only the conditioned output collapses a student's
  guidance gap, and that matching both branches restores it.
- **Test models.** Hugging Face's Model Integration Contracts (blog, 3 November 2026) shrink a real
  checkpoint's config with seeded random or overfit weights, keep its tokenizer and file format,
  and check them against reviewed baselines; on 24 faults injected into Whisper, random weights
  caught 18 and overfit weights all 24. The closest prior art to doubles: no calibration to the
  original's statistics, no distillation from it, no fidelity levels or reports. Its fault
  injection would serve as an evaluation of doubles.
- **Seeds across precisions.** In torch up to 2.11, the CPU's float16 and bfloat16 normal draws
  used the low 11 and 8 bits of each random word, other noise than the float32 draw; PyTorch PR
  #175988 (in 2.12) draws in float32 and casts, to improve the samples. diffusers draws starting
  latents in the pipeline's dtype (issue #11056, 2025: kept, `latents=` advised); ComfyUI draws
  in float32 since March 2026 (#13100). No evaluation confounded by it was reported.
