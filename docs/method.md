# Method: structure-preserving doubles

This note is the research side of doubler: what a double is, how each fidelity level is built,
how fidelity is measured, and what is still open. The code implements L0 and the report;
L1 and L2 are planned here.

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
embedding row (Qwen: 151 936 rows). See 6.1.

### 3.5 Output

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
- **Numerics** (L1+): per-layer RMS ratio to the original, fp16 overflow behaviour, memory per
  token or pixel. v1 reports size against the original's parameter count.
- **Behaviour** (L2): for diffusion, GRADIENT's model profile compared card to card (stable CFG
  range, enough steps, settle time, seed variety, guidance map); for language models,
  perplexity and agreement with the teacher on a calibration set.
- **Licence**: the original's licence and what was taken.

## 5. L1 and L2 (planned)

**L1: calibration.** On a handful of calibration inputs, run the original once (on Kaggle
for large models) and record per block, at matching *depth fractions*: output RMS, attention
logit scale, norm statistics, final logit temperature; for VAEs latent mean/std per channel.
Then scale each block of the double so its output RMS matches the original's at the same depth
fraction; set norm statistics and latent statistics; scale the LM head to the original's logit
temperature (so generation lengths become plausible). Only statistics leave the original.

**L2: structure-preserving reduction.**
- importance-based pruning of heads, channels and blocks (Minitron for language models;
  block removal as in BK-SDM for UNets, and Freepik's FLUX.1 Lite for MMDiT blocks);
- a *shared low-rank basis* for the residual stream, so all layers stay coherent after width
  reduction (project every residual write and read through the same basis);
- a short distillation on outputs plus a few intermediate features.

## 6. Research questions

1. **Vocabulary maps.** Embedding rows dominate small doubles of LLM-encoded pipelines
   (Qwen-Image's text encoder: 152k rows). Keeping the real tokenizer but remapping ids to a
   compact table (a `vocab_map.json` the tokenizer applies) would let the head size stay at 128.
   Trade-off: tokenizer files are no longer verbatim.
2. **What survives at 1 %, 5 %, 20 %?** Which properties are cheapest to keep (layout ≺ settle
   time ≺ CFG response ≺ prompt following?) and does the order differ between UNets and DiTs?
3. **Depth fractions.** Is "same output RMS at the same depth fraction" the right L1 target,
   or should the double match the original's residual-stream growth curve?
4. **Taps vs depth.** Remapping read indices (e.g. FLUX.3's 8 of 32 layers to 8 of 8) would
   shrink encoders 4×, at the cost of passing non-default indices to the pipeline.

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
- Freepik FLUX.1 Lite (2024): removes middle MMDiT blocks of FLUX.1-dev, fine-tunes the
  neighbours; early and late blocks matter most.
