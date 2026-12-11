# Changelog

## 0.3.1.dev14

- Distillation makes room on the GPU before each component trains: the original's other
  components go back to model offload (`Target.release`) and the double's other components to the
  CPU, and a trained component's gradients are dropped. FLUX.2 [klein]'s L2 double ran a T4 out of
  memory when its text encoder's training began, with the original's 8 GB transformer still on
  the GPU beside its 8 GB Qwen3 encoder.
- The L2 report gives the prompt agreement's mean and range over seeds when the spec takes more
  than one (`Spec.extra["agreement_seeds"]`), after the first seed's: "cosine 0.42 (seeds: mean
  ..., ... to ...)". The notebooks' summaries show the mean. Until now an L2 report gave the first
  seed's agreement only, while the noise floor gave both.
- `doubler_kaggle_floor_512_wide.ipynb`: SD 1.5's noise floor at 512 px at noise 0.15 to 0.5.
- `doubler_kaggle_l2_flux2.ipynb` runs without its noise floor (measured in its first run).

## 0.3.1.dev13

- `focus` (`make`, `plan_double`; `L2_FOCUS` in the notebooks): components that get the budget
  first, widened alone while the double stays within budget, then the others together with what
  is left. Widening all components together gave FLUX.2 [klein]'s double almost all of its
  budget in the text encoder (a 12 M-parameter transformer at 800 MB); with
  `focus=["transformer"]` at 1.5 GB the transformer keeps 8 of 24 heads (0.27 B parameters).
- `doubler_kaggle_l2_512.ipynb`: SD 1.5's L2 double at 512 px (6000 steps), with its noise
  floor at 512 px.
- `doubler_kaggle_l2_flux2.ipynb`: an L2 double of FLUX.2 [klein] 4B (1.5 GB, focus on the
  transformer, 6000 steps), with its noise floor.

## 0.3.1.dev12

- Seeded noise in float32 (`doubler.seeding.float32_noise`), around every pipeline run that
  doubler makes (statistics, behaviour, traces): a seed now starts a float16 or bfloat16
  pipeline from the float32 draw rounded. On torch 2.11 a half-precision draw from a seed was
  other noise, so a float16 double (doubles keep the original's precision) and its original
  measured in float32 started from different noise, and their prompt agreement measured that
  (about 0.1 for any SD 1.5 double on Kaggle). Behaviour of bfloat16 and float16 pipelines
  measured with earlier versions on torch 2.11 is not comparable with this one's.
- `floor.first_departure(rows)`: where two traces first part, naming the largest measure at
  that step; the diagnosis notebook uses it.
- `doubler_kaggle_l2_rerun.ipynb`: SD 1.5's L2 learning curve (800 MB, 15000 steps, checkpoints
  at 1000 to 15000) again, from matched noise and with agreement over 3 seeds; it first checks
  that this doubler draws seeded float16 noise as the float32 draw.

## 0.3.1.dev11

- `floor.trace(target, prompt, seed, spec)`: one pipeline run step by step (latents in, text
  conditioning, timestep, denoiser output, latents after the sampler step); `floor.compare_traces`
  shows at which step and in which of these two runs part.
- `floor.component_in(target, name, dtype)`: one component computed in another precision for a
  run, the pipeline still working in its own (a component's reported `dtype` is kept: SD takes its
  working precision from the text encoder's), its weights put back exactly afterwards.
  `floor.latents_rounded(target, dtype)`: the latents rounded after every sampler step.
- Scheduler-step wrappers nest: each puts back what was there before it.
- `doubler_kaggle_fp16_diagnosis.ipynb`: SD 1.5 at 512 px in float32, float16 and five hybrids,
  traced and compared, for why its float16 pipeline makes other pictures than its float32 one.

## 0.3.1.dev10

- Compute levels on the noise floor: `"fp16 compute"` and `"bf16 compute"` run the clean
  denoiser with its weights and activations in that precision inside the pipeline as loaded
  (inputs cast on the way in, outputs back on the way out), against the full-precision run, call
  by call and in behaviour; the model comes back in its dtype with every weight as it was.
- `doubler_kaggle_floor_precision.ipynb`: SD 1.5 at 512 px with both compute levels, fp16, bf16,
  Q8_0 and Q5_0 weights and noise of 0.1 % to 1 %, and the float16 pipeline's clean run against
  float32's, for the floor matrix's two open points.

## 0.3.1.dev9

- Pictures that are not square: `Spec.height` and `Spec.width` (default: `size`), used by the
  statistics' drive, the behaviour runs and every spec the floor, drift, importance and
  distillation derive. Packed latents (FLUX) are pooled on the picture's own grid; before, a
  non-square picture's tokens fell back to their channel means.
- The floor matrix adds SD 1.5 at 512x768 and 768x512 (landscape and portrait) with three noise
  sizes and Q4_0; conditions are compared only between pictures of one shape.

## 0.3.1.dev8

- The noise floor's levels take weight formats beside noise sizes: fp16, bf16 and GGUF's Q8_0,
  Q5_0 and Q4_0, rounded as llama.cpp's gguf-py does (`floor.FORMATS`, `floor.perturbed`); each
  row gives the weights' relative change (`weights`).
- For guided calls, the floor reports Imran's (NeurIPS 2026 AXIOM workshop) branch measures:
  `error alignment` (cosine of the two passes' errors), `amplification` (guided over
  unconditioned error at the pipeline's scale) and `pollution`.
- Prompt agreement over several seeds: `Spec.extra["agreement_seeds"]`; the floor's rows add
  `agreement mean`, `min` and `max`.
- `calibrate.behaviour.guidance_scale(pipe)`: a pipeline's default scale, from its guider or
  its `guidance_scale` argument. The floor's result carries the clean behaviour (`behaviour`).
- `doubler_kaggle_floor_matrix.ipynb`: SD 1.5 at 256 and 512 px, PNDM and Euler, float32 and
  float16, with noise and weight formats; FLUX.2 [klein] with the formats. The notebooks' floor
  lines show formats, weight change, branch measures and seeds.

## 0.3.1.dev7

- The noise floor measures guidance run as separate calls, as diffusers' guiders do (FLUX.3
  [klein] base's `ClassifierFreeGuidance`): `distil.guidance_pairs` pairs consecutive calls with
  the same latents and timestep and other conditioning, the floor samples the pairs whole
  (`floor.sample_calls`) and reports their guidance error. The prompt contrast now pairs
  conditioned calls only (`floor.partners`): with a guider it had swapped in the empty prompt as
  often as another prompt. The clean row is measured (the original against itself) rather than
  set to zero; the result names its `guidance pairs`.
- Behaviour of a modular pipeline: the settle curve from its scheduler's steps (it has no step
  callback) and the CFG response from its guider's scale.
- `doubler_kaggle_floor_flux3_base.ipynb`: the base's floor again, with its guidance error.
- Method: the FLUX.3 [klein] floor (0038), corrected: the base's contrast column mixed the
  prompt contrast with the guidance direction.
- Notebooks carry cell ids (nbformat 4.5), so papermill no longer warns.

## 0.3.1.dev6

- Fix: with 0.3.1.dev5 the noise floor of FLUX.3 [klein] ran the Kaggle session out of RAM
  (34 GB) as it loaded the original a second time, after the statistics. The statistics' copy
  was freed, but glibc kept its memory for the process (a local test: all 0.6 GB of a 0.6 GB
  model after closing it). `noise_floor(..., target=)` now takes an original already loaded, and
  the notebooks load each original once for statistics and floor. `Target.close()` also hands
  freed memory back to the system (`malloc_trim`).
- The statistics, behaviour and noise floor log lines show the machine's RAM in use.

## 0.3.1.dev5

- Fix: the noise floor of FLUX.3 [klein] ran out of GPU memory after its statistics had run.
  The statistics' copy of the original was dropped but not freed (offload hooks, the
  ComponentsManager and the pipeline hold its models in reference cycles), so its 11 GB
  transformer was still on the GPU when the floor loaded its own copy. `Target.close()` frees an
  original's models at once; `collect`, the noise floor, drift, head selection and distillation
  close every original they load.

## 0.3.1.dev4

- Test fixtures: FLUX.3 [klein] and its base carry the published configs, tokenizer and chat
  template (fetched on Kaggle; the weight files stay headers-only stubs), in place of configs
  made from class defaults. They differ in the prompt upsampler entries (another repo), the
  text encoder's transformers-4.57 config format (`rope_scaling`, tied embeddings), the base's
  `flow_map` and the VAE's `force_upcast`.
- Fix: FLUX.3 [klein]'s published `modular_model_index.json` points its prompt upsampler and
  that model's processor at another repo (`-pup`, 18.8 GB, not downloaded). Doubler marked them
  external but still tried to load the processor from a folder that is not there. Components of
  another repo are now left out, with the pipeline blocks that need them. doubler's fixtures,
  made from class defaults, had both entries empty and never took this path.

## 0.3.1.dev3

- Fix: a modular pipeline (FLUX.3 [klein]) ignored `offload` and went to the GPU whole (20 GB on
  a 14.5 GB T4: out of memory while collecting statistics). Under offload on a GPU its models
  now stay on the CPU and every one is registered with diffusers' `ComponentsManager`, whose
  automatic offload moves each to the GPU as it runs.
- The noise floor saves a large model's clean weights in 1 GB shards, so that at most one shard
  is in RAM while saving (a transformer still on the GPU is copied off shard by shard).

## 0.3.1.dev2

- `notebooks/doubler_kaggle_floor_flux3.ipynb`: the noise floor of FLUX.3 [klein] and its
  undistilled base, which runs classifier-free guidance: one architecture with and without
  guidance. It saves the published configs (`SAVE_CONFIGS`), to replace doubler's FLUX.3
  fixtures, which were made from class defaults.
- The noise floor keeps a large model's clean weights in a temporary file instead of RAM (over
  2 GB: FLUX.3 [klein]'s transformer is 11 GB).
- Kaggle template: `EXTRA_PIP` (e.g. `diffusers>=0.43`, which Kaggle's image does not have) and
  `SAVE_CONFIGS`.

## 0.3.1.dev1

- Fix: the noise floor ran out of GPU memory on FLUX.2 [klein] 4B with model offload (a T4):
  the transformer, replayed by itself, stayed on the GPU when the pipeline loaded its 8 GB
  Qwen3 text encoder beside it. `Target.release()` hands every component back to offload after
  direct calls (noise floor, head selection).
- docs/method.md: the noise floor of FLUX.2 [klein] 4B (no classifier-free guidance): prompt
  agreement 0.91 at 6.6 % per-call output error, where SD 1.5 keeps 0.43 and SDXL 0.19.

## 0.3.1.dev0

- The Zenodo DOI for all versions, 10.5281/zenodo.24986750: README badge and "Cite" section,
  `CITATION.cff` (`doi`).

## 0.3.0 (2026-12-08)

**L2 for diffusion pipelines, defined by what it keeps.** Nine Kaggle runs on SD 1.5 and SDXL
measured it: an L2 pipeline double keeps the interface, layout and latent statistics, its text
encoders' outputs, a sampler that settles, the original's seed spread and a prompt and CFG
response of about the original's size (SD 1.5, 15000 steps: 0.42x and 0.48x). It does not keep
where a prompt moves the picture: that rides on the guidance direction, which needs per-call
errors near 0.5 % (the noise floor); half of SD 1.5's UNet width reached 4.5 % in 15000 steps on
the original's latents and 20 % on its own (drift), and never learned the guidance direction.

- The report judges an L2 pipeline on settling (far at the start, within 0.1 at the last two
  steps), seed spread, and prompt spread and CFG response within 4x of the original's (WARN
  within 10x); prompt agreement is INFO. Language models and encoders are judged as before.
- docs/method.md: "What L2 means for a pipeline": what it supports for testing tools and what
  not; the drift of SD 1.5's 15000-step double; full width with fewer blocks as a research branch
  (faster rather than smaller); FLUX-type transformers (guidance-distilled: no unconditioned half
  to amplify; large language-model text encoders).
- README: the L2 row.
- `doubler.floor` and distillation detect guidance calls of denoisers called with keywords
  only (FLUX, SD3 transformers: `hidden_states`); the noise floor keeps its clean copy of the
  weights on the CPU (a 4B transformer cannot be held twice on a T4).
- `notebooks/doubler_kaggle_floor_flux.ipynb`: the noise floor of FLUX.2 [klein] 4B.
- docs/method.md, section 6: the research questions, answered and open.
- CI `gradient` job: GRADIENT's 26 tests that assume its tiny models' layout are deselected
  (`scripts/gradient_known_failures.txt`; `KNOWN=0` runs them), so the job passes unless
  something new breaks.
- **On PyPI**: `.github/workflows/release.yml` publishes each GitHub release (tag `vX.Y.Z`
  matching the version) with trusted publishing; `pip install "doubler[all]"`.
  docs/releasing.md: the one-time setup (PyPI, Zenodo) and the steps of a release.

## 0.3.0.dev10 (2026-12-07)

After the eighth Kaggle run (the noise floor of SD 1.5 and SDXL): noise that leaves SD 1.5's
UNet calls 0.6 % off keeps prompt agreement 0.63, 6.6 % keeps 0.43; the 15000-step double, at
3 % per call in training, has 0.10.

- **Drift** (`doubler.floor.drift`): a pipeline double's per-call errors where it runs, on the
  original's latents and on its own, each model with its own conditioning, and how far its
  latents are from the original's at each step.
- **A guidance-direction loss** (`make(distil_guidance=w)`, `distil.guidance_loss`, on the
  noise floor's scale). On the test bed it trades output error for guidance error and lowers
  agreement (0.42 -> 0.33 at weight 3); off by default.
- `notebooks/doubler_kaggle_drift.ipynb`: drift of the 15000-step SD 1.5 double and its
  checkpoints, read from that run's output (Add Input); no training. The template gained
  `DRIFT` and `L2_FROM`.
- docs/method.md, section 5b: the noise floor of SD 1.5 and SDXL, drift, the guidance loss.

## 0.3.0.dev9 (2026-12-07)

After the seventh Kaggle run (SD 1.5's half-width UNet for 15000 steps): per call the double
keeps learning (output error 3 %, prompt contrast 0.99 -> 0.57), its prompt spread and CFG
response grow fourfold, and its prompt agreement stays at 0.10.

- **The noise floor** (`doubler.floor.noise_floor`): the original's denoiser with Gaussian noise
  in its weights, against itself: per-call errors (output, prompt contrast, guidance direction)
  next to the behaviour measures they leave. On the shapes test bed, 5 % output error leaves
  agreement 0.41; the guidance direction's error is four times the prompt contrast's.
- Distillation logs the **guidance-direction error** (`terms_last["guidance"]`; not trained).
- `make(distil_schedule="constant")`: a learning rate that does not fall to zero, for long runs
  with checkpoints.
- `notebooks/doubler_kaggle_floor.ipynb`: the noise floor of SD 1.5 and SDXL (half an hour). The
  template gained `NOISE_FLOOR` and `L2_SCHEDULE`.
- docs/method.md, section 5b: the learning curve and the noise floor.
- Fix (0022): ruff SIM102 in `distil._swap`.

## 0.3.0.dev8 (2026-12-06)

After the fifth and sixth Kaggle runs (SD 1.5 and SDXL at 800 MB, 3000 steps; SD 1.5's four
L2 starts): the start changes little after 1000 steps; the UNet learns the prompt's effect
slowly (contrast error 0.91 -> 0.86 in 1000 steps); stage 2 made both models worse.

- **Stage 2 keeps the better stage**: `refine(keep="better")` (default) restores stage 1's
  denoiser and report when stage 2 behaves less like the original
  (`distil.behaviour_score`); `refinement.json` records both scores and which was kept.
- **A learning curve**: `make(distil_checkpoints=[...])` saves and reports the whole double at
  those denoiser steps (`_doubler/checkpoints/step-N`); `distil_steps` takes
  ``{component: steps, "*": others}``.
- **The loss, part by part**: `distillation.json` records output, blocks and the prompt
  contrast of outputs and of blocks, first and last (`terms_first`, `terms_last`).
  `make(distil_blocks=False)` leaves the block features out (on the test bed: worse).
- `notebooks/doubler_kaggle_l2_long.ipynb`: SD 1.5's half-width UNet distilled for 15000 steps,
  reported at 1000, 3000, 6000, 10000 and 15000. The template gained `L2_TE_STEPS` and
  `L2_CHECKPOINTS`; the summary lists the loss parts and the curve.
- docs/method.md, section 5b: the SD 1.5 starts and the loss parts.

## 0.3.0.dev7 (2026-12-05)

- **Fix: UNet skip connections at L2.** An up-block resnet reads its hidden state and a skip
  from the down path concatenated (SD 1.5: 1920 = 1280 + 640); doubler cut that input as one
  width, so at reduced width 7 of SD 1.5's 12 up resnets read the wrong original channels. Each
  part is now cut as its own width (`inherit.concat_parts`). On the trained test bed at an
  eighth of the UNet's width, prompt agreement after 1000 steps rises from 0.02 to 0.18.
- **How an L2 UNet starts**: `make(l2_init=...)`: `"first"` (leading heads, the default),
  `"importance"` (the heads whose removal moves the original's output most, scored on recorded
  calls: `doubler/importance.py`), `"fold"` (those, with each dropped head merged into the most
  similar kept one), `"first-unaligned"` (the pre-fix slicing, for comparison). The choice is
  written to `_doubler/selection.json` and used by distillation and stage 2.
- `notebooks/doubler_kaggle_l2_init.ipynb`: the four starts on SD 1.5 (800 MB), each reported
  at step 0 and after 1000 distillation steps. The notebook template gained `L2_INITS` and
  `L2_STEP0`; its summary shows each run's first and last distillation loss.
- docs/method.md, section 5b: the starts compared on the test bed.

## 0.3.0.dev6 (2026-12-05)

After the fourth Kaggle run (SD 1.5 and SDXL L2 doubles at 300 MB, 600 steps, then stage 2):
both still ignore their prompts (prompt spread 0.09x and 0.12x after stage 2).

- **Your own distillation prompts**: `make(distil_prompts=[...])` and `refine(prompts=[...])`
  take a list of prompts as well as a number. On the trained shapes test bed, distilled on its
  own kind of prompts for 3000 steps and refined, an L2 double at half the UNet's width reaches
  prompt agreement 0.44, prompt spread 1.07x and CFG response 0.94x (docs/method.md, 5b).
- The L2 pipelines notebook: `L2_BUDGET = "800MB"` (SD 1.5's UNet at half its width, SDXL's at
  2/5) and `L2_STEPS = 3000`; about 2 hours on a T4.
- docs/method.md: the in-domain and longer runs on the test bed, a guidance-direction loss that
  did not help (dropped), the fourth run's results.

## 0.3.0.dev5 (2026-12-05)

- **Stage 2 for pipelines** (`doubler.api.refine`, `distil.refine`): the double's own pipeline
  runs, its denoiser's calls are paired with the original's, and the denoiser learns the
  original's output on the double's latents (600 steps at 3e-4 by default). Writes
  `_doubler/refinement.json` and a new report. `distil.needs_refining(report)` says when:
  prompt agreement under 0.2 or prompt spread under 0.25x.
- Kaggle notebooks: `L2_REFINE = "auto"` runs stage 2 after an L2 pipeline double that ignores
  its prompts; the summary shows "L2 stage 1" and "L2".
- Fix: distillation cut the text conditioning even when the text encoders were not cut (a width
  pair that merely divided, or another component's exact pair: `RuntimeError 154x128 and
  256x16`). The conditioning's widths now come from the text encoders' configs alone, exact or
  composite pairs only (`Widths.target`).
- A trained test bed: `tests/synthetic.trained_sd`, an SD-shaped pipeline trained on coloured
  shapes, so prompt agreement measures something (docs/method.md, section 5b, with results).

## 0.3.0.dev4 (2026-12-05)

After the third Kaggle run (SD 1.5 and SDXL L2 doubles with the prompt contrast): their text
encoders learned what prompts change (contrast error 0.86 -> 0.14, 0.81 -> 0.09), their UNets
did not (1.08 -> 0.98, 1.07 -> 1.00), and the doubles still ignored their prompts.

- **L2 UNets drop whole heads** (`Knobs.whole_heads`, the UNet rule): fewer heads of the
  original's size per level, the original's GroupNorm groups whole where the levels allow one
  count. L0/L1's narrowing kept SD 1.5's 8 heads per level and cut each inherited head into
  pieces (8 heads of 8 channels from 40-channel heads). SD 1.5 at 300 MB: 2 heads per level,
  [80, 160, 320, 320] channels, 8 groups; SDXL: [1, 2, 4] heads of 64.
- **Denoiser blocks in the distillation loss**: a UNet's levels, a transformer's kept blocks
  against the original's, on the double's channels, each with its own prompt contrast
  (`distil.block_pairs`, `Taps`).

## 0.3.0.dev3 (2026-12-05)

- **Prompt contrast in distillation** (`distil.contrast_loss`, `make(distil_contrast=3.0)`):
  every step also replays the call with another prompt's text conditioning (a denoiser: the
  same latents and timestep) or another prompt (a text encoder), and the loss adds the error of
  the double's difference between the two outputs relative to the original's. The second
  Kaggle run's L2 doubles of SD 1.5, SDXL and FLUX.2 [klein] matched their originals' outputs
  to relative errors of 0.23-0.39 and ignored their prompts (prompt spread 0.00-0.02x); on a
  synthetic SD 1.5, prompt agreement goes from -0.12 to 0.45 and CFG response from 0.18x to
  0.97x (contrast 3, 240 steps; docs/method.md, section 5b). Language models keep their KL.
- Kaggle notebooks, both written by `scripts/kaggle_notebooks.py` from one template:
  `doubler_kaggle.ipynb` (all models, statistics, behaviour, L0/L1/L2; `L2_STEPS = 600`) and
  `doubler_kaggle_l2_pipelines.ipynb`, the L2 experiment on SD 1.5 and SDXL alone (no L0/L1,
  FLUX.2 [klein] left out on purpose: about 2.5 hours for its L2 double now that each step has
  two passes), with its own results file (`RESULTS`, `doubler-l2-pipelines.zip`).

## 0.3.0.dev2 (2026-12-04)

After the first L2 run on real originals (Kaggle; docs/method.md, section 5b):

- **Layers chosen from the statistics**: first and last, then the blocks that change the
  residual stream's RMS more than 2x, then evenly spaced (`inherit.select`, `block_scores`).
  Qwen3 0.6B keeps its third layer, which makes its massive activation (`[0, 2, 14, 27]`).
  The choice is recorded (`inheritance.json`, `layers`) and distillation pairs hidden states by it.
- **Distillation loss relative to each channel's mean square** (floored at 1 % of the median
  channel's): the huge constant channels of Qwen-type residual streams no longer drown the
  prompt-dependent ones (FLUX.2's first L2 double ignored its prompt).
- **No L1 calibration of inherited blocks**: its factors match full-width statistics, which a
  subset of channels does not have; only the VAE's latents are still matched (`calibrate(...,
  vae_only=True)`). The report's activation and output scale checks warn at most for L2.
- Fix: the original is loaded for distillation with its weight files' `variant` (SD 1.5 and
  SDXL L2 doubles stopped there: `make(..., variant=...)`, the notebook passes the catalog's).
- Fix: encoders' distillation texts cycle (CLIP's L2 double stopped with an IndexError);
  pictures at 224 px at most (DINOv2's config says 518); language models distil on 16 sampled
  sequences per prompt (512).

## 0.3.0.dev1 (2026-12-04)

- **L2, first version**: `make(folder_with_weights, level="L2", ...)`.
  - `inherit.py`: every parameter of the double is a slice of the original's. Layers evenly
    spaced with first and last kept (leading layers where a pipeline reads by index); widths
    by one rule, `{s·w + j : s < n/w, j < w'}`, which cuts plain widths, fused weights (q/k/v,
    FLUX.2's fused attention + SwiGLU), whole heads and wired widths (SDXL's two encoders,
    FLUX.2's three encoder layers) consistently. Head sizes are kept at L2. An L2 double at
    the original's own size is the original, bit for bit.
  - `distil.py`: the original runs on inputs it makes itself (pipelines: every component's
    calls along its own trajectories, recorded on the CPU; language models: sampled
    sequences; encoders: procedural pictures and prompts); each component of the double
    learns its counterpart's outputs and kept layers' hidden states on the kept channels
    (`distil_steps`, `distil_lr`, `distil_prompts`, `teacher_dtype`, `offload`).
  - On a 4-layer Qwen3 trained here: 2-layer L2 doubles reach perplexity 14.9 inherited and
    4.7 after 150 distillation steps (original 2.6, L1 306,000); next-token agreement 44 % and
    80 % (L1 0 %).
  - The model card and `taken` say that an L2 double carries slices of the original's weights
    (a derivative, under its licence); behaviour is judged PASS/WARN/FAIL for L2.
- Kaggle notebook: `MAKE_L2` makes an L2 double of each model while its weights are here
  (`L2_BUDGET` 300 MB, `L2_MIN_LAYERS` 4, `L2_STEPS` 300).
- Behaviour: greedy answers up to 128 tokens (Qwen3 0.6B's do not stop within 32).
- CITATION.cff and .zenodo.json.

## 0.2.0.dev5 (2026-12-04)

- **Behaviour measures** (`calibrate/behaviour.py`; docs/method.md, section 5b): what an
  original does, comparable with any double. Diffusion: settling per step, CFG response, seed
  and prompt spread, agreement of the prompt effects on the final latents (the shared seed's
  noise cancels); language models: perplexity, next-token agreement, answer lengths; encoders:
  similarity structure of their outputs. `doubler stats` collects them (`--no-behaviour` to
  skip), the report measures the double the same way: INFO for L0/L1 (the baseline), judged
  for L2. `Spec.behaviour_steps` (8).
- Kaggle notebook: `BEHAVIOUR = True`; statistics without a behaviour run are collected again;
  behaviour lines are printed and listed in summary.md.

## 0.2.0.dev4 (2026-12-04)

- **Results on six real originals** (docs/method.md, section 5; README): statistics of SD 1.5,
  SDXL, FLUX.2 [klein] 4B, CLIP ViT-L/14, DINOv2 and Qwen3 0.6B on a Kaggle T4; every L1 double
  (29 to 49 MB) passes every check, block RMS within 1.03x of the original's except Qwen3 (2.39x)
  and FLUX.2's text encoder (1.62x), where L0 is 4x to 500x off.
- Those statistics are fixtures (`tests/fixtures/real-stats`, numbers only), and
  `tests/test_real_stats.py` makes L1 doubles of the configs-only fixtures against them: the
  three encoders in the offline job, the three pipelines (minutes each on a CPU) under the
  `slow` marker in a CI job of their own.
- The `load` check expects the dtype the original itself loads as: transformers' `dtype="auto"`
  follows config.json before the weights (SDXL's text encoders say float16 over float32 files),
  so their doubles no longer warn.
- Kaggle notebook: a download link for the zip in the last cell.

## 0.2.0.dev3 (2026-12-04)

- Fix: L1 on the GPU stopped at the VAE fit (`Expected all tensors to be on the same device`):
  the original's latent statistics stayed on the CPU. SD1.5, SDXL and FLUX.2 L1 doubles failed
  on Kaggle; CLIP, DINOv2 and Qwen3 have no VAE and passed. A GPU-only test covers it.

## 0.2.0.dev2 (2026-12-04)

- Fix: `config.effective` failed Qwen-Image's text encoder on the Hub: transformers 5 adds
  `rope_theta` to `rope_scaling` on load (and may drop the legacy `type`). Dict fields are
  compared on the keys both sides have.
- Version 0.2.0.dev2, so an installed doubler shows which code it is (0005 and 0006 kept dev1).
- docs/gradient-compat.md: the 2026-12-04 GRADIENT run (26 failures, same groups; GRADIENT's
  new step-counting tests are group 1, the GGUF group passes).

## 0.2.0.dev1 (2026-12-03)

- Fix: **CLIP and SD1.5 doubles stayed at full size** (1.6 and 1.2 GB on Kaggle). The real
  configs of `openai/clip-vit-large-patch14` and SD1.5's safety checker carry legacy
  `text_config_dict` / `vision_config_dict` twins, which transformers lets override
  `text_config` / `vision_config`: every edit was ignored. Edits now go to both (logged as
  changes), and the report checks that the config the class loads has the planned values
  (`config.effective`). Fixtures carry the twins.
- Fix: L1 found no embedders when they sit beside the `encoder` holding the stack (DINOv2, CLIP
  towers), so the stack's input could not be brought down to the original's and blocks stayed
  3x too large (the DINOv2 fail). The search goes up from the stack's parent until it finds them.
- Fix: SDXL's VAE overflows in fp16 (all-NaN latent statistics), which made SDXL's L1 report
  fail. VAE statistics are collected in float32 (except under sequential offload); inf/nan in
  them is marked, also in existing stats files, and they are then no target or comparison.
- **Doubles calibrate and are measured on the GPU** (`make(device=...)`, `doubler make|report
  --device`; default CUDA when present). Before, L1 calibration and the report's measurements
  ran on the CPU, which made a CLIP-L double take over 20 minutes on Kaggle.
- **Progress lines** (logger `doubler`, on in the CLI): statistics loading and driving, planning,
  building, each L1 calibration round with its time, and the report's summary.
- Kaggle notebook: statistics for all models first, then doubles in a separate cell
  (`MAKE_DOUBLES = False` skips it); progress shown; checks that warn or fail are printed and
  listed in `summary.md`; scratch space under `/kaggle/temp` when it exists; statistics with
  inf/nan from an earlier run are collected again; the zip leaves out weights unless
  `ZIP_WEIGHTS = True`.
- **Vocabulary maps** (`--vocab N`, `doubler.vocab`): the real tokenizer with about N tokens,
  closed under BPE merges, keeping specials, the alphabet, the pipeline's prompt templates
  (read from its source), the chat template and the calibration prompts; ids renumbered in
  order, `vocab_size` and token-id fields of configs and generation configs remapped. The
  report checks that templates tokenize identically and other text round-trips.
- **Kaggle notebook** (`notebooks/doubler_kaggle.ipynb`) replaces `scripts/kaggle_stats.py`:
  models by GRADIENT catalog id or Hub repo; download, statistics (float32 where it fits, bf16
  otherwise; offload chosen from size and VRAM), L0 and L1 doubles with reports, one zip.
- **GRADIENT's catalog is the source of repo locations** (`doubler.catalog`, `doubler fetch ID`):
  repo ids, download patterns, variants and dtypes from GRADIENT's `config/model_catalog.yaml`
  (GitHub by default, or `GRADIENT_CATALOG`). `doubler stats --variant`.
- Fix: files copied from the Hugging Face cache kept its read-only mode in the double, so
  rewriting them (vocabulary maps, L1 weights, reports) failed for non-root users (the `hub`
  CI job). Copies take contents only, and rewritten files are replaced, not written into.
- Statistics with inf/nan (an overflowing fp16 run) are marked; those blocks are not calibration
  targets, and the report warns.
- **Modular pipelines run from the folder** (`doubler.modular`): FLUX.3 doubles are run by the
  report and driven by `doubler stats` and L1 calibration (its transformer is calibrated now),
  with components loaded locally, sub-blocks of absent components (the prompt upsampler)
  dropped, and a text-only processor where the real one needs torchvision.

## 0.2.0.dev0 (2026-12-03)

- **L1 (statistics).** `doubler stats` runs an original with its weights on a fixed
  calibration spec and writes its activation statistics (per-block output RMS and max |x| per
  stream, output scales, VAE latent mean/std per channel) as a small JSON file;
  `doubler make --level L1 --stats FILE` calibrates the double's random weights to them,
  without the weights: embedders, residual writers block by block at matching depth
  fractions, the output module, the VAE's latent moments. `scripts/kaggle_stats.py` collects
  statistics of real originals on a Kaggle GPU.
- Report: with statistics (`_doubler/stats.json`, or `doubler report --stats`), the numerics
  group measures block RMS, output scale, latent distribution and fp16 overflow against the
  original, at L0 too.
- Wiring: field-aware expression ranking (a pooled field prefers pooled widths), widths of a
  double of a double follow the relations its source recorded, ambiguous matches are
  reported.
- Tests: synthetic originals (tests/synthetic.py) for L1 across LMs, CLIP, FLUX.1/2, SD 1.5.

## 0.1.0.dev1 (2026-12-03)

- Fix: denoiser widths were wired to any CLIP tower of the original width, including SD 1.5's
  safety checker; with a budget that narrows the text encoder (as on the real SD 1.5, whose
  safety checker and fp32 weights take most of 50 MB) the UNet followed the checker and the
  pipeline failed. Only text and image encoders are wiring sources now.
- Report: every wired width is re-evaluated from the double's own configs (`wiring` checks),
  so a wrong coupling shows even where the report cannot run the pipeline (modular FLUX.3).
- Hub tests: FLUX.1 [schnell] is gated on the Hub now; the CLIP fixture's preprocessor config
  matches the live one.
- Docs: the FLUX.3 GGUF failure in GRADIENT's suite is diagnosed (a GGUF transformer's `dtype`
  is uint8 and diffusers' modular FLUX.3 blocks cast latents to it).

## 0.1.0.dev0 (2026-12-03)

First session.

- `make(source, level, budget, out)` and the `doubler` CLI (`make`, `plan`, `report`, `gguf`).
- Configs-only snapshots of Hub repos or local folders; weights described from safetensors
  headers (dtype, parameter counts) and read by byte range only for latent BN statistics.
- L0 shrink rules: generic transformer stacks (by field names), CLIP/SigLIP, vision-language
  models (Qwen2.5-VL, Qwen3-VL), backbones (DINOv2/v3), UNets, VAEs (KL, FLUX.2, Wan/Qwen-Image),
  diffusion transformers (FLUX.1/2/3, SD3, Qwen-Image, and others by field names).
- Pipeline wiring: read layers from pipeline defaults (FLUX.2, FLUX.2 [klein], FLUX.3 modular),
  coupling widths re-derived from the original's relations, SDXL micro-conditioning, SD3's T5 floor.
- Budget search on the meta device: head-size halving where it helps, then uniform widening.
- Fidelity report v1 (`fidelity.json`, `fidelity.md`): interface, layout, numerics, behaviour,
  licence groups; recomputable from the double's folder alone.
- GGUF export of a component (diffusers key names).
- Offline fixtures for 12 model layouts, Hub tests (configs only), GRADIENT compatibility run.
