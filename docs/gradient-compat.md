# GRADIENT's test suite on L0 doubles (2026-12-03)

`scripts/gradient_compat.sh` runs GRADIENT's own tests with `tests/helpers.py` replaced by
`examples/gradient_helpers.py`, which builds L0 doubles (from doubler's offline fixtures) instead
of GRADIENT's hand-written tiny models. Same machine, same packages (diffusers 0.43.0,
transformers 5.25.1, torch 2.15 CPU), two SSE streaming tests deselected in both runs because
they hang in the sandbox regardless of the model.

| Run | Passed | Failed | Skipped |
|---|---|---|---|
| GRADIENT's tiny models | all | 0 | 5 (torchao, checkout) |
| L0 doubles | 333 | 24 | 5 |
| L0 doubles, CI 2026-12-04 (GRADIENT with its new `test_step_counting.py`) | | 26 | 5 |
| L0 doubles, CI 2026-12-06 (doubler 0.3.0.dev8) | | 26: the same tests | 5 |

**In CI** (0.3.0): the 26 tests are listed in `scripts/gradient_known_failures.txt` and
`gradient_compat.sh` deselects them (`KNOWN=0` runs them too), so the `gradient` job passes when
every other GRADIENT test passes on doubles, and fails on anything new: a GRADIENT change that
breaks on a real layout, or a doubler change that breaks GRADIENT. A test leaves the list when
GRADIENT makes it read the loaded model instead of its tiny model's constants (counting
`len(scheduler.timesteps)` calls, shifting by the UNet's stride, reading widths and block
counts). The job stays `continue-on-error`: GRADIENT's own commits should not block doubler's.

The failures are the useful part. None is a crash in a double; they fall into four groups. In
the 2026-12-04 run the GGUF group (3) passes, and group 1 has grown by GRADIENT's new
step-counting tests, which fail for the same reason as the rest of it.

## 1. Real-model behaviour the tiny models hid (7 tests)

**SD 1.5's own scheduler calls the UNet steps + 1 times.** GRADIENT's tiny SD uses
`EulerDiscreteScheduler`; the real `stable-diffusion-v1-5` ships `PNDMScheduler` with
`skip_prk_steps`, whose timesteps have length `num_inference_steps + 1`. Tests that count
callbacks, applied guidance steps or preview frames per step see 5 for 4 steps:

- `test_queue.py::test_submit_runs_and_saves`, `::test_live_preview`
- `test_regions.py::test_the_same_prompt_everywhere_is_a_plain_render`,
  `::test_without_cfg_the_whole_batch_is_conditional[1.0]`
- `test_lab_maps.py::test_guidance_map` (7 entries for 6 steps)
- `test_refocus.py::test_spatial_guidance_equals_the_scale_it_asks_for` (applied 7, expected 6)
- `test_step_counting.py::test_text_to_image_counts_every_call[Default-4]`, `[PNDMScheduler-13]`,
  `::test_image_to_image_counts_the_tail_it_runs[Default-0.5-2]`, `[PNDMScheduler-0.5-11]`,
  `[Default-0.8-3]` (2026-12-04): the expected counts are constants for the tiny model's Euler
  ("Default") and for a PNDM config without `skip_prk_steps` (3 x 4 + 1 = 13); SD 1.5's own PNDM
  skips the Runge-Kutta warm-up, so both give steps + 1 = 5 here (3 of 2, 4 of 3 for img2img).
  Counting `len(scheduler.timesteps)` after `set_timesteps` would hold for both models.
- `test_prompt_syntax.py::test_prompt_editing_switches_mid_render` (`[cat:dog:0.25]` switches
  at step 2, expected 1) and `test_styles.py::test_render_with_styles` (`style_start=0.5` at
  step 3, expected 2): the switch step is a fraction of 5 timesteps, not of 4 steps.

This is what a user loading the real SD 1.5 with its default scheduler gets; step counting in
GRADIENT (progress, previews, per-step maps) should not assume one model call per step.

**Seamless tiling is shift-equivariant only at the UNet's total stride.**
`test_tiling.py::test_circular_padding_makes_the_render_shift_equivariant` and `::test_one_axis_only`
roll the latents by (4, 6). With circular padding, a UNet is equivariant to shifts that are
multiples of its total downsampling (2 for the tiny 2-level UNet, 8 latent pixels for SD 1.5's
4 levels). The property the test states holds for the real model only at multiples of 8.

## 2. Tests written against the tiny layout (11 tests)

- **VAE scale factor and latent channels** (the brief's first lesson):
  `test_flux3.py::test_steps_reach_probes_and_the_preview` expects `(1, 256, 16)` latent tokens,
  `::test_pack_inverts_unpack` builds 256 tokens for a 4 x 4 grid: both encode the tiny FLUX.3
  VAE (2 levels, 4 latent channels). The real layout (8x, 32 channels, 2x2 patchify) gives
  `(1, 16, 128)` at 64 px.
- **Layer names that do not exist on the real model**: `test_injection.py` injects into
  `up_blocks.0.attentions.1`; real SD 1.5's `up_blocks.0` is an `UpBlock2D` with no attention
  (the tiny UNet's first up block happens to be a cross-attention block).
- **Block counts**: `test_concept_attention.py` (4 tests) expects 4 double and 3 single FLUX.2
  blocks, token positions from the word-level tokenizer, and the message "0-3". The doubles have
  2 + 2 blocks (`min_layers=2`) and the real BPE tokenizer.
- **Hard-coded widths**: `test_embed.py` (CLIP width 16), `test_embeddings.py` (3 tests:
  textual-inversion files of width 16 refused by the width-128 text encoder, which GRADIENT
  correctly reports as a misfit), `test_prompt_syntax.py::test_long_prompts_and_weights`.

These would fail on the real models too; they are candidates for tests that read sizes from the
loaded model instead of constants.

## 3. A GGUF path not exercised before (3 tests): diagnosed

`test_flux3.py::test_gguf_only_download_renders_with_a_gguf`,
`test_flux3_explorer.py::test_a_gguf`, `test_quantization.py::test_precision_says_a_for_gguf_model_needs_one`:

```
RuntimeError: expected m1 and m2 to have the same dtype, but got: unsigned char != c10::BFloat16
  at Flux3Transformer2DModel.forward -> self.timestep_embedder(image_temb.to(dtype)) -> linear_1
```

The uint8 operand is the *input*, not the weight. diffusers' FLUX.3 modular blocks cast the
latents to `components.transformer.dtype` (`modular_pipelines/flux3/denoise.py`, lines 117 and
194; `inputs.py`, lines 152 and 232), and `ModelMixin.dtype` is the dtype of the model's first
parameter. In a GGUF-loaded transformer that parameter is `timestep_embedder.linear_1.weight`,
a Q8_0 `GGUFParameter` whose storage is `torch.uint8`, so the latents become uint8 and the
transformer computes `dtype = hidden_states.dtype` from them. Reproduced outside GRADIENT:

```python
t = Flux3Transformer2DModel.from_single_file(gguf, quantization_config=GGUFQuantizationConfig(
    compute_dtype=torch.bfloat16), config=double, subfolder="transformer")
t.dtype  # torch.uint8
```

GRADIENT's tiny transformer has an 8/16-wide first layer, which the test's GGUF writer keeps in
F32 (Q8_0 needs rows that are a multiple of 32), so `transformer.dtype` was float there. In a
real FLUX.3 GGUF that layer (256 inputs) is quantized like in the double, so real GGUF users
would hit the same error. It is a diffusers issue (the modular FLUX.3 blocks should use the GGUF
compute dtype, as `FluxPipeline` takes the latents' dtype from the prompt embeddings);
GRADIENT can work around it by giving the blocks the compute dtype for GGUF transformers.

## 4. A test that expects a warning (1 test)

`test_quiet_startup.py::test_loading_and_branches_are_quiet` expects GRADIENT to have silenced a
"modules that should be kept in float32: ['norm']" warning that the tiny model triggers; the
doubles do not trigger it, so the list of silenced messages is empty.

## Next

- make the step-counting and tiling tests scheduler- and stride-aware (group 1) and size-aware
  (group 2) in GRADIENT, then make the compat job required;
- report the FLUX.3 GGUF dtype issue to diffusers and work around it in GRADIENT (group 3);
- a `--min-layers 4` variant for tests that address specific blocks.
