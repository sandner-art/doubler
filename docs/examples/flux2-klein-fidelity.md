# Fidelity report: double of `black-forest-labs/FLUX.2-klein-4B (offline fixture)` (L0)

doubler 0.2.0.dev1 · revision `local` · 18 pass · 0 fail · 0 warn · 3 not measured at this level

## Interface

| | check | component | detail |
|---|---|---|---|
| ✅ | config.declared | text_encoder | 18 fields kept, 7 changed, each with a recorded reason |
| ✅ | config.declared | transformer | 12 fields kept, 4 changed, each with a recorded reason |
| ✅ | config.declared | vae | 16 fields kept, 3 changed, each with a recorded reason |
| ✅ | files.verbatim | · | 5 files byte-identical to the original (generation config, index, scheduler, tokenizer) |
| ✅ | load | text_encoder | loads as Qwen3ForCausalLM; weights bfloat16 |
| ✅ | load | transformer | loads as Flux2Transformer2DModel; weights bfloat16 |
| ✅ | load | vae | loads as AutoencoderKLFlux2; weights bfloat16 |
| ✅ | tokenizer | tokenizer | Qwen2Tokenizer, 372 tokens; round trip exact; max id 370 < embedding rows 151936; chat template present |
| ✅ | run | · | Flux2KleinPipeline runs (2 steps, 128x128, torch.bfloat16): images (1, 128, 128, 3), finite True |

## Layout

| | check | component | detail |
|---|---|---|---|
| ✅ | io.kept | transformer | kept: patch_size, in_channels, out_channels, guidance_embeds |
| ✅ | rope | transformer | axes_dims_rope [32, 32, 32, 32] |
| ✅ | vae.scale_factor | vae | 8 (original 8) |
| ✅ | io.kept | vae | kept: latent_channels, patch_size, in_channels, out_channels, sample_size |
| ✅ | taps | text_encoder | reads hidden_states[9, 18, 27]; double has 27 layers (Flux2KleinPipeline.__call__(text_encoder_out_layers=...)) |
| ✅ | wiring | transformer | joint_attention_dim = 240 = 3 x text_encoder.hidden (stacked layers) |
| ✅ | scheduler.sigmas | scheduler | FlowMatchEulerDiscreteScheduler: timesteps and sigmas equal for 4/16/28 steps |
| ✅ | latent.statistics | vae | 2 tensors copied verbatim: bn.running_mean, bn.running_var |

## Numerics

| | check | component | detail |
|---|---|---|---|
| ✅ | size | · | 35.0 MB (17.52M params) for a budget of 50.0 MB; original 7.98B params (0.2196%) |
| ➖ | activation.scale | · | per-block RMS ratio to the original: needs its statistics (doubler stats; L1) |
| ➖ | fp16.overflow | · | fp16 overflow behaviour: needs the original's statistics |

## Behaviour

| | check | component | detail |
|---|---|---|---|
| ➖ | behaviour | · | L0 doubles have random weights: no prompt following, settling or CFG response (L2) |
| ℹ️ | generation.length | · | random language models stop at once or never; generation_config.json kept verbatim |

## Licence

| | check | component | detail |
|---|---|---|---|
| ℹ️ | licence | · | original licence: apache-2.0; taken: configuration files; tokenizer, processor and scheduler files (verbatim); running statistics of the latent space (vae: bn.running_mean, bn.running_var) |

## Config changes

| component | field | original | double | kind | reason |
|---|---|---|---|---|---|
| text_encoder | `head_dim` | `128` | `32` | head_dim | head size halved 2x to fit the budget |
| text_encoder | `num_attention_heads` | `32` | `4` | heads | fewer attention heads |
| text_encoder | `num_key_value_heads` | `8` | `1` | heads | fewer key-value heads, same grouping ratio |
| text_encoder | `hidden_size` | `2560` | `80` | width | narrower stack |
| text_encoder | `intermediate_size` | `9728` | `304` | width | MLP width, same ratio to hidden |
| text_encoder | `num_hidden_layers` | `36` | `27` | depth | pipeline reads hidden_states[9, 18, 27] (Flux2KleinPipeline.__call__(text_encoder_out_layers=...)) |
| text_encoder | `max_window_layers` | `36` | `27` | remapped | sliding-window layers, same fraction of depth |
| vae | `block_out_channels` | `[128, 256, 512, 512]` | `[16, 32, 64, 64]` | width | narrower blocks, same number of levels (same scale factor) |
| vae | `norm_num_groups` | `32` | `8` | width | GroupNorm groups that divide the new widths |
| vae | `layers_per_block` | `2` | `1` | depth | one ResNet per level |
| transformer | `num_attention_heads` | `24` | `1` | heads | fewer attention heads, same head size |
| transformer | `num_layers` | `5` | `2` | depth | shallower stack |
| transformer | `num_single_layers` | `20` | `2` | depth | shallower stack |
| transformer | `joint_attention_dim` | `7680` | `240` | wired | = 3 x text_encoder.hidden (stacked layers), as in the original |

## Components

| component | class | dtype | params | original params | knobs |
|---|---|---|---|---|---|
| text_encoder | Qwen3ForCausalLM | bfloat16 | 14.82M | 4.02B | s=0 r=2 |
| vae | AutoencoderKLFlux2 | bfloat16 | 1.03M | 84.00M | s=0 r=0 |
| transformer | Flux2Transformer2DModel | bfloat16 | 1.67M | 3.88B | s=0 r=0 |
