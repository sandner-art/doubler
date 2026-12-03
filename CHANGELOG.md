# Changelog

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
