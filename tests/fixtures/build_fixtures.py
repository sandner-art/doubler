"""Write the offline fixtures: configs-only snapshots of real models, as on the Hub.

    python tests/fixtures/build_fixtures.py

Each fixture is a folder laid out like its Hub repo, holding:

- the original's configs (model_index / modular index, component config.json files, scheduler
  configs, processor configs, the model card's licence front matter), transcribed from the Hub
  repos named in SOURCES below (the `hub` tests in CI compare them with the live repos);
- small *toy* tokenizers with the original's tokenizer classes, special tokens and chat
  templates (the real vocabularies are large; the `hub` tests use the real ones);
- *header-only* safetensors stubs that describe the original weights' dtypes and parameter
  counts (no data), as the Hub serves them by range request. The FLUX.2 VAE stub also carries
  batch-norm running statistics (synthetic values) so statistic copying is tested end to end.

Values marked "approximate" in SOURCES were not verified against the Hub when written.

Fixtures in PUBLISHED hold the original's files as published (configs, tokenizer, chat template,
copied from a download); this script writes only their weight stubs and model card and leaves
the rest as committed.
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

HERE = Path(__file__).parent
CORPUS = [
    "a lighthouse on a rocky coast at sunset, dramatic clouds",
    "a red dog on a green hill", "a blue cat in a castle", "photo of a tree, painting of the sea",
    "Hello, double.", "user assistant system", "1024 x 768",
] * 8  # fmt: skip

# ------------------------------------------------------------------------- shared configs
CLIP_L = {
    "architectures": ["CLIPTextModel"], "attention_dropout": 0.0, "bos_token_id": 0, "dropout": 0.0,
    "eos_token_id": 2, "hidden_act": "quick_gelu", "hidden_size": 768, "initializer_factor": 1.0,
    "initializer_range": 0.02, "intermediate_size": 3072, "layer_norm_eps": 1e-05,
    "max_position_embeddings": 77, "model_type": "clip_text_model", "num_attention_heads": 12,
    "num_hidden_layers": 12, "pad_token_id": 1, "projection_dim": 768, "torch_dtype": "float32",
    "vocab_size": 49408,
}  # fmt: skip
CLIP_G = {
    **CLIP_L, "architectures": ["CLIPTextModelWithProjection"], "hidden_act": "gelu",
    "hidden_size": 1280, "intermediate_size": 5120, "num_attention_heads": 20, "num_hidden_layers": 32,
    "projection_dim": 1280, "torch_dtype": "float16",
}  # fmt: skip
T5_XXL = {
    "architectures": ["T5EncoderModel"], "d_ff": 10240, "d_kv": 64, "d_model": 4096,
    "decoder_start_token_id": 0, "dense_act_fn": "gelu_new", "dropout_rate": 0.1, "eos_token_id": 1,
    "feed_forward_proj": "gated-gelu", "initializer_factor": 1.0, "is_encoder_decoder": True,
    "is_gated_act": True, "layer_norm_epsilon": 1e-06, "model_type": "t5", "num_decoder_layers": 24,
    "num_heads": 64, "num_layers": 24, "output_past": True, "pad_token_id": 0,
    "relative_attention_max_distance": 128, "relative_attention_num_buckets": 32,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True, "vocab_size": 32128,
}  # fmt: skip
SD_VAE = {
    "_class_name": "AutoencoderKL", "act_fn": "silu", "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4, "in_channels": 3, "latent_channels": 4,
    "layers_per_block": 2, "norm_num_groups": 32, "out_channels": 3, "sample_size": 512,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
}  # fmt: skip
DIT_VAE = {
    **SD_VAE, "latent_channels": 16, "sample_size": 1024, "use_quant_conv": False,
    "use_post_quant_conv": False, "force_upcast": True, "mid_block_add_attention": True,
}  # fmt: skip
FLOW_DYNAMIC = {
    "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256, "base_shift": 0.5,
    "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000, "shift": 3.0,
    "use_dynamic_shifting": True,
}  # fmt: skip
EULER_SD = {
    "_class_name": "EulerDiscreteScheduler", "beta_end": 0.012, "beta_schedule": "scaled_linear",
    "beta_start": 0.00085, "clip_sample": False, "interpolation_type": "linear",
    "num_train_timesteps": 1000, "prediction_type": "epsilon", "sample_max_value": 1.0,
    "set_alpha_to_one": False, "skip_prk_steps": True, "steps_offset": 1,
    "timestep_spacing": "leading", "trained_betas": None, "use_karras_sigmas": False,
}  # fmt: skip
QWEN_CHAT = (
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
    "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
    "{% if enable_thinking is defined and enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}"
    "{% endif %}{% endif %}"
)
QWEN_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                 "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]  # fmt: skip
QWEN3_4B = {
    "architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
    "hidden_size": 2560, "initializer_range": 0.02, "intermediate_size": 9728,
    "max_position_embeddings": 40960, "max_window_layers": 36, "model_type": "qwen3",
    "num_attention_heads": 32, "num_hidden_layers": 36, "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000, "sliding_window": None,
    "tie_word_embeddings": True, "torch_dtype": "bfloat16", "use_cache": True,
    "use_sliding_window": False, "vocab_size": 151936,
}  # fmt: skip

# name -> (hub repo, notes)
SOURCES = {
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5", "configs transcribed"),
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", "configs transcribed"),
    "sd35m": ("stabilityai/stable-diffusion-3.5-medium", "configs transcribed; dtypes approximate"),
    "flux1-dev": ("black-forest-labs/FLUX.1-dev", "configs transcribed"),
    "flux2-klein": ("black-forest-labs/FLUX.2-klein-4B", "approximate: transformer sizes from the 4B card"),
    "flux3-klein": ("black-forest-labs/flux-3-image-klein", "configs, tokenizer and chat template as published "
                    "(revision 3b767ff9, fetched on Kaggle 2026-12-09); the weight files are doubler's headers-only stubs"),
    "flux3-klein-base": ("black-forest-labs/flux-3-image-klein-base", "configs, tokenizer and chat template as "
                         "published (revision 617a4602, fetched on Kaggle 2026-12-09); the weight files are "
                         "doubler's headers-only stubs"),
    "qwen-image": ("Qwen/Qwen-Image", "configs transcribed; scheduler approximate"),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "config transcribed"),
    "clip-vit-l": ("openai/clip-vit-large-patch14", "config transcribed (main fields and the legacy *_config_dict twins)"),
    "siglip-so400m": ("google/siglip-so400m-patch14-384", "config transcribed (main fields)"),
    "dinov2-base": ("facebook/dinov2-base", "config transcribed"),
}  # fmt: skip


# ------------------------------------------------------------------------- writers
def w(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        path.write_text(obj, encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def card(root: Path, licence: str, name: str | None = None, link: str | None = None) -> None:
    lines = ["---", f"license: {licence}"]
    if name:
        lines.append(f"license_name: {name}")
    if link:
        lines.append(f"license_link: {link}")
    w(root / "README.md", "\n".join(lines + ["---", "", "Fixture: configs only.", ""]))


def stub(path: Path, tensors: dict[str, tuple[str, list[int]]], data: dict | None = None) -> None:
    """A safetensors file whose header describes tensors; only those in `data` have bytes."""
    data = data or {}
    header, blobs, off = {}, [], 0
    for name, raw in data.items():  # tensors with data first
        dtype, shape, buf = raw
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(buf)]}
        blobs.append(buf)
        off += len(buf)
    for name, (dtype, shape) in tensors.items():  # described only
        n = 1
        for s in shape:
            n *= s
        size = n * {"F32": 4, "BF16": 2, "F16": 2}[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + size]}
        off += size
    header["__metadata__"] = {
        "doubler_fixture": "header-only stub: describes the original's tensors"
    }
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def clip_tokenizer(folder: Path, pad: str = "<|endoftext|>") -> None:
    vocab: dict[str, int] = {}
    for c in range(33, 127):
        vocab.setdefault(chr(c), len(vocab))
        vocab.setdefault(chr(c) + "</w>", len(vocab))
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    w(folder / "vocab.json", vocab)
    w(folder / "merges.txt", "#version: 0.2\n")
    sp = {"bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>",
          "pad_token": pad}  # fmt: skip
    w(folder / "tokenizer_config.json", {"tokenizer_class": "CLIPTokenizer", "model_max_length": 77,
                                         "do_lower_case": True, **sp})  # fmt: skip
    w(folder / "special_tokens_map.json", sp)


def t5_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

    # a fixed unigram vocabulary (training is not deterministic): words, then single characters
    words = sorted({w.strip(",.").lower() for line in CORPUS for w in line.split()})
    chars = sorted({c for line in CORPUS for c in line.lower() if not c.isspace()})
    pieces = [("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), ("\u2581", -2.0)]
    pieces += [("\u2581" + w, -5.0) for w in words] + [(c, -8.0) for c in chars]
    u = Tokenizer(models.Unigram(pieces, unk_id=2))
    u.pre_tokenizer = pre_tokenizers.Metaspace()
    u.decoder = decoders.Metaspace()
    u.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    folder.mkdir(parents=True, exist_ok=True)
    u.save(str(folder / "tokenizer.json"))
    w(folder / "tokenizer_config.json", {"tokenizer_class": "T5Tokenizer", "eos_token": "</s>",
                                         "pad_token": "<pad>", "unk_token": "<unk>",
                                         "model_max_length": 512, "extra_ids": 0})  # fmt: skip
    w(
        folder / "special_tokens_map.json",
        {"eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"},
    )


def qwen_tokenizer(
    folder: Path, cls: str = "Qwen2Tokenizer", template_file: str | None = None
) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS, trainers.BpeTrainer(
        vocab_size=400, special_tokens=QWEN_SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    cfg = {"tokenizer_class": cls, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
           "model_max_length": 131072, "additional_special_tokens": QWEN_SPECIALS[1:]}  # fmt: skip
    if template_file:
        w(
            folder / template_file,
            QWEN_CHAT if template_file.endswith(".jinja") else {"chat_template": QWEN_CHAT},
        )
    else:
        cfg["chat_template"] = QWEN_CHAT
    w(folder / "tokenizer_config.json", cfg)


# ------------------------------------------------------------------------- fixtures
def sd15(root: Path) -> None:
    w(root / "model_index.json", {
        "_class_name": "StableDiffusionPipeline", "_diffusers_version": "0.6.0",
        "feature_extractor": ["transformers", "CLIPImageProcessor"],
        "safety_checker": ["stable_diffusion", "StableDiffusionSafetyChecker"],
        "scheduler": ["diffusers", "PNDMScheduler"], "text_encoder": ["transformers", "CLIPTextModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"], "unet": ["diffusers", "UNet2DConditionModel"],
        "vae": ["diffusers", "AutoencoderKL"]})  # fmt: skip
    w(root / "unet/config.json", {
        "_class_name": "UNet2DConditionModel", "_diffusers_version": "0.6.0", "act_fn": "silu",
        "attention_head_dim": 8, "block_out_channels": [320, 640, 1280, 1280], "center_input_sample": False,
        "cross_attention_dim": 768, "down_block_types": ["CrossAttnDownBlock2D"] * 3 + ["DownBlock2D"],
        "downsample_padding": 1, "flip_sin_to_cos": True, "freq_shift": 0, "in_channels": 4,
        "layers_per_block": 2, "mid_block_scale_factor": 1, "norm_eps": 1e-05, "norm_num_groups": 32,
        "out_channels": 4, "sample_size": 64,
        "up_block_types": ["UpBlock2D"] + ["CrossAttnUpBlock2D"] * 3})  # fmt: skip
    w(root / "vae/config.json", SD_VAE)
    w(root / "text_encoder/config.json", CLIP_L)
    w(root / "safety_checker/config.json", {
        "architectures": ["StableDiffusionSafetyChecker"], "initializer_factor": 1.0,
        "logit_scale_init_value": 2.6592, "model_type": "clip", "projection_dim": 768,
        "text_config": {k: v for k, v in CLIP_L.items() if k not in ("architectures", "torch_dtype")},
        "vision_config": {"hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 16,
                          "num_hidden_layers": 24, "patch_size": 14, "image_size": 224,
                          "model_type": "clip_vision_model", "hidden_act": "quick_gelu"},
        "text_config_dict": {"hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12,
                             "num_hidden_layers": 12},
        "vision_config_dict": {"hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 16,
                               "num_hidden_layers": 24, "patch_size": 14},
        "torch_dtype": "float32"})  # fmt: skip
    w(root / "scheduler/scheduler_config.json", {
        "_class_name": "PNDMScheduler", "_diffusers_version": "0.6.0", "beta_end": 0.012,
        "beta_schedule": "scaled_linear", "beta_start": 0.00085, "num_train_timesteps": 1000,
        "set_alpha_to_one": False, "skip_prk_steps": True, "steps_offset": 1, "trained_betas": None,
        "clip_sample": False})  # fmt: skip
    w(root / "feature_extractor/preprocessor_config.json", {
        "crop_size": 224, "do_center_crop": True, "do_convert_rgb": True, "do_normalize": True,
        "do_resize": True, "feature_extractor_type": "CLIPFeatureExtractor",
        "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
        "resample": 3, "size": 224})  # fmt: skip
    clip_tokenizer(root / "tokenizer")
    card(root, "creativeml-openrail-m")


def sdxl(root: Path) -> None:
    w(root / "model_index.json", {
        "_class_name": "StableDiffusionXLPipeline", "_diffusers_version": "0.19.0.dev0",
        "force_zeros_for_empty_prompt": True, "scheduler": ["diffusers", "EulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
        "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "CLIPTokenizer"],
        "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]})  # fmt: skip
    w(root / "unet/config.json", {
        "_class_name": "UNet2DConditionModel", "_diffusers_version": "0.19.0.dev0", "act_fn": "silu",
        "addition_embed_type": "text_time", "addition_embed_type_num_heads": 64,
        "addition_time_embed_dim": 256, "attention_head_dim": [5, 10, 20],
        "block_out_channels": [320, 640, 1280], "center_input_sample": False, "class_embed_type": None,
        "class_embeddings_concat": False, "conv_in_kernel": 3, "conv_out_kernel": 3,
        "cross_attention_dim": 2048, "cross_attention_norm": None,
        "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
        "downsample_padding": 1, "dual_cross_attention": False, "encoder_hid_dim": None,
        "encoder_hid_dim_type": None, "flip_sin_to_cos": True, "freq_shift": 0, "in_channels": 4,
        "layers_per_block": 2, "mid_block_only_cross_attention": None, "mid_block_scale_factor": 1,
        "mid_block_type": "UNetMidBlock2DCrossAttn", "norm_eps": 1e-05, "norm_num_groups": 32,
        "num_attention_heads": None, "num_class_embeds": None, "only_cross_attention": False,
        "out_channels": 4, "projection_class_embeddings_input_dim": 2816, "resnet_out_scale_factor": 1.0,
        "resnet_skip_time_act": False, "resnet_time_scale_shift": "default", "sample_size": 128,
        "time_cond_proj_dim": None, "time_embedding_act_fn": None, "time_embedding_dim": None,
        "time_embedding_type": "positional", "timestep_post_act": None,
        "transformer_layers_per_block": [1, 2, 10],
        "up_block_types": ["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
        "upcast_attention": None, "use_linear_projection": True})  # fmt: skip
    w(
        root / "vae/config.json",
        {**SD_VAE, "force_upcast": True, "scaling_factor": 0.13025, "sample_size": 1024},
    )
    w(root / "text_encoder/config.json", {**CLIP_L, "torch_dtype": "float16"})
    w(root / "text_encoder_2/config.json", CLIP_G)
    w(root / "scheduler/scheduler_config.json", EULER_SD)
    clip_tokenizer(root / "tokenizer")
    clip_tokenizer(root / "tokenizer_2", pad="!")
    stub(root / "unet/diffusion_pytorch_model.safetensors", {"params": ("F32", [2567463684])})
    card(root, "openrail++")


def sd35m(root: Path) -> None:
    w(root / "model_index.json", {
        "_class_name": "StableDiffusion3Pipeline", "_diffusers_version": "0.31.0.dev0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
        "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
        "text_encoder_3": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "CLIPTokenizer"],
        "tokenizer_3": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "SD3Transformer2DModel"], "vae": ["diffusers", "AutoencoderKL"]})  # fmt: skip
    w(root / "transformer/config.json", {
        "_class_name": "SD3Transformer2DModel", "_diffusers_version": "0.31.0.dev0",
        "attention_head_dim": 64, "caption_projection_dim": 1536,
        "dual_attention_layers": list(range(13)), "in_channels": 16, "joint_attention_dim": 4096,
        "num_attention_heads": 24, "num_layers": 24, "out_channels": 16, "patch_size": 2,
        "pooled_projection_dim": 2048, "pos_embed_max_size": 384, "qk_norm": "rms_norm",
        "sample_size": 128})  # fmt: skip
    w(root / "vae/config.json", {**DIT_VAE, "scaling_factor": 1.5305, "shift_factor": 0.0609})
    w(root / "text_encoder/config.json", {**CLIP_L, "architectures": ["CLIPTextModelWithProjection"],
                                          "torch_dtype": "float16"})  # fmt: skip
    w(root / "text_encoder_2/config.json", CLIP_G)
    w(root / "text_encoder_3/config.json", {**T5_XXL, "torch_dtype": "float16"})
    w(root / "scheduler/scheduler_config.json", {"_class_name": "FlowMatchEulerDiscreteScheduler",
                                                 "num_train_timesteps": 1000, "shift": 3.0})  # fmt: skip
    clip_tokenizer(root / "tokenizer")
    clip_tokenizer(root / "tokenizer_2", pad="!")
    t5_tokenizer(root / "tokenizer_3")
    stub(
        root / "transformer/diffusion_pytorch_model.safetensors", {"params": ("BF16", [2243000000])}
    )
    card(root, "other", "stabilityai-ai-community", "LICENSE.md")


def flux1_dev(root: Path) -> None:
    w(root / "model_index.json", {
        "_class_name": "FluxPipeline", "_diffusers_version": "0.30.0.dev0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "FluxTransformer2DModel"], "vae": ["diffusers", "AutoencoderKL"]})  # fmt: skip
    w(root / "transformer/config.json", {
        "_class_name": "FluxTransformer2DModel", "_diffusers_version": "0.30.0.dev0",
        "attention_head_dim": 128, "axes_dims_rope": [16, 56, 56], "guidance_embeds": True,
        "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24, "num_layers": 19,
        "num_single_layers": 38, "patch_size": 1, "pooled_projection_dim": 768})  # fmt: skip
    w(root / "vae/config.json", {**DIT_VAE, "scaling_factor": 0.3611, "shift_factor": 0.1159})
    w(root / "text_encoder/config.json", {**CLIP_L, "torch_dtype": "bfloat16"})
    w(root / "text_encoder_2/config.json", T5_XXL)
    w(root / "scheduler/scheduler_config.json", FLOW_DYNAMIC)
    clip_tokenizer(root / "tokenizer")
    t5_tokenizer(root / "tokenizer_2")
    stub(
        root / "transformer/diffusion_pytorch_model.safetensors",
        {"params": ("BF16", [11901408320])},
    )
    stub(root / "vae/diffusion_pytorch_model.safetensors", {"params": ("BF16", [83819683])})
    stub(root / "text_encoder_2/model.safetensors", {"params": ("BF16", [4762310656])})
    card(root, "other", "flux-1-dev-non-commercial-license", "LICENSE.md")


def flux2_klein(root: Path) -> None:
    import torch

    w(root / "model_index.json", {
        "_class_name": "Flux2KleinPipeline", "_diffusers_version": "0.37.0.dev0", "is_distilled": True,
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3ForCausalLM"], "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["diffusers", "Flux2Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLFlux2"]})  # fmt: skip
    w(root / "transformer/config.json", {
        "_class_name": "Flux2Transformer2DModel", "_diffusers_version": "0.37.0.dev0",
        "attention_head_dim": 128, "axes_dims_rope": [32, 32, 32, 32], "eps": 1e-06,
        "guidance_embeds": False, "in_channels": 128, "joint_attention_dim": 7680, "mlp_ratio": 3.0,
        "num_attention_heads": 24, "num_layers": 5, "num_single_layers": 20, "out_channels": None,
        "patch_size": 1, "rope_theta": 2000, "timestep_guidance_channels": 256})  # fmt: skip
    w(root / "vae/config.json", {
        "_class_name": "AutoencoderKLFlux2", "_diffusers_version": "0.37.0.dev0", "act_fn": "silu",
        "batch_norm_eps": 0.0001, "batch_norm_momentum": 0.1, "block_out_channels": [128, 256, 512, 512],
        "decoder_block_out_channels": None, "down_block_types": ["DownEncoderBlock2D"] * 4,
        "in_channels": 3, "latent_channels": 32, "layers_per_block": 2, "mid_block_add_attention": True,
        "norm_num_groups": 32, "out_channels": 3, "patch_size": [2, 2], "sample_size": 1024,
        "up_block_types": ["UpDecoderBlock2D"] * 4, "use_post_quant_conv": True, "use_quant_conv": True})  # fmt: skip
    w(root / "text_encoder/config.json", QWEN3_4B)
    w(root / "text_encoder/generation_config.json", {"bos_token_id": 151643, "eos_token_id": [151645, 151643],
                                                     "do_sample": True, "temperature": 0.6, "top_p": 0.95})  # fmt: skip
    w(root / "scheduler/scheduler_config.json", FLOW_DYNAMIC)
    qwen_tokenizer(root / "tokenizer")
    stub(
        root / "transformer/diffusion_pytorch_model.safetensors", {"params": ("BF16", [3875000000])}
    )
    stub(root / "text_encoder/model.safetensors", {"params": ("BF16", [4022468096])})
    mean = torch.linspace(-0.5, 0.5, 128, dtype=torch.float32)
    var = torch.linspace(0.5, 2.0, 128, dtype=torch.float32)
    stub(root / "vae/diffusion_pytorch_model.safetensors", {"params": ("BF16", [84000000])}, data={
        "bn.running_mean": ("F32", [128], mean.numpy().tobytes()),
        "bn.running_var": ("F32", [128], var.numpy().tobytes())})  # fmt: skip
    card(root, "apache-2.0")


# Fixtures whose configs and tokenizer are the published files (see the module docstring)
PUBLISHED = {"flux3-klein", "flux3-klein-base"}


def flux3_klein_stubs(root: Path) -> None:
    """What doubler writes into the published FLUX.3 [klein] fixtures: weights and card."""
    stub(
        root / "transformer/diffusion_pytorch_model.safetensors", {"params": ("BF16", [4500000000])}
    )
    stub(root / "text_encoder/model.safetensors", {"params": ("BF16", [4437815808])})
    card(root, "other", "flux-non-commercial-license")


def flux3_klein(root: Path, distilled: bool = True) -> None:
    """FLUX.3 [klein] from diffusers 0.43's class defaults, as before the published configs
    (not in BUILDERS' use for the fixtures: kept to rebuild one where the download is gone)."""
    repo = "black-forest-labs/flux-3-image-klein" + ("" if distilled else "-base")
    blocks = "Flux3DistilledAutoBlocks" if distilled else "Flux3AutoBlocks"
    pipe = "Flux3DistilledModularPipeline" if distilled else "Flux3ModularPipeline"

    def spec(sub, lib, cls):
        return [lib, cls, {"pretrained_model_name_or_path": repo, "revision": None, "subfolder": sub,
                           "type_hint": [lib, cls], "variant": None}]  # fmt: skip

    w(root / "modular_model_index.json", {
        "_blocks_class_name": blocks, "_class_name": pipe,
        "_diffusers_version": "0.43.0", "prompt_upsampler": [None, None],
        "prompt_upsampler_processor": [None, None],
        "text_encoder": spec("text_encoder", "transformers", "Qwen3VLForConditionalGeneration"),
        "tokenizer": spec("text_encoder", "transformers", "Qwen3VLProcessor"),
        "transformer": spec("transformer", "diffusers", "Flux3Transformer2DModel"),
        "vae": spec("vae", "diffusers", "AutoencoderKLFlux2")})  # fmt: skip
    w(root / "transformer/config.json", {
        "_class_name": "Flux3Transformer2DModel", "_diffusers_version": "0.43.0", "attention_head_dim": 128,
        "axes_dims_rope": [32, 32, 32, 32], "cond_in_channels": 128, "eps": 1e-06, "flow_map": distilled,
        "in_channels": 128, "joint_attention_dim": 20480, "mlp_ratio": 3.0, "num_attention_heads": 24,
        "num_layers": 5, "num_single_layers": 28, "rope_theta": 10000, "timestep_channels": 256})  # fmt: skip
    w(root / "vae/config.json", {
        "_class_name": "AutoencoderKLFlux2", "_diffusers_version": "0.43.0", "act_fn": "silu",
        "batch_norm_eps": 0.0001, "batch_norm_momentum": 0.1, "block_out_channels": [128, 256, 512, 512],
        "decoder_block_out_channels": None, "down_block_types": ["DownEncoderBlock2D"] * 4,
        "in_channels": 3, "latent_channels": 32, "layers_per_block": 2, "mid_block_add_attention": True,
        "norm_num_groups": 32, "out_channels": 3, "patch_size": [2, 2], "sample_size": 1024,
        "up_block_types": ["UpDecoderBlock2D"] * 4, "use_post_quant_conv": True, "use_quant_conv": True})  # fmt: skip
    w(root / "text_encoder/config.json", {
        "architectures": ["Qwen3VLForConditionalGeneration"], "dtype": "bfloat16", "image_token_id": 151655,
        "model_type": "qwen3_vl", "tie_word_embeddings": True, "video_token_id": 151656,
        "vision_end_token_id": 151653, "vision_start_token_id": 151652,
        "text_config": {
            "attention_bias": False, "attention_dropout": 0.0, "head_dim": 128, "hidden_act": "silu",
            "hidden_size": 2560, "initializer_range": 0.02, "intermediate_size": 9728,
            "max_position_embeddings": 262144, "model_type": "qwen3_vl_text", "num_attention_heads": 32,
            "num_hidden_layers": 36, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [24, 20, 20],
                                "rope_theta": 5000000, "rope_type": "default"},
            "use_cache": True, "vocab_size": 151936},
        "vision_config": {
            "deepstack_visual_indexes": [5, 11, 17], "depth": 24, "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1024, "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4096,
            "model_type": "qwen3_vl_vision", "num_heads": 16, "num_position_embeddings": 2304,
            "out_hidden_size": 2560, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}})  # fmt: skip
    qwen_tokenizer(root / "text_encoder", template_file="chat_template.json")
    w(root / "text_encoder/preprocessor_config.json", {
        "image_processor_type": "Qwen2VLImageProcessorFast", "merge_size": 2, "patch_size": 16,
        "temporal_patch_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor"})  # fmt: skip
    flux3_klein_stubs(root)


def qwen_image(root: Path) -> None:
    w(root / "model_index.json", {
        "_class_name": "QwenImagePipeline", "_diffusers_version": "0.34.0.dev0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["diffusers", "QwenImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKLQwenImage"]})  # fmt: skip
    w(root / "transformer/config.json", {
        "_class_name": "QwenImageTransformer2DModel", "_diffusers_version": "0.34.0.dev0",
        "attention_head_dim": 128, "axes_dims_rope": [16, 56, 56], "guidance_embeds": False,
        "in_channels": 64, "joint_attention_dim": 3584, "num_attention_heads": 24, "num_layers": 60,
        "out_channels": 16, "patch_size": 2})  # fmt: skip
    w(root / "vae/config.json", {
        "_class_name": "AutoencoderKLQwenImage", "_diffusers_version": "0.34.0.dev0", "attn_scales": [],
        "base_dim": 96, "dim_mult": [1, 2, 4, 4], "dropout": 0.0,
        "latents_mean": [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                         -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921],
        "latents_std": [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
                        2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916],
        "num_res_blocks": 2, "temperal_downsample": [False, True, True], "z_dim": 16})  # fmt: skip
    w(root / "text_encoder/config.json", {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"], "attention_dropout": 0.0,
        "bos_token_id": 151643, "eos_token_id": 151645, "hidden_act": "silu", "hidden_size": 3584,
        "image_token_id": 151655, "initializer_range": 0.02, "intermediate_size": 18944,
        "max_position_embeddings": 128000, "max_window_layers": 28, "model_type": "qwen2_5_vl",
        "num_attention_heads": 28, "num_hidden_layers": 28, "num_key_value_heads": 4, "rms_norm_eps": 1e-06,
        "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default", "type": "default"},
        "rope_theta": 1000000.0, "sliding_window": 32768, "tie_word_embeddings": False,
        "torch_dtype": "bfloat16", "use_cache": True, "use_sliding_window": False,
        "video_token_id": 151656, "vision_end_token_id": 151653, "vision_start_token_id": 151652,
        "vision_token_id": 151654, "vocab_size": 152064,
        "vision_config": {
            "depth": 32, "fullatt_block_indexes": [7, 15, 23, 31], "hidden_act": "silu", "hidden_size": 1280,
            "in_channels": 3, "in_chans": 3, "intermediate_size": 3420, "model_type": "qwen2_5_vl",
            "num_heads": 16, "out_hidden_size": 3584, "patch_size": 14, "spatial_merge_size": 2,
            "spatial_patch_size": 14, "temporal_patch_size": 2, "tokens_per_second": 2, "window_size": 112}})  # fmt: skip
    w(root / "scheduler/scheduler_config.json", {
        "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256,
        "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 8192, "max_shift": 0.9,
        "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": 0.02, "stochastic_sampling": False,
        "time_shift_type": "exponential", "use_beta_sigmas": False, "use_dynamic_shifting": True,
        "use_exponential_sigmas": False, "use_karras_sigmas": False})  # fmt: skip
    qwen_tokenizer(root / "tokenizer")
    stub(
        root / "transformer/diffusion_pytorch_model.safetensors",
        {"params": ("BF16", [20430401088])},
    )
    stub(root / "text_encoder/model.safetensors", {"params": ("BF16", [8292166656])})
    stub(root / "vae/diffusion_pytorch_model.safetensors", {"params": ("BF16", [126892531])})
    card(root, "apache-2.0")


def qwen3_06b(root: Path) -> None:
    w(root / "config.json", {
        **QWEN3_4B, "hidden_size": 1024, "intermediate_size": 3072, "max_window_layers": 28,
        "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8})  # fmt: skip
    w(root / "generation_config.json", {"bos_token_id": 151643, "do_sample": True,
                                        "eos_token_id": [151645, 151643], "pad_token_id": 151643,
                                        "temperature": 0.6, "top_k": 20, "top_p": 0.95})  # fmt: skip
    qwen_tokenizer(root)
    stub(root / "model.safetensors", {"params": ("BF16", [751632384])})
    card(root, "apache-2.0")


def clip_vit_l(root: Path) -> None:
    w(root / "config.json", {
        "architectures": ["CLIPModel"], "initializer_factor": 1.0, "logit_scale_init_value": 2.6592,
        "model_type": "clip", "projection_dim": 768, "torch_dtype": "float32",
        "text_config": {k: v for k, v in CLIP_L.items() if k not in ("architectures", "torch_dtype")},
        "vision_config": {"hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 16,
                          "num_hidden_layers": 24, "patch_size": 14, "image_size": 224, "projection_dim": 768,
                          "model_type": "clip_vision_model", "hidden_act": "quick_gelu",
                          "layer_norm_eps": 1e-05},
        # legacy twins, as in the real file: transformers lets them override the configs above
        "text_config_dict": {"hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12,
                             "num_hidden_layers": 12, "projection_dim": 768},
        "vision_config_dict": {"hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 16,
                               "num_hidden_layers": 24, "patch_size": 14, "projection_dim": 768}})  # fmt: skip
    w(root / "preprocessor_config.json", {
        "crop_size": 224, "do_center_crop": True, "do_normalize": True, "do_resize": True,
        "feature_extractor_type": "CLIPFeatureExtractor",
        "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
        "resample": 3, "size": 224})  # fmt: skip
    clip_tokenizer(root)
    card(root, "mit")


def siglip(root: Path) -> None:
    w(root / "config.json", {
        "architectures": ["SiglipModel"], "initializer_factor": 1.0, "model_type": "siglip",
        "torch_dtype": "float32",
        "text_config": {"hidden_size": 1152, "intermediate_size": 4304, "model_type": "siglip_text_model",
                        "num_attention_heads": 16, "num_hidden_layers": 27, "vocab_size": 32000,
                        "max_position_embeddings": 64},
        "vision_config": {"hidden_size": 1152, "image_size": 384, "intermediate_size": 4304,
                          "model_type": "siglip_vision_model", "num_attention_heads": 16,
                          "num_hidden_layers": 27, "patch_size": 14}})  # fmt: skip
    card(root, "apache-2.0")


def dinov2(root: Path) -> None:
    w(root / "config.json", {
        "architectures": ["Dinov2Model"], "attention_probs_dropout_prob": 0.0, "drop_path_rate": 0.0,
        "hidden_act": "gelu", "hidden_dropout_prob": 0.0, "hidden_size": 768, "image_size": 518,
        "initializer_range": 0.02, "layer_norm_eps": 1e-06, "layerscale_value": 1.0, "mlp_ratio": 4,
        "model_type": "dinov2", "num_attention_heads": 12, "num_channels": 3, "num_hidden_layers": 12,
        "patch_size": 14, "qkv_bias": True, "torch_dtype": "float32", "use_swiglu_ffn": False})  # fmt: skip
    w(root / "preprocessor_config.json", {
        "crop_size": {"height": 224, "width": 224}, "do_center_crop": True, "do_normalize": True,
        "do_rescale": True, "do_resize": True, "image_mean": [0.485, 0.456, 0.406],
        "image_processor_type": "BitImageProcessor", "image_std": [0.229, 0.224, 0.225],
        "resample": 3, "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 256}})  # fmt: skip
    card(root, "apache-2.0")


BUILDERS = {
    "sd15": sd15, "sdxl": sdxl, "sd35m": sd35m, "flux1-dev": flux1_dev, "flux2-klein": flux2_klein,
    "flux3-klein": flux3_klein_stubs, "flux3-klein-base": flux3_klein_stubs,  # PUBLISHED
    "qwen-image": qwen_image, "qwen3-0.6b": qwen3_06b,
    "clip-vit-l": clip_vit_l, "siglip-so400m": siglip, "dinov2-base": dinov2,
}  # fmt: skip


def main() -> None:
    for name, fn in BUILDERS.items():
        root = HERE / name
        if name not in PUBLISHED:
            shutil.rmtree(root, ignore_errors=True)
        elif not (root / "text_encoder/config.json").is_file():
            raise SystemExit(
                f"{name}: the published files are missing (git checkout -- tests/fixtures/{name})"
            )
        fn(root)
    w(HERE / "SOURCES.json", {n: {"repo": r, "notes": t} for n, (r, t) in SOURCES.items()})
    print("fixtures:", ", ".join(BUILDERS))


if __name__ == "__main__":
    main()
