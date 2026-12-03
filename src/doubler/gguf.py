"""GGUF export of a double's component, for testing GGUF loaders.

Tensor names are the diffusers/transformers state-dict keys of the component. Loaders that
expect the original (BFL / ComfyUI) key names need a key map per family; that conversion is
planned. For language models, run llama.cpp's ``convert_hf_to_gguf.py`` on the double's folder
instead: it reads the double's real config and tokenizer like the original's.
"""

from __future__ import annotations

import json
from pathlib import Path

ARCH = {
    "FluxTransformer2DModel": "flux",
    "Flux2Transformer2DModel": "flux2",
    "Flux3Transformer2DModel": "flux3",
    "SD3Transformer2DModel": "sd3",
    "QwenImageTransformer2DModel": "qwen_image",
    "UNet2DConditionModel": "sdxl",
}


def export(path: str | Path, component: str, out: str | Path, arch: str | None = None,
           qtype: str = "Q8_0") -> Path:  # fmt: skip
    import gguf
    import numpy as np
    from safetensors.torch import load_file

    folder = Path(path) / component
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    cls = cfg.get("_class_name") or (cfg.get("architectures") or ["model"])[0]
    arch = arch or ARCH.get(cls, cls.lower())
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {folder}")
    q = getattr(gguf.GGMLQuantizationType, qtype.upper())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), arch=arch)
    w.add_string("doubler.class", cls)
    for f in files:
        for k, v in load_file(str(f)).items():
            a = v.float().numpy()
            if q == gguf.GGMLQuantizationType.Q8_0:
                if a.ndim >= 2 and a.shape[-1] % 32 == 0:
                    w.add_tensor(k, gguf.quants.quantize(a, q), raw_dtype=q)
                else:
                    w.add_tensor(k, a.astype(np.float32))
            elif q == gguf.GGMLQuantizationType.F16:
                w.add_tensor(k, a.astype(np.float16))
            elif q == gguf.GGMLQuantizationType.BF16:
                w.add_tensor(k, gguf.quants.quantize(a, q), raw_dtype=q)
            else:
                w.add_tensor(k, a.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out
