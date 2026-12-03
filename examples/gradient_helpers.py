"""A drop-in for GRADIENT's tests/helpers.py that builds L0 doubles instead of hand-written tiny models.

GRADIENT's builders (`build_tiny_sd`, `build_tiny_flux`, ...) write small random pipelines whose
code paths match the real models but whose layouts do not (two VAE levels instead of four, word
tokenizers, fp32 weights). These replacements make doubles of the real configurations instead:
same VAE scale factors, latent channels, read layers, schedulers, chat templates and dtypes.

Use (scripts/gradient_compat.sh does this):

    cp gradient/tests/helpers.py gradient/tests/helpers_original.py
    cp doubler/examples/gradient_helpers.py gradient/tests/helpers.py
    DOUBLER_FIXTURES=doubler/tests/fixtures pytest gradient/tests

Sources: `DOUBLER_SOURCE_<NAME>` (e.g. DOUBLER_SOURCE_FLUX=black-forest-labs/FLUX.1-dev) picks a
Hub repo or folder per builder; otherwise doubler's configs-only fixtures are used (offline).
Builders without a real counterpart (the LoRA, the prompt upsampler) come from the original file.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import helpers_original as _orig  # GRADIENT's own builders, kept for what has no original model

from doubler import make

FIXTURES = Path(os.environ.get("DOUBLER_FIXTURES", Path(__file__).resolve().parent / "fixtures"))
BUDGET = os.environ.get("DOUBLER_BUDGET", "50MB")
SOURCES = {
    "SD": "sd15", "SDXL": "sdxl", "SD3": "sd35m", "FLUX": "flux1-dev", "FLUX2_KLEIN": "flux2-klein",
    "FLUX3": "flux3-klein", "FLUX3_BASE": "flux3-klein-base", "CLIP": "clip-vit-l",
}  # fmt: skip

# names other GRADIENT tests may import from helpers
WORDS = _orig.WORDS
QWEN_CHAT_TEMPLATE = _orig.QWEN_CHAT_TEMPLATE
_write_tokenizer = _orig._write_tokenizer
build_tiny_lora = _orig.build_tiny_lora
build_tiny_pup = _orig.build_tiny_pup


def _source(key: str) -> str:
    return os.environ.get(f"DOUBLER_SOURCE_{key}") or str(FIXTURES / SOURCES[key])


def _double(key: str, path: Path, seed: int) -> Path:
    path = Path(path)
    cache = (
        Path(os.environ.get("DOUBLER_CACHE", Path.home() / ".cache" / "doubler"))
        / f"{SOURCES[key]}-{BUDGET}-{seed}"
    )
    if not (cache / "fidelity.json").is_file():
        shutil.rmtree(cache, ignore_errors=True)
        make(_source(key), budget=BUDGET, out=cache, seed=seed, run=False)
    if path.exists():
        shutil.rmtree(path)
    shutil.copytree(
        cache, path, ignore=shutil.ignore_patterns("_doubler", "fidelity.*", "README.md")
    )
    return path


def build_tiny_sd(path: Path, seed: int = 0) -> Path:
    return _double("SD", path, seed)


def build_tiny_sdxl(path: Path, seed: int = 0) -> Path:
    return _double("SDXL", path, seed)


def build_tiny_flux(path: Path, seed: int = 0) -> Path:
    return _double("FLUX", path, seed)


def build_tiny_sd3(path: Path, seed: int = 0) -> Path:
    return _double("SD3", path, seed)


def build_tiny_flux2_klein(path: Path, seed: int = 0) -> Path:
    return _double("FLUX2_KLEIN", path, seed)


def build_tiny_flux3(path: Path, seed: int = 0, distilled: bool = True) -> Path:
    return _double("FLUX3" if distilled else "FLUX3_BASE", path, seed)


def build_tiny_clip(path: Path) -> Path:
    return _double("CLIP", path, 0)
