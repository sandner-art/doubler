"""Seeded noise that does not depend on the pipeline's precision.

diffusers draws a pipeline's starting latents with `randn_tensor`, on the CPU and in the
pipeline's own dtype. On some torch versions (2.11, Kaggle's in December 2026) a float16 or
bfloat16 draw from a seed is not the float32 draw rounded but other noise (relative difference
1.41, two independent draws), so the same seed started a float16 pipeline, or a float16 double,
from other noise than a float32 original. On torch 2.15 the draws agree to 0.0002.
`float32_noise` makes every seeded draw in float32 and casts it, so a seed means one starting
noise in every precision and torch version (docs/method.md, section 5b).
"""

from __future__ import annotations

import contextlib

import torch

_HALF = (torch.float16, torch.bfloat16)


@contextlib.contextmanager
def float32_noise():
    """Within the block, `torch.randn` with a generator draws float16 and bfloat16 noise in
    float32 and casts it. Draws without a generator, or in other dtypes, are unchanged."""
    orig = torch.randn
    if getattr(orig, "_doubler_float32", False):  # already inside one
        yield
        return

    def randn(*size, generator=None, dtype=None, **kw):
        if generator is not None and dtype in _HALF and kw.get("out") is None:
            return orig(*size, generator=generator, dtype=torch.float32, **kw).to(dtype)
        return orig(*size, generator=generator, dtype=dtype, **kw)

    randn._doubler_float32 = True
    torch.randn = randn
    try:
        yield
    finally:
        torch.randn = orig
