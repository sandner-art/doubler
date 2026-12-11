"""doubler: small, measured doubles of diffusion and language models.

    >>> from doubler import make
    >>> double = make("black-forest-labs/FLUX.2-klein-4B", level="L0", budget="50MB", out="flux2-klein-double")
    >>> double.report["summary"]

A double loads with the same code as its original (``from_pretrained``, the same pipeline,
tokenizer and processor classes), takes the same inputs and returns the same shapes. Its
fidelity report says which properties it keeps.
"""

__version__ = "0.3.1.dev12"

from .api import Double, make, plan_double  # noqa: E402

__all__ = ["Double", "__version__", "make", "plan_double"]
