"""Byte sizes and dtypes."""

from __future__ import annotations

import re

# bytes per element, keyed by safetensors dtype names and torch names
DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
}  # fmt: skip

SAFETENSORS_TO_TORCH = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
}  # fmt: skip

_UNITS = {"": 1, "B": 1, "K": 1e3, "KB": 1e3, "M": 1e6, "MB": 1e6, "G": 1e9, "GB": 1e9,
          "KIB": 2**10, "MIB": 2**20, "GIB": 2**30}  # fmt: skip


def parse_size(text: str | int | float) -> int:
    """'50MB' -> 50_000_000; '20MiB' -> 20 * 2**20; plain numbers are bytes."""
    if isinstance(text, int | float):
        return int(text)
    m = re.fullmatch(r"\s*([\d.]+)\s*([A-Za-z]*)\s*", text)
    if not m or m.group(2).upper() not in _UNITS:
        raise ValueError(f"not a size: {text!r} (use e.g. 50MB, 20MiB, 1GB)")
    return int(float(m.group(1)) * _UNITS[m.group(2).upper()])


def fmt_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def fmt_params(n: float) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f}{unit}"
    return str(int(n))


def torch_dtype_name(name: str | None) -> str | None:
    """Normalise 'BF16', 'torch.bfloat16', 'bfloat16' to 'bfloat16'."""
    if name is None:
        return None
    name = str(name).replace("torch.", "")
    return SAFETENSORS_TO_TORCH.get(name, name)
