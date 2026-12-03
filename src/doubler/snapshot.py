"""A configs-only view of a model: from a local folder or from the Hub, never downloading weights.

What a double needs from the original is small: configs, tokenizer and processor files, the
scheduler config, chat templates, the model card. The weights themselves are only *described*:
their dtypes and parameter counts come from safetensors headers, which the Hub serves with HTTP
range requests. A few tiny tensors (e.g. batch-norm running statistics of a latent space) can be
read the same way, by byte range, without fetching the file.
"""

from __future__ import annotations

import json
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".msgpack", ".h5",
                   ".onnx", ".onnx_data", ".pb", ".tflite", ".mlmodel", ".npz")  # fmt: skip
CONFIG_PATTERNS = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "*.md", "LICENSE*",
                   "*.yaml", "*.yml", "**/*.json", "**/*.jinja", "**/*.txt", "**/*.model",
                   "**/*.tiktoken", "**/LICENSE*"]  # fmt: skip
SKIP_FILES = (".gitattributes",)


def replace_file(path: Path, data: str | bytes) -> None:
    """Write `data` as a new file at `path`. Files copied from the Hugging Face cache are
    read-only, and so may be their copies in a double: never write into one, replace it."""
    path = Path(path)
    path.unlink(missing_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    """Copy contents only: not the source's (read-only cache) permission bits."""
    import shutil

    Path(dst).unlink(missing_ok=True)
    shutil.copyfile(src, dst)


def is_weight_file(name: str) -> bool:
    return (
        name.endswith(WEIGHT_SUFFIXES)
        or ".safetensors.index" in name
        or name.endswith(".bin.index.json")
    )


def is_copyable(name: str) -> bool:
    """Files a double copies verbatim: everything but weights, weight indices and code."""
    base = name.rsplit("/", 1)[-1]
    return not (is_weight_file(name) or base in SKIP_FILES or base.endswith(".py"))


@dataclass
class WeightInfo:
    """What the weights of one component folder hold, from safetensors headers only."""

    files: list[str] = field(default_factory=list)
    params_by_dtype: Counter = field(default_factory=Counter)
    tensors: dict[str, tuple[str, list[int], str]] = field(
        default_factory=dict
    )  # name->(dtype, shape, file)

    @property
    def params(self) -> int:
        return sum(self.params_by_dtype.values())

    @property
    def dtype(self) -> str | None:
        """The dtype holding most parameters (safetensors name, e.g. 'BF16')."""
        return self.params_by_dtype.most_common(1)[0][0] if self.params_by_dtype else None

    def to_dict(self) -> dict:
        return {
            "files": self.files,
            "params": self.params,
            "params_by_dtype": dict(self.params_by_dtype),
        }


@dataclass
class Snapshot:
    source: str
    root: Path
    is_local: bool
    revision: str | None = None
    files: list[str] = field(default_factory=list)  # every file of the original, weights included
    weights: dict[str, WeightInfo] = field(default_factory=dict)  # subfolder ('' = root) -> info
    token: str | bool | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, source: str | Path, revision: str | None = None, token: str | bool | None = None,
             cache_dir: str | Path | None = None, weights: bool = True) -> Snapshot:  # fmt: skip
        path = Path(source).expanduser()
        if path.is_dir():
            snap = cls(str(source), path.resolve(), True, revision)
            snap.files = sorted(
                p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()
            )
            if weights:
                snap._local_weights()
            return snap
        return cls._from_hub(str(source), revision, token, cache_dir, weights)

    @classmethod
    def _from_hub(cls, repo: str, revision, token, cache_dir, weights: bool) -> Snapshot:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi(token=token)
        info = api.model_info(repo, revision=revision, files_metadata=False)
        sha = info.sha
        files = sorted(s.rfilename for s in (info.siblings or []))
        root = snapshot_download(
            repo, revision=sha, allow_patterns=CONFIG_PATTERNS, token=token, cache_dir=cache_dir
        )
        snap = cls(repo, Path(root), False, sha, files, token=token)
        if weights:
            snap._hub_weights(api)
        return snap

    # ------------------------------------------------------------------ weight descriptions
    def weight_files(self) -> dict[str, list[str]]:
        """Safetensors files per folder, preferring non-variant files (no '.fp16.' etc.)."""
        by_dir: dict[str, list[str]] = {}
        for f in self.files:
            if f.endswith(".safetensors"):
                by_dir.setdefault(f.rsplit("/", 1)[0] if "/" in f else "", []).append(f)
        out = {}
        for d, fs in by_dir.items():
            plain = [f for f in fs if _variant(f) is None]
            out[d] = sorted(plain or [f for f in fs if _variant(f) == _variant(fs[0])])
        return out

    def _local_weights(self) -> None:
        for d, fs in self.weight_files().items():
            wi = WeightInfo(files=fs)
            for f in fs:
                header = _read_header_local(self.root / f)
                _add_header(wi, header, f)
            self.weights[d] = wi

    def _hub_weights(self, api) -> None:
        for d, fs in self.weight_files().items():
            wi = WeightInfo(files=fs)
            for f in fs:
                try:
                    meta = api.parse_safetensors_file_metadata(
                        self.source, f, revision=self.revision
                    )
                except Exception:  # noqa: BLE001 - a missing header only weakens the report
                    continue
                header = {n: {"dtype": t.dtype, "shape": t.shape, "data_offsets": t.data_offsets}
                          for n, t in meta.tensors.items()}  # fmt: skip
                _add_header(wi, header, f)
            self.weights[d] = wi

    def read_tensors(self, names: list[str], folder: str) -> dict:
        """Read a few named tensors by byte range (local file or Hub) as torch tensors."""
        import torch

        from .sizes import SAFETENSORS_TO_TORCH

        wi = self.weights.get(folder)
        out = {}
        if wi is None:
            return out
        for name in names:
            if name not in wi.tensors:
                continue
            dtype, shape, f = wi.tensors[name]
            start, end = self._offsets(f, name)
            raw = self._read_range(f, start, end)
            t = torch.frombuffer(bytearray(raw), dtype=getattr(torch, SAFETENSORS_TO_TORCH[dtype]))
            out[name] = t.reshape(shape).clone()
        return out

    def _offsets(self, f: str, name: str) -> tuple[int, int]:
        if self.is_local:
            header, n = _read_header_local(self.root / f, with_size=True)
        else:
            header, n = _read_header_remote(self.source, f, self.revision, self.token)
        a, b = header[name]["data_offsets"]
        return 8 + n + a, 8 + n + b

    def _read_range(self, f: str, start: int, end: int) -> bytes:
        if self.is_local:
            with open(self.root / f, "rb") as fh:
                fh.seek(start)
                return fh.read(end - start)
        return _http_range(self.source, f, self.revision, self.token, start, end)

    # ------------------------------------------------------------------ files
    def path(self, rel: str) -> Path:
        return self.root / rel

    def json(self, rel: str) -> dict | None:
        p = self.root / rel
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def copyable_files(self) -> list[str]:
        present = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
        return sorted(f for f in present if is_copyable(f) and not f.startswith("_doubler/"))

    def describe(self) -> dict:
        return {
            "source": self.source,
            "revision": self.revision,
            "local": self.is_local,
            "weights": {d or ".": w.to_dict() for d, w in sorted(self.weights.items())},
        }


# --------------------------------------------------------------------------- safetensors headers
def _variant(f: str) -> str | None:
    parts = f.rsplit("/", 1)[-1].split(".")
    # model.fp16.safetensors / diffusion_pytorch_model.fp16-00001-of-00002.safetensors
    return parts[-2].split("-")[0] if len(parts) >= 3 else None


def _add_header(wi: WeightInfo, header: dict, f: str) -> None:
    for name, t in header.items():
        if name == "__metadata__":
            continue
        n = 1
        for s in t["shape"]:
            n *= s
        wi.params_by_dtype[t["dtype"]] += n
        wi.tensors[name] = (t["dtype"], list(t["shape"]), f)


def _read_header_local(path: Path, with_size: bool = False):
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
    return (header, n) if with_size else header


_REMOTE_HEADERS: dict[tuple, tuple[dict, int]] = {}


def _read_header_remote(repo: str, f: str, revision, token) -> tuple[dict, int]:
    key = (repo, f, revision)
    if key not in _REMOTE_HEADERS:
        (n,) = struct.unpack("<Q", _http_range(repo, f, revision, token, 0, 8))
        _REMOTE_HEADERS[key] = (json.loads(_http_range(repo, f, revision, token, 8, 8 + n)), n)
    return _REMOTE_HEADERS[key]


def _http_range(repo: str, f: str, revision, token, start: int, end: int) -> bytes:
    """Bytes [start, end) of a Hub file, by HTTP range request (HfFileSystem handles auth)."""
    from huggingface_hub import HfFileSystem

    path = f"{repo}@{revision}/{f}" if revision else f"{repo}/{f}"
    with HfFileSystem(token=token).open(path, "rb", block_size=1 << 16) as fh:
        fh.seek(start)
        return fh.read(end - start)
