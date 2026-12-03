"""Vocabulary maps: the real tokenizer with fewer rows.

A double keeps the original tokenizer, and with it every embedding row (Qwen: 151 936). For
pipelines with language-model encoders those rows take most of a small budget and force tiny
head sizes. A vocabulary map keeps a closed subset of the tokenizer instead:

- every special and added token, and every token a config refers to by id;
- the base alphabet (byte-level bytes, single characters, CLIP's end-of-word symbols), so any
  text still tokenizes;
- every token, with its whole merge ancestry, of a *keep corpus*: the pipeline's own prompt
  templates (read from its source), the chat template rendered, the calibration prompts and a
  sample of English;
- then the most frequent pieces (BPE merges in rank order, unigram pieces by score) up to the
  requested size.

Kept tokens are renumbered in their original order. For the keep corpus the new tokenizer
produces exactly the original token strings (BPE: every merge it applies is kept; unigram:
the original best segmentation is still available and still best). Other text tokenizes into
the same or shorter pieces. Token-id fields in configs (``eos_token_id``, ``image_token_id``,
...) and ``vocab_size`` follow the map, recorded as changes of kind ``vocab``.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import pkgutil
import re
from dataclasses import dataclass, field
from pathlib import Path

from .layout import PROCESSOR, TOKENIZER, Layout
from .snapshot import Snapshot

ENGLISH = (
    "The quick brown fox jumps over the lazy dog. A photograph of a red car parked on a street "
    "at night, with neon signs and wet asphalt reflecting the lights. An oil painting of a "
    "mountain lake in autumn; trees, clouds, a small wooden boat. Close-up portrait of a woman "
    "with freckles, soft window light, shallow depth of field, 85 mm lens. A watercolor map of "
    "an island city, high detail, 4k, isometric, minimalist logo, text that says 'Hello'."
)
ID_FIELD = re.compile(r"(_token_id|_token_ids|_token_index|_start_token_id)$")
DROP_FILES = (".model", ".tiktoken")  # sentencepiece / tiktoken files cannot be remapped


@dataclass
class VocabMap:
    folder: str  # tokenizer folder ('' = root)
    encoder: str  # component whose embeddings it indexes
    old_size: int  # rows in the original embedding (config vocab_size)
    old_to_new: dict[int, int]
    corpus: list[str] = field(default_factory=list)
    kind: str = ""

    @property
    def size(self) -> int:
        return len(self.old_to_new)

    def map_id(self, i):
        if isinstance(i, list):
            return [self.map_id(x) for x in i]
        if isinstance(i, int) and not isinstance(i, bool):
            return self.old_to_new.get(i, i if i < self.size else None)
        return i

    def to_dict(self) -> dict:
        return {"folder": self.folder, "encoder": self.encoder, "kind": self.kind,
                "original_rows": self.old_size, "rows": self.size, "corpus": self.corpus}  # fmt: skip


# --------------------------------------------------------------------------- planning
def tokenizer_folders(layout: Layout) -> dict[str, str]:
    """tokenizer folder -> the component whose embeddings its ids index."""
    if layout.kind == "transformers-model":
        return {"": ""}
    out = {}
    for name, comp in layout.components.items():
        if comp.library != "transformers" or comp.kind not in (TOKENIZER, PROCESSOR):
            continue
        if comp.subfolder in layout.models:  # modular: the processor lives with its encoder
            enc = comp.subfolder
        elif "tokenizer" in name:
            enc = name.replace("tokenizer", "text_encoder")
        else:
            continue
        if enc in layout.models:
            out[comp.subfolder] = enc
    return out


def plan_maps(
    snap: Snapshot, layout: Layout, rows: int, prompts: tuple = ()
) -> dict[str, VocabMap]:
    """encoder name -> VocabMap keeping about `rows` tokens of its tokenizer."""
    from transformers import AutoTokenizer

    maps = {}
    corpus_base = list(prompts) + [ENGLISH] + pipeline_strings(layout)
    for folder, enc in tokenizer_folders(layout).items():
        path = snap.root / folder if folder else snap.root
        cfg = layout.models[enc].config or {}
        old_rows = _vocab_size(cfg)
        if not old_rows or old_rows <= rows:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(str(path))
            backend = json.loads(tok.backend_tokenizer.to_str())
        except Exception:  # noqa: BLE001 - no fast tokenizer: keep the full vocabulary
            continue
        corpus = corpus_base + _chat_renders(tok)
        ids = set(_config_ids(cfg))
        gen = snap.json(f"{layout.models[enc].subfolder}/generation_config.json" if layout.models[enc].subfolder
                        else "generation_config.json") or {}  # fmt: skip
        ids |= set(_config_ids(gen))
        keep = _keep_set(tok, backend, corpus, rows, ids)
        if keep is None:
            continue
        old_to_new = {old: new for new, old in enumerate(sorted(keep))}
        maps[enc] = VocabMap(folder, enc, old_rows, old_to_new, corpus, backend["model"]["type"])
    return maps


def _vocab_size(cfg: dict) -> int | None:
    t = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    return t.get("vocab_size") or cfg.get("vocab_size")


def _config_ids(cfg: dict) -> list[int]:
    out = []
    for k, v in cfg.items():
        if isinstance(v, dict):
            out += _config_ids(v)
        elif ID_FIELD.search(k):
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
                    out.append(x)
    return out


def _chat_renders(tok) -> list[str]:
    out = []
    if not getattr(tok, "chat_template", None):
        return out
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Describe a lighthouse on a rocky coast."}]  # fmt: skip
    for kw in ({}, {"enable_thinking": False}, {"enable_thinking": True}):
        try:
            out.append(
                tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            )
        except Exception:  # noqa: BLE001 - templates differ in what they accept
            continue
    return list(dict.fromkeys(out))


def pipeline_strings(layout: Layout) -> list[str]:
    """Prompt templates and system prompts written in the pipeline's own source."""
    mods = []
    try:
        if layout.kind == "diffusers-pipeline" and layout.pipeline_class:
            import diffusers

            mods.append(
                importlib.import_module(getattr(diffusers, layout.pipeline_class).__module__)
            )
        elif layout.kind == "modular-pipeline" and layout.pipeline_class:
            import diffusers

            pkg = importlib.import_module(
                getattr(diffusers, layout.pipeline_class).__module__.rsplit(".", 1)[0]
            )
            for info in pkgutil.iter_modules(pkg.__path__):
                mods.append(importlib.import_module(f"{pkg.__name__}.{info.name}"))
    except Exception:  # noqa: BLE001 - unknown pipeline: no templates
        return []
    out = []
    for mod in mods:
        try:
            tree = ast.parse(inspect.getsource(mod))
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(
                getattr(node, "value", None), ast.Constant
            ):
                v = node.value.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = " ".join(ast.unparse(t) for t in targets)
                if (
                    isinstance(v, str)
                    and re.search(r"template|system|prompt", names, re.I)
                    and len(v) > 8
                ):
                    out.append(v)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "<|" in node.value
            ):
                out.append(node.value)
    return list(dict.fromkeys(s.replace("{}", "a lighthouse") for s in out))


# --------------------------------------------------------------------------- which tokens
def _keep_set(tok, backend: dict, corpus: list[str], rows: int, ids: set[int]) -> set[int] | None:
    model = backend["model"]
    vocab = _vocab_of(model)
    if vocab is None:
        return None
    keep: set[str] = set()
    for a in backend.get("added_tokens", []):
        keep.add(a["content"])
    by_id = {i: t for t, i in vocab.items()}
    for i in ids:
        if i in by_id:
            keep.add(by_id[i])
    used = set()
    for text in corpus:
        used.update(tok.convert_ids_to_tokens(tok(text, add_special_tokens=False)["input_ids"]))
    if model["type"] == "BPE":
        merges = [
            tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))
            for m in model.get("merges", [])
        ]
        parents = {}
        for a, b in merges:
            parents.setdefault(a + b, (a, b))
        base = [t for t in vocab if t not in parents]
        keep.update(base)

        def add(t):
            stack = [t]
            while stack:
                x = stack.pop()
                if x in keep or x not in vocab:
                    continue
                keep.add(x)
                if x in parents:
                    stack.extend(parents[x])

        for t in used:
            add(t)
        for a, b in merges:
            if len(keep) >= rows:
                break
            add(a + b)
    elif model["type"] == "Unigram":
        pieces = model["vocab"]
        keep.update(p for p, _ in pieces if len(p) == 1)
        keep.update(t for t in used if t in vocab)
        for p, _ in sorted(pieces, key=lambda ps: -ps[1]):
            if len(keep) >= rows:
                break
            keep.add(p)
    else:  # WordPiece / WordLevel: the first ids, plus what the corpus uses
        keep.update(t for t in used if t in vocab)
        keep.update(
            t
            for t, i in sorted(vocab.items(), key=lambda kv: kv[1])
            if len(t) <= 1 or t.startswith("##") and len(t) <= 3
        )
        for t, _ in sorted(vocab.items(), key=lambda kv: kv[1]):
            if len(keep) >= rows:
                break
            keep.add(t)
    added = {a["content"]: a["id"] for a in backend.get("added_tokens", [])}
    out = {vocab[t] for t in keep if t in vocab} | {added[t] for t in keep if t in added}
    return out


def _vocab_of(model: dict) -> dict[str, int] | None:
    v = model.get("vocab")
    if isinstance(v, dict):
        return v
    if isinstance(v, list):  # unigram: [[piece, score], ...]
        return {p: i for i, (p, _) in enumerate(v)}
    return None


# --------------------------------------------------------------------------- rewriting
def remap_backend(backend: dict, m: VocabMap) -> dict:
    b = json.loads(json.dumps(backend))
    model = b["model"]
    o2n = m.old_to_new
    if isinstance(model.get("vocab"), dict):
        model["vocab"] = {
            t: o2n[i] for t, i in sorted(model["vocab"].items(), key=lambda kv: kv[1]) if i in o2n
        }
        if model["type"] == "BPE":
            keep = set(model["vocab"])
            merges = model.get("merges", [])
            out = []
            for mg in merges:
                a, c = mg if isinstance(mg, list) else mg.split(" ", 1)
                if a in keep and c in keep and a + c in keep:
                    out.append(mg)
            model["merges"] = out
    elif isinstance(model.get("vocab"), list):
        model["vocab"] = [pc for i, pc in enumerate(model["vocab"]) if i in o2n]
        if model.get("unk_id") is not None:
            model["unk_id"] = o2n.get(model["unk_id"], 0)
    b["added_tokens"] = [
        dict(a, id=o2n[a["id"]]) for a in b.get("added_tokens", []) if a["id"] in o2n
    ]
    if b.get("post_processor"):
        b["post_processor"] = _remap_ids(b["post_processor"], o2n)
    return b


def _remap_ids(x, o2n):
    if isinstance(x, dict):
        return {k: ([o2n.get(i, i) for i in v] if k == "ids" and isinstance(v, list) else _remap_ids(v, o2n))
                for k, v in x.items()}  # fmt: skip
    if isinstance(x, list):
        if len(x) == 2 and isinstance(x[0], str) and isinstance(x[1], int):  # ["</s>", 2] pairs
            return [x[0], o2n.get(x[1], x[1])]
        return [_remap_ids(v, o2n) for v in x]
    return x


def write_tokenizer(src: Path, dst: Path, m: VocabMap) -> list[str]:
    """Rewrite the tokenizer files in `dst` (copied from `src`); returns the files it touched."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(src))
    backend = remap_backend(json.loads(tok.backend_tokenizer.to_str()), m)
    touched = []
    (dst / "tokenizer.json").write_text(json.dumps(backend, ensure_ascii=False), encoding="utf-8")
    touched.append("tokenizer.json")
    model = backend["model"]
    if (dst / "vocab.json").is_file() and isinstance(model.get("vocab"), dict):
        (dst / "vocab.json").write_text(
            json.dumps(model["vocab"], ensure_ascii=False), encoding="utf-8"
        )
        touched.append("vocab.json")
    if (dst / "merges.txt").is_file() and model["type"] == "BPE":
        lines = [" ".join(mg) if isinstance(mg, list) else mg for mg in model.get("merges", [])]
        (dst / "merges.txt").write_text(
            "#version: 0.2\n" + "\n".join(lines) + "\n", encoding="utf-8"
        )
        touched.append("merges.txt")
    tc = dst / "tokenizer_config.json"
    if tc.is_file():
        cfg = json.loads(tc.read_text(encoding="utf-8"))
        if isinstance(cfg.get("added_tokens_decoder"), dict):
            cfg["added_tokens_decoder"] = {str(m.old_to_new[int(k)]): v for k, v in cfg["added_tokens_decoder"].items()
                                           if int(k) in m.old_to_new}  # fmt: skip
        tc.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        touched.append("tokenizer_config.json")
    for p in list(dst.iterdir()):
        if p.name.endswith(DROP_FILES):
            p.unlink()
            touched.append(p.name + " (removed)")
    return touched


def remap_config(cfg: dict, m: VocabMap, edit=None, prefix: str = "") -> dict:
    """Token-id fields and vocab_size of a config (or generation config) under the map."""
    for k, v in list(cfg.items()):
        if isinstance(v, dict):
            sub = edit.sub(k) if edit is not None else None
            remap_config(v, m, sub, prefix + k + ".")
            continue
        new = None
        if k == "vocab_size" and isinstance(v, int) and v == m.old_size:
            new = m.size
        elif ID_FIELD.search(k) and v is not None:
            new = m.map_id(v)
        if new is not None and new != v:
            if edit is not None:
                edit.set(k, new, "vocab", "vocabulary map: kept tokens renumbered")
            else:
                cfg[k] = new
    return cfg
