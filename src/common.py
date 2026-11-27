"""Shared helpers: config loading, path resolution, JSON I/O, code extraction."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
log = logging.getLogger("cobol_synth")


@dataclass
class Config:
    raw: dict
    root: Path

    def __getitem__(self, k: str) -> Any:
        return self.raw[k]

    def get(self, k: str, default: Any = None) -> Any:
        return self.raw.get(k, default)

    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    path = Path(path) if path else PROJECT_ROOT / "config" / "pipeline_config.yaml"
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return Config(raw=raw, root=PROJECT_ROOT)


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        for noisy in ("httpx", "httpx2", "httpcore", "openai", "google_genai"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


# ------------------------------------------------------------------ JSON I/O
def read_json(p: Path) -> Any:
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, p)


def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def read_text(p: Path) -> str:
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def stable_hash(*parts: Any, n: int = 16) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(json.dumps(part, sort_keys=True, default=str).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:n]


# ------------------------------------------------------- dataset traversal
def seed_dirs(processed: Path, split: str) -> list[Path]:
    d = processed / split
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.exists() else []


def variant_dirs(processed: Path, split: str) -> Iterator[tuple[Path, Path]]:
    """Yield (seed_dir, variant_dir) pairs inside one split (never crosses splits)."""
    for sd in seed_dirs(processed, split):
        vroot = sd / "variants"
        if vroot.exists():
            for vd in sorted(p for p in vroot.iterdir() if p.is_dir()):
                yield sd, vd


# ------------------------------------------------------- LLM output parsing
_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_code(text: str, langs: tuple[str, ...]) -> str | None:
    """Return the largest fenced block whose language tag is in ``langs``.

    Falls back to the largest untagged block. Returns None if nothing found.
    """
    blocks = _FENCE.findall(text or "")
    tagged = [b for lang, b in blocks if lang.lower() in langs]
    untagged = [b for lang, b in blocks if not lang]
    pool = tagged or untagged
    if not pool:
        return None
    return max(pool, key=len).rstrip() + "\n"


def extract_json(text: str) -> Any:
    block = extract_code(text, ("json",))
    candidates = [block] if block else []
    candidates.append(text)
    for c in candidates:
        if not c:
            continue
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            pass
        m = re.search(r"(\{.*\}|\[.*\])", c, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
    raise ValueError("no parseable JSON in LLM response")
