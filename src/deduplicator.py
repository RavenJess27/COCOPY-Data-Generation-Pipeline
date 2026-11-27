"""Cross-split and intra-split MinHash/LSH deduplicator.

Prevents Train/Val/Test leakage (and near-duplicate bloat within a split)
across three views of each verified sample:

1. **Lexical COBOL** (`clean.cbl` / `expected.cbl` raw token k-shingles).
2. **Structural COBOL** (identifier- & literal-abstracted token k-shingles).
3. **Specification** (`spec.json` description word k-shingles).

When a cross-split collision occurs (e.g. a train variant is too similar to a
val or test variant/seed), the sample in ``cfg["dedup"]["drop_from"]``
(default ``train``) is quarantined so evaluation splits remain pristine.
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from collections import defaultdict
from pathlib import Path

from common import SPLITS, Config, read_json, read_text, seed_dirs, variant_dirs, write_json
from metrics import KEYWORDS, RESERVED_STMT, CobolProgram

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ Shingling
def word_shingles(text: str, k: int = 3) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not words:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def cobol_shingles(src: str, k: int = 5, structural: bool = False) -> set[str]:
    """Extract k-shingles from COBOL PROCEDURE/DATA tokens.

    When ``structural=True``, user-defined identifiers, string literals, and
    numeric literals are abstracted to ``<ID>``, ``<STR>``, and ``<NUM>`` so
    renamed clones are caught.
    """
    prog = CobolProgram(src)
    toks: list[str] = []
    for t in prog.tokens:
        if t.kind == "period":
            toks.append(".")
        elif t.kind == "str":
            toks.append("<STR>" if structural else t.text)
        elif t.kind == "num":
            toks.append("<NUM>" if structural else t.text)
        elif t.kind == "word":
            if structural and t.text not in KEYWORDS and t.text not in RESERVED_STMT:
                toks.append("<ID>")
            else:
                toks.append(t.text)
        else:
            toks.append(t.text)
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


# ------------------------------------------------------------------ MinHash + LSH
_MERSENNE_PRIME = (1 << 61) - 1


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 20261116):
        self.num_perm = num_perm
        # Deterministic universal hash parameters (a*x + b) mod P
        import random

        rng = random.Random(seed)
        self._a = [rng.randint(1, _MERSENNE_PRIME - 1) for _ in range(num_perm)]
        self._b = [rng.randint(0, _MERSENNE_PRIME - 1) for _ in range(num_perm)]

    @staticmethod
    def _hash64(s: str) -> int:
        return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")

    def signature(self, shingles: set[str]) -> list[int]:
        if not shingles:
            return [_MERSENNE_PRIME] * self.num_perm
        hv = [self._hash64(sh) for sh in shingles]
        sig = [_MERSENNE_PRIME] * self.num_perm
        for i in range(self.num_perm):
            a, b = self._a[i], self._b[i]
            m = _MERSENNE_PRIME
            for x in hv:
                v = (a * x + b) % _MERSENNE_PRIME
                if v < m:
                    m = v
            sig[i] = m
        return sig

    @staticmethod
    def jaccard(a: set[str] | list[int], b: set[str] | list[int]) -> float:
        if isinstance(a, set) and isinstance(b, set):
            if not a and not b:
                return 0.0
            return len(a & b) / len(a | b)
        if not a or not b or len(a) != len(b):
            return 0.0
        return sum(x == y for x, y in zip(a, b)) / len(a)


class LSHIndex:
    def __init__(self, num_perm: int = 128, bands: int = 32):
        self.num_perm = num_perm
        self.bands = bands
        self.rows = max(1, num_perm // bands)
        self.buckets: list[dict[tuple[int, ...], list[str]]] = [
            defaultdict(list) for _ in range(bands)
        ]

    def insert(self, key: str, sig: list[int]) -> None:
        for b in range(self.bands):
            lo = b * self.rows
            band_key = tuple(sig[lo : lo + self.rows])
            self.buckets[b][band_key].append(key)

    def query(self, sig: list[int]) -> set[str]:
        hits: set[str] = set()
        for b in range(self.bands):
            lo = b * self.rows
            band_key = tuple(sig[lo : lo + self.rows])
            hits.update(self.buckets[b].get(band_key, ()))
        return hits


# ------------------------------------------------------------------ Pipeline Stage
def _load_sample_views(vd: Path, k_code: int, k_spec: int = 3) -> dict[str, set[str]]:
    cbl_path = vd / "clean.cbl"
    if not cbl_path.exists():
        # fallback for partial runs before Stage 2
        seed_cbl = vd.parents[1] / "seed" / "expected.cbl"
        cbl_text = read_text(seed_cbl) if seed_cbl.exists() else ""
    else:
        cbl_text = read_text(cbl_path)

    spec_text = ""
    if (vd / "spec.json").exists():
        spec = read_json(vd / "spec.json")
        spec_text = spec.get("description", "")

    return {
        "lex": cobol_shingles(cbl_text, k=k_code, structural=False),
        "ast": cobol_shingles(cbl_text, k=k_code, structural=True),
        "spec": word_shingles(spec_text, k=k_spec),
    }


def _quarantine(vd: Path, quarantine_dir: Path, split: str, reason: dict) -> None:
    rel = f"{split}__{vd.parents[1].name}__{vd.name}"
    dst = quarantine_dir / "dedup" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(vd), str(dst))
    write_json(dst / "quarantine_reason.json", reason)


def run(cfg: Config, splits: tuple[str, ...] = SPLITS) -> dict:
    dc = cfg["dedup"]
    num_perm = int(dc.get("num_perm", 128))
    bands = int(dc.get("lsh_bands", 32))
    k_code = int(dc.get("shingle_k", 5))
    thresh = {
        "lex": float(dc.get("lexical_threshold", 0.80)),
        "ast": float(dc.get("structural_threshold", 0.90)),
        "spec": float(dc.get("spec_threshold", 0.75)),
    }
    drop_from = dc.get("drop_from", "train")
    intra_split = bool(dc.get("intra_split", True))

    processed = cfg.path("processed_dir")
    quarantine_dir = cfg.path("quarantine_dir")
    mh = MinHasher(num_perm=num_perm, seed=cfg["seed"])

    # Index priority: val & test first so they are never dropped on cross-split collision
    ordered_splits = [sp for sp in ("test", "val", "train") if sp in splits]
    if drop_from in ordered_splits:
        ordered_splits.remove(drop_from)
        ordered_splits.append(drop_from)

    indices = {view: LSHIndex(num_perm, bands) for view in ("lex", "ast", "spec")}
    records: dict[str, dict] = {}
    dropped: list[dict] = []
    kept_counts = {sp: 0 for sp in splits}

    # Pre-seed index with raw seed expected.cbl from eval splits to guard against
    # train variants regenerating an eval seed verbatim.
    for sp in ("test", "val"):
        if sp not in splits:
            continue
        for sd in seed_dirs(processed, sp):
            seed_cbl = sd / "seed" / "expected.cbl"
            seed_task = sd / "seed" / "task.json"
            if not seed_cbl.exists():
                continue
            key = f"{sp}/{sd.name}/__seed__"
            views = {
                "lex": cobol_shingles(read_text(seed_cbl), k=k_code, structural=False),
                "ast": cobol_shingles(read_text(seed_cbl), k=k_code, structural=True),
                "spec": word_shingles(
                    read_json(seed_task).get("instruct_prompt", "") if seed_task.exists() else "", 3
                ),
            }
            sigs = {v: mh.signature(s) for v, s in views.items()}
            records[key] = {"split": sp, "views": views, "sigs": sigs, "path": None}
            for v in views:
                if views[v]:
                    indices[v].insert(key, sigs[v])

    for sp in ordered_splits:
        for sd, vd in variant_dirs(processed, sp):
            key = f"{sp}/{sd.name}/{vd.name}"
            views = _load_sample_views(vd, k_code=k_code)
            sigs = {v: mh.signature(s) for v, s in views.items()}

            collision = None
            for v in ("lex", "ast", "spec"):
                if not views[v]:
                    continue
                candidates = indices[v].query(sigs[v])
                for cand in sorted(candidates):
                    other = records[cand]
                    # Skip same-seed lineage comparisons unless intra_split is True
                    if other["split"] == sp and not intra_split:
                        continue
                    # Don't drop a seed's own variant against its own __seed__ anchor
                    if cand == f"{sp}/{sd.name}/__seed__":
                        continue
                    sim = mh.jaccard(views[v], other["views"][v])
                    if sim >= thresh[v]:
                        collision = {
                            "dropped": key,
                            "matched": cand,
                            "matched_split": other["split"],
                            "view": v,
                            "jaccard": round(sim, 4),
                            "threshold": thresh[v],
                            "cross_split": other["split"] != sp,
                        }
                        break
                if collision:
                    break

            if collision:
                dropped.append(collision)
                _quarantine(vd, quarantine_dir, sp, collision)
            else:
                records[key] = {"split": sp, "views": views, "sigs": sigs, "path": vd}
                for v in views:
                    if views[v]:
                        indices[v].insert(key, sigs[v])
                kept_counts[sp] += 1

    summary = {
        "kept": kept_counts,
        "dropped_count": len(dropped),
        "cross_split_dropped": sum(1 for d in dropped if d["cross_split"]),
        "intra_split_dropped": sum(1 for d in dropped if not d["cross_split"]),
        "thresholds": thresh,
        "dropped": dropped,
    }
    write_json(cfg.path("reports_dir") / "dedup_report.json", summary)
    log.info(
        "dedup summary: kept=%s dropped=%d (cross_split=%d intra_split=%d)",
        kept_counts,
        summary["dropped_count"],
        summary["cross_split_dropped"],
        summary["intra_split_dropped"],
    )
    return summary
