"""Stage 0: leak-free, stratified 70/15/15 split of the 46 seed tasks.

Runs BEFORE any LLM expansion (Core Rule 1). Strata are the cross product
of baseline McCabe CC bucket (quantiles over the canonical solutions) and a
file-I/O type label; small strata are merged into a catch-all so every
stratum can be apportioned. Exact split sizes (32/7/7) are realised with a
largest-remainder allocation per stratum, deterministic given the seed.

Outputs
-------
data/processed/splits.json                 manifest (task -> split, strata, metrics)
data/processed/<split>/<task_id>/seed/     copied seed (task.json, expected.cbl, metrics.json)
"""
from __future__ import annotations

import logging
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

from common import SPLITS, Config, read_json, write_json
from metrics import analyze

log = logging.getLogger(__name__)


def io_type(task: dict, m) -> str:
    ins = [x for x in str(task.get("input_file_names") or "").split(",") if x.strip()]
    outs = [x for x in str(task.get("output_file_names") or "").split(",") if x.strip()]
    if not ins:
        return "generate"            # no input file: program synthesises output
    if len(ins) > 1:
        return "multi_input"         # merge / lookup / match-merge
    if len(outs) > 1:
        return "fan_out"             # one input, several outputs
    return "single_transform"


def load_seeds(raw_dir: Path) -> list[dict]:
    seeds = []
    for d in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        task = read_json(d / "task.json")
        src = (d / "expected.cbl").read_text(encoding="utf-8")
        m = analyze(src)
        seeds.append({"task_id": task["task_id"], "dir": d, "task": task, "metrics": m.to_dict()})
    return seeds


def _quantile_edges(values: list[float], k: int) -> list[float]:
    s = sorted(values)
    return [s[min(len(s) - 1, int(math.ceil(q * len(s) / k)) - 1)] for q in range(1, k)]


def assign_strata(seeds: list[dict], cfg: Config) -> None:
    k = int(cfg["split"].get("cc_buckets", 3))
    edges = _quantile_edges([s["metrics"]["cyclomatic"] for s in seeds], k)
    for s in seeds:
        cc = s["metrics"]["cyclomatic"]
        s["cc_bucket"] = f"cc{sum(cc > e for e in edges)}"
        s["io_type"] = io_type(s["task"], s["metrics"])
    keys = cfg["split"].get("stratify_by", ["cc_bucket", "io_type"])
    min_size = int(cfg["split"].get("min_stratum_size", 3))
    for s in seeds:
        s["stratum"] = "|".join(s[k_] for k_ in keys)
    counts = defaultdict(int)
    for s in seeds:
        counts[s["stratum"]] += 1
    # merge small strata: first fall back to cc bucket only, then to a catch-all
    for s in seeds:
        if counts[s["stratum"]] < min_size:
            s["stratum"] = f"{s['cc_bucket']}|other_io"
    counts = defaultdict(int)
    for s in seeds:
        counts[s["stratum"]] += 1
    for s in seeds:
        if counts[s["stratum"]] < min_size:
            s["stratum"] = "misc"


def target_counts(n: int, cfg: Config) -> dict[str, int]:
    counts = cfg["split"].get("counts")
    if counts and sum(counts.values()) == n:
        return {k: int(counts[k]) for k in SPLITS}
    r = cfg["split"]["ratios"]
    val, test = round(n * r["val"]), round(n * r["test"])
    return {"train": n - val - test, "val": val, "test": test}


def allocate(seeds: list[dict], targets: dict[str, int], rng: random.Random) -> dict[str, str]:
    """Largest-remainder apportionment of val/test slots across strata."""
    strata: dict[str, list[dict]] = defaultdict(list)
    for s in sorted(seeds, key=lambda x: x["task_id"]):
        strata[s["stratum"]].append(s)
    n = len(seeds)
    alloc = {st: {"val": 0, "test": 0} for st in strata}
    for split in ("val", "test"):
        quotas = {st: len(m) * targets[split] / n for st, m in strata.items()}
        for st, q in quotas.items():
            alloc[st][split] = int(math.floor(q))
        remaining = targets[split] - sum(a[split] for a in alloc.values())
        order = sorted(quotas, key=lambda st: (-(quotas[st] - math.floor(quotas[st])), rng.random()))
        for st in order:
            if remaining <= 0:
                break
            if alloc[st]["val"] + alloc[st]["test"] < len(strata[st]):
                alloc[st][split] += 1
                remaining -= 1
        if remaining:  # degenerate: fill wherever capacity remains
            for st in sorted(strata, key=lambda s_: -len(strata[s_])):
                while remaining and alloc[st]["val"] + alloc[st]["test"] < len(strata[st]):
                    alloc[st][split] += 1
                    remaining -= 1
    assignment: dict[str, str] = {}
    for st, members in strata.items():
        # sort by complexity then shuffle within ties so each split spans the CC range
        members = sorted(members, key=lambda s_: (s_["metrics"]["cyclomatic"], s_["task_id"]))
        rng.shuffle(members)
        nv, nt = alloc[st]["val"], alloc[st]["test"]
        for i, s in enumerate(members):
            assignment[s["task_id"]] = "val" if i < nv else ("test" if i < nv + nt else "train")
    return assignment


def run(cfg: Config, force: bool = False) -> dict:
    raw_dir, out_dir = cfg.path("raw_dir"), cfg.path("processed_dir")
    manifest_path = out_dir / "splits.json"
    if manifest_path.exists() and not force:
        log.info("splits.json exists; refusing to re-split (use --force). Leak-free invariant preserved.")
        return read_json(manifest_path)
    seeds = load_seeds(raw_dir)
    if not seeds:
        raise SystemExit(f"no seeds in {raw_dir}; run `python run_pipeline.py --stage fetch` first")
    assign_strata(seeds, cfg)
    targets = target_counts(len(seeds), cfg)
    rng = random.Random(cfg["seed"])
    assignment = allocate(seeds, targets, rng)

    for split in SPLITS:
        shutil.rmtree(out_dir / split, ignore_errors=True)
    entries = []
    for s in seeds:
        split = assignment[s["task_id"]]
        dst = out_dir / split / s["task_id"] / "seed"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(s["dir"] / "task.json", dst / "task.json")
        shutil.copy(s["dir"] / "expected.cbl", dst / "expected.cbl")
        write_json(dst / "metrics.json", s["metrics"])
        entries.append({"task_id": s["task_id"], "split": split, "stratum": s["stratum"],
                        "cc_bucket": s["cc_bucket"], "io_type": s["io_type"],
                        "cyclomatic": s["metrics"]["cyclomatic"], "cognitive": s["metrics"]["cognitive"],
                        "loc": s["metrics"]["loc"]})

    summary = {sp: {"n": sum(e["split"] == sp for e in entries)} for sp in SPLITS}
    for sp in SPLITS:
        es = [e for e in entries if e["split"] == sp]
        summary[sp]["mean_cc"] = round(sum(e["cyclomatic"] for e in es) / max(1, len(es)), 2)
        summary[sp]["io_types"] = {t: sum(e["io_type"] == t for e in es) for t in sorted({e["io_type"] for e in entries})}
        summary[sp]["cc_buckets"] = {b: sum(e["cc_bucket"] == b for e in es) for b in sorted({e["cc_bucket"] for e in entries})}
    manifest = {"seed": cfg["seed"], "targets": targets, "summary": summary,
                "tasks": sorted(entries, key=lambda e: e["task_id"])}
    write_json(manifest_path, manifest)
    for sp in SPLITS:
        log.info("split %-5s n=%-3d mean_cc=%-5s io=%s cc=%s", sp, summary[sp]["n"], summary[sp]["mean_cc"],
                 summary[sp]["io_types"], summary[sp]["cc_buckets"])
    return manifest


def split_of(cfg: Config) -> dict[str, str]:
    m = read_json(cfg.path("processed_dir") / "splits.json")
    return {e["task_id"]: e["split"] for e in m["tasks"]}
