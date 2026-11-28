"""Python-first stage P0 + P1: seed specifications, leak-free split, Evol-Instruct expansion.

The original pipeline starts from COBOL seeds (CobolCodeBench) and derives Python from COBOL, so the
Python side inherits COBOL's shape. Here the order is reversed (Python first):

  P0  seed specs     one specification per (business domain x algorithmic skill x I/O shape) cell of a
                     fixed taxonomy (config ``pyseed``), written by the LLM and validated like Stage 1
                     specs (LINE SEQUENTIAL fixed-width records, deterministic, COBOL-implementable).
  P0  split          stratified 70/15/15 split of the SEEDS by (skill, io_type), BEFORE any expansion
                     (same leak-free rule as Stage 0: a seed and all of its variants share one split).
  P1  evolve         ACT dataset expansion: breadth (new domain/schema, same skill) and depth
                     (constraints / edge cases) variants of every seed, inside its split only.

Output layout is the same as the original pipeline, so dedup/rot/verify work unchanged:
    <processed_dir>/<split>/<seed_id>/seed/spec.json
    <processed_dir>/<split>/<seed_id>/variants/<vid>/{spec.json, evolution.json}
"""
from __future__ import annotations

import itertools
import json
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import SPLITS, Config, read_json, seed_dirs, write_json
from llm_client import LLMUnavailable
from progress import Progress
from stage0_split import allocate, target_counts
from stage1_evol_instruct import DEPTH_OPERATORS, RULES, SPEC_SCHEMA, Evolver, _depth_prompt

log = logging.getLogger(__name__)

IO_SHAPES = {
    "single_transform": "one input file -> one output file",
    "fan_out": "one input file -> two output files (e.g. accepted + rejected, detail + summary)",
    "multi_input": "two input files (e.g. master + transactions, or data + lookup table) -> one output file",
}


def _seed_prompt(domain: str, skill: str, io_type: str, k: int) -> str:
    return f"""Design a NEW batch-program specification (seed #{k}) for this cell of our task taxonomy:
  business domain : {domain}
  core skill      : {skill}
  I/O shape       : {IO_SHAPES[io_type]}

The program will be written FIRST in idiomatic Python and later re-implemented in COBOL, so it must be
expressible in both: fixed-width LINE SEQUENTIAL records, exact fixed-point decimal arithmetic, bounded
in-memory tables (max 50 entries), no recursion, no floating point, no dates/times/randomness.
Use realistic field names and business rules for the domain; state every rounding/truncation rule.

{RULES}

Return JSON with exactly this schema:
{SPEC_SCHEMA}"""


def _breadth_prompt(parent: dict, k: int, avoid: list[str]) -> str:
    view = {k_: v for k_, v in parent.items() if k_ not in ("layout_errors", "taxonomy")}
    return f"""Evolve the following batch-program specification with a BREADTH mutation (Evol-Instruct).

Create a NEW task that exercises the SAME core algorithmic skill, but in a DIFFERENT business domain with a
DIFFERENT fixed-width record schema (different field names, widths, numeric precision and file names).
Do not copy text from the parent. Variant #{k}.
Domains already used for this seed (choose something else): {', '.join(avoid) or 'none'}.

=== PARENT SPEC ===
{json.dumps(view, indent=2)[:8000]}

{RULES}

Return JSON with exactly this schema:
{SPEC_SCHEMA}"""


class PySeedEvolver(Evolver):
    """Stage 1's Evolver (validation, novelty filter, retries), driven by specs instead of COBOL seeds."""

    def make_seed(self, seed_id: str, cell: dict, k: int) -> dict | None:
        prompt = _seed_prompt(cell["domain"], cell["skill"], cell["io_type"], k)
        spec = self._gen_spec(prompt, "", seed_id)
        if spec:
            spec["taxonomy"] = cell
        return spec

    def evolve_seed(self, split: str, sd: Path, force: bool = False) -> dict:
        vroot = sd / "variants"
        stats = {"seed": sd.name, "created": 0, "skipped": 0, "eliminated": 0}
        seed = read_json(sd / "seed" / "spec.json")
        if not (vroot / "v00_seed" / "spec.json").exists() or force:
            write_json(vroot / "v00_seed" / "spec.json", seed)
            write_json(vroot / "v00_seed" / "evolution.json", {"operation": "seed", "parent": None, "split": split})
            stats["created"] += 1
        rng = random.Random(f"{self.cfg['seed']}:{sd.name}")

        def emit(vid: str, spec: dict | None, lineage: dict):
            if spec is None:
                stats["eliminated"] += 1
                return
            spec["taxonomy"] = seed.get("taxonomy")
            write_json(vroot / vid / "spec.json", spec)
            write_json(vroot / vid / "evolution.json", {**lineage, "split": split})
            stats["created"] += 1

        domains = [seed.get("domain", "")]
        breadth_ids = []
        try:
            for k in range(1, self._count("breadth_per_seed", split) + 1):
                vid = f"b{k:02d}"
                if not force and (vroot / vid / "spec.json").exists():
                    stats["skipped"] += 1
                    domains.append(read_json(vroot / vid / "spec.json").get("domain", ""))
                    breadth_ids.append(vid)
                    continue
                spec = self._gen_spec(_breadth_prompt(seed, k, domains), seed["description"], f"{sd.name}/{vid}")
                if spec:
                    domains.append(spec.get("domain", ""))
                    breadth_ids.append(vid)
                emit(vid, spec, {"operation": "breadth", "parent": "v00_seed"})
            ops = DEPTH_OPERATORS[:]
            rng.shuffle(ops)
            for k in range(1, self._count("depth_per_seed", split) + 1):
                vid = f"d{k:02d}"
                if not force and (vroot / vid / "spec.json").exists():
                    stats["skipped"] += 1
                    continue
                op = ops[(k - 1) % len(ops)]
                emit(vid, self._gen_spec(_depth_prompt(seed, op), seed["description"], f"{sd.name}/{vid}"),
                     {"operation": "depth", "parent": "v00_seed", "operator": op})
            for bvid in breadth_ids[: self._count("depth_chain_length", split) and len(breadth_ids)]:
                vid = f"{bvid}d01"
                if not force and (vroot / vid / "spec.json").exists():
                    stats["skipped"] += 1
                    continue
                parent = read_json(vroot / bvid / "spec.json")
                op = rng.choice(DEPTH_OPERATORS)
                emit(vid, self._gen_spec(_depth_prompt(parent, op), parent["description"], f"{sd.name}/{vid}"),
                     {"operation": "breadth+depth", "parent": bvid, "operator": op})
        except LLMUnavailable as e:
            log.warning("%s: %s", sd.name, e)
        return stats


def taxonomy_cells(cfg: Config) -> list[dict]:
    """Deterministic, balanced list of n_seeds taxonomy cells (every skill and I/O shape covered)."""
    pc = cfg["pyseed"]
    rng = random.Random(f"{cfg['seed']}:taxonomy")
    # every (skill, I/O shape) pair gets the same share; domains rotate so no (domain, skill, I/O) cell
    # repeats until all of them have been used once
    pairs = list(itertools.product(pc["skills"], pc["io_types"]))
    triples = [(d, s, io) for d in pc["domains"] for s, io in pairs]
    rng.shuffle(triples)
    triples.sort(key=lambda t: pairs.index((t[1], t[2])))          # group by pair ...
    by_pair: dict = {}
    for t in triples:
        by_pair.setdefault((t[1], t[2]), []).append(t)
    n = int(pc.get("n_seeds", 120))
    cells, r = [], 0
    while len(cells) < n:                                           # ... then deal them round-robin
        for p in pairs:
            lst = by_pair[p]
            d, s, io = lst[r % len(lst)]
            cells.append({"domain": d, "skill": s, "io_type": io})
            if len(cells) == n:
                break
        r += 1
    return cells


def run_seeds(cfg: Config, force: bool = False, limit: int | None = None) -> dict:
    """P0: generate seed specs and split them (refuses to re-split once splits.json exists)."""
    processed = cfg.path("processed_dir")
    manifest_path = processed / "splits.json"
    if manifest_path.exists() and not force:
        log.info("splits.json exists; refusing to re-split (use --force). Leak-free invariant preserved.")
        return read_json(manifest_path)
    raw_dir = cfg.path("raw_dir")
    ev = PySeedEvolver(cfg)
    if not ev.llm.available:
        raise SystemExit("Python-first seeds need an LLM (llm.provider is offline or the API key is missing).")
    cells = taxonomy_cells(cfg)[: limit or None]          # --limit: small trial run

    def one(i_cell):
        i, cell = i_cell
        sid = f"py{i:03d}_" + re.sub(r"[^a-z0-9]+", "_", f"{cell['skill']}_{cell['io_type']}".lower())[:40]
        path = raw_dir / sid / "spec.json"
        if path.exists() and not force:
            return sid, read_json(path)
        prog.start(sid)
        spec = ev.make_seed(sid, cell, i)
        if spec:
            write_json(path, spec)
        prog.finish(sid, "made" if spec else "rejected (invalid 3 times)")
        return sid, spec

    todo = sum(1 for i, c in enumerate(cells) if not (raw_dir / (
        f"py{i:03d}_" + re.sub(r"[^a-z0-9]+", "_", f"{c['skill']}_{c['io_type']}".lower())[:40]) / "spec.json").exists())
    prog = Progress("seeds", todo if not force else len(cells), cfg.path("reports_dir"))
    seeds = []
    with ThreadPoolExecutor(max_workers=int(cfg["runtime"].get("workers", 4))) as ex:
        futs = [ex.submit(one, x) for x in enumerate(cells)]
        for fut in as_completed(futs):
            try:
                sid, spec = fut.result()
            except LLMUnavailable as e:
                for f in futs:
                    f.cancel()
                raise SystemExit(f"Stopped: {e}\nThe seed specs made so far are kept; run the same command "
                                 "again once the key works.") from None
            if spec:
                seeds.append({"task_id": sid, "spec": spec, "metrics": {"cyclomatic": 0},
                              "stratum": f"{spec['taxonomy']['skill']}|{spec['taxonomy']['io_type']}"})
    prog.close()
    seeds.sort(key=lambda s: s["task_id"])
    log.info("P0: %d/%d seed specs generated", len(seeds), len(cells))

    # merge strata too small to apportion, then the same largest-remainder split as Stage 0
    counts: dict[str, int] = {}
    for s in seeds:
        counts[s["stratum"]] = counts.get(s["stratum"], 0) + 1
    min_size = int(cfg["split"].get("min_stratum_size", 3))
    for s in seeds:
        if counts[s["stratum"]] < min_size:
            s["stratum"] = s["spec"]["taxonomy"]["io_type"] + "|misc"
    targets = target_counts(len(seeds), cfg)
    assignment = allocate(seeds, targets, random.Random(cfg["seed"]))
    entries = []
    for s in seeds:
        sp = assignment[s["task_id"]]
        write_json(processed / sp / s["task_id"] / "seed" / "spec.json", s["spec"])
        entries.append({"task_id": s["task_id"], "split": sp, "stratum": s["stratum"], **s["spec"]["taxonomy"]})
    summary = {sp: sum(e["split"] == sp for e in entries) for sp in SPLITS}
    write_json(manifest_path, {"seed": cfg["seed"], "mode": "python_first", "targets": targets,
                               "summary": summary, "tasks": entries})
    log.info("P0 split: %s", summary)
    return {"summary": summary, "llm": dict(ev.llm.stats)}


def run_evolve(cfg: Config, splits: tuple[str, ...] = SPLITS, limit: int | None = None, force: bool = False) -> dict:
    """P1: breadth/depth expansion of every seed, confined to its split."""
    ev = PySeedEvolver(cfg)
    processed = cfg.path("processed_dir")
    jobs = [(sp, sd) for sp in splits for sd in seed_dirs(processed, sp)[: limit or None]]
    summary: dict = {sp: {"seeds": 0, "created": 0, "skipped": 0, "eliminated": 0} for sp in splits}
    prog = Progress("evolve", len(jobs), cfg.path("reports_dir"))

    def one(sp, sd):
        prog.start(f"{sp}/{sd.name}")
        st = ev.evolve_seed(sp, sd, force)
        prog.finish(f"{sp}/{sd.name}", "done" if not st["eliminated"] else "done, some variants rejected",
                    f"{st['created']} new, {st['skipped']} already there, {st['eliminated']} rejected")
        return st

    with ThreadPoolExecutor(max_workers=int(cfg["runtime"].get("workers", 4))) as ex:
        futs = {ex.submit(one, sp, sd): sp for sp, sd in jobs}
        for fut in as_completed(futs):
            sp, st = futs[fut], fut.result()
            summary[sp]["seeds"] += 1
            for k in ("created", "skipped", "eliminated"):
                summary[sp][k] += st[k]
    prog.close()
    summary["llm"] = dict(ev.llm.stats)
    write_json(cfg.path("reports_dir") / "stagep1_evolve.json", summary)
    log.info("P1 summary: %s", summary)
    return summary
