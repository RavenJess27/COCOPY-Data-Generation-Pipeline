"""Stage 1: Evol-Instruct task evolution (breadth + depth), split-confined.

For every seed *inside its own split directory* this stage produces task
specifications under ``<split>/<seed>/variants/<vid>/spec.json``:

* ``v00_seed``  – the original CobolCodeBench task (layouts from its FDs).
* ``bNN``       – **breadth** evolution: new business domain + new fixed-width
                  record schema, same core algorithmic skill as the seed.
* ``dNN``       – **depth** evolution of the seed: added constraints / edge cases.
* ``bNNdMM``    – depth evolution chained on top of a breadth variant.

The LLM only ever sees the seed (and its descendants) being evolved, so no
information flows between splits. Every evolved spec must satisfy Core
Rule 3 (LINE SEQUENTIAL, PIC X / 9 / S9V9 only, SIGN LEADING SEPARATE) and
pass an Evol-Instruct elimination filter (novelty vs. parent, schema
validity) or it is regenerated with the validator's feedback.
"""
from __future__ import annotations

import json
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cobol_layout import extract_fd_layouts, validate_spec_layout
from common import SPLITS, Config, extract_json, read_json, seed_dirs, write_json
from deduplicator import MinHasher, word_shingles
from llm_client import LLMUnavailable, get_client

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a senior mainframe COBOL architect and benchmark designer. You write precise, "
    "unambiguous, fully deterministic program specifications for batch COBOL programs that "
    "read and write fixed-width LINE SEQUENTIAL files. You always answer with a single JSON "
    "object inside a ```json fenced block and nothing else."
)

SPEC_SCHEMA = """{
  "title": "short title",
  "program_id": "UPPER-CASE-COBOL-ID (max 20 chars, letters/digits/hyphens)",
  "domain": "business domain",
  "skill": "core algorithmic pattern (e.g. control-break totals, two-file match-merge, table lookup, validation & reject routing, running aggregates)",
  "description": "complete natural-language specification (what to read, how to process, what to write, exact formatting)",
  "files": [
    {"name": "lowercase_file.dat", "direction": "input|output", "description": "...",
     "record": [{"name": "FIELD-NAME", "pic": "X(10) | 9(5) | 9(5)V99 | S9(7)V99", "description": "..."}]}
  ],
  "stdout_contract": "exact lines the program DISPLAYs (use COBOL DISPLAY semantics for numerics: zero-padded digits, no decimal point, leading +/- only for signed items) or empty string",
  "processing_rules": ["numbered, deterministic rules incl. rounding/truncation and ordering"],
  "edge_cases": ["behaviour for empty files, zero values, duplicates, invalid records, overflow ..."]
}"""

RULES = """HARD CONSTRAINTS (violations are rejected automatically):
1. Every file is ORGANIZATION IS LINE SEQUENTIAL with ONE fixed-width record layout.
2. Field PICs are ONLY X(n), 9(n), 9(n)V9(m) or S9(n)V9(m). No COMP, COMP-3, BINARY, edited
   pictures (Z, $, comma, '.'), OCCURS, or REDEFINES in file records. Signed fields are stored as
   SIGN IS LEADING SEPARATE ('+'/'-' then digits); implied decimals have no '.' in the file.
3. At most 12 fields per record and at most 200 characters per record.
4. The program reads only the declared input files and writes only the declared output files;
   no ACCEPT from console, no dates/times/random numbers, no environment access -> fully deterministic.
5. Output records are written in a deterministic order that the spec states explicitly.
6. All arithmetic states its precision and whether it truncates or rounds (half-up).
7. Missing/empty input files must be described (empty file = zero records, not an error).
8. Keep the program implementable in 80-250 lines of COBOL."""


def _seed_layouts(task: dict, canonical: str) -> list[dict]:
    fds = extract_fd_layouts(canonical)
    files = []
    ins = [x.strip() for x in str(task.get("input_file_names") or "").split(",") if x.strip()]
    outs = [x.strip() for x in str(task.get("output_file_names") or "").split(",") if x.strip()]
    for direction, names in (("input", ins), ("output", outs)):
        for n in names:
            rec = [{"name": f.name, "pic": f.pic} for f in fds.get(n, [])]
            files.append({"name": n, "direction": direction, "record": rec})
    return files


def seed_spec(seed_dir: Path) -> dict:
    task = read_json(seed_dir / "task.json")
    canonical = (seed_dir / "expected.cbl").read_text(encoding="utf-8")
    files = _seed_layouts(task, canonical)
    spec = {
        "title": task.get("program_name"),
        "program_id": re.sub(r"[^A-Z0-9-]", "-", str(task.get("program_name", "SEED")).upper())[:20],
        "domain": "cobolcodebench",
        "skill": "seed",
        "description": task.get("instruct_prompt", ""),
        "files": files,
        "stdout_contract": "as described in the description (DISPLAY output is part of the contract)",
        "processing_rules": [],
        "edge_cases": [],
        "seed_io": {"inputs": task.get("inputs") or {}, "outputs": task.get("outputs") or {}},
    }
    spec["layout_errors"] = validate_spec_layout(json.loads(json.dumps(spec)))
    return spec


def _breadth_prompt(seed_task: dict, canonical: str, k: int, avoid: list[str]) -> str:
    return f"""Evolve the following COBOL benchmark task with a BREADTH mutation (Evol-Instruct).

Create a NEW task that exercises the SAME core algorithmic skill as the seed, but in a DIFFERENT
business domain with a DIFFERENT fixed-width record schema (different field names, widths, numeric
precision and file names). Do not copy text from the seed. Variant #{k}.
Domains already used for this seed (choose something else): {', '.join(avoid) or 'none'}.

=== SEED TASK DESCRIPTION ===
{seed_task.get('instruct_prompt', '')[:4000]}

=== SEED CANONICAL COBOL (for understanding the skill only) ===
{canonical[:6000]}

{RULES}

Return JSON with exactly this schema:
{SPEC_SCHEMA}"""


DEPTH_OPERATORS = [
    "add input validation: records failing explicit numeric/range checks are written to a separate reject output file with a reason code, and excluded from totals",
    "add control-break processing on a sorted key with per-group subtotal records and a final grand-total record",
    "add signed S9(n)V99 amounts (SIGN IS LEADING SEPARATE) including negative values and specify truncation vs half-up rounding for every computed field",
    "add duplicate-key handling (first occurrence wins, later duplicates counted and reported) and an explicit record-count trailer line",
    "add a bounded in-memory lookup table (max 20 entries) loaded from a second input file, with explicit behaviour for keys not found",
    "add boundary conditions: empty input file, all-zero amounts, maximum field values causing high-order truncation, and specify exactly what is written in each case",
    "add a multi-condition classification (EVALUATE-style, at least 4 categories) whose category code is written to each output record and counted on stdout",
]


def _depth_prompt(parent: dict, op: str) -> str:
    parent_view = {k: v for k, v in parent.items() if k not in ("seed_io", "layout_errors")}
    return f"""Evolve the following COBOL task specification with a DEPTH mutation (Evol-Instruct).

Make the task strictly harder by applying this operator:
  -> {op}
Keep the domain, but you may add fields/files as needed. The result must remain fully
deterministic and unambiguous. Update description, files, processing_rules, edge_cases and
stdout_contract consistently.

=== PARENT SPEC ===
{json.dumps(parent_view, indent=2)[:8000]}

{RULES}

Return JSON with exactly this schema:
{SPEC_SCHEMA}"""


class Evolver:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.llm = get_client(cfg)
        ec = cfg["evolve"]
        self.max_fields = int(ec.get("max_fields_per_record", 12))
        self.max_width = int(ec.get("max_record_width", 200))
        self.mh = MinHasher(int(cfg["dedup"].get("num_perm", 128)), seed=cfg["seed"])
        self.novelty_max = float(ec.get("max_parent_similarity", 0.8))

    def _count(self, key: str, split: str) -> int:
        v = self.cfg["evolve"].get(key, 0)
        return int(v.get(split, 0)) if isinstance(v, dict) else int(v)

    def _gen_spec(self, prompt: str, parent_text: str, tag: str) -> dict | None:
        feedback = ""
        for attempt in range(3):
            try:
                text = self.llm.complete(prompt + feedback, system=SYSTEM, purpose="evolve",
                                         sample_idx=attempt)
                spec = extract_json(text)
                if not isinstance(spec, dict):
                    raise ValueError("spec is not a JSON object")
            except LLMUnavailable:
                raise
            except Exception as e:  # noqa: BLE001
                feedback = f"\n\nYour previous answer was invalid ({e}). Return ONLY the JSON object."
                continue
            errs = validate_spec_layout(spec, self.max_fields, self.max_width)
            for key in ("description", "files", "program_id"):
                if not spec.get(key):
                    errs.append(f"missing {key}")
            if not errs:
                sim = self.mh.jaccard(word_shingles(parent_text, 3), word_shingles(spec["description"], 3))
                if sim > self.novelty_max:
                    errs.append(f"too similar to parent (jaccard={sim:.2f}); change more")
            if not errs:
                spec["program_id"] = re.sub(r"[^A-Z0-9-]", "-", spec["program_id"].upper())[:20].strip("-") or "EVOLVED"
                return spec
            log.debug("%s: spec rejected: %s", tag, errs)
            feedback = ("\n\nYour previous answer violated these constraints, fix them:\n- "
                        + "\n- ".join(errs[:10]))
        log.warning("%s: evolution eliminated after 3 attempts", tag)
        return None

    def evolve_seed(self, split: str, sd: Path, force: bool = False) -> dict:
        vroot = sd / "variants"
        seed = sd / "seed"
        stats = {"seed": sd.name, "created": 0, "skipped": 0, "eliminated": 0}
        if self.cfg["evolve"].get("include_seed_variant", True):
            vd = vroot / "v00_seed"
            if force or not (vd / "spec.json").exists():
                write_json(vd / "spec.json", seed_spec(seed))
                write_json(vd / "evolution.json", {"operation": "seed", "parent": None, "split": split})
                stats["created"] += 1
        if not self.llm.available:
            return stats
        task = read_json(seed / "task.json")
        canonical = (seed / "expected.cbl").read_text(encoding="utf-8")
        rng = random.Random(f"{self.cfg['seed']}:{sd.name}")
        base_text = task.get("instruct_prompt", "")

        def emit(vid: str, spec: dict | None, lineage: dict):
            if spec is None:
                stats["eliminated"] += 1
                return
            write_json(vroot / vid / "spec.json", spec)
            write_json(vroot / vid / "evolution.json", {**lineage, "split": split})
            stats["created"] += 1

        domains: list[str] = []
        breadth_ids = []
        try:
            for k in range(1, self._count("breadth_per_seed", split) + 1):
                vid = f"b{k:02d}"
                if not force and (vroot / vid / "spec.json").exists():
                    stats["skipped"] += 1
                    domains.append(read_json(vroot / vid / "spec.json").get("domain", ""))
                    breadth_ids.append(vid)
                    continue
                spec = self._gen_spec(_breadth_prompt(task, canonical, k, domains), base_text, f"{sd.name}/{vid}")
                if spec:
                    domains.append(spec.get("domain", ""))
                    breadth_ids.append(vid)
                emit(vid, spec, {"operation": "breadth", "parent": "v00_seed"})
            ops = DEPTH_OPERATORS[:]
            rng.shuffle(ops)
            parent_seed = seed_spec(seed)
            for k in range(1, self._count("depth_per_seed", split) + 1):
                vid = f"d{k:02d}"
                if not force and (vroot / vid / "spec.json").exists():
                    stats["skipped"] += 1
                    continue
                op = ops[(k - 1) % len(ops)]
                emit(vid, self._gen_spec(_depth_prompt(parent_seed, op), base_text, f"{sd.name}/{vid}"),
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


def run(cfg: Config, splits: tuple[str, ...] = SPLITS, limit: int | None = None,
        force: bool = False) -> dict:
    ev = Evolver(cfg)
    if not ev.llm.available:
        log.warning("LLM unavailable (provider=%s): only seed variants will be materialised", ev.llm.provider)
    processed = cfg.path("processed_dir")
    jobs = [(sp, sd) for sp in splits for sd in seed_dirs(processed, sp)[: limit or None]]
    total = len(jobs)
    done = 0
    results = []
    with ThreadPoolExecutor(max_workers=int(cfg["runtime"].get("workers", 4))) as ex:
        futs = [ex.submit(lambda j: (j[0], ev.evolve_seed(j[0], j[1], force)), j) for j in jobs]
        for fut in as_completed(futs):
            sp, st = fut.result()
            results.append((sp, st))
            done += 1
            if st["created"] or st["eliminated"] or done == total or done % 10 == 0:
                log.info(
                    "[%d/%d] %s/%s: created=%d skipped=%d eliminated=%d",
                    done, total, sp, st["seed"], st["created"], st["skipped"], st["eliminated"],
                )
    summary: dict = {sp: {"seeds": 0, "created": 0, "skipped": 0, "eliminated": 0} for sp in splits}
    for sp, st in results:
        summary[sp]["seeds"] += 1
        for k in ("created", "skipped", "eliminated"):
            summary[sp][k] += st[k]
    summary["llm"] = dict(ev.llm.stats)
    write_json(cfg.path("reports_dir") / "stage1_evolve.json", summary)
    log.info("stage1 summary: %s", summary)
    return summary
