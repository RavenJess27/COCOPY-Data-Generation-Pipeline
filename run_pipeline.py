#!/usr/bin/env python3
"""CLI entrypoint for the COBOL Refactoring & Modernization Dataset Synthesis Pipeline.

Usage:
    python run_pipeline.py --stage all
    python run_pipeline.py --stage split
    python run_pipeline.py --stage evolve --splits train --limit 2
    python run_pipeline.py --stage act --provider offline --limit 5
    python run_pipeline.py --stage rot --limit 5
    python run_pipeline.py --stage dedup
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import deduplicator  # noqa: E402
import fetch_seeds  # noqa: E402
import stage0_split  # noqa: E402
import stage1_evol_instruct  # noqa: E402
import stage2_act_verifier  # noqa: E402
import stage3_cobol_rot  # noqa: E402
from common import SPLITS, load_config, read_json, setup_logging, variant_dirs, write_json  # noqa: E402


def verify_dataset_integrity(cfg) -> dict:
    """Verify leak-free split invariant and quadruplet completeness."""
    processed = cfg.path("processed_dir")
    manifest = read_json(processed / "splits.json") if (processed / "splits.json").exists() else {}
    task_split = {t["task_id"]: t["split"] for t in manifest.get("tasks", [])}

    report: dict = {"splits": {}, "leak_violations": []}
    seen_seeds: dict[str, str] = {}

    for sp in SPLITS:
        total_variants = 0
        complete_quads = 0
        offline_triples = 0
        for sd, vd in variant_dirs(processed, sp):
            total_variants += 1
            if sd.name in seen_seeds and seen_seeds[sd.name] != sp:
                report["leak_violations"].append(f"seed {sd.name} appears in both {seen_seeds[sd.name]} and {sp}")
            seen_seeds[sd.name] = sp
            if task_split and task_split.get(sd.name) != sp:
                report["leak_violations"].append(f"seed {sd.name} in {sp} but manifest says {task_split.get(sd.name)}")

            has_rotten = (vd / "rotten.cbl").exists()
            has_clean = (vd / "clean.cbl").exists()
            has_ref = (vd / "reference.py").exists()
            has_suite = (vd / "test_suite" / "cases.json").exists()
            if has_rotten and has_clean and has_ref and has_suite:
                complete_quads += 1
            elif has_rotten and has_clean and has_suite:
                offline_triples += 1

        report["splits"][sp] = {
            "variants": total_variants,
            "complete_quadruplets": complete_quads,
            "offline_verified_triples": offline_triples,
        }

    write_json(cfg.path("reports_dir") / "integrity_report.json", report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="COBOL Refactoring & Modernization Dataset Synthesis Pipeline")
    p.add_argument(
        "--stage",
        default="all",
        choices=("all", "fetch", "split", "evolve", "act", "rot", "dedup", "verify"),
        help="Pipeline stage to execute",
    )
    p.add_argument("--config", default=None, help="Path to pipeline_config.yaml")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS), help="Splits to process")
    p.add_argument("--limit", type=int, default=None, help="Optional max seeds/variants per stage (for smoke tests)")
    p.add_argument("--provider", choices=("gemini", "openai", "offline"), default=None, help="Override llm.provider")
    p.add_argument("--workers", type=int, default=None, help="Override runtime.workers")
    p.add_argument("--force", action="store_true", help="Re-run and overwrite existing stage outputs")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    return p.parse_args(argv)


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def main(argv: list[str] | None = None) -> int:
    _load_dotenv(ROOT / ".env")
    args = parse_args(argv)
    setup_logging(args.verbose)

    overrides = {}
    if args.provider:
        overrides["llm.provider"] = args.provider
    if args.workers is not None:
        overrides["runtime.workers"] = args.workers
    cfg = load_config(args.config, overrides=overrides)
    splits = tuple(args.splits)

    results: dict = {}
    if args.stage == "fetch":
        results["fetch"] = fetch_seeds.fetch(cfg.path("raw_dir"))

    if args.stage in ("all", "split"):
        results["split"] = stage0_split.run(cfg, force=args.force)["summary"]

    if args.stage in ("all", "evolve"):
        results["evolve"] = stage1_evol_instruct.run(cfg, splits=splits, limit=args.limit, force=args.force)

    if args.stage in ("all", "act"):
        results["act"] = stage2_act_verifier.run(cfg, splits=splits, limit=args.limit, force=args.force)

    if args.stage in ("all", "rot"):
        results["rot"] = stage3_cobol_rot.run(cfg, splits=splits, limit=args.limit, force=args.force)

    if args.stage in ("all", "dedup"):
        results["dedup"] = deduplicator.run(cfg, splits=splits)

    if args.stage in ("all", "verify"):
        results["integrity"] = verify_dataset_integrity(cfg)

    print(json.dumps(results, indent=2, default=str))
    if results.get("integrity", {}).get("leak_violations"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
