#!/usr/bin/env python3
"""Python-first dataset for the stage-2 (clean COBOL -> Python) LoRA.

    Python (from a spec) -> clean COBOL (verified against the Python) -> rotten COBOL (Spec2COBOLRot)
    exported reversed:  clean COBOL -> Python  (train.jsonl / val.jsonl / test.jsonl)

Usage (config/python_first.yaml; the original pipeline and its data are untouched):
    python run_python_first.py --stage all --old-dataset path/to/old/train.jsonl path/to/old/val.jsonl path/to/old/test.jsonl
    python run_python_first.py --stage seeds            # P0  seed specs + leak-free split
    python run_python_first.py --stage evolve           # P1  breadth / depth expansion
    python run_python_first.py --stage act              # P2  Python refs, votes, mutation tests, clean COBOL
    python run_python_first.py --stage retry            # put the programs act rejected back in the queue
    python run_python_first.py --stage status [--part 1/2]   # counts: verified / rejected / waiting per split
    python run_python_first.py --stage rot --splits test   # optional: messy legacy COBOL for full-app tests
    python run_python_first.py --stage dedup            # cross/intra-split near-duplicate filter
    python run_python_first.py --stage crosscheck --old-dataset ...   # vs the existing CoCoPy dataset
    python run_python_first.py --stage export [--legacy-share 0.2]
Every stage resumes from what is on disk; LLM answers are cached.

Two (or more) people sharing the work (see README "Splitting the work"):
    person 1:  --stage seeds                 -> share data/processed_python_first with everyone
    person k:  --stage evolve --part k/N, then act and rot with the same --part
    person 1:  --stage merge --from <unzipped data/processed_python_first of person k>  (for every k)
               then dedup, crosscheck and export once, on the merged folder
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import deduplicator  # noqa: E402
import export_translate  # noqa: E402
import stage3_cobol_rot  # noqa: E402
import stagep0_python_seeds  # noqa: E402
import stagep2_python_first  # noqa: E402
from common import SPLITS, load_config, read_json, setup_logging, write_json  # noqa: E402


def _load_dotenv_override(path: Path) -> None:
    """Keys in this folder's .env WIN over keys set for the whole computer (e.g. `setx DEEPSEEK_API_KEY`
    for the CoCoPy app), so this pipeline always bills the account whose key is in .env."""
    import os
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip("'\"")
    for k in ("DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        v = os.environ.get(k, "")
        print(f"{k}: " + (f"key ending in ...{v[-4:]}" if v else "not set"), flush=True)


STAGES = ("all", "seeds", "evolve", "act", "retry", "status", "rot", "merge", "dedup", "crosscheck", "export")
PER_PART = ("evolve", "act", "rot")            # the stages that may be split between people


def _use_part(cfg, part: str) -> str:
    """--part k/N: this person only works on every N-th seed (k-th of N). The seed list comes from
    splits.json, which everybody shares, so the N parts never overlap and together cover every seed."""
    k, n = (int(x) for x in part.split("/"))
    if not 1 <= k <= n:
        raise SystemExit(f"--part {part}: expected k/N with 1 <= k <= N, e.g. 1/2")
    manifest = cfg.path("processed_dir") / "splits.json"
    if not manifest.exists():
        raise SystemExit("No splits.json yet: one person runs  --stage seeds  first and shares the "
                         "data/processed_python_first folder.")
    ids = sorted(t["task_id"] for t in read_json(manifest)["tasks"])
    mine = {sid for i, sid in enumerate(ids) if i % n == k - 1}

    def only_mine(fn):
        def wrapped(processed, split):
            items = fn(processed, split)
            return [x for x in items if (x[0] if isinstance(x, tuple) else x).name in mine]
        return wrapped
    for mod in (stagep0_python_seeds, stagep2_python_first, stage3_cobol_rot):
        if hasattr(mod, "seed_dirs"):
            mod.seed_dirs = only_mine(mod.seed_dirs)
        if hasattr(mod, "variant_dirs"):
            mod.variant_dirs = only_mine(mod.variant_dirs)
    return f"part {k} of {n}: {len(mine)} of {len(ids)} seeds"


def _use_first(cfg, n: int) -> str:
    """pyseed.use_first: only the first n seeds (the same share of train / val / test as splits.json) go
    through evolve / act / rot. The rest stay in splits.json untouched; raise the number later to make more."""
    manifest = cfg.path("processed_dir") / "splits.json"
    if not manifest.exists():
        return "all seeds"
    tasks = read_json(manifest)["tasks"]
    by_split: dict[str, list[str]] = {}
    for t in tasks:
        by_split.setdefault(t["split"], []).append(t["task_id"])
    total = len(tasks)
    keep = set()
    for ids in by_split.values():
        keep.update(sorted(ids)[:max(1, round(n * len(ids) / total))])

    def only(fn):
        def wrapped(processed, split):
            return [x for x in fn(processed, split) if (x[0] if isinstance(x, tuple) else x).name in keep]
        return wrapped
    for mod in (stagep0_python_seeds, stagep2_python_first, stage3_cobol_rot):
        if hasattr(mod, "seed_dirs"):
            mod.seed_dirs = only(mod.seed_dirs)
        if hasattr(mod, "variant_dirs"):
            mod.variant_dirs = only(mod.variant_dirs)
    return f"first {len(keep)} of {total} seeds (pyseed.use_first)"


def status(cfg, part: str | None) -> None:
    """Counts per split: programs verified, rejected (quarantined), still waiting, seeds not yet evolved."""
    root = cfg.path("processed_dir")
    if not (root / "splits.json").exists():
        raise SystemExit("No splits.json yet: run --stage seeds first.")
    tasks = read_json(root / "splits.json")["tasks"]
    ids = sorted(t["task_id"] for t in tasks)
    split_of = {t["task_id"]: t["split"] for t in tasks}
    n = int(cfg["pyseed"].get("use_first") or 0)
    used = set(ids)
    if n:
        used = set()
        for sp in SPLITS:
            sp_ids = sorted(i for i in ids if split_of[i] == sp)
            used.update(sp_ids[:max(1, round(n * len(sp_ids) / len(ids)))] if sp_ids else [])
    if part:
        k, m = (int(x) for x in part.split("/"))
        used &= {sid for i, sid in enumerate(ids) if i % m == k - 1}
    rows = {sp: {"seeds": 0, "not_evolved": 0, "programs": 0, "verified": 0, "waiting": 0, "rejected": 0}
            for sp in SPLITS}
    reasons: dict[str, int] = {}
    for sid in sorted(used):
        sp = split_of[sid]
        r = rows[sp]
        r["seeds"] += 1
        vdir = root / sp / sid / "variants"
        variants = [v for v in vdir.iterdir() if v.is_dir()] if vdir.is_dir() else []
        if not variants:
            r["not_evolved"] += 1
        for v in variants:
            r["programs"] += 1
            if (v / "act_status.json").exists() and (v / "clean.cbl").exists():
                r["verified"] += 1
            else:
                r["waiting"] += 1
    qroot = cfg.path("quarantine_dir") / "act"
    for qd in sorted(qroot.glob("*__*__*")) if qroot.exists() else []:
        sp, sid, _ = qd.name.split("__", 2)
        if sid not in used or sp not in rows:
            continue
        rows[sp]["rejected"] += 1
        rows[sp]["programs"] += 1
        try:
            why = read_json(qd / "quarantine_reason.json").get("stage", "?")
        except (OSError, ValueError):
            why = "?"
        reasons[why] = reasons.get(why, 0) + 1
    print(f"\nSeeds in use: {len(used)}" + (f" (part {part})" if part else "") + (f", use_first={n}" if n else ""))
    print(f"{'split':<7}{'seeds':>7}{'not evolved':>13}{'programs':>10}{'verified':>10}{'rejected':>10}{'waiting':>9}")
    tot = {k: 0 for k in rows["train"]}
    for sp in SPLITS:
        r = rows[sp]
        print(f"{sp:<7}{r['seeds']:>7}{r['not_evolved']:>13}{r['programs']:>10}{r['verified']:>10}"
              f"{r['rejected']:>10}{r['waiting']:>9}")
        for k in tot:
            tot[k] += r[k]
    print(f"{'total':<7}{tot['seeds']:>7}{tot['not_evolved']:>13}{tot['programs']:>10}{tot['verified']:>10}"
          f"{tot['rejected']:>10}{tot['waiting']:>9}")
    done = tot["verified"] + tot["rejected"]
    if done:
        print(f"\npass rate so far: {100 * tot['verified'] / done:.0f}% of finished programs")
    if reasons:
        names = {"py_reference": "Python versions disagreed", "py_mutation": "tests too weak",
                 "cobol_from_python": "COBOL never matched", "py_first_exception": "crashed"}
        print("rejected because: " + ", ".join(f"{names.get(k, k)}: {v}" for k, v in sorted(reasons.items())))
    print("waiting = not done yet or stopped by an error; the next --stage act run does them again.")


def merge(cfg, src: Path) -> dict:
    """Copy another person's finished work into this data folder. A variant is copied when the other
    folder has more of it (clean.cbl / reference.py / rotten.cbl) than this one; nothing is deleted."""
    dst_root = cfg.path("processed_dir")
    src = src.resolve()
    if (src / "processed_python_first").is_dir():          # they pointed at data/ instead
        src = src / "processed_python_first"
    if not (src / "splits.json").exists():
        raise SystemExit(f"{src} is not a processed_python_first folder (no splits.json in it).")
    if read_json(src / "splits.json") != read_json(dst_root / "splits.json"):
        raise SystemExit("The two folders were split differently (splits.json differs). Everybody must start "
                         "from the SAME seeds folder shared by the person who ran --stage seeds.")
    score = lambda d: sum((d / f).exists() for f in ("clean.cbl", "reference.py", "rotten.cbl"))  # noqa: E731
    copied = same = 0
    for sp in SPLITS:
        for vd in sorted((src / sp).glob("*/variants/*")):
            target = dst_root / vd.relative_to(src)
            if target.exists() and score(target) >= score(vd):
                same += 1
                continue
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(vd, target)
            copied += 1
    q_copied = 0
    for qd in sorted((src / "_quarantine").glob("*/*")) if (src / "_quarantine").exists() else []:
        target = dst_root / "_quarantine" / qd.relative_to(src / "_quarantine")
        if not target.exists():
            shutil.copytree(qd, target)
            q_copied += 1
        # the other person rejected this variant: drop our unprocessed copy of it (spec only)
        parts = qd.name.split("__")
        if len(parts) == 3:
            shell = dst_root / parts[0] / parts[1] / "variants" / parts[2]
            if shell.is_dir() and score(shell) == 0:
                shutil.rmtree(shell)
    return {"from": str(src), "variants_copied": copied, "already_here": same, "rejected_copied": q_copied}


def retry_rejected(cfg) -> dict:
    """Put the programs the act stage rejected back in the queue (e.g. after a fix); run --stage act again."""
    qroot = cfg.path("quarantine_dir") / "act"
    moved = 0
    for qd in sorted(qroot.glob("*__*__*")) if qroot.exists() else []:
        sp, seed, var = qd.name.split("__", 2)
        target = cfg.path("processed_dir") / sp / seed / "variants" / var
        if target.exists():
            continue
        (qd / "quarantine_reason.json").unlink(missing_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(qd), str(target))
        moved += 1
    return {"put_back": moved, "next": "run --stage act again"}


def _keep_on_rot_failure(cfg) -> None:
    """Spec2COBOLRot quarantines a sample whose rot misses its targets. For the translation dataset the
    clean COBOL -> Python pair is still good, so only record the failure (no rotten.cbl)."""
    if not cfg["rot"].get("keep_sample_if_rot_fails", True):
        return

    def note(vd, _quarantine_dir, split, reason):
        write_json(vd / "rot_status.json", {"rotted": False, "split": split, **reason})
    stage3_cobol_rot._quarantine = note


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Python-first COBOL -> Python dataset")
    p.add_argument("--stage", default="all", choices=STAGES)
    p.add_argument("--config", default=str(ROOT / "config" / "python_first.yaml"))
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--limit", type=int, default=None, help="max seeds / variants per stage (smoke tests)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--old-dataset", nargs="*", default=[],
                   help="the existing dataset's train/val/test .jsonl (split taken from the file name)")
    p.add_argument("--part", default=None, help="k/N: work on part k of N (evolve, act, rot only)")
    p.add_argument("--from", dest="from_dir", default=None,
                   help="merge: the other person's data/processed_python_first folder (unzipped)")
    p.add_argument("--legacy-share", type=float, default=0.0,
                   help="also add rotten COBOL -> Python rows for this fraction of train/val samples")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    _load_dotenv_override(ROOT / ".env")
    setup_logging(a.verbose)
    cfg = load_config(a.config, overrides={"runtime.workers": a.workers} if a.workers else None)
    splits = tuple(a.splits)
    res: dict = {}
    run = lambda s: a.stage in ("all", s)  # noqa: E731
    use_first = int(cfg["pyseed"].get("use_first") or 0)
    if use_first and a.stage in PER_PART + ("all",):
        res["seeds_used"] = _use_first(cfg, use_first)
    if a.part and a.stage != "status":
        if a.stage not in PER_PART:
            raise SystemExit(f"--part only works with --stage {', '.join(PER_PART)} (one at a time). "
                             "seeds, merge, dedup, crosscheck and export are run once, by one person.")
        res["part"] = _use_part(cfg, a.part)

    if run("seeds"):
        res["seeds"] = stagep0_python_seeds.run_seeds(cfg, force=a.force, limit=a.limit)
    if run("evolve"):
        res["evolve"] = stagep0_python_seeds.run_evolve(cfg, splits, a.limit, a.force)
    if run("act"):
        res["act"] = stagep2_python_first.run(cfg, splits, a.limit, a.force)
    if a.stage == "status":
        status(cfg, a.part)
        return 0
    if a.stage == "retry":
        res["retry"] = retry_rejected(cfg)
    if a.stage == "rot":                    # optional, not part of "all": only for full-app tests on test programs
        _keep_on_rot_failure(cfg)
        res["rot"] = stage3_cobol_rot.run(cfg, splits, a.limit, a.force)
    if a.stage == "merge":
        if not a.from_dir:
            raise SystemExit("merge needs --from <the other person's processed_python_first folder>")
        res["merge"] = merge(cfg, Path(a.from_dir))
    if run("dedup"):
        res["dedup"] = deduplicator.run(cfg, splits)
    if run("crosscheck"):
        old = {sp: [f for f in a.old_dataset if sp in Path(f).stem.lower()] for sp in SPLITS}
        if not any(old.values()):
            print("crosscheck skipped: pass --old-dataset train.jsonl val.jsonl test.jsonl of the existing dataset")
        else:
            res["crosscheck"] = {k: v for k, v in export_translate.crosscheck(cfg, old).items() if k != "details"}
    if run("export"):
        res["export"] = export_translate.export(cfg, cfg.path("export_dir"), legacy_share=a.legacy_share)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())