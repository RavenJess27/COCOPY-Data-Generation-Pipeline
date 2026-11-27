"""Export and optionally 2x-upsample the Train split of a verified release.

Supports two modes (never touches Val or Test):
* ``manifest``: exports ``train.jsonl`` (with each Train sample repeated Nx),
  ``val.jsonl``, and ``test.jsonl`` for direct fine-tuning ingestion.
* ``jitter``:   runs deterministic Stage 3 rot with a fresh RNG seed inside
  ``cobol-eval-sandbox`` to mint (N - 1) additional, distinct, Docker-verified
  ``rotten.cbl`` variants per Train sample (0 LLM calls).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import load_config, read_json, read_text, setup_logging, write_json, write_text  # noqa: E402
from docker_runner import Case, DockerRunner, Program  # noqa: E402
from metrics import analyze, rot_score, smell_delta  # noqa: E402
from stage3_cobol_rot import DETERMINISTIC_TRANSFORMS, _targets_met  # noqa: E402


def _iter_quads(release_dir: Path, split: str):
    sp_dir = release_dir / split
    if not sp_dir.exists():
        return
    for sd in sorted(p for p in sp_dir.iterdir() if p.is_dir()):
        vroot = sd / "variants"
        if not vroot.exists():
            continue
        for vd in sorted(p for p in vroot.iterdir() if p.is_dir()):
            if all((vd / f).exists() for f in ("rotten.cbl", "clean.cbl", "reference.py")) and (
                vd / "test_suite" / "cases.json"
            ).exists():
                yield sd.name, vd


def _record(split: str, seed_id: str, vd: Path, copy_idx: int = 0) -> dict:
    spec = read_json(vd / "spec.json") if (vd / "spec.json").exists() else {}
    return {
        "id": f"{split}/{seed_id}/{vd.name}" + (f"_u{copy_idx}" if copy_idx else ""),
        "split": split,
        "seed_id": seed_id,
        "variant_id": vd.name,
        "copy_idx": copy_idx,
        "description": spec.get("description", ""),
        "rotten_cobol": read_text(vd / "rotten.cbl"),
        "clean_cobol": read_text(vd / "clean.cbl"),
        "reference_python": read_text(vd / "reference.py"),
    }


def export_manifest(release_dir: Path, train_factor: int = 2, seed: int = 20261116) -> dict:
    out_dir = release_dir / f"exports_train_{train_factor}x"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for sp in ("train", "val", "test"):
        mult = train_factor if sp == "train" else 1
        rows = []
        for seed_id, vd in _iter_quads(release_dir, sp):
            for k in range(mult):
                rows.append(_record(sp, seed_id, vd, copy_idx=k))
        if sp == "train":
            random.Random(seed).shuffle(rows)
        out_path = out_dir / f"{sp}.jsonl"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[sp] = len(rows)
    write_json(out_dir / "summary.json", {"mode": "manifest", "train_factor": train_factor, "counts": counts})
    return counts


def _jitter_one(cfg, runner: DockerRunner, seed_id: str, vd: Path, j_idx: int) -> tuple[str, bool]:
    dst = vd.parent / f"{vd.name}_j{j_idx}"
    if (dst / "rotten.cbl").exists():
        return f"{seed_id}/{dst.name}", True

    rc = cfg["rot"]
    max_steps = int(rc.get("max_steps", 40))
    max_fail = int(rc.get("max_failures_per_transform", 3))
    weights = {k: v for k, v in (rc.get("transform_weights", {})).items() if k in DETERMINISTIC_TRANSFORMS}
    targets = dict(rc.get("targets", {}))

    clean_src = read_text(vd / "clean.cbl")
    clean_m = analyze(clean_src)
    cases = [Case.from_dict(d) for d in read_json(vd / "test_suite" / "cases.json")]

    cur_src, cur_m = clean_src, clean_m
    rng = random.Random(f"{cfg['seed']}:jitter:{j_idx}:{seed_id}:{vd.name}")
    failures: dict[str, int] = {}
    accepted: list[dict] = []
    rollbacks: list[dict] = []

    for step in range(max_steps):
        unmet = _targets_met(clean_m, cur_m, accepted, targets)
        if not unmet:
            break
        pool = [(n, float(w)) for n, w in weights.items() if failures.get(n, 0) < max_fail]
        if not pool:
            break
        names, wts = zip(*pool)
        tx_name = rng.choices(names, weights=wts, k=1)[0]
        cand = DETERMINISTIC_TRANSFORMS[tx_name](cur_src, rng, step)
        if not cand or cand == cur_src or rot_score(analyze(cand)) < rot_score(cur_m) - 0.5:
            failures[tx_name] = failures.get(tx_name, 0) + 1
            continue
        rep = runner.verify_against_expected(Program("rotten", "cobol", cand), cases, True, tag=f"jit_{vd.name}")
        if rep.get("all_passed"):
            cand_m = analyze(cand)
            accepted.append({"step": step, "transform": tx_name, "delta": smell_delta(cur_m, cand_m)})
            cur_src, cur_m = cand, cand_m
        else:
            failures[tx_name] = failures.get(tx_name, 0) + 1
            rollbacks.append({"step": step, "transform": tx_name})

    if _targets_met(clean_m, cur_m, accepted, targets) or cur_src == read_text(vd / "rotten.cbl"):
        return f"{seed_id}/{dst.name}", False

    shutil.copytree(vd, dst, dirs_exist_ok=True)
    write_text(dst / "rotten.cbl", cur_src)
    write_json(dst / "rotten_metrics.json", cur_m.to_dict())
    write_json(dst / "smell_delta.json", smell_delta(clean_m, cur_m))
    write_json(dst / "rot_history.json", {"accepted": accepted, "rollbacks": rollbacks, "jitter": j_idx})
    return f"{seed_id}/{dst.name}", True


def jitter_train(release_dir: Path, train_factor: int = 2, workers: int = 8) -> dict:
    cfg = load_config(overrides={"runtime.workers": workers})
    runner = DockerRunner(cfg)
    runner.ensure_image()
    base_items = [(sid, vd) for sid, vd in _iter_quads(release_dir, "train") if "_j" not in vd.name]
    jobs = [(sid, vd, j) for sid, vd in base_items for j in range(1, train_factor)]
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_jitter_one, cfg, runner, sid, vd, j) for sid, vd, j in jobs]):
            _, passed = fut.result()
            ok += int(passed)
            fail += int(not passed)
    return {"base_train": len(base_items), "jitter_created": ok, "jitter_failed": fail}


def main() -> int:
    p = argparse.ArgumentParser(description="2x upsample Train split (manifest JSONL or Docker-verified rot jitter)")
    p.add_argument("--release", required=True, help="Path to release dir (e.g. data/releases/v2_verified_369_compounded_smells)")
    p.add_argument("--factor", type=int, default=2, help="Train upsample factor (default: 2)")
    p.add_argument("--mode", choices=("manifest", "jitter"), default="manifest")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    setup_logging(False)
    rel = Path(args.release)
    if args.mode == "jitter":
        print(json.dumps(jitter_train(rel, args.factor, args.workers), indent=2))
    print(json.dumps(export_manifest(rel, args.factor if args.mode == "manifest" else 1), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
