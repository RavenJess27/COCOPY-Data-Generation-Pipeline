"""Python-first: cross-dataset leakage check + export of the COBOL -> Python LoRA dataset.

crosscheck  Compares every new sample with the EXISTING CoCoPy dataset (the v2 model's train/val/test
            .jsonl) on three views (Python tokens, COBOL tokens, identifier-abstracted COBOL):
              * new train  vs old val/test        -> drop the new train sample (old evaluation stays clean)
              * new val/test vs old train/val/test -> drop the new sample (the new evaluation must contain
                programs neither v2 nor the LoRA has seen)
            Dropped samples go to _quarantine/crosscheck/.
export      train.jsonl / val.jsonl / test.jsonl in the fine-tuning notebook's schema
            ({"task", "messages": [user, assistant], ...metadata}), with the SAME prompt the app sends for
            stage 2 (backend/PyMigrationEngine.py: _FT_INSTRUCTION + "COBOL source:"), plus eval/<split>/
            folders (rotten.cbl, clean.cbl, reference.py, test_cases.json) for running the app and
            evaluate_results.py on val/test.
"""
from __future__ import annotations

import json
import logging
import random
import re
import shutil
from pathlib import Path

from common import SPLITS, Config, read_json, read_text, variant_dirs, write_json, write_text
from deduplicator import LSHIndex, MinHasher, cobol_shingles

log = logging.getLogger(__name__)

# Must stay identical to backend/PyMigrationEngine.py (_FT_INSTRUCTION, _build_ft_prompt) in the app.
FT_INSTRUCTION = ("Translate the following clean COBOL program into an equivalent Python 3 program. Preserve all "
                  "behavior, input/output formats, file behavior, numeric precision, error handling and exit "
                  "behavior. Return only the complete Python source without Markdown or explanation.")


def fixed_layout(code: str) -> str:
    """Same as the app's _fixed_layout: column-8 code stays, free-format code is indented 7 spaces."""
    lines = code.splitlines()
    if lines and sum(1 for line in lines if line.startswith("       ")) > len(lines) / 2:
        return code
    return "\n".join(("       " + line) if line.strip() else "" for line in lines)


def ft_prompt(cobol: str) -> str:
    return FT_INSTRUCTION + "\n\nCOBOL source:\n" + fixed_layout(cobol)


def py_shingles(src: str, k: int = 5) -> set[str]:
    toks = re.findall(r"[A-Za-z_]\w*|\d+|\S", re.sub(r"#.*", "", src or ""))
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _old_rows(paths: list[Path]):
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = r.get("messages") or []
                user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                answer = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
                cobol = user.split("COBOL source:", 1)[-1] if "COBOL source:" in user else user
                task = r.get("task", "")
                py = answer if task == "translate" else (r.get("reference_python") or "")
                cbl = cobol + ("\n" + answer if task == "refactor" else "")
                yield f"{p.stem}:{i}", py, cbl


def crosscheck(cfg: Config, old: dict[str, list[Path]]) -> dict:
    """``old`` = {"train": [paths], "val": [...], "test": [...]} of the existing dataset's .jsonl files."""
    dc = cfg["dedup"]
    num_perm, bands, k = int(dc.get("num_perm", 128)), int(dc.get("lsh_bands", 32)), int(dc.get("shingle_k", 5))
    thr = {"py": float(dc.get("python_threshold", 0.80)), "lex": float(dc.get("lexical_threshold", 0.80)),
           "ast": float(dc.get("structural_threshold", 0.90))}
    mh = MinHasher(num_perm, seed=cfg["seed"])
    idx = {sp: {v: LSHIndex(num_perm, bands) for v in thr} for sp in SPLITS}
    views_of: dict[str, dict] = {}
    for sp, paths in old.items():
        for key, py, cbl in _old_rows([Path(p) for p in paths]):
            views = {"py": py_shingles(py, k), "lex": cobol_shingles(cbl, k), "ast": cobol_shingles(cbl, k, True)}
            views_of[key] = views
            for v, s in views.items():
                if s:
                    idx[sp][v].insert(key, mh.signature(s))
    log.info("crosscheck: indexed %d rows of the existing dataset", len(views_of))

    against = {"train": ("val", "test"), "val": SPLITS, "test": SPLITS}
    dropped, kept = [], {sp: 0 for sp in SPLITS}
    for sp in SPLITS:
        for sd, vd in list(variant_dirs(cfg.path("processed_dir"), sp)):
            if not (vd / "reference.py").exists() or not (vd / "clean.cbl").exists():
                continue
            cbl = read_text(vd / "clean.cbl")
            mine = {"py": py_shingles(read_text(vd / "reference.py"), k), "lex": cobol_shingles(cbl, k),
                    "ast": cobol_shingles(cbl, k, True)}
            hit = None
            for osp in against[sp]:
                for v, s in mine.items():
                    if not s:
                        continue
                    for cand in idx[osp][v].query(mh.signature(s)):
                        j = mh.jaccard(s, views_of[cand][v])
                        if j >= thr[v]:
                            hit = {"sample": f"{sp}/{sd.name}/{vd.name}", "old": cand, "old_split": osp,
                                   "view": v, "jaccard": round(j, 3)}
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                dst = cfg.path("quarantine_dir") / "crosscheck" / f"{sp}__{sd.name}__{vd.name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(vd), str(dst))
                write_json(dst / "quarantine_reason.json", hit)
                dropped.append(hit)
            else:
                kept[sp] += 1
    report = {"kept": kept, "dropped": len(dropped), "details": dropped}
    write_json(cfg.path("reports_dir") / "crosscheck_report.json", report)
    log.info("crosscheck: kept %s, dropped %d", kept, len(dropped))
    return report


def _cases_for_eval(cases: list[dict]) -> list[dict]:
    """test_suite/cases.json -> the test_cases.json format evaluate_results.py reads."""
    out = []
    for c in cases:
        exp = c.get("expected") or {}
        out.append({"test_id": c["id"], "stdin": "", "files": c.get("inputs") or {},
                    "expected_output": exp.get("stdout", ""),
                    "expected_files": {k: v for k, v in (exp.get("files") or {}).items() if v is not None}})
    return out


def export(cfg: Config, out_dir: Path, legacy_share: float = 0.0, eval_splits=("val", "test")) -> dict:
    """``legacy_share``: fraction of train/val samples that also get a rotten.cbl -> reference.py row (same
    instruction), for stage-2-only runs where the app sends legacy COBOL. 0 = clean -> Python only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg["seed"])
    counts, chars = {}, {}
    for sp in SPLITS:
        rows = []
        for sd, vd in variant_dirs(cfg.path("processed_dir"), sp):
            if not all((vd / f).exists() for f in ("clean.cbl", "reference.py", "spec.json")):
                continue
            spec = read_json(vd / "spec.json")
            status = read_json(vd / "act_status.json") if (vd / "act_status.json").exists() else {}
            if status.get("mode") != "python_first":
                continue
            clean, ref = read_text(vd / "clean.cbl"), read_text(vd / "reference.py")
            rotten = read_text(vd / "rotten.cbl") if (vd / "rotten.cbl").exists() else ""
            cases = read_json(vd / "test_suite" / "cases.json")
            tax = spec.get("taxonomy") or {}
            meta = {"split": sp, "source": "python_first", "seed_id": sd.name, "variant_id": vd.name,
                    "domain": spec.get("domain"), "skill": tax.get("skill"), "io_type": tax.get("io_type"),
                    "n_cases": len(cases), "mutation_score": status.get("mutation_score")}
            rows.append({"id": f"{sp}/{sd.name}/{vd.name}", "task": "translate",
                         "messages": [{"role": "user", "content": ft_prompt(clean)},
                                      {"role": "assistant", "content": ref}],
                         **meta, "rotten_cobol": rotten,
                         **({"test_cases": _cases_for_eval(cases)} if sp != "train" else {})})
            if legacy_share > 0 and rotten and sp != "test" and rng.random() < legacy_share:
                rows.append({"id": f"{sp}/{sd.name}/{vd.name}/legacy", "task": "translate_legacy",
                             "messages": [{"role": "user", "content": ft_prompt(rotten)},
                                          {"role": "assistant", "content": ref}], **meta})
            if sp in eval_splits:
                d = out_dir / "eval" / sp / f"{sd.name}__{vd.name}"
                write_text(d / "clean.cbl", clean)
                write_text(d / "reference.py", ref)
                if rotten:
                    write_text(d / "rotten.cbl", rotten)
                write_json(d / "test_cases.json", _cases_for_eval(cases))
                write_json(d / "metadata.json", {**meta, "spec": spec})
        if sp == "train":
            rng.shuffle(rows)
        with open(out_dir / f"{sp}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[sp] = len(rows)
        lens = sorted(len(r["messages"][0]["content"]) + len(r["messages"][1]["content"]) for r in rows) or [0]
        chars[sp] = {"median": lens[len(lens) // 2], "max": lens[-1]}
    summary = {"counts": counts, "chars_per_row": chars, "legacy_share": legacy_share,
               "instruction": FT_INSTRUCTION}
    write_json(out_dir / "summary.json", summary)
    log.info("export: %s -> %s", counts, out_dir)
    return summary
