"""Stage 3: Spec2COBOLRot Phase 2 — iterative, rollback-safe smell injection.

Starting from each verified ``clean.cbl``, iteratively applies COBOL smell
transforms (cryptic renaming, dead storage, ``PERFORM ... THRU ... EXIT``,
``GO TO`` spaghetti, nested dead branches, paragraph cloning, comment
stripping, magic literals, and optional LLM-driven monolith/GO TO rewrites).

Core Rule 4 (Rollback-Safe Degradation):
    Every single mutation step is compiled and differentially tested in
    ``cobol-eval-sandbox`` against 100% of ``test_suite/cases.json``. If a
    mutation breaks compilation, times out, or changes a single output byte,
    it is automatically rolled back and another transform is sampled.
"""
from __future__ import annotations

import logging
import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (
    SPLITS,
    Config,
    extract_code,
    read_json,
    read_text,
    variant_dirs,
    write_json,
    write_text,
)
from docker_runner import Case, DockerRunner, Program
from llm_client import LLMUnavailable, get_client
from metrics import KEYWORDS, RESERVED_STMT, CobolProgram, Metrics, analyze, rot_score, smell_delta

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ Formatting helpers
def _fmt_stmt(stmt: str, free: bool, indent: int = 11) -> str:
    if free:
        return f"    {stmt.strip()}"
    pad = " " * max(11, indent)
    line = f"{pad}{stmt.strip()}"
    return line[:72]


def _fmt_para(name: str, free: bool) -> str:
    if free:
        return f"{name}."
    return f"       {name}."[:72]


def _insert_ws_items(src: str, items: list[str]) -> str | None:
    prog = CobolProgram(src)
    ws_line = prog.section_line("WORKING-STORAGE")
    if ws_line is None:
        return None
    lines = src.splitlines()
    pad = "" if prog.free else "       "
    formatted = [f"{pad}{it}"[:72] if not prog.free else it for it in items]
    lines[ws_line + 1 : ws_line + 1] = formatted
    return "\n".join(lines) + ("\n" if src.endswith("\n") else "")


def _ensure_rot_flag(src: str, flag_name: str = "WS-ROT-FLG") -> str:
    if re.search(rf"\b{re.escape(flag_name)}\b", src, re.I):
        return src
    return _insert_ws_items(src, [f"01  {flag_name}                PIC 9(01) VALUE 0."]) or src


def _safe_para_insert_line(prog: CobolProgram, para) -> int | None:
    """Find a line index inside ``para`` right before its terminating period."""
    for ln_idx in range(para.end - 1, para.start, -1):
        ln = prog.lines[ln_idx]
        if not ln.is_comment and ln.code.strip():
            # Avoid splitting multi-line statements by inserting right after
            # a line that does NOT end with a period, or right before the last line
            # if it ends with a period.
            return ln_idx
    return None


# ------------------------------------------------------------------ Deterministic Transforms
def tx_strip_comments(src: str, rng: random.Random, step: int) -> str | None:
    prog = CobolProgram(src)
    lines = src.splitlines()
    kept = [lines[ln.idx] for ln in prog.lines if not ln.is_comment]
    if len(kept) == len(lines):
        return None
    return "\n".join(kept) + ("\n" if src.endswith("\n") else "")


def tx_dead_storage(src: str, rng: random.Random, step: int) -> str | None:
    items = [
        f"01  WS-Z{step:02d}-FLG                PIC X(01) VALUE 'N'.",
        f"01  WS-Z{step:02d}-CTR                PIC 9(05) VALUE ZEROS.",
    ]
    return _insert_ws_items(src, items)


def tx_rename_cryptic(src: str, rng: random.Random, step: int) -> str | None:
    prog = CobolProgram(src)
    # Only rename WORKING-STORAGE / LOCAL-STORAGE elementary/group items not already cryptic
    candidates = [
        it.name
        for it in prog.data_items
        if it.section in ("WORKING-STORAGE", "LOCAL-STORAGE")
        and it.name != "FILLER"
        and it.level != 88
        and len(it.name) > 5
        and not re.match(r"^W[A-Z]?\d+$", it.name)
        and it.name not in KEYWORDS
    ]
    if not candidates:
        return None
    rng.shuffle(candidates)
    chosen = candidates[: min(4, len(candidates))]
    out = src
    changed = 0
    for idx, old in enumerate(chosen):
        new = f"W{step}{idx}{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}"
        if re.search(rf"\b{re.escape(new)}\b", out, re.I):
            continue
        # Only replace outside string literals
        out, n = _replace_word_outside_quotes(out, old, new)
        if n > 0:
            changed += 1
    return out if changed else None


def _replace_word_outside_quotes(src: str, old: str, new: str) -> tuple[str, int]:
    pat = re.compile(rf"(?<![A-Za-z0-9-]){re.escape(old)}(?![A-Za-z0-9-])", re.I)
    total = 0
    new_lines = []
    for line in src.splitlines():
        if len(line) > 6 and line[6] in "*/":
            new_lines.append(line)
            continue
        parts = re.split(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")", line)
        for i in range(0, len(parts), 2):
            parts[i], n = pat.subn(new, parts[i])
            total += n
        new_lines.append("".join(parts))
    return "\n".join(new_lines) + ("\n" if src.endswith("\n") else ""), total


def tx_perform_thru_exit(src: str, rng: random.Random, step: int) -> str | None:
    prog = CobolProgram(src)
    if len(prog.paragraphs) < 2:
        return None
    para_names = set(prog.paragraph_names)
    # Find paragraphs invoked via `PERFORM <NAME>.` (not already THRU)
    performable = []
    pt = prog.proc_tokens
    for i, t in enumerate(pt):
        if t.text == "PERFORM" and i + 1 < len(pt):
            target = pt[i + 1].text
            nxt = pt[i + 2].text if i + 2 < len(pt) else ""
            if target in para_names and nxt not in ("THRU", "THROUGH") and not target.endswith("-EXIT"):
                performable.append(target)
    if not performable:
        # Universal fallback (e.g. single-paragraph or SORT INPUT/OUTPUT PROCEDURE):
        # append a no-op paragraph + -EXIT sibling and PERFORM ... THRU it.
        noop = f"Z-ROT-{step:02d}"
        exit_name = f"{noop}-EXIT"
        if noop in para_names or exit_name in para_names:
            return None
        src2 = _ensure_rot_flag(src)
        prog2 = CobolProgram(src2)
        if not prog2.paragraphs:
            return None
        lines = src2.splitlines()
        main_p = prog2.paragraphs[0]
        # Ensure the last paragraph terminates with a period before appending
        last_code_idx = max((ln.idx for ln in prog2.lines if not ln.is_comment and ln.code.strip()), default=len(lines) - 1)
        if not prog2.lines[last_code_idx].code.rstrip().endswith("."):
            lines[last_code_idx] = lines[last_code_idx].rstrip() + "."
        lines.insert(main_p.start + 1, _fmt_stmt(f"PERFORM {noop} THRU {exit_name}", prog2.free))
        lines.extend([
            _fmt_para(noop, prog2.free),
            _fmt_stmt("IF WS-ROT-FLG = 9", prog2.free),
            _fmt_stmt(f"    GO TO {exit_name}", prog2.free),
            _fmt_stmt("END-IF", prog2.free),
            _fmt_stmt("CONTINUE.", prog2.free),
            _fmt_para(exit_name, prog2.free),
            _fmt_stmt("EXIT.", prog2.free),
        ])
        return "\n".join(lines) + ("\n" if src2.endswith("\n") else "")
    target = rng.choice(performable)
    exit_name = f"{target[:22]}-EXIT"
    if exit_name in para_names:
        return None

    para = next(p for p in prog.paragraphs if p.name == target)
    lines = src.splitlines()
    # Insert `<target>-EXIT.\n           EXIT.` right after para's last non-blank line
    insert_at = para.end
    lines[insert_at:insert_at] = [_fmt_para(exit_name, prog.free), _fmt_stmt("EXIT.", prog.free)]
    out = "\n".join(lines) + ("\n" if src.endswith("\n") else "")

    pat = re.compile(rf"\bPERFORM\s+{re.escape(target)}\b(?!\s+(?:THRU|THROUGH)\b)", re.I)

    def _repl(m: re.Match) -> str:
        one_line = f"PERFORM {target} THRU {exit_name}"
        if prog.free:
            return one_line
        # Check column position on this line to avoid fixed-format col-72 overflow
        line_start = out.rfind("\n", 0, m.start()) + 1
        col = m.start() - line_start
        if col + len(one_line) <= 71:
            return one_line
        indent = " " * min(col + 4, 40)
        return f"PERFORM {target}\n{indent}THRU {exit_name}"

    out = pat.sub(_repl, out)
    return out


def tx_goto_exit(src: str, rng: random.Random, step: int) -> str | None:
    src2 = _ensure_rot_flag(src)
    prog = CobolProgram(src2)
    # Prefer paragraphs that already have a -EXIT sibling so PERFORM P THRU P-EXIT
    # stays intact without splitting the paragraph.
    with_exit = [
        (p, next((q for q in prog.paragraphs if q.name == f"{p.name[:22]}-EXIT"), None))
        for p in prog.paragraphs[1:]
        if not p.name.endswith("-EXIT")
    ]
    with_exit = [(p, ep) for p, ep in with_exit if ep is not None]
    if not with_exit:
        # Create a -EXIT sibling via tx_perform_thru_exit first
        src2 = tx_perform_thru_exit(src2, rng, step)
        if not src2:
            return None
        prog = CobolProgram(src2)
        with_exit = [
            (p, next((q for q in prog.paragraphs if q.name == f"{p.name[:22]}-EXIT"), None))
            for p in prog.paragraphs[1:]
            if not p.name.endswith("-EXIT")
        ]
        with_exit = [(p, ep) for p, ep in with_exit if ep is not None]
        if not with_exit:
            return None

    para, exit_para = rng.choice(with_exit)
    lines = src2.splitlines()
    guard = [
        _fmt_stmt("IF WS-ROT-FLG = 9", prog.free),
        _fmt_stmt(f"    GO TO {exit_para.name}", prog.free),
        _fmt_stmt("END-IF", prog.free),
    ]
    lines[para.start + 1 : para.start + 1] = guard
    return "\n".join(lines) + ("\n" if src2.endswith("\n") else "")


def tx_dead_branch(src: str, rng: random.Random, step: int) -> str | None:
    src2 = _ensure_rot_flag(src)
    prog = CobolProgram(src2)
    paras = [p for p in prog.paragraphs if not p.name.endswith("-EXIT") and (p.end - p.start) >= 2]
    if not paras:
        return None
    para = rng.choice(paras)
    lines = src2.splitlines()
    block = [
        _fmt_stmt("IF WS-ROT-FLG = 8", prog.free),
        _fmt_stmt("    IF WS-ROT-FLG = 7", prog.free),
        _fmt_stmt("        ADD 1 TO WS-ROT-FLG", prog.free),
        _fmt_stmt("    ELSE", prog.free),
        _fmt_stmt("        SUBTRACT 1 FROM WS-ROT-FLG", prog.free),
        _fmt_stmt("    END-IF", prog.free),
        _fmt_stmt("END-IF.", prog.free),
    ]
    lines[para.start + 1 : para.start + 1] = block
    return "\n".join(lines) + ("\n" if src2.endswith("\n") else "")


def tx_magic_literal_display(src: str, rng: random.Random, step: int) -> str | None:
    src2 = _ensure_rot_flag(src)
    prog = CobolProgram(src2)
    paras = [p for p in prog.paragraphs if not p.name.endswith("-EXIT")]
    if not paras:
        return None
    para = rng.choice(paras)
    magic = rng.choice([42, 99, 137, 255, 777])
    lines = src2.splitlines()
    block = [
        _fmt_stmt(f"IF WS-ROT-FLG = {magic}", prog.free),
        _fmt_stmt("    MOVE 0 TO WS-ROT-FLG", prog.free),
        _fmt_stmt("END-IF.", prog.free),
    ]
    lines[para.start + 1 : para.start + 1] = block
    return "\n".join(lines) + ("\n" if src2.endswith("\n") else "")


def tx_clone_paragraph(src: str, rng: random.Random, step: int) -> str | None:
    prog = CobolProgram(src)
    paras = [p for p in prog.paragraphs[1:] if not p.name.endswith("-EXIT") and (p.end - p.start) >= 3]
    if not paras:
        return None
    para = rng.choice(paras)
    clone_name = f"{para.name[:20]}-C{step:02d}"
    if clone_name in prog.paragraph_names:
        return None
    lines = src.splitlines()
    body = lines[para.start + 1 : para.end]
    # Ensure previous paragraph ends before appending clone at end of PROCEDURE DIVISION
    cloned = [_fmt_para(clone_name, prog.free)] + body
    # Also add an unreachable call so it's wired into control flow
    src2 = _ensure_rot_flag("\n".join(lines + cloned) + ("\n" if src.endswith("\n") else ""))
    prog2 = CobolProgram(src2)
    if not prog2.paragraphs:
        return None
    lines2 = src2.splitlines()
    lines2[prog2.paragraphs[0].start + 1 : prog2.paragraphs[0].start + 1] = [
        _fmt_stmt("IF WS-ROT-FLG = 6", prog.free),
        _fmt_stmt(f"    PERFORM {clone_name}", prog.free),
        _fmt_stmt("END-IF.", prog.free),
    ]
    return "\n".join(lines2) + ("\n" if src.endswith("\n") else "")


# ------------------------------------------------------------------ LLM-assisted Transforms
def tx_llm_goto_spaghetti(src: str, llm, step: int) -> str | None:
    prompt = f"""Refactor the following COBOL program to inject realistic legacy COBOL-74
technical debt (GO TO / PERFORM THRU / cryptic paragraph labels) while preserving
100% IDENTICAL runtime behaviour, file schemas, and STDOUT output.
Keep fixed-format columns 8-72. Return ONLY a ```cobol code block.

```cobol
{src[:9000]}
```"""
    raw = llm.complete(prompt, purpose="rot", sample_idx=step)
    return extract_code(raw, ("cobol", "cob", "cbl"))


def tx_llm_monolith_merge(src: str, llm, step: int) -> str | None:
    prompt = f"""Inline 2-3 small helper paragraphs into their callers and introduce
nested IF/ELSE control flow and legacy flag variables in this COBOL program, while
preserving 100% IDENTICAL runtime behaviour, file schemas, and STDOUT output.
Keep fixed-format columns 8-72. Return ONLY a ```cobol code block.

```cobol
{src[:9000]}
```"""
    raw = llm.complete(prompt, purpose="rot", sample_idx=step)
    return extract_code(raw, ("cobol", "cob", "cbl"))


DETERMINISTIC_TRANSFORMS = {
    "rename_cryptic": tx_rename_cryptic,
    "dead_storage": tx_dead_storage,
    "perform_thru_exit": tx_perform_thru_exit,
    "goto_exit": tx_goto_exit,
    "dead_branch": tx_dead_branch,
    "clone_paragraph": tx_clone_paragraph,
    "strip_comments": tx_strip_comments,
    "magic_literal_display": tx_magic_literal_display,
}


# ------------------------------------------------------------------ Target Gating
def _targets_met(clean_m: Metrics, cur_m: Metrics, accepted_steps: list[dict], targets: dict) -> list[str]:
    unmet = []
    if len(accepted_steps) < int(targets.get("min_accepted_mutations", 4)):
        unmet.append("accepted_mutations")
    distinct = len({s["transform"] for s in accepted_steps})
    if distinct < int(targets.get("min_distinct_transforms", 3)):
        unmet.append("distinct_transforms")
    if cur_m.goto < int(targets.get("min_goto", 2)):
        unmet.append("goto")
    if cur_m.perform_thru < int(targets.get("min_perform_thru", 1)):
        unmet.append("perform_thru")
    if cur_m.dead_vars < int(targets.get("min_dead_vars", 2)):
        unmet.append("dead_vars")
    if (cur_m.cyclomatic - clean_m.cyclomatic) < int(targets.get("min_cc_delta", 2)):
        unmet.append("cc_delta")
    if (cur_m.cognitive - clean_m.cognitive) < int(targets.get("min_cognitive_delta", 3)):
        unmet.append("cognitive_delta")
    return unmet


def _quarantine(vd: Path, quarantine_dir: Path, split: str, reason: dict) -> None:
    rel = f"{split}__{vd.parents[1].name}__{vd.name}"
    dst = quarantine_dir / "rot" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(vd), str(dst))
    write_json(dst / "quarantine_reason.json", reason)


# ------------------------------------------------------------------ Stage 3 Runner
class COBOLRotator:
    def __init__(self, cfg: Config, runner: DockerRunner):
        self.cfg = cfg
        self.runner = runner
        self.llm = get_client(cfg)
        self.compare_stdout = bool(cfg["act"].get("compare_stdout", True))

    def rot_variant(self, split: str, sd: Path, vd: Path, force: bool = False) -> dict:
        if not force and (vd / "rotten.cbl").exists() and (vd / "rot_history.json").exists():
            return {"status": "skipped", "vid": f"{sd.name}/{vd.name}"}
        if not (vd / "clean.cbl").exists() or not (vd / "test_suite" / "cases.json").exists():
            return {"status": "skipped_unverified", "vid": f"{sd.name}/{vd.name}"}

        log.info("-> %s/%s/%s: rotting clean.cbl -> rotten.cbl", split, sd.name, vd.name)

        rc = self.cfg["rot"]
        max_steps = int(rc.get("max_steps", 40))
        max_fail = int(rc.get("max_failures_per_transform", 3))
        weights = dict(rc.get("transform_weights", {}))
        targets = dict(rc.get("targets", {}))
        use_llm = bool(rc.get("use_llm_transforms", True)) and self.llm.available

        clean_src = read_text(vd / "clean.cbl")
        clean_m = analyze(clean_src)
        cases = [Case.from_dict(d) for d in read_json(vd / "test_suite" / "cases.json")]

        cur_src = clean_src
        cur_m = clean_m
        rng = random.Random(f"{self.cfg['seed']}:rot:{sd.name}:{vd.name}")

        failures: dict[str, int] = {}
        accepted: list[dict] = []
        rollbacks: list[dict] = []

        for step in range(max_steps):
            unmet = _targets_met(clean_m, cur_m, accepted, targets)
            if not unmet:
                break

            # Build eligible transform pool, biasing toward transforms that address unmet targets
            pool = []
            for name, w in weights.items():
                if failures.get(name, 0) >= max_fail:
                    continue
                if name.startswith("llm_") and not use_llm:
                    continue
                if name not in DETERMINISTIC_TRANSFORMS and not name.startswith("llm_"):
                    continue
                boost = 1.0
                if "perform_thru" in unmet and name == "perform_thru_exit":
                    boost = 3.0
                elif "goto" in unmet and name in ("goto_exit", "llm_goto_spaghetti"):
                    boost = 3.0
                elif "dead_vars" in unmet and name == "dead_storage":
                    boost = 3.0
                elif ("cc_delta" in unmet or "cognitive_delta" in unmet) and name in ("dead_branch", "goto_exit"):
                    boost = 2.5
                pool.append((name, float(w) * boost))

            if not pool:
                break

            names, wts = zip(*pool)
            tx_name = rng.choices(names, weights=wts, k=1)[0]

            try:
                if tx_name == "llm_goto_spaghetti":
                    cand = tx_llm_goto_spaghetti(cur_src, self.llm, step)
                elif tx_name == "llm_monolith_merge":
                    cand = tx_llm_monolith_merge(cur_src, self.llm, step)
                else:
                    cand = DETERMINISTIC_TRANSFORMS[tx_name](cur_src, rng, step)
            except LLMUnavailable:
                failures[tx_name] = max_fail
                continue
            except Exception as e:  # noqa: BLE001
                failures[tx_name] = failures.get(tx_name, 0) + 1
                rollbacks.append({"step": step, "transform": tx_name, "reason": f"exception: {e}"})
                continue

            if not cand or cand == cur_src:
                failures[tx_name] = failures.get(tx_name, 0) + 1
                continue

            cand_m = analyze(cand)
            if rot_score(cand_m) < rot_score(cur_m) - 0.5:
                failures[tx_name] = failures.get(tx_name, 0) + 1
                rollbacks.append({"step": step, "transform": tx_name, "reason": "rot_score_regressed"})
                continue

            # Differential verification in Docker (Core Rule 4)
            rep = self.runner.verify_against_expected(
                Program("rotten", "cobol", cand), cases, self.compare_stdout, tag=f"rot_{vd.name}"
            )
            if rep.get("all_passed"):
                delta = smell_delta(cur_m, cand_m)
                accepted.append({"step": step, "transform": tx_name, "delta": delta})
                cur_src = cand
                cur_m = cand_m
            else:
                # Automatic rollback
                failures[tx_name] = failures.get(tx_name, 0) + 1
                rollbacks.append({
                    "step": step,
                    "transform": tx_name,
                    "compiled": rep["compiled"],
                    "failed": rep["failed"],
                    "sample_failure": next(iter(rep["failures"].values()), None),
                })

        unmet_final = _targets_met(clean_m, cur_m, accepted, targets)
        if unmet_final:
            _quarantine(
                vd,
                self.cfg.path("quarantine_dir"),
                split,
                {"stage": "rot", "unmet_targets": unmet_final, "accepted": len(accepted), "rollbacks": len(rollbacks)},
            )
            return {"status": "quarantined", "unmet": unmet_final, "vid": f"{sd.name}/{vd.name}"}

        write_text(vd / "rotten.cbl", cur_src)
        write_json(vd / "rotten_metrics.json", cur_m.to_dict())
        write_json(vd / "smell_delta.json", smell_delta(clean_m, cur_m))
        write_json(vd / "rot_history.json", {"accepted": accepted, "rollbacks": rollbacks})
        return {
            "status": "rotted",
            "accepted": len(accepted),
            "rollbacks": len(rollbacks),
            "vid": f"{sd.name}/{vd.name}",
        }


def run(cfg: Config, splits: tuple[str, ...] = SPLITS, limit: int | None = None, force: bool = False) -> dict:
    runner = DockerRunner(cfg)
    runner.ensure_image()
    rotator = COBOLRotator(cfg, runner)
    processed = cfg.path("processed_dir")

    jobs = [(sp, sd, vd) for sp in splits for sd, vd in variant_dirs(processed, sp)]
    if limit:
        jobs = jobs[:limit]

    total = len(jobs)
    done = 0
    counts = {"rotted": 0, "skipped": 0, "skipped_unverified": 0, "quarantined": 0}
    results = []
    with ThreadPoolExecutor(max_workers=int(cfg["runtime"].get("workers", 4))) as ex:
        futs = [ex.submit(lambda j: (j[0], rotator.rot_variant(j[0], j[1], j[2], force)), j) for j in jobs]
        for fut in as_completed(futs):
            sp, res = fut.result()
            results.append((sp, res))
            done += 1
            st = res["status"]
            counts[st] = counts.get(st, 0) + 1
            if st not in ("skipped", "skipped_unverified") or done == total or done % 25 == 0:
                log.info(
                    "[%d/%d] %s/%s: %s (rotted=%d skipped=%d unverified=%d quarantined=%d)",
                    done, total, sp, res.get("vid", "?"), st,
                    counts["rotted"], counts["skipped"], counts["skipped_unverified"], counts["quarantined"],
                )

    summary: dict = {sp: {"rotted": 0, "skipped": 0, "skipped_unverified": 0, "quarantined": 0, "rollbacks": 0} for sp in splits}
    for sp, res in results:
        st = res["status"]
        summary[sp][st] = summary[sp].get(st, 0) + 1
        summary[sp]["rollbacks"] += res.get("rollbacks", 0)
    summary["docker"] = dict(runner.stats)
    summary["llm"] = dict(rotator.llm.stats)
    write_json(cfg.path("reports_dir") / "stage3_rot.json", summary)
    log.info("stage3 summary: %s", summary)
    return summary
