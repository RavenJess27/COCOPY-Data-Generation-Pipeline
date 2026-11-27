"""Stage 2: Clean COBOL synthesis/verification + COBOL-to-Python translation in Docker.

For each variant directory ``<split>/<seed>/variants/<vid>/``:

1. **Test Fixtures**: Combines any seed I/O samples, LLM-generated boundary
   fixtures, and grammar-respecting ``MutationFuzzer`` fixtures.
2. **Clean COBOL (``clean.cbl``)**: For ``v00_seed``, starts from the canonical
   seed COBOL (normalized to ``LINE SEQUENTIAL``); for evolved variants,
   generates structured COBOL-85/2002. Enforces ``clean_gates`` (0 ``GO TO``,
   0 ``PERFORM THRU``, ``LINE SEQUENTIAL``, no binary/packed FD fields) and
   runs up to ``max_cobol_attempts`` Docker compile+execution repair rounds.
   Freezes ``clean.cbl``'s verified observations into ``test_suite/cases.json``.
3. **Python Translation (``reference.py``)**: Translates ``clean.cbl`` into a
   clean, idiomatic, **pure Python 3 stdlib** program (no ``cobol_fmt`` import)
   and differentially verifies it 100% against ``clean.cbl`` on every case in
   ``cobol-eval-sandbox`` (with up to ``max_reference_attempts`` repair rounds).

Variants that fail verification are moved to ``_quarantine/act/`` so downstream
stages and final exports only contain 100%-verified quadruplets.
"""
from __future__ import annotations

import json
import logging
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cobol_fmt import field_width, parse_pic
from cobol_layout import (
    MutationFuzzer,
    extract_fd_layouts,
    lint_cobol,
    normalize_line_sequential,
    render_layout_md,
    spec_layouts,
)
from common import (
    SPLITS,
    Config,
    extract_code,
    extract_json,
    read_json,
    read_text,
    variant_dirs,
    write_json,
    write_text,
)
from docker_runner import Case, DockerRunner, Program, SandboxError
from llm_client import LLMUnavailable, get_client
from metrics import analyze

log = logging.getLogger(__name__)

PY_SYSTEM = (
    "You are a principal mainframe COBOL & Python engineer. Translate the given "
    "COBOL program into clean, idiomatic, self-contained Python 3 using ONLY the "
    "Python standard library (NO third-party or custom helper imports). Preserve "
    "100% identical file I/O, fixed-width formatting, arithmetic precision, and "
    "stdout output. Return ONLY a single ```python code block."
)

COBOL_SYSTEM = (
    "You are a principal mainframe COBOL architect. Write clean, structured, "
    "standard-conforming GnuCOBOL (fixed-format, cols 8-72, Area A/B respected) "
    "without GO TO, PERFORM THRU, or ALTER. Use ORGANIZATION IS LINE SEQUENTIAL "
    "and SIGN IS LEADING SEPARATE for all signed file fields. Return ONLY a "
    "single ```cobol code block."
)

FIXTURE_SYSTEM = (
    "You are a QA engineer designing fixed-width batch test fixtures for COBOL "
    "programs. Return ONLY a single ```json code block containing a list of test cases."
)


# ------------------------------------------------------------------ Helpers
def _io_names(spec: dict) -> tuple[list[str], list[str]]:
    ins = [f["name"] for f in spec.get("files", []) if f.get("direction") == "input"]
    outs = [f["name"] for f in spec.get("files", []) if f.get("direction") == "output"]
    return ins, outs


def _clean_gate_errors(src: str, cfg: Config) -> list[str]:
    gates = cfg["act"].get("clean_gates", {})
    errs: list[str] = []
    if gates.get("require_line_sequential", True):
        errs.extend(lint_cobol(src)["errors"])
    m = analyze(src)
    if m.goto > int(gates.get("max_goto", 0)):
        errs.append(f"GO TO count {m.goto} > {gates.get('max_goto', 0)}")
    if m.perform_thru > int(gates.get("max_perform_thru", 0)):
        errs.append(f"PERFORM THRU count {m.perform_thru} > {gates.get('max_perform_thru', 0)}")
    if m.cyclomatic > int(gates.get("max_cyclomatic", 40)):
        errs.append(f"cyclomatic complexity {m.cyclomatic} > {gates.get('max_cyclomatic', 40)}")
    return errs


def _quarantine(vd: Path, quarantine_dir: Path, split: str, reason: dict) -> None:
    rel = f"{split}__{vd.parents[1].name}__{vd.name}"
    dst = quarantine_dir / "act" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(vd), str(dst))
    write_json(dst / "quarantine_reason.json", reason)


def _synth_record_line(layout: list[dict], rng: random.Random) -> str:
    parts = []
    for fld in layout:
        info = parse_pic(fld["pic"])
        w = field_width(fld["pic"])
        if info["kind"] == "alnum":
            val = f"REC{rng.randint(10, 99)}"
            parts.append(val[:w].ljust(w))
        else:
            nd = info["int"] + info["dec"]
            digits = str(rng.randint(0, min(10**nd - 1, 9999))).zfill(nd)
            parts.append((rng.choice("+-") + digits) if info["signed"] else digits)
    return "".join(parts)


# ------------------------------------------------------------------ Prompts
def _fixture_prompt(spec: dict, n: int) -> str:
    ins, _ = _io_names(spec)
    return f"""Generate {n} diverse test input cases for this COBOL program specification.
Include normal cases, boundary/zero/negative values (if signed), and at least one empty-input case.

=== SPECIFICATION ===
{spec.get('description', '')[:4000]}

=== FILE SCHEMAS ===
{render_layout_md(spec)}

Return a JSON array of {n} objects, each with:
{{"id": "llm_00", "inputs": {{{', '.join(f'"{fn}": "fixed-width lines..."' for fn in ins)}}}}}
Every line in each input file must match the exact fixed-width column layout above."""


def _cobol_prompt(spec: dict) -> str:
    return f"""Write a complete, compilable GnuCOBOL program for this specification.

=== PROGRAM-ID ===
{spec.get('program_id', 'SYNTHPROG')}

=== DESCRIPTION ===
{spec.get('description', '')[:4000]}

=== FILE SCHEMAS ===
{render_layout_md(spec)}

=== PROCESSING RULES ===
{json.dumps(spec.get('processing_rules', []), indent=2)}

=== EDGE CASES ===
{json.dumps(spec.get('edge_cases', []), indent=2)}

=== STDOUT CONTRACT ===
{spec.get('stdout_contract', '')}

Requirements:
1. Fixed-format COBOL (columns 8-72, Area A for divisions/sections/01/paragraphs, Area B for statements).
2. Every SELECT must specify `ORGANIZATION IS LINE SEQUENTIAL`.
3. Every signed FD numeric field must specify `SIGN IS LEADING SEPARATE`. No COMP/COMP-3 in FDs.
4. Structured control flow ONLY: use `PERFORM ... UNTIL / VARYING`, `IF ... END-IF`, `EVALUATE ... END-EVALUATE`.
   NO `GO TO`, NO `PERFORM ... THRU`, NO `ALTER`.
5. Handle missing or empty input files gracefully (check FILE STATUS or AT END)."""


def _translate_prompt(clean_cbl: str, spec: dict) -> str:
    return f"""Translate the following clean COBOL program into clean, idiomatic, standalone Python 3.

=== CLEAN COBOL SOURCE ===
```cobol
{clean_cbl[:12000]}
```

=== FILE SCHEMAS (reference) ===
{render_layout_md(spec)}

Requirements:
1. Use ONLY the Python 3 standard library (`decimal.Decimal`, `pathlib`, etc.). Do NOT import `cobol_fmt` or any non-stdlib module.
2. Read/write files in the current working directory using the exact filenames in the COBOL `ASSIGN TO` clauses.
3. Match GnuCOBOL `LINE SEQUENTIAL` behaviour:
   - When reading, strip only `\\r` / `\\n` and pad short lines with spaces as needed.
   - When writing, strip trailing spaces on each line and terminate with `\\n`.
4. Match COBOL fixed-point `Decimal` arithmetic (`ROUND_DOWN` truncation unless `ROUNDED`, high-order truncation modulo `10**width`), zero-padding, `SIGN IS LEADING SEPARATE` (`+`/`-` prefix), and `DISPLAY` formatting (including `.` for `V` decimals in `DISPLAY` items).
5. Structure the Python code cleanly with well-named functions and `if __name__ == "__main__": main()`."""


# ------------------------------------------------------------------ Stage 2 Verifier
class ACTVerifier:
    def __init__(self, cfg: Config, runner: DockerRunner):
        self.cfg = cfg
        self.runner = runner
        self.llm = get_client(cfg)
        self.compare_stdout = bool(cfg["act"].get("compare_stdout", True))

    def _build_fixtures(self, spec: dict, vd: Path, seed_cbl: str | None) -> list[Case]:
        ins, outs = _io_names(spec)
        cases: list[Case] = []
        rng = random.Random(f"{self.cfg['seed']}:{vd.parents[1].name}:{vd.name}")

        # 1. Seed I/O sample if present
        seed_io = spec.get("seed_io") or {}
        if seed_io.get("inputs") is not None and ins:
            cases.append(Case("seed_00", dict(seed_io["inputs"]), outs))
        elif not ins:
            cases.append(Case("gen_00", {}, outs))

        # 2. LLM fixtures
        n_llm = int(self.cfg["act"].get("n_llm_fixtures", 6))
        if ins and n_llm > 0 and self.llm.available:
            try:
                raw = self.llm.complete(_fixture_prompt(spec, n_llm), system=FIXTURE_SYSTEM, purpose="fixtures")
                arr = extract_json(raw)
                if isinstance(arr, list):
                    for i, item in enumerate(arr[:n_llm]):
                        if isinstance(item, dict) and isinstance(item.get("inputs"), dict):
                            inp = {fn: str(item["inputs"].get(fn, "")) for fn in ins}
                            cases.append(Case(f"llm_{i:02d}", inp, outs))
            except Exception as e:  # noqa: BLE001
                log.debug("%s: LLM fixture generation failed: %s", vd.name, e)

        # 3. Ensure at least one baseline input if still empty
        layouts = spec_layouts(spec)
        if not any(layouts.values()) and seed_cbl:
            layouts = {k: v for k, v in extract_fd_layouts(seed_cbl).items()}
        if ins and not cases:
            base_inp = {}
            for fn in ins:
                lay = layouts.get(fn) or []
                if lay and isinstance(lay[0], dict):
                    base_inp[fn] = "\n".join(_synth_record_line(lay, rng) for _ in range(4)) + "\n"
                else:
                    base_inp[fn] = ""
            cases.append(Case("synth_00", base_inp, outs))

        # 4. Grammar-respecting mutation fuzzing
        n_fuzz = int(self.cfg["act"].get("n_fuzz_fixtures", 10))
        if ins and cases and n_fuzz > 0:
            fuzzer = MutationFuzzer(layouts, rng)
            for i in range(n_fuzz):
                base = rng.choice(cases[: max(1, len(cases))])
                mutated = {}
                for fn in ins:
                    content = base.inputs.get(fn, "")
                    mutated[fn] = fuzzer.mutate_file(content, layouts.get(fn) or [])
                cases.append(Case(f"fuzz_{i:02d}", mutated, outs))

        return cases

    def _generate_and_verify_cobol(
        self, spec: dict, cases: list[Case], vd: Path, initial_cbl: str | None = None
    ) -> tuple[str | None, list[Case], dict]:
        max_attempts = int(self.cfg["act"].get("max_cobol_attempts", 4))
        min_fix = int(self.cfg["act"].get("min_valid_fixtures", 6))
        src = initial_cbl
        history: list[dict] = []

        for attempt in range(max_attempts):
            if src is None:
                if not self.llm.available:
                    break
                raw = self.llm.complete(_cobol_prompt(spec), system=COBOL_SYSTEM, purpose="cobol", sample_idx=attempt)
                src = extract_code(raw, ("cobol", "cob", "cbl"))
                if not src:
                    history.append({"attempt": attempt, "error": "no cobol code block"})
                    continue

            gate_errs = _clean_gate_errors(src, self.cfg)
            rr, obs = self.runner.observe([Program("clean", "cobol", src)], cases, tag=f"cbl_{vd.name}")
            compiled = rr.compiled("clean")
            ok_cases = [
                Case(c.id, c.inputs, c.outputs, obs["clean"][c.id])
                for c in cases
                if compiled and (obs["clean"][c.id] or {}).get("ok")
            ]
            history.append({
                "attempt": attempt,
                "compiled": compiled,
                "ok_cases": len(ok_cases),
                "total_cases": len(cases),
                "gate_errors": gate_errs,
            })

            if compiled and not gate_errs and len(ok_cases) >= min(min_fix, len(cases)):
                return src, ok_cases, {"attempts": attempt + 1, "history": history, "all_passed": True}

            if not self.llm.available or attempt + 1 >= max_attempts:
                break

            diag_parts = []
            if gate_errs:
                diag_parts.append("Gate violations:\n- " + "\n- ".join(gate_errs))
            if not compiled:
                diag_parts.append("Compiler error:\n" + rr.compile_log("clean")[-1500:])
            elif len(ok_cases) < len(cases):
                bad = [
                    f"{c.id}: rc={(obs['clean'][c.id] or {}).get('rc')} timed_out={(obs['clean'][c.id] or {}).get('timed_out')}"
                    for c in cases
                    if not (obs["clean"][c.id] or {}).get("ok")
                ]
                diag_parts.append("Runtime failures:\n- " + "\n- ".join(bad[:4]))

            repair_prompt = (
                f"{_cobol_prompt(spec)}\n\n=== PREVIOUS ATTEMPT ===\n```cobol\n{src[:8000]}\n```\n\n"
                f"=== ERRORS TO FIX ===\n" + "\n\n".join(diag_parts)
            )
            raw = self.llm.complete(repair_prompt, system=COBOL_SYSTEM, purpose="repair", sample_idx=attempt)
            src = extract_code(raw, ("cobol", "cob", "cbl"))

        return None, cases, {"attempts": len(history), "history": history, "all_passed": False}

    def _translate_to_python(
        self, clean_cbl: str, spec: dict, cases: list[Case], vd: Path
    ) -> tuple[str | None, dict]:
        max_attempts = max(2, int(self.cfg["act"].get("max_reference_attempts", 2)) + 1)
        base_prompt = _translate_prompt(clean_cbl, spec)
        src: str | None = None
        history: list[dict] = []

        for attempt in range(max_attempts):
            prompt = base_prompt
            if attempt > 0 and src is not None and history:
                last = history[-1]
                diag = []
                if last.get("forbidden_import"):
                    diag.append("Do NOT import `cobol_fmt`; use Python 3 standard library only.")
                if not last.get("compiled"):
                    diag.append("Python syntax/compile error:\n" + last.get("compile_log", "")[-1500:])
                elif last.get("failures"):
                    diffs = [f"{cid}: {'; '.join(ds)}" for cid, ds in list(last["failures"].items())[:5]]
                    diag.append("Differential test failures vs clean.cbl:\n- " + "\n- ".join(diffs))
                prompt = (
                    f"{base_prompt}\n\n=== PREVIOUS PYTHON ATTEMPT ===\n```python\n{src[:8000]}\n```\n\n"
                    f"=== ERRORS TO FIX ===\n" + "\n\n".join(diag)
                )

            raw = self.llm.complete(prompt, system=PY_SYSTEM, purpose="reference", sample_idx=attempt)
            src = extract_code(raw, ("python", "py"))
            if not src:
                history.append({"attempt": attempt, "compiled": False, "compile_log": "no python code block"})
                continue

            if "import cobol_fmt" in src or "from cobol_fmt" in src:
                history.append({"attempt": attempt, "compiled": False, "forbidden_import": True})
                continue

            rep = self.runner.verify_against_expected(
                Program("ref", "python", src), cases, self.compare_stdout, tag=f"py_{vd.name}"
            )
            history.append({
                "attempt": attempt,
                "compiled": rep["compiled"],
                "compile_log": rep["compile_log"][-800:],
                "passed": rep["passed"],
                "failed": rep["failed"],
                "failures": rep["failures"],
            })
            if rep.get("all_passed"):
                return src, {"attempts": attempt + 1, "all_passed": True, "history": history}

        return None, {"attempts": len(history), "all_passed": False, "history": history}

    def process_variant(self, split: str, sd: Path, vd: Path, force: bool = False) -> dict:
        status_path = vd / "act_status.json"
        if not force and status_path.exists() and (vd / "clean.cbl").exists():
            cur_status = read_json(status_path)
            if cur_status.get("mode") == "cobol_to_python" and (vd / "reference.py").exists():
                return {"status": "skipped", "vid": f"{sd.name}/{vd.name}"}

        spec = read_json(vd / "spec.json")
        is_seed = vd.name == "v00_seed"
        seed_cbl = read_text(sd / "seed" / "expected.cbl") if is_seed and (sd / "seed" / "expected.cbl").exists() else None

        # Fast-path: reuse existing verified clean.cbl + test_suite/cases.json and only
        # re-translate clean.cbl -> pure-stdlib reference.py.
        reusing_clean = (
            not force
            and (vd / "clean.cbl").exists()
            and (vd / "test_suite" / "cases.json").exists()
            and self.llm.available
        )

        if reusing_clean:
            log.info("-> %s/%s/%s: reusing clean.cbl, translating -> reference.py", split, sd.name, vd.name)
            clean_src = read_text(vd / "clean.cbl")
            verified_cases = [Case.from_dict(d) for d in read_json(vd / "test_suite" / "cases.json")]
            cbl_info = (read_json(status_path).get("cobol") if status_path.exists() else None) or {"reused": True}
        else:
            log.info("-> %s/%s/%s: building fixtures & verifying clean.cbl", split, sd.name, vd.name)
            cases = self._build_fixtures(spec, vd, seed_cbl)
            init_cbl = normalize_line_sequential(seed_cbl)[0] if seed_cbl else None
            clean_src, verified_cases, cbl_info = self._generate_and_verify_cobol(
                spec, cases, vd, initial_cbl=init_cbl
            )
            if not clean_src:
                _quarantine(vd, self.cfg.path("quarantine_dir"), split, {"stage": "act_cobol", "info": cbl_info})
                return {"status": "quarantined", "reason": "cobol_verification_failed", "vid": f"{sd.name}/{vd.name}"}
            log.info("   %s/%s/%s: clean.cbl verified (%d cases), translating -> reference.py",
                     split, sd.name, vd.name, len(verified_cases))

        if self.llm.available:
            try:
                ref_src, ref_info = self._translate_to_python(clean_src, spec, verified_cases, vd)
            except LLMUnavailable:
                ref_src, ref_info = None, {"all_passed": False, "reason": "llm_unavailable"}
            if not ref_src:
                _quarantine(vd, self.cfg.path("quarantine_dir"), split, {"stage": "act_translate", "info": ref_info})
                return {"status": "quarantined", "reason": "python_translation_failed", "vid": f"{sd.name}/{vd.name}"}
            mode = "cobol_to_python"
        else:
            ref_src = None
            ref_info = {"mode": "offline_seed_oracle"}
            mode = "offline_seed"

        write_text(vd / "clean.cbl", clean_src)
        if ref_src is not None:
            write_text(vd / "reference.py", ref_src)
            if (vd / "cobol_fmt.py").exists():
                (vd / "cobol_fmt.py").unlink()
        write_json(vd / "test_suite" / "cases.json", [c.to_dict() for c in verified_cases])
        write_json(vd / "clean_metrics.json", analyze(clean_src).to_dict())
        write_json(
            status_path,
            {
                "mode": mode,
                "cases": len(verified_cases),
                "reference": ref_info,
                "cobol": cbl_info,
            },
        )
        return {"status": "verified", "mode": mode, "cases": len(verified_cases), "vid": f"{sd.name}/{vd.name}"}


def run(cfg: Config, splits: tuple[str, ...] = SPLITS, limit: int | None = None, force: bool = False) -> dict:
    runner = DockerRunner(cfg)
    runner.ensure_image()
    verifier = ACTVerifier(cfg, runner)
    processed = cfg.path("processed_dir")

    jobs = [(sp, sd, vd) for sp in splits for sd, vd in variant_dirs(processed, sp)]
    if limit:
        jobs = jobs[:limit]

    def _safe_process(j):
        sp, sd, vd = j
        try:
            return sp, verifier.process_variant(sp, sd, vd, force)
        except SandboxError as e:
            log.error("%s/%s: Docker sandbox error (leaving unquarantined for retry): %s", sd.name, vd.name, e)
            return sp, {"status": "error", "reason": f"sandbox: {e}", "vid": f"{sd.name}/{vd.name}"}
        except Exception as e:  # noqa: BLE001
            log.exception("%s/%s: unexpected Stage 2 error, quarantining: %s", sd.name, vd.name, e)
            if vd.exists():
                _quarantine(vd, cfg.path("quarantine_dir"), sp, {"stage": "act_exception", "error": str(e)})
            return sp, {"status": "quarantined", "reason": f"exception: {e}", "vid": f"{sd.name}/{vd.name}"}

    total = len(jobs)
    done = 0
    counts = {"verified": 0, "skipped": 0, "quarantined": 0, "error": 0}
    results = []
    with ThreadPoolExecutor(max_workers=int(cfg["runtime"].get("workers", 4))) as ex:
        futs = [ex.submit(_safe_process, j) for j in jobs]
        for fut in as_completed(futs):
            sp, res = fut.result()
            results.append((sp, res))
            done += 1
            st = res["status"]
            counts[st] = counts.get(st, 0) + 1
            if st != "skipped" or done == total or done % 25 == 0:
                log.info(
                    "[%d/%d] %s/%s: %s (verified=%d skipped=%d quarantined=%d err=%d)",
                    done, total, sp, res.get("vid", "?"), st,
                    counts["verified"], counts["skipped"], counts["quarantined"], counts["error"],
                )

    summary: dict = {sp: {"verified": 0, "skipped": 0, "quarantined": 0} for sp in splits}
    for sp, res in results:
        summary[sp][res["status"]] = summary[sp].get(res["status"], 0) + 1
    summary["docker"] = dict(runner.stats)
    summary["llm"] = dict(verifier.llm.stats)
    write_json(cfg.path("reports_dir") / "stage2_act.json", summary)
    log.info("stage2 summary: %s", summary)
    return summary
