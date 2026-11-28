"""Python-first stage P2 (ACT): Python reference -> test suite -> clean COBOL, all Docker-verified.

For every ``<split>/<seed>/variants/<vid>/spec.json``:

1. Fixtures       seed/LLM fixtures + grammar-respecting MutationFuzzer fixtures (as Stage 2).
2. Python first   ``reference_votes`` independent Python implementations of the SPEC (different models /
                  samples). They run on every fixture in the sandbox; only fixtures on which all of them
                  succeed and agree byte-for-byte are kept, and their output becomes the expected output.
                  The first implementation that passes the style gates is ``reference.py`` (the training
                  TARGET: idiomatic, stdlib-only, Decimal arithmetic, small functions).
3. Mutation test  ACT 2.1.3: single-point AST mutants of reference.py run on the kept fixtures. If too many
                  survive, the LLM is asked for fixtures that tell the survivors apart from the reference
                  (validated by the reference votes again), once per round.
4. Clean COBOL    generated from the spec + reference.py, gated (0 GO TO / PERFORM THRU, LINE SEQUENTIAL),
                  and differentially verified against the expected outputs, with compiler / diff feedback
                  repair rounds.

Writes reference.py, clean.cbl, test_suite/cases.json, clean_metrics.json, act_status.json
(mode "python_first"). Failures go to _quarantine/act/ like Stage 2.
"""
from __future__ import annotations

import json
import logging
import random
import re
from decimal import Decimal, InvalidOperation
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cobol_fmt import field_width, fmt_field, parse_pic
from cobol_layout import MutationFuzzer, render_layout_md, spec_layouts
from common import SPLITS, Config, extract_code, extract_json, read_json, variant_dirs, write_json, write_text
from docker_runner import Case, DockerRunner, Program, SandboxError, diff_observations
from llm_client import LLMUnavailable
from metrics import analyze
from progress import Progress
from py_quality import flake8_report, make_mutants, style_errors
from stage2_act_verifier import COBOL_SYSTEM, ACTVerifier, _clean_gate_errors, _cobol_prompt, _io_names, _quarantine

log = logging.getLogger(__name__)

_FENCE_OPEN = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+-]*)[^\n]*$", re.M)


def _extract(raw: str, langs: tuple[str, ...], marker: str = "") -> str | None:
    """extract_code, plus what it misses: fences with extra words (```cobol fixed), a last fence that was never
    closed (answer cut off), and no fence at all when ``marker`` (e.g. IDENTIFICATION DIVISION) is in the text."""
    src = extract_code(raw, langs)
    if src:
        return src
    text = raw or ""
    opens = list(_FENCE_OPEN.finditer(text))
    blocks = []
    for i, m in enumerate(opens):
        end = opens[i + 1].start() if i + 1 < len(opens) else len(text)
        body = text[m.end():end].strip("\n")
        if body.strip() and (m.group(1).lower() in langs or not m.group(1)):
            blocks.append(body)
    if blocks:
        return max(blocks, key=len).rstrip() + "\n"
    if marker and marker in text.upper():
        lines = text.splitlines()
        start = next(i for i, ln in enumerate(lines) if marker in ln.upper())
        return "\n".join(lines[start:]).rstrip() + "\n"
    return None


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(text: str | None) -> list[str]:
    """The numbers in a console text, without leading zeros: 'TOTAL READ:   000004' -> ['4']."""
    out = []
    for n in _NUM.findall(text or ""):
        neg, n = n.startswith("-"), n.lstrip("-")
        whole, _, frac = n.partition(".")
        n = (whole.lstrip("0") or "0") + ("." + frac.rstrip("0") if frac.rstrip("0") else "")
        out.append(("-" if neg and n != "0" else "") + n)
    return out


def _long_lines(src: str, limit: int = 72) -> list[str]:
    """Fixed-format COBOL lines with code past column 72 (the compiler silently drops it)."""
    out = []
    for i, ln in enumerate(src.splitlines(), 1):
        if len(ln.rstrip()) > limit and not (len(ln) > 6 and ln[6] in "*/"):
            out.append(f"line {i} is {len(ln.rstrip())} columns: {ln.strip()[:70]}")
    return out


def _error_context(src: str, log_text: str, max_lines: int = 6) -> str:
    """The source lines named in the compiler log (with 2 lines around each), numbered, so the model does not
    have to count lines itself."""
    lines = src.splitlines()
    nums = []
    for m in re.finditer(r":(\d+): error", log_text or ""):
        n = int(m.group(1))
        if n not in nums:
            nums.append(n)
    out = []
    for n in nums[:max_lines]:
        lo, hi = max(1, n - 2), min(len(lines), n + 2)
        out.append("\n".join(f"{'>>' if i == n else '  '} {i:4d} | {lines[i - 1]}" for i in range(lo, hi + 1)))
    return ("Where the errors are (>> = the line the compiler names):\n" + "\n...\n".join(out)) if out else ""


def _gate_errors(src: str, cfg) -> list[str]:
    """Clean-code gates of the original pipeline, plus a per-paragraph complexity cap. The whole-program cap is
    looser here (python_first.yaml) because these specs are bigger; complexity is judged per paragraph."""
    errs = _clean_gate_errors(src, cfg)
    cap = int(cfg["act"].get("clean_gates", {}).get("max_paragraph_cyclomatic", 0) or 0)
    if cap:
        m = analyze(src)
        if m.max_paragraph_cc > cap:
            errs.append(f"a paragraph has cyclomatic complexity {m.max_paragraph_cc} > {cap}: split it")
    return errs


def _render_value(value, pic: str) -> str:
    """One field of a test record, laid out by code (AIs miscount fixed-width columns). A deliberately
    invalid value (e.g. '12A45' in a numeric field) is kept as written, padded / cut to the field width."""
    info, w = parse_pic(pic), field_width(pic)
    if info["kind"] == "alnum":
        return fmt_field("" if value is None else value, pic)
    if isinstance(value, bool) or value is None:
        value = 0
    if isinstance(value, (int, float, Decimal)):
        return fmt_field(Decimal(str(value)), pic)
    s = str(value).strip()
    try:
        return fmt_field(Decimal(s), pic)
    except (InvalidOperation, ValueError):
        return s[:w].ljust(w)


def _render_records(records, layout: list[dict]) -> str:
    lines = []
    for rec in records or []:
        if isinstance(rec, str):                  # a raw line (only for deliberately malformed records)
            lines.append(rec)
        elif isinstance(rec, dict):
            lines.append("".join(_render_value(rec.get(f["name"]), f["pic"]) for f in layout).rstrip())
    return "\n".join(lines) + ("\n" if lines else "")


def _fixture_values_prompt(spec: dict, n: int) -> str:
    layouts = spec_layouts(spec)
    ins, _ = _io_names(spec)
    parts = []
    for fn in ins:
        names = [json.dumps(fld["name"]) + ": ..." for fld in layouts.get(fn, [])[:3]]
        more = ", ..." if len(layouts.get(fn, [])) > 3 else ""
        parts.append(json.dumps(fn) + ": [{" + ", ".join(names) + more + "}, ...]")
    shape = ", ".join(parts)
    return f"""Design {n} diverse test cases (input files) for this batch program. Cover normal data, every
processing rule and edge case below, group / control breaks, boundaries (zero, maximum, rounding edges,
negative values for signed fields), invalid records the spec says must be rejected, and one case with
empty input files.

{_spec_text(spec)}

Give each record as a JSON object of FIELD VALUES, not as a fixed-width line: the test harness lays out
the columns itself. Numeric fields: plain numbers with a decimal point where the PIC has V (e.g. 12.5 for
9(3)V99, -3 for S9(4)); text fields: plain strings. A deliberately invalid numeric value (to test a reject
rule) may be a string such as "12A45" or "     ". Keep files sorted the way the spec says.

Return ONLY a ```json block: an array of {n} objects like
{{"id": "llm_00", "records": {{{shape}}}}}"""


_FILE_DIFF = re.compile(r"^file (\S+) line \d+: expected '(.*)' got '(.*)'$", re.S)


def _field_hint(spec: dict, diff: str) -> str:
    """'file X line 3: expected ... got ...' -> which output field differs first, e.g.
    ' [first difference at column 38 = field RATE-OUT PIC 9(5)V99: expected '0001250', got '1  2500']'."""
    m = _FILE_DIFF.match(diff)
    layout = spec_layouts(spec).get(m.group(1)) if m else None
    if not m or not layout:
        return ""
    exp, got = m.group(2), m.group(3)
    col = next((i for i in range(max(len(exp), len(got))) if exp[i:i + 1] != got[i:i + 1]), None)
    if col is None:
        return ""
    pos = 0
    for f in layout:
        try:
            w = field_width(f["pic"])
        except ValueError:
            return ""
        if pos <= col < pos + w:
            return (f" [first difference at column {col + 1} = field {f['name']} PIC {f['pic']}: expected "
                    f"{exp[pos:pos + w]!r}, got {got[pos:pos + w]!r}]")
        pos += w
    return f" [first difference at column {col + 1}, past the record layout: the line is too long]"


def _diff_lines(rep: dict) -> int:
    """How far a COBOL attempt is from the Python (smaller = closer); used to repair the best attempt."""
    if not rep.get("compiled"):
        return 10 ** 9
    return sum(len(d) for d in (rep.get("failures") or {}).values()) + 1000 * int(rep.get("failed", 0))


PY_FIRST_SYSTEM = (
    "You are a principal Python engineer who writes batch programs for financial back offices. You write "
    "clean, idiomatic, fully typed Python 3.11 using ONLY the standard library. Return ONLY a single "
    "```python code block."
)

PY_STYLE = """STYLE (the code is a teaching example, it is graded on readability):
- Small single-purpose functions with type hints and a one-line docstring each; one `main()` and
  `if __name__ == "__main__": main()`. Records as `@dataclass(frozen=True)` classes with parse/format helpers.
- Module-level UPPER_CASE constants for file names, field widths and business limits. No `global`.
- Money and every numeric field: `decimal.Decimal` only (never float), with explicit
  `.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP or ROUND_DOWN)` exactly as the spec states.
- Stdlib modules allowed: decimal, pathlib, dataclasses, typing, collections, itertools, functools, sys, io,
  re, string, enum, operator. No other imports.
- Lines <= 100 characters, functions <= 60 lines, no commented-out code."""

IO_RULES = """I/O CONTRACT (byte-exact, the program will be re-implemented in GnuCOBOL and compared):
1. Read/write only the files named in the spec, in the current working directory. A missing or empty input
   file means zero records (not an error).
2. LINE SEQUENTIAL semantics. Reading: strip only '\\r'/'\\n', pad short lines with spaces to the record
   width. Writing: right-strip spaces of each record and end it with '\\n'.
3. Fixed-width fields: PIC X(n) left-justified space-padded; PIC 9(n)V9(m) zero-padded digits with no
   decimal point; PIC S9(n)V9(m) as '+'/'-' followed by the digits (SIGN IS LEADING SEPARATE). Values that
   do not fit lose their high-order digits (modulo 10**digits), as COBOL MOVE does.
4. stdout: exactly the lines of the spec's stdout contract, nothing else (no prompts, no debug output).
5. Deterministic: no dates, times, randomness, environment variables or console input."""


_SPEC_PARTS = ("title", "program_id", "domain", "skill", "description", "files", "stdout_contract",
               "processing_rules", "edge_cases", "seed_io", "layout_errors", "taxonomy")


def _spec_text(spec: dict) -> str:
    """The WHOLE spec as readable sections (was: json.dumps(spec)[:9000], which cut off the stdout contract,
    processing rules and edge cases of most specs, so the two Python versions had to guess them)."""
    files = "\n".join(f"- {f.get('name')} ({f.get('direction')}): {f.get('description', '')}"
                       for f in spec.get("files") or [])
    rules = "\n".join(f"{i}. {r}" for i, r in enumerate(spec.get("processing_rules") or [], 1))
    edges = "\n".join(f"- {e}" for e in spec.get("edge_cases") or [])
    rest = {k: v for k, v in spec.items() if k not in _SPEC_PARTS}
    return (f"=== PROGRAM ===\n{spec.get('title', '')} ({spec.get('program_id', '')}), domain: {spec.get('domain', '')}"
            f"\n\n=== DESCRIPTION ===\n{spec.get('description', '')}"
            f"\n\n=== FILES ===\n{files}"
            f"\n\n=== FILE SCHEMAS ===\n{render_layout_md(spec)}"
            f"\n\n=== PROCESSING RULES ===\n{rules}"
            f"\n\n=== EDGE CASES ===\n{edges}"
            f"\n\n=== STDOUT CONTRACT (print EXACTLY these lines: same labels, spacing and number widths) ===\n"
            f"{spec.get('stdout_contract') or '(none: print nothing)'}"
            + (f"\n\n=== OTHER ===\n{json.dumps(rest, indent=1)}" if rest else ""))


def _reference_prompt(spec: dict) -> str:
    return f"""Implement this batch-program specification in Python.

{_spec_text(spec)}

{IO_RULES}

{PY_STYLE}"""


def _cobol_from_python_prompt(spec: dict, reference: str) -> str:
    desc = spec.get("description", "")
    base = _cobol_prompt(spec).replace(desc[:4000], desc, 1)       # (was: description cut at 4000 characters)
    files = "\n".join(f"- {f.get('name')} ({f.get('direction')}): {f.get('description', '')}"
                       for f in spec.get("files") or [])
    return f"""{base}

=== FILES ===
{files}

=== REFERENCE IMPLEMENTATION (Python, already verified; reproduce its behaviour byte-for-byte) ===
```python
{reference[:40000]}
```
Re-implement the behaviour in idiomatic COBOL (paragraphs per responsibility, WORKING-STORAGE records,
COMPUTE ... ROUNDED where the Python rounds half-up, plain MOVE/COMPUTE truncation where it rounds down).
Do not mimic Python syntax; write the COBOL a senior mainframe developer would write.
Fixed format: code only in columns 8-72 (anything after column 72 is ignored). Split long literals, file names
and statements over several lines; never let a quoted literal run past column 72."""


def _targeted_fixture_prompt(spec: dict, survivors: list[dict], n: int) -> str:
    ins, _ = _io_names(spec)
    lines = "\n".join(f"- {m['operator']} mutation at line {m['line']}" for m in survivors[:8])
    return f"""The following single-point mutations of a reference program are NOT detected by the current tests:
{lines}

Write {n} NEW test input cases that would expose such mistakes (boundary values around comparisons,
rounding edges, sign changes, off-by-one counts, empty and single-record files).

=== SPECIFICATION ===
{spec.get('description', '')[:4000]}

=== FILE SCHEMAS ===
{render_layout_md(spec)}

Return a JSON array of {n} objects, each with:
{{"id": "tgt_00", "inputs": {{{', '.join(f'"{fn}": "fixed-width lines..."' for fn in ins)}}}}}
Every line in each input file must match the exact fixed-width column layout above."""


class PythonFirstVerifier(ACTVerifier):
    def __init__(self, cfg: Config, runner: DockerRunner):
        super().__init__(cfg, runner)
        self.pc = cfg["act_py"]

    # ------------------------------------------------------------ 1. test inputs
    def _build_fixtures(self, spec: dict, vd: Path, seed_cbl: str | None) -> list[Case]:
        """Test inputs from FIELD VALUES chosen by the AI and laid out by code (was: the AI typed the fixed-width
        lines itself and often shifted columns, so both Pythons crashed on most inputs), then the original
        grammar-respecting fuzzing on top."""
        if self.pc.get("fixtures_as_values", True) is False:
            return super()._build_fixtures(spec, vd, seed_cbl)
        ins, outs = _io_names(spec)
        layouts = spec_layouts(spec)
        if not ins:
            return [Case("gen_00", {}, outs)]
        n_llm = int(self.cfg["act"].get("n_llm_fixtures", 6))
        cases: list[Case] = []
        try:
            raw = self.llm.complete(_fixture_values_prompt(spec, n_llm), system="Return ONLY a ```json block.",
                                    purpose="fixtures", sample_idx=1)
            block = _extract(raw, ("json",)) or raw
            arr = json.loads(block[block.find("["):block.rfind("]") + 1], parse_float=Decimal)
            for i, item in enumerate(arr[:n_llm] if isinstance(arr, list) else []):
                recs = item.get("records") if isinstance(item, dict) else None
                if isinstance(recs, dict):
                    cases.append(Case(f"llm_{i:02d}", {fn: _render_records(recs.get(fn), layouts.get(fn) or [])
                                                       for fn in ins}, outs))
        except LLMUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            log.info("%s: test-input answer unusable (%s); using the old fixture method", vd.name, str(e)[:120])
            return super()._build_fixtures(spec, vd, seed_cbl)
        if not cases:
            return super()._build_fixtures(spec, vd, seed_cbl)
        rng = random.Random(f"{self.cfg['seed']}:{vd.parents[1].name}:{vd.name}")
        fuzzer = MutationFuzzer(layouts, rng)
        for i in range(int(self.cfg["act"].get("n_fuzz_fixtures", 10))):
            base = rng.choice(cases)
            cases.append(Case(f"fuzz_{i:02d}", {fn: fuzzer.mutate_file(base.inputs.get(fn, ""), layouts.get(fn) or [])
                                                for fn in ins}, outs))
        return cases

    # ------------------------------------------------------------ 2. Python references (votes)
    def _reference_candidates(self, spec: dict, attempt: int, feedback: str = "") -> list[str]:
        purposes = list(self.pc.get("reference_purposes", ["python_ref", "python_ref_alt"]))
        n_votes = int(self.pc.get("reference_votes", 2))
        out = []
        for v in range(n_votes):
            purpose = purposes[v % len(purposes)]
            raw = self.llm.complete(_reference_prompt(spec) + feedback, system=PY_FIRST_SYSTEM, purpose=purpose,
                                    sample_idx=attempt * 10 + v)
            src = _extract(raw, ("python", "py"))
            if src:
                out.append(src)
        return out

    def _vote(self, refs: list[str], cases: list[Case], tag: str) -> tuple[list[Case], dict]:
        """Run all references; keep cases where every one succeeds with identical observable output."""
        progs = [Program(f"ref{i}", "python", s) for i, s in enumerate(refs)]
        rr, obs = self.runner.observe(progs, cases, tag=tag)
        kept, disagree, failed, examples = [], [], [], []
        for c in cases:
            o = [obs[p.id][c.id] for p in progs]
            if not all(x and x["ok"] for x in o):
                failed.append(c.id)
                if len(examples) < 3:
                    crashes = []
                    for i, p in enumerate(progs):
                        raw = rr.case(p.id, c.id) or {}
                        if not (o[i] and o[i]["ok"]):
                            why = "timed out" if raw.get("timed_out") else f"exit code {raw.get('rc')}"
                            crashes.append(f"version {i + 1} {why}: {(raw.get('stderr') or '').strip()[-400:]}")
                    examples.append({"case": c.id, "inputs": {k: v[:600] for k, v in c.inputs.items()},
                                     "diffs": crashes})
                continue
            # files must match exactly; the console text only in its numbers when vote_stdout = numbers, because
            # the spec rarely fixes its wording ('TOTAL READ: 4' vs 'TOTAL READ   4'). The COBOL is still checked
            # against version 1's exact console text.
            exact = self.compare_stdout and self.pc.get("vote_stdout", "numbers") != "numbers"
            d = [x for other in o[1:] for x in diff_observations(o[0], other, exact)]
            if self.compare_stdout and not exact:
                d += [f"stdout numbers: version 1 wrote {' '.join(_numbers(o[0]['stdout']))[:200]!r} / version 2 "
                      f"wrote {' '.join(_numbers(x['stdout']))[:200]!r}"
                      for x in o[1:] if _numbers(x["stdout"]) != _numbers(o[0]["stdout"])]
            if d:
                disagree.append(c.id)
                if len(examples) < 3:
                    examples.append({"case": c.id, "inputs": {k: v[:600] for k, v in c.inputs.items()},
                                     "diffs": [x.replace("expected", "version 1 wrote", 1).replace(
                                         " got ", " / version 2 wrote ", 1) for x in d[:4]]})
                continue
            kept.append(Case(c.id, c.inputs, c.outputs, o[0]))
        return kept, {"kept": len(kept), "disagree": disagree[:20], "failed": failed[:20], "examples": examples}

    def _python_reference(self, spec: dict, cases: list[Case], vd: Path):
        min_fix = int(self.cfg["act"].get("min_valid_fixtures", 6))
        history, feedback = [], ""
        for attempt in range(int(self.pc.get("max_reference_attempts", 2)) + 1):
            refs = self._reference_candidates(spec, attempt, feedback)
            if len(refs) < 2:
                history.append({"attempt": attempt, "error": "fewer than 2 implementations"})
                continue
            styled = [(r, style_errors(r, self.pc.get("style"))) for r in refs]
            styled.sort(key=lambda t: bool(t[1]))     # a version that passes the style rules goes first: its
            refs = [r for r, _ in styled]               # outputs become the expected outputs for the COBOL
            kept, info = self._vote(refs, cases, tag=f"vote_{vd.name}")
            history.append({"attempt": attempt, **info, "style_errors": [e for _, e in styled]})
            primary = next((r for r, e in styled if not e), None)
            if primary and len(kept) >= min(min_fix, len(cases)):
                return primary, kept, refs, {"attempts": attempt + 1, "history": history}
            if not primary and len(kept) >= min(min_fix, len(cases)):
                # both versions agree but break a style rule: tidy up version 1 (one cheap call) instead of
                # writing both again; the tidy version must give exactly the same outputs
                fixed = self._style_fix(refs[0], styled[0][1], kept, vd, attempt)
                history[-1]["style_fixed"] = bool(fixed)
                if fixed:
                    return fixed, kept, [fixed] + refs[1:], {"attempts": attempt + 1, "history": history}
            notes = []
            if not primary:
                notes.append("Style violations to fix:\n- " + "\n- ".join(styled[0][1][:10]))
            if info["disagree"] or info["failed"]:
                notes.append(f"{len(info['failed'])} test inputs crashed or timed out and {len(info['disagree'])} "
                             "gave different results between two independent implementations: re-read the "
                             "rounding, truncation, ordering and empty-file rules of the spec.")
                for ex in info.get("examples", []):
                    files = "\n".join(f"--- {k} ---\n{v}" for k, v in ex["inputs"].items())
                    notes.append(f"Example ({ex['case']}), input files:\n{files}\nDifferences:\n- "
                                 + "\n- ".join(ex["diffs"]) + "\nDecide from the spec which output is right.")
            feedback = "\n\n=== FIX THESE PROBLEMS ===\n" + "\n\n".join(notes)
        return None, [], [], {"attempts": len(history), "history": history}

    def _style_fix(self, ref: str, errors: list[str], kept: list[Case], vd: Path, attempt: int) -> str | None:
        prompt = ("Refactor this Python program so it passes the style rules below. Fix ONLY these problems:\n- "
                  + "\n- ".join(errors[:10]) + "\n\nThe behaviour (output files and console output) must stay "
                  "byte-for-byte identical: only move code into smaller functions, rename, add type hints / "
                  f"docstrings.\n\n{PY_STYLE}\n\n```python\n{ref}\n```")
        try:
            raw = self.llm.complete(prompt, system=PY_FIRST_SYSTEM, purpose="python_ref", sample_idx=50 + attempt)
        except LLMUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            log.debug("%s: style fix failed: %s", vd.name, e)
            return None
        src = _extract(raw, ("python", "py"))
        if not src or style_errors(src, self.pc.get("style")):
            return None
        _, obs = self.runner.observe([Program("tidy", "python", src)], kept, tag=f"tidy_{vd.name}")
        if any(diff_observations(c.expected, obs["tidy"][c.id], self.compare_stdout) for c in kept):
            return None
        log.info("%s/%s: Python tidied up to pass the style rules (same outputs)", vd.parent.parent.name, vd.name)
        return src

    # ------------------------------------------------------------ 3. mutation testing
    def _mutation_score(self, reference: str, cases: list[Case], vd: Path) -> tuple[float, list[dict]]:
        mutants = make_mutants(reference, int(self.pc.get("n_mutants", 12)), seed=f"{self.cfg['seed']}:{vd}")
        if not mutants or not cases:
            return 1.0, []
        # one mutant per container, a few cases at a time, stopping at the first kill: a mutant that loops
        # forever then costs one batch of timeouts instead of the whole suite
        batch = int(self.pc.get("mutant_case_batch", 4))
        survivors = []
        for m in mutants:
            killed = False
            for i in range(0, len(cases), batch):
                part = cases[i:i + batch]
                _, obs = self.runner.observe([Program("mut", "python", m["source"])], part, tag=f"mut_{vd.name}")
                if any(diff_observations(c.expected, obs["mut"][c.id], self.compare_stdout) for c in part):
                    killed = True
                    break
            if not killed:
                survivors.append(m)
        return 1 - len(survivors) / len(mutants), survivors

    def _strengthen(self, spec: dict, refs: list[str], cases: list[Case], survivors: list[dict],
                    vd: Path, round_no: int) -> list[Case]:
        ins, outs = _io_names(spec)
        n = int(self.pc.get("n_targeted_fixtures", 4))
        try:
            raw = self.llm.complete(_targeted_fixture_prompt(spec, survivors, n), system="Return ONLY a ```json block.",
                                    purpose="fixtures", sample_idx=100 + round_no)
            arr = extract_json(raw)
        except Exception as e:  # noqa: BLE001
            log.debug("%s: targeted fixtures failed: %s", vd.name, e)
            return cases
        new = [Case(f"tgt{round_no}_{i:02d}", {fn: str(item["inputs"].get(fn, "")) for fn in ins}, outs)
               for i, item in enumerate(arr if isinstance(arr, list) else [])
               if isinstance(item, dict) and isinstance(item.get("inputs"), dict)]
        if not new:
            return cases
        kept, _ = self._vote(refs, new, tag=f"tgt_{vd.name}")
        return cases + kept

    # ------------------------------------------------------------ 4. clean COBOL from Python
    def _cobol_from_python(self, spec: dict, reference: str, cases: list[Case], vd: Path):
        history, src, best = [], None, None      # best = (distance, source, history entry) of the closest attempt
        prompt = _cobol_from_python_prompt(spec, reference)
        max_chars = int(self.pc.get("repair_max_program_chars", 60000))
        for attempt in range(int(self.cfg["act"].get("max_cobol_attempts", 4))):
            p = prompt
            never_compiled = bool(history) and not any(h.get("compiled") for h in history)
            if never_compiled and attempt >= 3:
                # the same program keeps failing to compile: start again from scratch instead of patching it
                errs = "\n".join(sorted({h.get("compile_log", "")[:600] for h in history if h.get("compile_log")}))
                p = (f"{prompt}\n\n=== NOTE ===\nEarlier attempts never compiled; the errors were:\n{errs[:2500]}\n"
                     "Write the program again from scratch and avoid those constructs (e.g. a period inside an "
                     "inline PERFORM ... END-PERFORM or IF ... END-IF block ends the statement early).")
            elif best is not None or history:
                # repair the CLOSEST attempt so far (not just the last one, which may be worse), shown in full
                src, last = (best[1], best[2]) if best is not None else (src, history[-1])
                diag = []
                if last.get("gate_errors"):
                    diag.append("Gate violations:\n- " + "\n- ".join(last["gate_errors"]))
                if last.get("long_lines"):
                    diag.append("Lines past column 72 (the compiler IGNORES everything after column 72, which breaks "
                                "literals and statements). Split them over several lines or shorten names:\n- "
                                + "\n- ".join(last["long_lines"][:12]))
                if not last.get("compiled"):
                    diag.append("Compiler error:\n" + last.get("compile_log", "")[:2000])
                    if src:
                        diag.append(_error_context(src, last.get("compile_log", "")))
                elif last.get("failures"):
                    seen, rows = set(), []
                    for cid, d in last["failures"].items():
                        for x in d:
                            if x not in seen and len(rows) < 12:
                                seen.add(x)
                                rows.append(f"{cid}: {x}{_field_hint(spec, x)}")
                    diag.append(f"{last.get('failed')} of {last.get('passed', 0) + last.get('failed', 0)} tests "
                                "differ from the Python reference. Fix EVERY difference below and change nothing "
                                "else (the rest is already right):\n- " + "\n- ".join(rows))
                if src is None:
                    diag.append("Your last answer had no complete ```cobol block. Return the whole program in one.")
                    p = f"{prompt}\n\n=== ERRORS TO FIX ===\n" + "\n\n".join(diag)
                else:
                    p = f"{prompt}\n\n=== PREVIOUS ATTEMPT ===\n```cobol\n{src[:max_chars]}\n```\n\n" \
                        "=== ERRORS TO FIX ===\n" + "\n\n".join(diag)
            raw = self.llm.complete(p, system=COBOL_SYSTEM, purpose="cobol_from_py" if attempt == 0 else "repair",
                                    sample_idx=attempt)
            src = _extract(raw, ("cobol", "cob", "cbl"), marker="IDENTIFICATION DIVISION")
            if not src:
                history.append({"attempt": attempt, "compiled": False, "compile_log": "no cobol code block",
                                "answer_start": (raw or "")[:300], "answer_end": (raw or "")[-300:],
                                "answer_chars": len(raw or "")})
                log.info("%s/%s: COBOL attempt %d: answer had no COBOL in it (%d characters)",
                         vd.parent.parent.name, vd.name, attempt + 1, len(raw or ""))
                continue
            gate = _gate_errors(src, self.cfg)
            rep = self.runner.verify_against_expected(Program("clean", "cobol", src), cases, self.compare_stdout,
                                                      tag=f"cbl_{vd.name}")
            log.info("%s/%s: COBOL attempt %d: %s", vd.parent.parent.name, vd.name, attempt + 1,
                     "did not compile" if not rep["compiled"] else
                     f"{rep['passed']}/{rep['passed'] + rep['failed']} tests match the Python"
                     + (f", {len(gate)} style problem(s)" if gate else ""))
            history.append({"attempt": attempt, "compiled": rep["compiled"], "compile_log": rep["compile_log"][:3000],
                            "long_lines": _long_lines(src),
                            "passed": rep["passed"], "failed": rep["failed"], "failures": rep["failures"],
                            "gate_errors": gate})
            if rep["all_passed"] and not gate:
                return src, {"attempts": attempt + 1, "history": history}
            dist = _diff_lines(rep) + 10 * len(gate)
            if best is None or dist < best[0] or (dist == best[0] and not rep["compiled"]):
                best = (dist, src, history[-1])
        if src:
            history[-1]["last_cobol"] = src             # kept in the quarantine for a later look
        return None, {"attempts": len(history), "history": history}

    # ------------------------------------------------------------ driver
    def process_variant(self, split: str, sd: Path, vd: Path, force: bool = False) -> dict:
        vid = f"{sd.name}/{vd.name}"
        status_path = vd / "act_status.json"
        if not force and status_path.exists() and read_json(status_path).get("mode") == "python_first" \
                and (vd / "clean.cbl").exists() and (vd / "reference.py").exists():
            return {"status": "skipped", "vid": vid}
        spec = read_json(vd / "spec.json")
        qdir = self.cfg.path("quarantine_dir")

        cases = self._build_fixtures(spec, vd, None)
        log.info("%s: %d test inputs made; writing the Python (2 versions)", vid, len(cases))
        reference, kept, refs, ref_info = self._python_reference(spec, cases, vd)
        if reference:
            log.info("%s: Python ready, both versions agree on %d/%d test inputs", vid, len(kept), len(cases))
        else:
            log.info("%s: rejected - the two Python versions never agreed / failed the style rules", vid)
        if not reference:
            _quarantine(vd, qdir, split, {"stage": "py_reference", "info": ref_info})
            return {"status": "quarantined", "reason": "python_reference_failed", "vid": vid}

        score, survivors = self._mutation_score(reference, kept, vd)
        rounds = 0
        while score < float(self.pc.get("min_mutation_score", 0.6)) and rounds < int(self.pc.get("max_fixture_rounds", 1)):
            rounds += 1
            kept = self._strengthen(spec, refs, kept, survivors, vd, rounds)
            score, survivors = self._mutation_score(reference, kept, vd)
        log.info("%s: tests catch %.0f%% of deliberately broken Pythons; writing the COBOL", vid, score * 100)
        if score < float(self.pc.get("reject_below_mutation_score", 0.0)):
            _quarantine(vd, qdir, split, {"stage": "py_mutation", "score": score})
            return {"status": "quarantined", "reason": "weak_tests", "vid": vid}

        clean, cbl_info = self._cobol_from_python(spec, reference, kept, vd)
        if not clean:
            _quarantine(vd, qdir, split, {"stage": "cobol_from_python", "info": cbl_info, "reference": ref_info})
            return {"status": "quarantined", "reason": "cobol_failed", "vid": vid}

        write_text(vd / "reference.py", reference)
        write_text(vd / "clean.cbl", clean)
        write_json(vd / "test_suite" / "cases.json", [c.to_dict() for c in kept])
        write_json(vd / "clean_metrics.json", analyze(clean).to_dict())
        write_json(status_path, {"mode": "python_first", "cases": len(kept), "mutation_score": round(score, 3),
                                 "surviving_mutants": [{k: m[k] for k in ("operator", "line")} for m in survivors],
                                 "fixture_rounds": rounds, "flake8": flake8_report(reference),
                                 "reference": ref_info, "cobol": cbl_info})
        return {"status": "verified", "vid": vid, "cases": len(kept), "mutation_score": score}


def run(cfg: Config, splits: tuple[str, ...] = SPLITS, limit: int | None = None, force: bool = False) -> dict:
    runner = DockerRunner(cfg)
    runner.ensure_image()
    ver = PythonFirstVerifier(cfg, runner)
    if not ver.llm.available:
        raise SystemExit("Stage P2 needs an LLM (llm.provider is offline or the API key is missing).")
    jobs = [(sp, sd, vd) for sp in splits for sd, vd in variant_dirs(cfg.path("processed_dir"), sp)]
    jobs = jobs[:limit] if limit else jobs
    todo = [j for j in jobs if not ((j[2] / "act_status.json").exists() and (j[2] / "clean.cbl").exists())]
    prog = Progress("act", len(todo), cfg.path("reports_dir"))
    if len(todo) < len(jobs):
        log.info("[act] %d already done earlier (skipped)", len(jobs) - len(todo))
    stop = threading.Event()                            # set when the key / balance / daily quota is refused

    def safe(j):
        sp, sd, vd = j
        item = f"{sp}/{sd.name}/{vd.name}"
        if stop.is_set():
            return sp, {"status": "not started", "vid": f"{sd.name}/{vd.name}"}
        prog.start(item)
        res = _safe(j)
        prog.finish(item, res[1]["status"], res[1].get("reason", "")[:120] if res[1]["status"] != "verified"
                    else f"{res[1].get('cases')} tests")
        return res

    def _safe(j):
        sp, sd, vd = j
        try:
            return sp, ver.process_variant(sp, sd, vd)
        except LLMUnavailable as e:                     # key refused / no balance / daily quota: stop everything
            if not stop.is_set():
                stop.set()
                log.error("STOPPING: %s", e)
            return sp, {"status": "error", "vid": f"{sd.name}/{vd.name}", "reason": str(e)}
        except SandboxError as e:                       # infrastructure: leave it for a retry
            log.error("%s/%s: %s (left for retry)", sd.name, vd.name, e)
            return sp, {"status": "error", "vid": f"{sd.name}/{vd.name}", "reason": str(e)}
        except RuntimeError as e:
            if "LLM call failed after" not in str(e):  # API unreachable for all retries: also a retry later
                raise
            log.error("%s/%s: %s (left for retry)", sd.name, vd.name, e)
            return sp, {"status": "error", "vid": f"{sd.name}/{vd.name}", "reason": str(e)}
        except Exception as e:  # noqa: BLE001
            log.exception("%s/%s: unexpected error, quarantining", sd.name, vd.name)
            if vd.exists():
                _quarantine(vd, cfg.path("quarantine_dir"), sp, {"stage": "py_first_exception", "error": str(e)})
            return sp, {"status": "quarantined", "vid": f"{sd.name}/{vd.name}", "reason": str(e)}

    summary: dict = {sp: {"verified": 0, "skipped": 0, "quarantined": 0, "error": 0} for sp in splits}
    scores = []
    with ThreadPoolExecutor(max_workers=int(cfg["runtime"].get("workers", 4))) as ex:
        for fut in as_completed([ex.submit(safe, j) for j in todo]):
            sp, res = fut.result()
            summary[sp][res["status"]] = summary[sp].get(res["status"], 0) + 1
            if "mutation_score" in res:
                scores.append(res["mutation_score"])
    prog.close()
    for sp in splits:
        summary[sp]["skipped"] += sum(1 for j in jobs if j[0] == sp and j not in todo)
    if stop.is_set():
        log.error("Stopped early because the AI refused the key / balance / daily limit (see above). Fix it and "
                  "run the same command again: finished programs are kept.")
    summary["mean_mutation_score"] = round(sum(scores) / len(scores), 3) if scores else None
    summary["docker"] = dict(runner.stats)
    summary["llm"] = dict(ver.llm.stats)
    write_json(cfg.path("reports_dir") / "stagep2_python_first.json", summary)
    log.info("P2 summary: %s", summary)
    return summary
