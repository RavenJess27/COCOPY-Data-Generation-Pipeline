"""Deterministic I/O schema utilities (Core Rule 3).

* Validate spec record layouts (only PIC X / 9 / S9V9, no COMP/COMP-3).
* Extract FD record layouts from COBOL sources.
* Lint COBOL for LINE SEQUENTIAL + USAGE DISPLAY file schemas.
* Normalise legacy SELECTs to ``ORGANIZATION IS LINE SEQUENTIAL``.
* Grammar-respecting mutation fuzzing of fixture inputs from layouts.
"""
from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass

from cobol_fmt import field_width, parse_pic
from metrics import CobolProgram

ALLOWED_PIC = re.compile(
    r"^(X(\(\d+\))?X*|9(\(\d+\))?9*(V9(\(\d+\))?9*)?|S9(\(\d+\))?9*(V9(\(\d+\))?9*)?)$")
BANNED_USAGE = ("COMP", "COMP-1", "COMP-2", "COMP-3", "COMP-4", "COMP-5", "COMPUTATIONAL",
                "COMPUTATIONAL-3", "BINARY", "PACKED-DECIMAL")


# ----------------------------------------------------------------- specs
def validate_spec_layout(spec: dict, max_fields: int = 12, max_width: int = 200) -> list[str]:
    errs: list[str] = []
    files = spec.get("files") or []
    if not files:
        errs.append("spec.files is empty")
    names = set()
    for f in files:
        n = f.get("name", "")
        if not re.match(r"^[A-Za-z0-9_.-]{1,40}$", n):
            errs.append(f"bad file name {n!r}")
        if n in names:
            errs.append(f"duplicate file {n}")
        names.add(n)
        if f.get("direction") not in ("input", "output"):
            errs.append(f"{n}: direction must be input|output")
        rec = f.get("record") or []
        if not rec:
            errs.append(f"{n}: empty record layout")
        if len(rec) > max_fields:
            errs.append(f"{n}: {len(rec)} fields > {max_fields}")
        width = 0
        for fld in rec:
            pic = str(fld.get("pic", "")).upper().replace(" ", "")
            if not ALLOWED_PIC.match(pic):
                errs.append(f"{n}.{fld.get('name')}: PIC {pic!r} not in X/9/S9V9 whitelist")
                continue
            if any(u in str(fld).upper() for u in BANNED_USAGE):
                errs.append(f"{n}.{fld.get('name')}: binary/packed usage forbidden")
            fld["pic"] = pic
            width += field_width(pic)
        if width > max_width:
            errs.append(f"{n}: record width {width} > {max_width}")
    if not any(f.get("direction") == "output" for f in files) and not spec.get("stdout_contract"):
        errs.append("spec must declare at least one output file or a stdout contract")
    return errs


def spec_layouts(spec: dict) -> dict[str, list[dict]]:
    return {f["name"]: f["record"] for f in spec.get("files", [])}


def _safe_pic_width(pic: str) -> int:
    try:
        return field_width(pic)
    except ValueError:
        exp = re.sub(r"(.)\((\d+)\)", lambda m: m.group(1) * int(m.group(2)), pic.upper().replace(" ", ""))
        return len(exp.replace("V", "").replace("S", ""))


def render_layout_md(spec: dict) -> str:
    out = []
    for f in spec.get("files", []):
        out.append(f"* `{f['name']}` ({f['direction']}, LINE SEQUENTIAL)")
        pos = 1
        for fld in f["record"]:
            w = _safe_pic_width(fld["pic"])
            sign = " SIGN IS LEADING SEPARATE" if str(fld["pic"]).upper().startswith("S") else ""
            out.append(f"    - cols {pos}-{pos + w - 1}: {fld['name']} PIC {fld['pic']}{sign}"
                       f" -- {fld.get('description', '')}".rstrip(" -"))
            pos += w
    return "\n".join(out)


# ----------------------------------------------------------- COBOL side
@dataclass
class FdField:
    name: str
    pic: str
    width: int
    signed_separate: bool


def extract_fd_layouts(src: str) -> dict[str, list[FdField]]:
    """Map ASSIGN-literal file name -> elementary fields of the (widest) FD record."""
    prog = CobolProgram(src)
    toks = prog.tokens
    assign: dict[str, str] = {}
    for i, t in enumerate(toks):
        if t.text == "SELECT" and i + 1 < len(toks):
            fd_name = toks[i + 1].text
            j = i + 2
            while j < len(toks) and toks[j].kind != "period":
                if toks[j].text == "ASSIGN":
                    k = j + 1
                    while k < len(toks) and toks[k].text in ("TO", "USING"):
                        k += 1
                    if k < len(toks):
                        assign[fd_name] = toks[k].text.strip("'\"")
                    break
                j += 1
    # walk FILE SECTION items grouped by FD
    layouts: dict[str, list[list[FdField]]] = {}
    current_fd = None
    fd_lines = {}
    for i, t in enumerate(toks):
        if t.text in ("FD", "SD") and i + 1 < len(toks):
            fd_lines[t.line] = toks[i + 1].text
    fd_starts = sorted(fd_lines)
    for it in prog.data_items:
        if it.section != "FILE":
            continue
        owner = [l for l in fd_starts if l <= it.line]
        current_fd = fd_lines[owner[-1]] if owner else None
        if current_fd is None:
            continue
        recs = layouts.setdefault(current_fd, [])
        if it.level == 1:
            recs.append([])
            if it.pic:
                recs[-1].append(_fd_field(it.name, it.pic, prog.lines[it.line].code))
            continue
        if it.pic and recs and it.level != 88:
            recs[-1].append(_fd_field(it.name, it.pic, prog.lines[it.line].code))
    out: dict[str, list[FdField]] = {}
    for fd, recs in layouts.items():
        if not recs:
            continue
        best = max(recs, key=lambda r: sum(f.width for f in r))
        out[assign.get(fd, fd)] = best
    return out


def _fd_field(name: str, pic: str, code: str) -> FdField:
    sep = bool(re.search(r"SIGN\s+(IS\s+)?(LEADING|TRAILING)\s+SEPARATE", code, re.I))
    try:
        w = field_width(pic, sign_separate=sep)
    except ValueError:
        exp = re.sub(r"(.)\((\d+)\)", lambda m: m.group(1) * int(m.group(2)), pic)
        w = len(exp.replace("V", "").replace("S", ""))
    return FdField(name, pic, w, sep)


def lint_cobol(src: str) -> dict:
    """Rule-3 lint. ``errors`` block acceptance; ``warnings`` are informational."""
    prog = CobolProgram(src)
    errors, warnings = [], []
    from metrics import _file_stats  # local import to share logic
    fs = _file_stats(prog)
    if fs["non_line_sequential_files"]:
        errors.append(f"{fs['non_line_sequential_files']} SELECT(s) without ORGANIZATION IS LINE SEQUENTIAL")
    for it in prog.data_items:
        if it.section == "FILE" and it.usage:
            errors.append(f"FD field {it.name} uses {it.usage} (binary/packed forbidden in file schemas)")
        if it.section == "FILE" and it.pic:
            pic = it.pic.upper()
            if pic.startswith("S") and not re.search(r"SEPARATE", prog.lines[it.line].code, re.I):
                warnings.append(f"FD field {it.name} signed without SIGN SEPARATE (overpunch)")
            if not ALLOWED_PIC.match(pic):
                warnings.append(f"FD field {it.name} PIC {pic} outside X/9/S9V9 whitelist")
    if prog.proc_line is None:
        errors.append("no PROCEDURE DIVISION")
    return {"errors": errors, "warnings": warnings}


def normalize_line_sequential(src: str) -> tuple[str, int]:
    """Force ORGANIZATION IS LINE SEQUENTIAL on every non-sort SELECT.

    Returns (new_src, n_changed). Semantics are re-verified by the caller.
    """
    lines = src.split("\n")
    prog = CobolProgram(src)
    toks = prog.tokens
    sort_files = {toks[k + 1].text for k in range(len(toks) - 1) if toks[k].text == "SD"}
    edits = []  # (line_idx, kind)
    i = 0
    while i < len(toks):
        if toks[i].text == "SELECT" and i + 1 < len(toks) and toks[i + 1].text not in sort_files:
            j = i + 1
            org_idx = None
            while j < len(toks) and toks[j].kind != "period":
                if toks[j].text == "ORGANIZATION":
                    org_idx = j
                j += 1
            if j >= len(toks):
                break
            if org_idx is None:
                edits.append(("insert", toks[j].line))
            else:
                k = org_idx + 1
                while toks[k].text == "IS":
                    k += 1
                if toks[k].text != "LINE":
                    edits.append(("replace", toks[k].line))
            i = j
        i += 1
    for kind, ln in sorted(edits, key=lambda e: -e[1]):
        if kind == "insert":
            line = lines[ln]
            cut = _last_period_outside_quotes(line)
            if cut is None:
                continue
            lines[ln] = line[:cut].rstrip()
            lines.insert(ln + 1, " " * 15 + "ORGANIZATION IS LINE SEQUENTIAL.")
        else:
            lines[ln] = re.sub(r"\b(IS\s+)?(RECORD\s+)?SEQUENTIAL\b", r"\1LINE SEQUENTIAL",
                               lines[ln], count=1, flags=re.I)
    return "\n".join(lines), len(edits)


def _last_period_outside_quotes(line: str) -> int | None:
    in_q, last = None, None
    for j, ch in enumerate(line[:72]):
        if in_q:
            if ch == in_q:
                in_q = None
        elif ch in "'\"":
            in_q = ch
        elif ch == ".":
            last = j
    return last


# ----------------------------------------------------------- fuzzing
_ALNUM = string.ascii_uppercase + string.digits


class MutationFuzzer:
    """Grammar-respecting input mutator driven by fixed-width layouts.

    Lines that match the record width are parsed into fields and mutated
    field-wise (numeric fields stay numeric, alphanumeric fields reuse
    column vocabulary or random words). Lines that do not match the layout
    (headers, blank separators) are preserved verbatim.
    """

    def __init__(self, layouts: dict[str, list], rng: random.Random):
        self.layouts = layouts
        self.rng = rng

    @staticmethod
    def _fields(layout) -> list[tuple[str, str, int, bool]]:
        out = []
        for f in layout:
            if isinstance(f, FdField):
                out.append((f.name, f.pic, f.width, f.signed_separate))
            else:
                pic = f["pic"]
                out.append((f["name"], pic, field_width(pic), pic.upper().startswith("S")))
        return out

    def mutate_file(self, content: str, layout) -> str:
        r = self.rng
        trailing_nl = content.endswith("\n")
        lines = content.split("\n")
        if trailing_nl:
            lines = lines[:-1]
        fields = self._fields(layout) if layout else []
        width = sum(f[2] for f in fields)
        is_rec = [bool(fields) and self._matches(l, fields, width) for l in lines]
        vocab = self._vocab(lines, fields, is_rec)
        rec_idx = [i for i, ok in enumerate(is_rec) if ok]

        # field-level mutations
        for i in rec_idx:
            if r.random() < 0.6:
                lines[i] = self._mutate_record(lines[i].ljust(width), fields, vocab).rstrip()
        # line-level mutations (records only, headers untouched)
        op = r.choice(["dup", "drop", "swap", "none", "add"])
        if rec_idx:
            if op == "dup":
                i = r.choice(rec_idx)
                lines.insert(i + 1, lines[i])
            elif op == "drop" and len(rec_idx) > 1:
                del lines[r.choice(rec_idx)]
            elif op == "swap" and len(rec_idx) > 1:
                a, b = r.sample(rec_idx, 2)
                lines[a], lines[b] = lines[b], lines[a]
            elif op == "add":
                i = r.choice(rec_idx)
                lines.insert(i + 1, self._mutate_record(lines[i].ljust(width), fields, vocab, p=1.0).rstrip())
        elif not fields and lines and op in ("dup", "swap") and len(lines) > 1:
            a, b = r.sample(range(len(lines)), 2)
            lines[a], lines[b] = lines[b], lines[a]
        return "\n".join(lines) + ("\n" if trailing_nl else "")

    def _matches(self, line: str, fields, width: int) -> bool:
        if not line.strip() or len(line) > width + 1:
            return False
        padded, pos = line.ljust(width), 0
        for _, pic, w, sep in fields:
            seg = padded[pos:pos + w]
            pos += w
            try:
                info = parse_pic(pic)
            except ValueError:
                return False
            if info["kind"] == "num":
                core = seg[1:] if (info["signed"] and sep) else seg
                if not core.strip().isdigit() and core.strip() != "":
                    return False
        return True

    def _vocab(self, lines, fields, is_rec):
        vocab: dict[int, list[str]] = {}
        for line, ok in zip(lines, is_rec):
            if not ok:
                continue
            pos = 0
            width = sum(f[2] for f in fields)
            padded = line.ljust(width)
            for k, (_, _, w, _) in enumerate(fields):
                vocab.setdefault(k, []).append(padded[pos:pos + w])
                pos += w
        return vocab

    def _mutate_record(self, line: str, fields, vocab, p: float = 0.5) -> str:
        r = self.rng
        out, pos = [], 0
        for k, (_, pic, w, sep) in enumerate(fields):
            seg = line[pos:pos + w]
            pos += w
            if r.random() > p:
                out.append(seg)
                continue
            info = parse_pic(pic)
            if info["kind"] == "num":
                nd = info["int"] + info["dec"]
                choice = r.random()
                if choice < 0.15:
                    digits = "0" * nd
                elif choice < 0.25:
                    digits = "9" * nd
                elif choice < 0.6:
                    digits = str(r.randint(0, min(10 ** nd - 1, 10 ** max(1, nd - 1)))).zfill(nd)
                else:
                    digits = str(r.randint(0, 10 ** nd - 1)).zfill(nd)
                if info["signed"] and sep:
                    out.append(r.choice("+-") + digits)
                else:
                    out.append(digits)
            else:
                pool = vocab.get(k) or []
                if pool and r.random() < 0.5:
                    out.append(r.choice(pool)[:w].ljust(w))
                else:
                    n = r.randint(1, max(1, min(w, 12)))
                    word = "".join(r.choice(string.ascii_uppercase) for _ in range(n))
                    out.append(word[:w].ljust(w))
        return "".join(out)
