"""Static analyzer for COBOL sources.

Computes the metrics used for stratified splitting (stage 0), clean-code
gates (stage 2), rot target gating (stage 3) and structural fingerprints
(deduplicator):

* McCabe cyclomatic complexity (program-level and max per paragraph)
* Cognitive complexity (SonarSource-style, nesting aware)
* GO TO / PERFORM THRU / ALTER counts
* LOC, comment lines, paragraph count, max nesting depth
* Dead (never referenced) WORKING-STORAGE data items
* Magic numeric literals, cryptic data-name ratio

The analyzer is a tolerant lexer, not a full parser: it handles fixed
format (cols 1-6 sequence, col 7 indicator, cols 8-72 program text) and
``>>SOURCE FORMAT FREE`` sources.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# --------------------------------------------------------------------------
# Lexing
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"""
    (?P<str>"(?:[^"]|"")*"|'(?:[^']|'')*')      # string literal
  | (?P<num>[+-]?\d+(?:\.\d+)?(?![A-Za-z0-9-]))   # numeric literal
  | (?P<word>[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9]|[A-Za-z0-9])  # COBOL word
  | (?P<period>\.(?=\s|$))                       # sentence terminator
  | (?P<op>>=|<=|[()=<>+\-*/:,;.])
    """,
    re.X,
)

RESERVED_STMT = {
    "ACCEPT", "ADD", "ALTER", "CALL", "CANCEL", "CLOSE", "COMPUTE", "CONTINUE",
    "DELETE", "DISPLAY", "DIVIDE", "ELSE", "END-IF", "END-PERFORM", "END-READ",
    "END-EVALUATE", "EVALUATE", "EXIT", "GO", "GOBACK", "IF", "INITIALIZE",
    "INSPECT", "MOVE", "MULTIPLY", "OPEN", "PERFORM", "READ", "RELEASE",
    "RETURN", "REWRITE", "SEARCH", "SET", "SORT", "START", "STOP", "STRING",
    "SUBTRACT", "UNSTRING", "WHEN", "WRITE", "MERGE", "NOT", "AT",
}
KEYWORDS = RESERVED_STMT | {
    "TO", "FROM", "BY", "GIVING", "INTO", "UNTIL", "VARYING", "THRU", "THROUGH",
    "TIMES", "WITH", "TEST", "BEFORE", "AFTER", "AND", "OR", "THEN", "OTHER",
    "END", "RUN", "INPUT", "OUTPUT", "EXTEND", "I-O", "RECORD", "KEY", "INVALID",
    "SIZE", "ERROR", "ON", "OVERFLOW", "EXCEPTION", "TRUE", "FALSE", "ZERO",
    "ZEROS", "ZEROES", "SPACE", "SPACES", "HIGH-VALUE", "HIGH-VALUES",
    "LOW-VALUE", "LOW-VALUES", "QUOTE", "QUOTES", "ALL", "IS", "ARE", "EQUAL",
    "GREATER", "LESS", "THAN", "NUMERIC", "ALPHABETIC", "POSITIVE", "NEGATIVE",
    "OF", "IN", "DELIMITED", "COUNT", "POINTER", "TALLYING", "REPLACING",
    "LEADING", "FIRST", "CHARACTERS", "CORRESPONDING", "CORR", "ROUNDED",
    "REMAINDER", "UPON", "ADVANCING", "LINE", "LINES", "PAGE", "NO", "DIVISION",
    "SECTION", "PROCEDURE", "USING", "RETURNING", "FUNCTION", "END-WRITE",
    "END-STRING", "END-UNSTRING", "END-COMPUTE", "END-ADD", "END-SUBTRACT",
    "END-MULTIPLY", "END-DIVIDE", "END-SEARCH", "END-CALL", "END-RETURN",
    "END-REWRITE", "END-DELETE", "END-START", "DEPENDING", "ALSO", "ANY",
    "NEXT", "SENTENCE", "INITIAL", "CONVERTING", "ASCENDING", "DESCENDING",
    "DATE", "DAY", "TIME", "DAY-OF-WEEK", "UP", "DOWN", "ADDRESS", "LENGTH",
}
LEVEL_RE = re.compile(r"^(0?[1-9]|[1-4][0-9]|66|77|88)$")
PARA_HDR_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9-]*)(\s+SECTION)?\s*\.\s*$", re.I)
DIVISION_RE = re.compile(r"\b(IDENTIFICATION|ID|ENVIRONMENT|DATA|PROCEDURE)\s+DIVISION\b", re.I)


@dataclass
class Token:
    kind: str
    text: str     # upper-cased for words, verbatim for strings
    line: int     # 0-based physical line index


@dataclass
class SrcLine:
    idx: int
    code: str          # program text area (cols 8-72 for fixed format)
    is_comment: bool
    is_blank: bool
    area_a: bool       # code starts in Area A (cols 8-11) -- fixed format only


def is_free_format(src: str) -> bool:
    head = src[:2000].upper()
    if ">>SOURCE FORMAT FREE" in head or ">>SOURCE FREE" in head:
        return True
    lines = [l for l in src.splitlines() if l.strip()]
    if not lines:
        return False
    early = sum(1 for l in lines if (len(l) - len(l.lstrip(" "))) < 7 and not l.lstrip().startswith("*>"))
    return early / len(lines) > 0.5


def split_lines(src: str) -> list[SrcLine]:
    free = is_free_format(src)
    out: list[SrcLine] = []
    for i, raw in enumerate(src.replace("\t", "    ").splitlines()):
        if free:
            s = raw.strip()
            comment = s.startswith("*>") or s.upper().startswith(">>")
            code = raw.split("*>", 1)[0] if not comment else ""
            out.append(SrcLine(i, code, comment, not s, False))
            continue
        ind = raw[6] if len(raw) > 6 else " "
        comment = ind in "*/" or raw.lstrip().startswith("*>") or raw.lstrip().upper().startswith(">>")
        code = raw[7:72] if len(raw) > 7 else ""
        if "*>" in code:  # floating comment (GnuCOBOL extension)
            code = _strip_floating_comment(code)
        if ind == "D":
            comment = True
        blank = not raw.strip()
        area_a = bool(code[:4].strip()) if not comment else False
        out.append(SrcLine(i, "" if comment else code, comment, blank and not comment, area_a))
    return out


def _strip_floating_comment(code: str) -> str:
    in_q = None
    for j, ch in enumerate(code):
        if in_q:
            if ch == in_q:
                in_q = None
        elif ch in "'\"":
            in_q = ch
        elif code.startswith("*>", j):
            return code[:j]
    return code


def tokenize(lines: list[SrcLine]) -> list[Token]:
    toks: list[Token] = []
    for ln in lines:
        if ln.is_comment or not ln.code.strip():
            continue
        for m in _TOKEN_RE.finditer(ln.code):
            kind = m.lastgroup
            text = m.group(kind)
            if kind == "word":
                text = text.upper()
            toks.append(Token(kind, text, ln.idx))
    return toks


# --------------------------------------------------------------------------
# Structure discovery
# --------------------------------------------------------------------------
@dataclass
class DataItem:
    level: int
    name: str
    section: str
    line: int
    pic: str | None = None
    usage: str | None = None
    occurs: bool = False
    redefines: str | None = None
    parent: str | None = None
    children: list[str] = field(default_factory=list)


@dataclass
class Paragraph:
    name: str
    start: int        # header physical line index
    end: int          # exclusive physical line index
    is_section: bool = False


class CobolProgram:
    """Lightweight structural view over a COBOL source string."""

    def __init__(self, src: str):
        self.src = src
        self.lines = split_lines(src)
        self.free = is_free_format(src)
        self.tokens = tokenize(self.lines)
        self.proc_line = self._find_division_line("PROCEDURE")
        self.data_line = self._find_division_line("DATA")
        self.proc_tokens = [t for t in self.tokens if self.proc_line is not None and t.line > self.proc_line]
        self.data_items = self._parse_data_items()
        self.paragraphs = self._find_paragraphs()

    # ---------------------------------------------------------------- utils
    def _find_division_line(self, name: str) -> int | None:
        for ln in self.lines:
            m = DIVISION_RE.search(ln.code)
            if m and m.group(1).upper() == name:
                return ln.idx
        return None

    def section_line(self, name: str) -> int | None:
        pat = re.compile(rf"^\s*{re.escape(name)}\s+SECTION\s*\.", re.I)
        for ln in self.lines:
            if pat.match(ln.code):
                return ln.idx
        return None

    def _parse_data_items(self) -> list[DataItem]:
        if self.data_line is None:
            return []
        end = self.proc_line if self.proc_line is not None else 10 ** 9
        section = "UNKNOWN"
        items: list[DataItem] = []
        stack: list[DataItem] = []
        sentence: list[Token] = []
        dtoks = [t for t in self.tokens if self.data_line < t.line < end]

        def flush(sent: list[Token]):
            nonlocal section
            if not sent:
                return
            words = [t.text for t in sent if t.kind == "word"]
            if len(sent) >= 2 and sent[1].text == "SECTION":
                section = sent[0].text
                return
            if sent[0].kind not in ("word", "num") or not LEVEL_RE.match(sent[0].text.lstrip("+")):
                return
            level = int(sent[0].text)
            name = sent[1].text if len(sent) > 1 and sent[1].kind == "word" else "FILLER"
            if name in KEYWORDS and name not in ("FILLER",) and name in ("PIC", "PICTURE", "VALUE", "OCCURS", "REDEFINES"):
                name = "FILLER"
            it = DataItem(level, name, section, sent[0].line)
            for j, t in enumerate(sent):
                if t.text in ("PIC", "PICTURE") and j + 1 < len(sent):
                    k = j + 1
                    if sent[k].text == "IS":
                        k += 1
                    pic = "".join(x.text for x in sent[k:k + 1])
                    # rebuild picture text from raw line (lexer splits '(' ')')
                    it.pic = _raw_pic(self.lines[t.line].code) or pic
                elif t.text in ("COMP", "COMP-1", "COMP-2", "COMP-3", "COMP-4", "COMP-5",
                                "COMPUTATIONAL", "COMPUTATIONAL-3", "BINARY", "PACKED-DECIMAL",
                                "POINTER", "INDEX"):
                    it.usage = t.text
                elif t.text == "OCCURS":
                    it.occurs = True
                elif t.text == "REDEFINES" and j + 1 < len(sent):
                    it.redefines = sent[j + 1].text
            if level in (66, 77):
                stack.clear()
            elif level == 88:
                it.parent = stack[-1].name if stack else None
                items.append(it)
                return
            else:
                while stack and stack[-1].level >= level:
                    stack.pop()
                if stack:
                    it.parent = stack[-1].name
                    stack[-1].children.append(it.name)
                stack.append(it)
            items.append(it)
            _ = words

        for t in dtoks:
            if t.kind == "period":
                flush(sentence)
                sentence = []
            else:
                sentence.append(t)
        flush(sentence)
        return items

    def _find_paragraphs(self) -> list[Paragraph]:
        if self.proc_line is None:
            return []
        hdrs: list[Paragraph] = []
        for ln in self.lines[self.proc_line + 1:]:
            if ln.is_comment or ln.is_blank:
                continue
            m = PARA_HDR_RE.match(ln.code.strip())
            if not m:
                continue
            name = m.group(1).upper()
            if name in RESERVED_STMT or name in ("END-IF", "END-PERFORM", "END-EVALUATE", "END-READ"):
                continue
            if not self.free and not ln.area_a:
                continue
            hdrs.append(Paragraph(name, ln.idx, -1, bool(m.group(2))))
        last = len(self.lines)
        for i, p in enumerate(hdrs):
            p.end = hdrs[i + 1].start if i + 1 < len(hdrs) else last
        return hdrs

    def paragraph_tokens(self, p: Paragraph) -> list[Token]:
        return [t for t in self.proc_tokens if p.start < t.line < p.end]

    @property
    def paragraph_names(self) -> list[str]:
        return [p.name for p in self.paragraphs]


def _raw_pic(code: str) -> str | None:
    m = re.search(r"\bPIC(?:TURE)?\s+(?:IS\s+)?([^\s.]+(?:\.[^\s]+)?)", code, re.I)
    if not m:
        return None
    return m.group(1).rstrip(".").upper()


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
@dataclass
class Metrics:
    loc: int = 0
    comment_lines: int = 0
    paragraphs: int = 0
    cyclomatic: int = 1
    max_paragraph_cc: int = 1
    cognitive: int = 0
    max_nesting: int = 0
    goto: int = 0
    perform_thru: int = 0
    alter: int = 0
    dead_vars: int = 0
    dead_var_names: list[str] = field(default_factory=list)
    ws_items: int = 0
    magic_numbers: int = 0
    cryptic_name_ratio: float = 0.0
    file_count: int = 0
    input_files: int = 0
    output_files: int = 0
    non_display_file_fields: int = 0
    non_line_sequential_files: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _decisions(toks: list[Token]) -> int:
    d = 0
    for i, t in enumerate(toks):
        if t.kind != "word":
            continue
        prev = toks[i - 1].text if i else ""
        prev2 = toks[i - 2].text if i > 1 else ""
        nxt = toks[i + 1].text if i + 1 < len(toks) else ""
        w = t.text
        if w in ("IF", "UNTIL", "AND", "OR"):
            d += 1
        elif w == "WHEN" and nxt != "OTHER":
            d += 1
        elif w == "AT" and nxt == "END" and prev != "NOT":
            d += 1
        elif w == "INVALID" and prev != "NOT":
            d += 1
        elif w == "SIZE" and nxt == "ERROR" and prev != "NOT" and not (prev == "ON" and prev2 == "NOT"):
            d += 1
        elif w in ("OVERFLOW", "EXCEPTION") and prev != "NOT" and not (prev == "ON" and prev2 == "NOT"):
            d += 1
        elif w == "DEPENDING" and i > 2:
            # GO TO A B C DEPENDING ON X  -> n-1 extra branches
            j, n = i - 1, 0
            while j >= 0 and toks[j].text not in ("TO", "GO"):
                n += 1
                j -= 1
            d += max(n - 1, 0)
    return d


def _cognitive(toks: list[Token]) -> tuple[int, int]:
    score, nesting, max_nest = 0, 0, 0
    stack: list[str] = []
    last_bool: str | None = None
    for i, t in enumerate(toks):
        w = t.text
        nxt = toks[i + 1].text if i + 1 < len(toks) else ""
        nxt2 = toks[i + 2].text if i + 2 < len(toks) else ""
        if t.kind == "period":
            stack.clear()
            nesting = 0
            last_bool = None
            continue
        if t.kind != "word":
            continue
        if w in ("IF", "EVALUATE"):
            score += 1 + nesting
            stack.append(w)
            nesting += 1
            last_bool = None
        elif w == "ELSE":
            score += 1
        elif w == "PERFORM":
            if nxt in ("UNTIL", "VARYING", "WITH", "TEST"):
                score += 1 + nesting
                stack.append("PERFORM")
                nesting += 1
            elif nxt2 == "TIMES":
                score += 1 + nesting
                stack.append("PERFORM")
                nesting += 1
            elif nxt2 in ("UNTIL", "VARYING") or (
                    nxt2 in ("THRU", "THROUGH") and i + 4 < len(toks)
                    and toks[i + 4].text in ("UNTIL", "VARYING", "TIMES")):
                score += 1 + nesting  # out-of-line loop: no nesting push
        elif w in ("END-IF", "END-EVALUATE", "END-PERFORM"):
            want = {"END-IF": "IF", "END-EVALUATE": "EVALUATE", "END-PERFORM": "PERFORM"}[w]
            while stack:
                top = stack.pop()
                nesting -= 1
                if top == want:
                    break
            nesting = max(nesting, 0)
        elif w == "GO" and nxt == "TO":
            score += 1
        elif w in ("AND", "OR"):
            if last_bool != w:
                score += 1
            last_bool = w
        elif w in RESERVED_STMT:
            last_bool = None
        max_nest = max(max_nest, nesting)
    return score, max_nest


def _dead_vars(prog: CobolProgram) -> list[str]:
    referenced = {t.text for t in prog.proc_tokens if t.kind == "word"}
    # data-division references (OCCURS DEPENDING ON x, REDEFINES x, INDEXED BY ...)
    dtoks = [t for t in prog.tokens if prog.data_line is not None and prog.data_line < t.line
             and (prog.proc_line is None or t.line < prog.proc_line)]
    for i, t in enumerate(dtoks):
        if t.text in ("DEPENDING", "REDEFINES", "INDEXED", "KEY") and i + 1 < len(dtoks):
            j = i + 1
            while j < len(dtoks) and dtoks[j].text in ("ON", "BY", "IS"):
                j += 1
            if j < len(dtoks):
                referenced.add(dtoks[j].text)
    by_name = {it.name: it for it in prog.data_items}

    def related_used(it: DataItem) -> bool:
        if it.name in referenced:
            return True
        p = it.parent
        while p:
            if p in referenced:
                return True
            p = by_name[p].parent if p in by_name else None
        todo = list(it.children)
        while todo:
            c = todo.pop()
            if c in referenced:
                return True
            if c in by_name:
                todo.extend(by_name[c].children)
                # 88-levels under a child
            todo.extend(x.name for x in prog.data_items if x.level == 88 and x.parent == c)
        if any(x.level == 88 and x.parent == it.name and x.name in referenced for x in prog.data_items):
            return True
        return False

    dead = []
    for it in prog.data_items:
        if it.section not in ("WORKING-STORAGE", "LOCAL-STORAGE") or it.name == "FILLER":
            continue
        if not related_used(it):
            dead.append(it.name)
    return dead


def _file_stats(prog: CobolProgram) -> dict:
    toks = prog.tokens
    selects, non_ls = 0, 0
    i = 0
    inputs, outputs = set(), set()
    sort_files = {toks[k + 1].text for k in range(len(toks) - 1) if toks[k].text == "SD"}
    while i < len(toks):
        if toks[i].text == "SELECT" and i + 1 < len(toks) and toks[i + 1].text in sort_files:
            i += 1
            continue
        if toks[i].text == "SELECT":
            selects += 1
            j = i + 1
            org = None
            while j < len(toks) and toks[j].kind != "period":
                if toks[j].text == "ORGANIZATION":
                    k = j + 1
                    while k < len(toks) and toks[k].text in ("IS",):
                        k += 1
                    org = " ".join(x.text for x in toks[k:k + 2])
                j += 1
            if not org or not org.startswith("LINE SEQUENTIAL"):
                non_ls += 1
            i = j
        i += 1
    for i, t in enumerate(prog.proc_tokens):
        if t.text == "OPEN":
            mode = None
            j = i + 1
            while j < len(prog.proc_tokens):
                w = prog.proc_tokens[j]
                if w.text in ("INPUT", "OUTPUT", "EXTEND", "I-O"):
                    mode = w.text
                elif w.kind != "word" or w.text in RESERVED_STMT:
                    break
                else:
                    (inputs if mode == "INPUT" else outputs).add(w.text)
                j += 1
    non_display = sum(1 for it in prog.data_items if it.section == "FILE" and it.usage)
    return {"file_count": selects, "non_line_sequential_files": non_ls,
            "input_files": len(inputs), "output_files": len(outputs),
            "non_display_file_fields": non_display}


def _cryptic_ratio(prog: CobolProgram) -> float:
    names = [it.name for it in prog.data_items if it.name != "FILLER" and it.level != 88]
    if not names:
        return 0.0

    def cryptic(n: str) -> bool:
        parts = [p for p in re.split(r"[-\d]+", n) if p]
        return all(len(p) <= 2 for p in parts) or len(n) <= 3
    return round(sum(cryptic(n) for n in names) / len(names), 3)


def analyze(src: str) -> Metrics:
    prog = CobolProgram(src)
    m = Metrics()
    m.loc = sum(1 for l in prog.lines if not l.is_comment and not l.is_blank and l.code.strip())
    m.comment_lines = sum(1 for l in prog.lines if l.is_comment)
    m.paragraphs = len(prog.paragraphs)
    pt = prog.proc_tokens
    m.cyclomatic = 1 + _decisions(pt)
    m.max_paragraph_cc = max([1 + _decisions(prog.paragraph_tokens(p)) for p in prog.paragraphs] or [m.cyclomatic])
    m.cognitive, m.max_nesting = _cognitive(pt)
    for i, t in enumerate(pt):
        if t.text == "GO" and i + 1 < len(pt) and pt[i + 1].text == "TO":
            m.goto += 1
        elif t.text == "PERFORM" and i + 2 < len(pt) and pt[i + 2].text in ("THRU", "THROUGH") \
                and pt[i + 1].kind == "word" and pt[i + 1].text not in KEYWORDS:
            m.perform_thru += 1
        elif t.text == "ALTER":
            m.alter += 1
    dead = _dead_vars(prog)
    m.dead_vars, m.dead_var_names = len(dead), dead
    m.ws_items = sum(1 for it in prog.data_items if it.section == "WORKING-STORAGE")
    m.magic_numbers = sum(1 for t in pt if t.kind == "num" and t.text.lstrip("+-") not in ("0", "1"))
    m.cryptic_name_ratio = _cryptic_ratio(prog)
    for k, v in _file_stats(prog).items():
        setattr(m, k, v)
    return m


def smell_delta(clean: Metrics, rotten: Metrics) -> dict:
    keys = ("loc", "paragraphs", "cyclomatic", "cognitive", "max_nesting", "goto",
            "perform_thru", "alter", "dead_vars", "magic_numbers", "comment_lines")
    d = {k: getattr(rotten, k) - getattr(clean, k) for k in keys}
    d["cryptic_name_ratio"] = round(rotten.cryptic_name_ratio - clean.cryptic_name_ratio, 3)
    return d


def rot_score(m: Metrics) -> float:
    """Scalar 'smelliness' used to keep degradation monotone."""
    return (m.cyclomatic + m.cognitive + 3 * m.goto + 3 * m.perform_thru + 4 * m.alter
            + 1.5 * m.dead_vars + 0.5 * m.magic_numbers + 10 * m.cryptic_name_ratio
            - 0.2 * m.comment_lines)


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(analyze(open(sys.argv[1], encoding="utf-8").read()).to_dict(), indent=2))
