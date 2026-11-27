"""cobol_fmt: fixed-width record helpers shared by every generated reference.py.

This module is copied next to each ``reference.py`` (inside the sandbox and
inside each published sample) so reference implementations reproduce
GnuCOBOL ``LINE SEQUENTIAL`` / ``DISPLAY`` byte layouts deterministically.

Conventions (mirrors the COBOL schemas enforced by the pipeline):

* ``PIC X(n)``           -> left-justified, space padded / right-truncated.
* ``PIC 9(n)V9(m)``      -> unsigned, zero padded, implied decimal point,
                            high-order truncation (COBOL MOVE semantics),
                            low-order decimal truncation (no rounding).
* ``PIC S9(n)V9(m)`` with ``SIGN IS LEADING SEPARATE`` -> '+'/'-' then digits.
* Records are written with trailing spaces removed and '\n' line endings,
  matching GnuCOBOL's default LINE SEQUENTIAL writer.
"""
from __future__ import annotations

import re
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "parse_pic", "fmt_x", "fmt_9", "fmt_s9", "fmt_field", "parse_field",
    "parse_record", "fmt_record", "display_num", "read_lines", "write_lines",
    "cobol_round", "cobol_trunc", "D",
]


def D(v) -> Decimal:
    if isinstance(v, Decimal):
        return v
    try:
        return Decimal(str(v).strip() or "0")
    except InvalidOperation:
        return Decimal(0)


def parse_pic(pic: str) -> dict:
    """'S9(5)V99' -> {'kind': 'num', 'signed': True, 'int': 5, 'dec': 2, 'width': 7}."""
    p = pic.upper().replace(" ", "")
    expanded = re.sub(r"(.)\((\d+)\)", lambda m: m.group(1) * int(m.group(2)), p)
    if set(expanded) <= {"X", "A"}:
        return {"kind": "alnum", "signed": False, "int": 0, "dec": 0, "width": len(expanded)}
    signed = expanded.startswith("S")
    body = expanded[1:] if signed else expanded
    if "V" in body:
        ip, dp = body.split("V", 1)
    else:
        ip, dp = body, ""
    if set(ip + dp) - {"9"}:
        raise ValueError(f"unsupported PIC for deterministic I/O: {pic}")
    return {"kind": "num", "signed": signed, "int": len(ip), "dec": len(dp),
            "width": len(ip) + len(dp)}


def fmt_x(value, width: int) -> str:
    s = "" if value is None else str(value)
    return s[:width].ljust(width)


def cobol_trunc(value, dec: int) -> Decimal:
    q = Decimal(1).scaleb(-dec)
    return D(value).quantize(q, rounding=ROUND_DOWN)


def cobol_round(value, dec: int) -> Decimal:
    """COMPUTE ... ROUNDED semantics (half away from zero)."""
    q = Decimal(1).scaleb(-dec)
    return D(value).quantize(q, rounding=ROUND_HALF_UP)


def _digits(value, int_d: int, dec_d: int, rounded: bool = False) -> str:
    v = cobol_round(value, dec_d) if rounded else cobol_trunc(value, dec_d)
    scaled = int((abs(v) * (Decimal(10) ** dec_d)).to_integral_value(rounding=ROUND_DOWN))
    scaled %= 10 ** (int_d + dec_d)          # high-order truncation
    return str(scaled).zfill(int_d + dec_d)


def fmt_9(value, int_d: int, dec_d: int = 0, rounded: bool = False) -> str:
    """Unsigned DISPLAY numeric: sign is dropped (absolute value), like MOVE to PIC 9."""
    return _digits(value, int_d, dec_d, rounded)


def fmt_s9(value, int_d: int, dec_d: int = 0, rounded: bool = False) -> str:
    """Signed numeric with SIGN IS LEADING SEPARATE."""
    v = cobol_round(value, dec_d) if rounded else cobol_trunc(value, dec_d)
    digits = _digits(v, int_d, dec_d)
    neg = v < 0 and int(digits) != 0
    return ("-" if neg else "+") + digits


def fmt_field(value, pic: str, rounded: bool = False) -> str:
    info = parse_pic(pic)
    if info["kind"] == "alnum":
        return fmt_x(value, info["width"])
    if info["signed"]:
        return fmt_s9(value, info["int"], info["dec"], rounded)
    return fmt_9(value, info["int"], info["dec"], rounded)


def parse_field(text: str, pic: str, sign_separate: bool = True):
    info = parse_pic(pic)
    if info["kind"] == "alnum":
        return text
    t = text.strip()
    sign = 1
    if info["signed"] and sign_separate and t[:1] in "+-":
        sign = -1 if t[0] == "-" else 1
        t = t[1:]
    t = t.replace(" ", "0") or "0"
    if not t.isdigit():
        t = "".join(ch for ch in t if ch.isdigit()) or "0"
    n = Decimal(int(t))
    if info["dec"]:
        n = n.scaleb(-info["dec"])
    return n * sign


def field_width(pic: str, sign_separate: bool = True) -> int:
    info = parse_pic(pic)
    return info["width"] + (1 if info["signed"] and sign_separate else 0)


def parse_record(line: str, layout: list[dict]) -> dict:
    """layout = [{'name': 'AMT', 'pic': 'S9(5)V99'}, ...] -> {'AMT': Decimal(...)}"""
    out, pos = {}, 0
    for f in layout:
        w = field_width(f["pic"])
        out[f["name"]] = parse_field(line[pos:pos + w].ljust(w), f["pic"])
        pos += w
    return out


def fmt_record(values: dict, layout: list[dict]) -> str:
    return "".join(fmt_field(values.get(f["name"], "" if parse_pic(f["pic"])["kind"] == "alnum" else 0),
                             f["pic"]) for f in layout)


def display_num(value, int_d: int, dec_d: int = 0, signed: bool = False) -> str:
    """How GnuCOBOL (-std=default) DISPLAYs a numeric DISPLAY item ('.' at V if dec_d > 0)."""
    raw = fmt_s9(value, int_d, dec_d) if signed else fmt_9(value, int_d, dec_d)
    if dec_d > 0:
        return f"{raw[:-dec_d]}.{raw[-dec_d:]}"
    return raw


def read_lines(path: str) -> list[str]:
    """Read a LINE SEQUENTIAL file: strips CR/LF; missing file -> []."""
    try:
        with open(path, encoding="latin-1", newline="") as fh:
            data = fh.read()
    except FileNotFoundError:
        return []
    lines = data.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def write_lines(path: str, lines) -> None:
    with open(path, "w", encoding="latin-1", newline="") as fh:
        for ln in lines:
            fh.write(ln.rstrip(" ") + "\n")
