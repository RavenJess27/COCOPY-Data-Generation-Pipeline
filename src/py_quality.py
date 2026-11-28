"""Python-first helpers: style gates for reference.py and AST mutation testing (ACT section 2.1.3).

Everything here is static (``ast``); nothing is executed on the host.
"""
from __future__ import annotations

import ast
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Stdlib modules a COBOL-translatable batch program needs. No floats/dates/randomness/OS access.
ALLOWED_IMPORTS = {
    "__future__", "decimal", "pathlib", "dataclasses", "typing", "collections", "itertools",
    "functools", "sys", "io", "re", "string", "enum", "operator",
}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "input", "float", "breakpoint"}


def style_errors(src: str, cfg: dict | None = None) -> list[str]:
    """Hard gates for a Python reference (the training TARGET, so it must be clean and idiomatic)."""
    g = cfg or {}
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    errs: list[str] = []
    allowed = set(g.get("allowed_imports", ALLOWED_IMPORTS))
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in allowed:
                    errs.append(f"import {a.name} is not allowed (stdlib subset: {', '.join(sorted(allowed))})")
        elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in allowed:
            errs.append(f"from {n.module} import ... is not allowed")
        elif isinstance(n, ast.Global):
            errs.append(f"`global {', '.join(n.names)}`: pass state as arguments / return values")
        elif isinstance(n, ast.Constant) and isinstance(n.value, float):
            errs.append(f"float literal {n.value!r}: use decimal.Decimal for every amount")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in BANNED_CALLS:
            errs.append(f"call to {n.func.id}() is not allowed")
    if not any(f.name == "main" for f in funcs):
        errs.append("no main() function")
    if not any(isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) for n in tree.body):
        errs.append('missing  if __name__ == "__main__": main()')
    if len(funcs) < int(g.get("min_functions", 3)):
        errs.append(f"only {len(funcs)} function(s): split reading, processing and writing into functions")
    max_len = int(g.get("max_function_lines", 60))
    for f in funcs:
        n_lines = (f.end_lineno or f.lineno) - f.lineno + 1
        if n_lines > max_len:
            errs.append(f"function {f.name}() is {n_lines} lines (> {max_len}): split it")
    long_lines = [i for i, line in enumerate(src.splitlines(), 1) if len(line) > int(g.get("max_line_length", 100))]
    if long_lines:
        errs.append(f"{len(long_lines)} line(s) longer than {g.get('max_line_length', 100)} chars (first: line {long_lines[0]})")
    return errs


def flake8_report(src: str, select: str = "E,W,F,C90", max_complexity: int = 10) -> dict | None:
    """Static flake8 run on the source text (no execution). None when flake8 is not installed."""
    if shutil.which("flake8") is None:
        try:
            import flake8  # noqa: F401
        except ImportError:
            return None
        cmd = [sys.executable, "-m", "flake8"]
    else:
        cmd = ["flake8"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "reference.py"
        p.write_text(src, encoding="utf-8")
        r = subprocess.run(cmd + ["--isolated", f"--select={select}", f"--max-complexity={max_complexity}",
                                  "--max-line-length=100", "--format=%(code)s", str(p)],
                           capture_output=True, text=True, timeout=60)
    codes = [c.strip() for c in r.stdout.splitlines() if c.strip()]
    loc = sum(1 for line in src.splitlines() if line.strip() and not line.strip().startswith("#"))
    return {"violations": len(codes), "per_kloc": round(len(codes) / max(loc, 1) * 1000, 2),
            "errors": sorted({c for c in codes if c.startswith(("E9", "F"))}), "codes": codes[:50]}


# ------------------------------------------------------------------ mutation testing
_CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mod, ast.Mod: ast.FloorDiv}


def _sites(tree: ast.AST) -> list[tuple[str, ast.AST, int]]:
    """(operator, node, index) for every single-point mutation site outside the __main__ guard."""
    guard = {id(n) for top in getattr(tree, "body", []) if isinstance(top, ast.If)
             and "__name__" in ast.unparse(top.test) for n in ast.walk(top)}
    out = []
    for n in ast.walk(tree):
        if id(n) in guard:
            continue
        if isinstance(n, ast.Compare):
            out += [("cmp", n, i) for i, op in enumerate(n.ops) if type(op) in _CMP_SWAP]
        elif isinstance(n, (ast.BinOp, ast.AugAssign)) and type(n.op) in _BIN_SWAP:
            out.append(("bin", n, 0))
        elif isinstance(n, ast.BoolOp):
            out.append(("bool", n, 0))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            out.append(("not", n, 0))
        elif isinstance(n, ast.Constant) and type(n.value) is int and not isinstance(n.value, bool):
            out.append(("const", n, 0))
    return out


def make_mutants(src: str, n: int, seed: str) -> list[dict]:
    """Up to ``n`` single-point mutants: [{"id", "operator", "line", "source"}]."""
    try:
        base = ast.parse(src)
    except SyntaxError:
        return []
    n_sites = len(_sites(base))
    rng = random.Random(seed)
    picks = rng.sample(range(n_sites), min(n, n_sites))
    mutants = []
    for k, idx in enumerate(sorted(picks)):
        tree = ast.parse(src)                      # fresh copy; site order is deterministic
        kind, node, i = _sites(tree)[idx]
        if kind == "cmp":
            node.ops[i] = _CMP_SWAP[type(node.ops[i])]()
        elif kind == "bin":
            node.op = _BIN_SWAP[type(node.op)]()
        elif kind == "bool":
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        elif kind == "const":
            node.value = node.value + 1
        elif kind == "not":                        # `not x` -> `x`
            target = node

            class _Drop(ast.NodeTransformer):
                def visit_UnaryOp(self, u):
                    self.generic_visit(u)
                    return u.operand if u is target else u
            tree = _Drop().visit(tree)
        try:
            mutated = ast.unparse(ast.fix_missing_locations(tree))
            compile(mutated, "<mutant>", "exec")
        except (SyntaxError, ValueError, TypeError):
            continue
        mutants.append({"id": f"mut_{k:02d}", "operator": kind, "line": getattr(node, "lineno", 0),
                        "source": mutated})
    return mutants
