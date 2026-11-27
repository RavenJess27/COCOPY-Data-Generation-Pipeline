#!/usr/bin/env python3
"""In-container execution harness for cobol-eval-sandbox.

Runs INSIDE the Docker container only. Reads ``/work/job.json``, compiles /
executes every listed program against every test case in a fresh per-case
directory, and writes ``/work/result.json``.

job.json schema::

    {
      "timeout_s": 10,
      "cobc_flags": ["-x", "-free"],
      "programs": [{"id": "clean", "kind": "cobol",  "path": "clean.cbl"},
                   {"id": "ref",   "kind": "python", "path": "reference.py"}],
      "cases": [{"id": "c000",
                 "inputs":  {"input.txt": "..."},
                 "outputs": ["output.txt"]}]
    }

All file contents in result.json are latin-1 decoded so that the host can
reconstruct the exact output bytes (latin-1 is a lossless byte<->str map).
"""
import json
import os
import shutil
import subprocess
import sys
import time

WORK = os.environ.get("HARNESS_WORK", "/work")
MAX_CAPTURE = 256 * 1024  # cap captured stdout/stderr/file sizes per case


def _dec(b):
    if b is None:
        return None
    if len(b) > MAX_CAPTURE:
        b = b[:MAX_CAPTURE] + b"\n<<TRUNCATED>>"
    return b.decode("latin-1")


def _run(cmd, cwd, timeout_s):
    """Run with coreutils `timeout` (hard kill) plus a Python-side guard."""
    full = ["timeout", "-s", "KILL", f"{timeout_s}s"] + cmd
    t0 = time.monotonic()
    try:
        p = subprocess.run(full, cwd=cwd, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout_s + 5)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = 137, e.stdout or b"", e.stderr or b""
    elapsed = time.monotonic() - t0
    timed_out = rc in (124, 137) and elapsed >= timeout_s - 0.05
    return {"rc": rc, "timed_out": timed_out, "elapsed_s": round(elapsed, 3),
            "stdout": _dec(out), "stderr": _dec(err)}


def compile_cobol(src, exe, flags, timeout_s):
    res = _run(["cobc"] + flags + ["-o", exe, src], WORK, max(timeout_s, 30))
    res["ok"] = res["rc"] == 0 and os.path.exists(exe)
    return res


def main():
    with open(os.path.join(WORK, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    timeout_s = int(job.get("timeout_s", 10))
    flags = job.get("cobc_flags", ["-x"])
    result = {"programs": {}}

    for prog in job["programs"]:
        pid, kind, path = prog["id"], prog["kind"], os.path.join(WORK, prog["path"])
        pres = {"kind": kind, "compile": None, "cases": {}}
        result["programs"][pid] = pres
        if kind == "cobol":
            exe = os.path.join(WORK, f"__bin_{pid}")
            pres["compile"] = compile_cobol(path, exe, flags, timeout_s)
            if not pres["compile"]["ok"]:
                continue
            cmd = [exe]
        elif kind == "python":
            chk = _run(["python3", "-m", "py_compile", path], WORK, 30)
            chk["ok"] = chk["rc"] == 0
            pres["compile"] = chk
            if not chk["ok"]:
                continue
            # -E -s: ignore env vars / user site; script dir (/work) stays on
            # sys.path so the bundled cobol_fmt.py helper is importable.
            cmd = ["python3", "-E", "-s", path]
        else:
            pres["compile"] = {"ok": False, "stderr": f"unknown kind {kind}"}
            continue

        for case in job["cases"]:
            cdir = os.path.join(WORK, "runs", pid, case["id"])
            shutil.rmtree(cdir, ignore_errors=True)
            os.makedirs(cdir)
            for name, content in case.get("inputs", {}).items():
                with open(os.path.join(cdir, name), "wb") as fh:
                    fh.write(content.encode("utf-8"))
            r = _run(cmd, cdir, timeout_s)
            outs = {}
            for name in case.get("outputs", []):
                fp = os.path.join(cdir, name)
                if os.path.exists(fp):
                    with open(fp, "rb") as fh:
                        outs[name] = _dec(fh.read())
                else:
                    outs[name] = None
            r["outputs"] = outs
            pres["cases"][case["id"]] = r
            shutil.rmtree(cdir, ignore_errors=True)

    with open(os.path.join(WORK, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
