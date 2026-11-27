"""Fetch the 46 CobolCodeBench seed tasks into data/raw_cobolcodebench/.

Each seed is materialised as one directory::

    data/raw_cobolcodebench/<task_id>/
        task.json            # full row (prompts, file names, I/O samples)
        expected.cbl         # canonical COBOL solution

This is the only stage that needs network access. Every later stage reads
from the local copy, so the pipeline is reproducible offline.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

HF_DATASET = "harshini-kumar/CobolCodeBench"


def _slug(name: str, idx: int) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(name or "")).strip("_").lower()
    return f"cb{idx:03d}_{s[:40] or 'task'}"


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str):
        t = v.strip()
        if t[:1] in "[{":
            try:
                return json.loads(t)
            except json.JSONDecodeError:
                return v
    return v


def fetch(raw_dir: Path, dataset: str = HF_DATASET, split: str | None = None) -> int:
    from datasets import load_dataset  # lazy import: optional dependency

    raw_dir.mkdir(parents=True, exist_ok=True)
    ds_dict = load_dataset(dataset)
    split = split or next(iter(ds_dict.keys()))
    ds = ds_dict[split]
    log.info("Loaded %s[%s]: %d rows, columns=%s", dataset, split, len(ds), ds.column_names)

    for idx, row in enumerate(ds):
        row = {k: _maybe_json(v) for k, v in row.items()}
        name = row.get("program_name") or row.get("Program_name") or f"task{idx}"
        tid = _slug(name, idx)
        tdir = raw_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        code = (row.get("Expected_Program") or row.get("canonical_solution") or "")
        (tdir / "expected.cbl").write_text(code, encoding="utf-8")
        row["task_id"] = tid
        (tdir / "task.json").write_text(json.dumps(row, indent=2, default=str), encoding="utf-8")
    return len(ds)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "raw_cobolcodebench"
    print(fetch(out))
