from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cobol_fmt  # noqa: E402
import cobol_layout  # noqa: E402
import deduplicator  # noqa: E402
import llm_client  # noqa: E402
import metrics  # noqa: E402
import stage0_split  # noqa: E402
import stage3_cobol_rot  # noqa: E402
from common import load_config  # noqa: E402
from docker_runner import Case, DockerRunner, Program  # noqa: E402

SAMPLE_CLEAN = """\
       IDENTIFICATION DIVISION.
       PROGRAM-ID. TEST-SUM.
       ENVIRONMENT DIVISION.
       INPUT-OUTPUT SECTION.
       FILE-CONTROL.
           SELECT IN-FILE ASSIGN TO 'in.dat'
               ORGANIZATION IS LINE SEQUENTIAL.
           SELECT OUT-FILE ASSIGN TO 'out.dat'
               ORGANIZATION IS LINE SEQUENTIAL.
       DATA DIVISION.
       FILE SECTION.
       FD  IN-FILE.
       01  IN-REC.
           05  IN-KEY          PIC X(05).
           05  IN-AMT          PIC S9(04)V99 SIGN IS LEADING SEPARATE.
       FD  OUT-FILE.
       01  OUT-REC.
           05  OUT-KEY         PIC X(05).
           05  OUT-AMT         PIC S9(04)V99 SIGN IS LEADING SEPARATE.
       WORKING-STORAGE SECTION.
       01  WS-EOF              PIC X(01) VALUE 'N'.
       01  WS-TOTAL-AMOUNT     PIC S9(06)V99 VALUE ZEROS.
       PROCEDURE DIVISION.
       MAIN-PARA.
           OPEN INPUT IN-FILE
           OPEN OUTPUT OUT-FILE
           PERFORM READ-LOOP UNTIL WS-EOF = 'Y'
           CLOSE IN-FILE
           CLOSE OUT-FILE
           DISPLAY WS-TOTAL-AMOUNT
           STOP RUN.
       READ-LOOP.
           READ IN-FILE
               AT END
                   MOVE 'Y' TO WS-EOF
               NOT AT END
                   PERFORM PROCESS-REC
           END-READ.
       PROCESS-REC.
           ADD IN-AMT TO WS-TOTAL-AMOUNT
           MOVE IN-KEY TO OUT-KEY
           MOVE IN-AMT TO OUT-AMT
           WRITE OUT-REC.
"""


def test_metrics_and_lint():
    m = metrics.analyze(SAMPLE_CLEAN)
    assert m.goto == 0
    assert m.perform_thru == 0
    assert m.dead_vars == 0
    assert m.cyclomatic >= 3
    assert m.non_line_sequential_files == 0
    lint = cobol_layout.lint_cobol(SAMPLE_CLEAN)
    assert lint["errors"] == []


def test_cobol_fmt_fixed_width():
    layout = [{"name": "K", "pic": "X(5)"}, {"name": "A", "pic": "S9(4)V99"}]
    rec = cobol_fmt.fmt_record({"K": "ABC", "A": "-12.34"}, layout)
    assert rec == "ABC  -001234"
    parsed = cobol_fmt.parse_record(rec, layout)
    assert parsed["K"] == "ABC  "
    assert str(parsed["A"]) == "-12.34"


def test_validate_spec_layout_rejects_comp3():
    bad = {
        "files": [
            {"name": "a.dat", "direction": "input", "record": [{"name": "X", "pic": "9(5) COMP-3"}]},
            {"name": "b.dat", "direction": "output", "record": [{"name": "Y", "pic": "X(5)"}]},
        ]
    }
    errs = cobol_layout.validate_spec_layout(bad)
    assert errs


def test_minhash_dedup_cross_split():
    mh = deduplicator.MinHasher(num_perm=64, seed=42)
    s1 = deduplicator.cobol_shingles(SAMPLE_CLEAN, k=5, structural=True)
    renamed = SAMPLE_CLEAN.replace("WS-TOTAL-AMOUNT", "WS-GRAND-SUM")
    s2 = deduplicator.cobol_shingles(renamed, k=5, structural=True)
    assert mh.jaccard(mh.signature(s1), mh.signature(s2)) > 0.90


def test_stage0_split_counts(tmp_path):
    raw_dir = ROOT / "data" / "raw_cobolcodebench"
    if not raw_dir.exists() or len(list(raw_dir.iterdir())) < 46:
        pytest.skip("46 raw seeds not present")
    cfg = load_config(overrides={"paths.processed_dir": str(tmp_path / "processed")})
    manifest = stage0_split.run(cfg, force=True)
    assert manifest["summary"]["train"]["n"] == 32
    assert manifest["summary"]["val"]["n"] == 7
    assert manifest["summary"]["test"]["n"] == 7
    ids_by_split = {
        sp: {t["task_id"] for t in manifest["tasks"] if t["split"] == sp}
        for sp in ("train", "val", "test")
    }
    assert not (ids_by_split["train"] & ids_by_split["val"])
    assert not (ids_by_split["train"] & ids_by_split["test"])
    assert not (ids_by_split["val"] & ids_by_split["test"])


def test_deterministic_rot_transforms():
    rng = random.Random(123)
    s = SAMPLE_CLEAN
    for step, fn in enumerate([
        stage3_cobol_rot.tx_dead_storage,
        stage3_cobol_rot.tx_perform_thru_exit,
        stage3_cobol_rot.tx_goto_exit,
        stage3_cobol_rot.tx_dead_branch,
        stage3_cobol_rot.tx_rename_cryptic,
    ]):
        nxt = fn(s, rng, step)
        assert nxt is not None and nxt != s
        s = nxt
    m = metrics.analyze(s)
    assert m.goto >= 1
    assert m.perform_thru >= 1
    assert m.dead_vars >= 2
    assert m.cyclomatic > metrics.analyze(SAMPLE_CLEAN).cyclomatic


def test_docker_differential_and_rot_verification(tmp_path):
    cfg = load_config(overrides={"paths.work_dir": str(tmp_path / "work")})
    runner = DockerRunner(cfg)
    if not runner.available() or not runner.image_exists():
        pytest.skip("cobol-eval-sandbox Docker image not available")

    ref_py = """\
import cobol_fmt
def main():
    layout = [{"name": "K", "pic": "X(5)"}, {"name": "A", "pic": "S9(4)V99"}]
    total = cobol_fmt.D(0)
    out = []
    for ln in cobol_fmt.read_lines("in.dat"):
        r = cobol_fmt.parse_record(ln, layout)
        total += r["A"]
        out.append(cobol_fmt.fmt_record({"K": r["K"], "A": r["A"]}, layout))
    cobol_fmt.write_lines("out.dat", out)
    print(cobol_fmt.display_num(total, 6, 2, signed=True))
if __name__ == "__main__":
    main()
"""
    cases = [
        Case("c0", {"in.dat": "ITEM1+001050\nITEM2-000225\n"}, ["out.dat"]),
        Case("c1", {"in.dat": ""}, ["out.dat"]),
    ]
    rr, obs = runner.observe(
        [Program("ref", "python", ref_py), Program("clean", "cobol", SAMPLE_CLEAN)],
        cases,
        tag="pytest_diff",
    )
    assert rr.compiled("ref")
    assert rr.compiled("clean"), rr.compile_log("clean")
    for c in cases:
        assert obs["ref"][c.id]["files"] == obs["clean"][c.id]["files"]
        assert obs["ref"][c.id]["stdout"] == obs["clean"][c.id]["stdout"]

    # Apply deterministic rot transforms and verify rotten.cbl matches expected 100%
    rng = random.Random(7)
    rotten = SAMPLE_CLEAN
    for step, fn in enumerate([
        stage3_cobol_rot.tx_dead_storage,
        stage3_cobol_rot.tx_perform_thru_exit,
        stage3_cobol_rot.tx_goto_exit,
        stage3_cobol_rot.tx_dead_branch,
    ]):
        rotten = fn(rotten, rng, step) or rotten
    verified_cases = [Case(c.id, c.inputs, c.outputs, obs["ref"][c.id]) for c in cases]
    rep = runner.verify_against_expected(Program("rotten", "cobol", rotten), verified_cases, tag="pytest_rot")
    assert rep["all_passed"], json.dumps(rep, indent=2)


def test_llm_purpose_routing():
    cfg = load_config(overrides={
        "llm.provider": "gemini",
        "llm.models_by_purpose": {
            "fixtures": "gemini-3.5-flash-lite",
            "reference": {"provider": "openai", "model": "gpt-4o"},
        },
    })
    c = llm_client.LLMClient(cfg)
    assert c.resolve_target("fixtures") == ("gemini", "gemini-3.5-flash-lite")
    assert c.resolve_target("reference") == ("openai", "gpt-4o")
    assert c.resolve_target("unknown_purpose") == ("gemini", cfg["llm"]["gemini"]["model"])

    off_cfg = load_config(overrides={"llm.provider": "offline"})
    assert llm_client.LLMClient(off_cfg).resolve_target("fixtures") == ("offline", "none")
