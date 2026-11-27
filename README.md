# COBOL Refactoring & Modernization Dataset Synthesis Pipeline

End-to-end, leak-free synthetic data generation and Dockerized differential testing pipeline built on **CobolCodeBench** (46 seed tasks). Produces verified quadruplets `(rotten.cbl, clean.cbl, reference.py, test_suite)` split **70% Train / 15% Validation / 15% Test**.

## Architecture

1. **Stage 0 — Leak-Free Stratified Split (`src/stage0_split.py`):** Partitions the 46 seed tasks into `32 train / 7 val / 7 test` stratified by McCabe cyclomatic complexity and file-I/O type before any LLM expansion.
2. **Stage 1 — Evol-Instruct (`src/stage1_evol_instruct.py`):** Split-confined breadth (domain/schema) and depth (constraints/edge cases) task evolution enforcing `ORGANIZATION IS LINE SEQUENTIAL` and fixed-width `PIC X / 9 / S9V9` (`SIGN IS LEADING SEPARATE`).
3. **Stage 2 — Clean COBOL & Python Translation (`src/stage2_act_verifier.py`):** Generates/verifies `clean.cbl` (0 `GO TO`, 0 `PERFORM THRU`) against seed, LLM, and layout-fuzzed fixtures (`MutationFuzzer`), then translates `clean.cbl` into standalone Python 3 stdlib (`reference.py`) with 100% Docker differential verification.
4. **Stage 3 — Spec2COBOLRot Phase 2 (`src/stage3_cobol_rot.py`):** Iteratively injects legacy COBOL smells (`rename_cryptic`, `dead_storage`, `perform_thru_exit`, `goto_exit`, `dead_branch`, `clone_paragraph`, `strip_comments`, `magic_literal_display`, `llm_goto_spaghetti`, `llm_monolith_merge`) with automatic Docker rollback on any compile or output-byte mismatch.
5. **Deduplication (`src/deduplicator.py`):** Cross-split and intra-split MinHash/LSH filtering across lexical, identifier-abstracted structural, and specification views.
6. **Upsampling & Export (`src/upsample_train.py`):** Exports `train.jsonl` / `val.jsonl` / `test.jsonl` with optional Train-only `manifest` or Docker-verified `jitter` upsampling.

## Setup

```bash
# 1. Build the isolated GnuCOBOL + Python 3 sandbox image
docker build -t cobol-eval-sandbox docker/

# 2. Install Python dependencies
pip install pyyaml datasets google-genai openai pytest

# 3. Configure API keys (create a .env file; never commit it)
# GEMINI_API_KEY=...
# DEEPSEEK_API_KEY=...
```

## Usage

```bash
# Fetch the 46 CobolCodeBench seeds
python run_pipeline.py --stage fetch

# Run the full pipeline (resumes automatically from cache & verified outputs)
python run_pipeline.py --stage all --workers 8

# Run individual stages
python run_pipeline.py --stage split
python run_pipeline.py --stage evolve
python run_pipeline.py --stage act
python run_pipeline.py --stage rot
python run_pipeline.py --stage dedup
python run_pipeline.py --stage verify

# Run unit and Docker tests
pytest -v tests/test_pipeline.py
```
