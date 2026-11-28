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

## Python-first variant (for the stage-2 Python model)

The pipeline above writes COBOL first and translates it into Python, so the Python ends up looking like COBOL.
`run_python_first.py` does it the other way round: it writes good Python first, then the COBOL from it,
then the messy "legacy" COBOL. The training files pair **clean COBOL (question) -> Python (answer)**.

What each step does:

| Step | Command | What happens |
|---|---|---|
| 1 | `--stage seeds` | Writes ~450 short program descriptions (business topic x type of task) and puts each one in train, val or test. **Run once, by one person.** Only the first `use_first` (220, about 1,200 pairs) go through the next steps; raise it in the config if you need more. |
| 2 | `--stage evolve` | Makes ~10 new descriptions from each one (other business topics, extra rules). |
| 3 | `--stage act` | For each description: two AIs each write the Python; test inputs are kept only where both give the same result; the tests are checked by breaking the Python on purpose and seeing if a test notices; then the COBOL is written and must give exactly the same results as the Python. |
| (if needed) | `--stage retry`, then `--stage act` again | Puts the programs step 3 rejected (`_quarantine/act`) back in the queue, e.g. after an update to the pipeline. |
| (optional) | `--stage rot --splits test` | Makes a messy "legacy" version of the test programs, only needed to test the full app (legacy COBOL -> stage 1 -> stage 2) on them. **Not needed for the LoRA**, and not part of `--stage all`. Set `use_llm_transforms: false` in the config so it costs nothing. |
| 5 | `--stage dedup` | Removes near-copies. |
| 6 | `--stage crosscheck --old-dataset old/train.jsonl old/val.jsonl old/test.jsonl` | Removes anything too similar to our existing dataset, so neither model has seen its own test programs. |
| 7 | `--stage export` | Writes `data/releases/python_first_translate/train.jsonl`, `val.jsonl`, `test.jsonl` (+ `eval/` folders). |

Settings: `config/python_first.yaml`. The original dataset and its folders are not touched.

### Setup (everyone who runs it)

1. Install Docker Desktop and start it. Then, in this folder: `docker build -t cobol-eval-sandbox docker/`
2. `pip install pyyaml datasets google-genai openai pytest`
3. Create a file called `.env` in this folder with your own keys (never share or upload it):
   ```
   GEMINI_API_KEY=...
   DEEPSEEK_API_KEY=...
   ```
4. Everyone must use the **same version of this code and the same `config/python_first.yaml`**. Don't change
   settings halfway through.

### Try it small first (about 30 minutes)

Before the big run, check that everything works and how long one program takes:
```
python run_python_first.py --stage seeds --limit 3
```
then the other steps. Look in `data/reports_python_first/` for how many programs passed. Then delete the
`data/processed_python_first` and `data/raw_python_first` folders and do the real run.

### Doing it alone

```
python run_python_first.py --stage all --old-dataset old/train.jsonl old/val.jsonl old/test.jsonl
```
If it stops (crash, sleep, no internet, no balance), fix the cause and run the same command again: it
continues where it stopped, and answers the AI already gave are re-used for free (saved in `data/cache`).

### Splitting the work between two people

Yes, this makes it faster: each person's computer and API keys work on half of the programs at the same time,
so two people take roughly half the time. It only helps fully if each person uses **their own API keys** (keys
have a speed limit per account). Steps 2-4 are split; steps 1 and 5-7 are done once by one person.

We call the two people **Person A** (starts and finishes) and **Person B** (helps in the middle).

**Person A - start**
1. `python run_python_first.py --stage seeds`
2. Zip the folder `data/processed_python_first` and send it to Person B.

**Person B - get ready**
1. Get the same code and `config/python_first.yaml` as Person A.
2. Unzip Person A's folder so it is at `data/processed_python_first` in your copy of the code
   (the `splits.json` file must be directly inside it).

**Both - each on your own computer, whenever you are ready** (you do NOT have to start together; A can start
right away and B later). A types `1/2`, B types `2/2`; the two halves never overlap:
```
python run_python_first.py --stage evolve --part 1/2
python run_python_first.py --stage act    --part 1/2
```
If something stops, run the same line again. `act` is the long one.

While it runs:
- Normal use of the computer (browser, documents, chat) is fine. The results are the same; only speed changes.
- Avoid heavy things (games, video editing, other big programs): every test program must finish within 10
  seconds, and on an overloaded computer some can run out of time and be counted as failed.
- Set the computer to **never sleep** (plugged in). Sleep, shutting down or closing the terminal window stops
  the run; running the same line again continues it.
- Don't edit or move anything in the `data` folder or the config while it runs.

**Person B - when done**
1. Zip your `data/processed_python_first` folder and send it to Person A.

**Person A - finish**
1. Unzip Person B's folder somewhere else (NOT over your own), e.g. `from_B/processed_python_first`.
2. `python run_python_first.py --stage merge --from from_B/processed_python_first`
   (copies B's finished programs into your folder; nothing of yours is deleted)
3. ```
   python run_python_first.py --stage dedup
   python run_python_first.py --stage crosscheck --old-dataset old/train.jsonl old/val.jsonl old/test.jsonl
   python run_python_first.py --stage export
   ```
4. The three files are in `data/releases/python_first_translate/`. Upload `train.jsonl`, `val.jsonl` and
   `test.jsonl` to the Hugging Face dataset used by the notebook.

Three people? Use `1/3`, `2/3`, `3/3`, and Person A runs `merge` once for each other person's folder.
