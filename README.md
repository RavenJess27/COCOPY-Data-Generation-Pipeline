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
`run_python_first.py` does it the other way round: an AI writes good, business-style Python first, then the
COBOL from that Python. Every pair is checked by actually running both programs. The training files pair
**clean COBOL (question) -> Python (answer)**, with the exact prompt the CoCoPy app sends in stage 2.

Settings: `config/python_first.yaml`. The original dataset and its folders are not touched.

### What each step does

| Step | Command | What happens |
|---|---|---|
| 1 | `--stage seeds` | Writes ~450 short program descriptions (20 business topics x 10 kinds of batch task x 3 file shapes) and puts each one in train (70%), val (15%) or test (15%). **Run once, by one person.** Only the first `use_first` in the config (now **120**) go through the next steps. |
| 2 | `--stage evolve` | Turns each seed into ~10 different programs (other business topics `b01`-`b04`, extra rules `d01`-`d03`, and both `b01d01`...). |
| 3 | `--stage act` | The long one. For each description: test inputs are made; two different AIs each write the Python; it is kept only if both give the same results; the tests are checked by breaking the Python on purpose; then the COBOL is written and must give exactly the same results as the Python (up to 6 tries). |
| (if needed) | `--stage retry`, then `--stage act` again | Puts the programs step 3 rejected back in the queue (e.g. after an update to the pipeline). |
| 4 | `--stage rot --splits test` | Makes a messy "legacy" version of the **test** programs. Not used for training, but `evaluate_results.py` and full-app tests (legacy COBOL -> stage 1 -> stage 2) need it. Free (no AI calls). |
| 5 | `--stage dedup` | Removes near-copies. |
| 6 | `--stage crosscheck --old-dataset old/train.jsonl old/val.jsonl old/test.jsonl` | Removes anything too similar to our existing dataset, so no model is tested on programs it has seen. |
| 7 | `--stage export` | Writes `train.jsonl`, `val.jsonl`, `test.jsonl` and `eval/` folders (see "What you get"). |

### How many pairs, and what it costs

- **Programs are not pairs.** `act` *tries* programs; each one that passes every check becomes one pair.
  The progress line shows both: `[act] 120/490 done (14 quarantined, 106 verified)`.
- `use_first: 120` = 120 seeds = 60 per person = **~620 programs per person** (~490 train, ~65 val, ~65 test).
  At ~85% passing that is roughly **800 train pairs** in total plus small val and test sets, about the size of
  the old dataset.
- **Cost:** the config uses `deepseek-flash` for every step (the cheapest DeepSeek model). After your first
  ~100 programs, open the DeepSeek usage page and divide what you spent by your number of verified programs:
  that is your real cost per pair. DeepSeek is half price off-peak (see their pricing page for the hours).
- **You don't have to finish.** Every verified program is saved the moment it passes, and `export` uses
  whatever is finished. When your budget is reached, press Ctrl+C and go to the finish steps.
- Need more later? Raise `use_first`, run `evolve` and `act` again (finished work is kept), then steps 4-7.

Change `use_first` only in agreement with the other person (both must have the same value). Don't change
`split: ratios`: the split is fixed once `--stage seeds` has run.

### Setup (everyone who runs it)

1. Install Docker Desktop and start it. Then, in this folder: `docker build -t cobol-eval-sandbox docker/`
2. `pip install pyyaml datasets openai pytest`
3. Put the old dataset's `train.jsonl`, `val.jsonl`, `test.jsonl` in a folder called `old/` and add `old/` to
   `.gitignore`, so it is never uploaded. Only Person A needs it, for `crosscheck`.
4. Create a file called `.env` in this folder with **your own** DeepSeek key (never share or upload it;
   `.env` is already in `.gitignore`):
   ```
   DEEPSEEK_API_KEY=sk-...
   ```
   This key wins over a key set with `setx` for the CoCoPy app. At start the pipeline prints
   `DEEPSEEK_API_KEY: key ending in ...abcd` - check that it is the account you want to pay.
   (Gemini is not used any more: its free tier allows only ~20 requests a day.)
5. Everyone must use the **same version of this code and the same `config/python_first.yaml`**. Don't change
   settings halfway through.

### Doing it alone

```
python run_python_first.py --stage seeds
python run_python_first.py --stage evolve
python run_python_first.py --stage act --splits test --limit 80
python run_python_first.py --stage act --splits val --limit 60
python run_python_first.py --stage act --splits train
python run_python_first.py --stage rot --splits test
python run_python_first.py --stage dedup
python run_python_first.py --stage crosscheck --old-dataset old/train.jsonl old/val.jsonl old/test.jsonl
python run_python_first.py --stage export
```
If it stops (crash, sleep, no internet, no balance), fix the cause and run the same command again: it
continues where it stopped, and answers the AI already gave are re-used for free (saved in `data/cache`).

### Splitting the work between two people

Two people take roughly half the time, as long as each uses **their own** DeepSeek key in their own `.env`.
Steps 2-3 are split; steps 1 and 4-7 are done once by one person.
We call the two people **Person A** (starts and finishes) and **Person B** (helps in the middle).

**Person A - start**
1. If you made a trial run before: delete `data/processed_python_first` and `data/reports_python_first`
   (keep `data/cache`, it holds answers already paid for).
2. `python run_python_first.py --stage seeds`
3. Zip the folder `data/processed_python_first` and send it to Person B.

**Person B - get ready**
1. Pull the same code (same `config/python_first.yaml`) as Person A and create your own `.env`.
2. Unzip Person A's folder so it is at `data/processed_python_first` in your copy of the code
   (the `splits.json` file must be directly inside it).

**Both - each on your own computer, whenever you are ready** (you do NOT have to start together; A can start
right away and B later). A types `1/2`, B types `2/2`; the two halves never overlap:
```
python run_python_first.py --stage evolve --part 1/2
python run_python_first.py --stage act --part 1/2 --splits test --limit 40
python run_python_first.py --stage act --part 1/2 --splits val --limit 30
python run_python_first.py --stage act --part 1/2 --splits train
```
Test and val go first on purpose: `act` would otherwise do all train programs first, and if the money runs
out early there would be no val/test programs. `--limit` caps them (they are only for measuring), so most of
the budget goes to train. If something stops, run the same line again.

**Person B can't come, or A finishes first?** Person A simply runs the `--part 2/2` lines too, and skips the
merge below. Tell Person B, so the same part is never run twice (that would pay twice for the same work).

**Person B - when done**
1. Zip your `data/processed_python_first` folder and send it to Person A.

**Person A - finish**
1. Unzip Person B's folder somewhere else (NOT over your own), e.g. `from_B/processed_python_first`.
2. `python run_python_first.py --stage merge --from from_B/processed_python_first`
   (copies B's finished programs into your folder; nothing of yours is deleted)
3. ```
   python run_python_first.py --stage rot --splits test
   python run_python_first.py --stage dedup
   python run_python_first.py --stage crosscheck --old-dataset old/train.jsonl old/val.jsonl old/test.jsonl
   python run_python_first.py --stage export
   ```
4. Upload `train.jsonl`, `val.jsonl` and `test.jsonl` (see below) to the Hugging Face dataset used by the
   fine-tuning notebook.

Three people? Use `1/3`, `2/3`, `3/3`, and Person A runs `merge` once for each other person's folder.

### While it runs

- **Progress:** the console prints a line like
  `[act] 37/490 done (6 quarantined, 31 verified) | 24 running | 1h05m so far | about 2h40m left`
  after every program and every minute. The same line is in `data/reports_python_first/progress_act.txt`.
  The estimate settles after the first few programs.
- **Speed:** `runtime.workers: 24` in the config = 24 programs at once (or `--workers N` on the command line).
  Most of the time is spent waiting for DeepSeek, so this can be more than your CPU cores. If the computer
  gets slow or you see many "LLM call failed" lines, stop with Ctrl+C and restart with `--workers 12`.
- **Cost:** check the DeepSeek usage page after the first hour to see what it really costs per program.
- **Normal computer use** (browser, documents, chat) is fine. Avoid heavy programs (games, video editing):
  every test program must finish within 10 seconds, and on an overloaded computer some can run out of time.
- Set the computer to **never sleep** (plugged in). Sleep, shutting down or closing the window stops the run;
  running the same line again continues it.
- Don't edit or move anything in the `data` folder or the config while it runs.

### How far along am I?

```
python run_python_first.py --stage status --part 1/2
```
(Person B: `--part 2/2`; after the merge, without `--part` for everything.) It prints, per split, how many
programs are **verified** (finished pairs), **rejected** (and why), and **waiting** (not done yet, or stopped by
an error such as a lost connection; the next `--stage act` run does them again automatically). Programs
rejected for a reason that a pipeline update fixes can be put back with `--stage retry`.

### Messages you may see

| Message | Meaning |
|---|---|
| `quarantined (python_reference_failed / cobol_failed)` | That program was rejected (the two Pythons disagreed, or no COBOL matched the Python in 6 tries). Normal for some of them; the reason is in `data/processed_python_first/_quarantine/act/<program>/quarantine_reason.json`. |
| `answer cut off at max_output_tokens` / `empty LLM response; retrying` | The AI got stuck "thinking". Retried automatically; fine unless it happens all the time. |
| `refused the key ending in ...` | Wrong key or no balance. The run stops; fix `.env` or top up, then run the same line again. |
| `Python tidied up to pass the style rules` | The Python was fine but too long in places; it was tidied and re-checked. |

### What you get

`data/releases/python_first_translate/`:
- `train.jsonl`, `val.jsonl`, `test.jsonl`: one line per pair, in the fine-tuning notebook's format
  (`messages`: the app's stage-2 prompt with the clean COBOL -> the Python).
- `eval/val/` and `eval/test/`: one folder per program with `clean.cbl`, `rotten.cbl`, `reference.py`,
  `test_cases.json` and `metadata.json`, ready for running the app on and for `evaluate_results.py`.
- `summary.json`: counts and sizes.
