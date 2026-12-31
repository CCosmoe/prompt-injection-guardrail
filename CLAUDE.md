# CLAUDE.md

This is a learning project: a prompt injection guardrail, built step by step for an AI/ML Engineer
interview. The full plan, milestones and checkpoint questions are in `PLAN.md`. Read it before doing
anything, and check the "Status" section below to see where we are.

## Working rules (apply on every machine and in every session)

1. **One milestone at a time.** At the end of a milestone, stop, summarize what was built, and ask the
   checkpoint questions from `PLAN.md`. Don't start the next milestone until the user says so.
2. **One file at a time, with visible edits.** Create or change one file per step using the file
   edit tools (not bulk shell scripts that write several files), so the user can see each change.
   Fill in `src/` files one by one and explain how each fits the flow before moving on.
3. **Explain before each file** in 2-3 sentences: what it does and why. Add short comments where
   something is non-obvious (label masking, padding side, fp16, attention masks, ...).
4. **Plain libraries only:** `transformers`, `peft`, `datasets`, `torch`, `sentence-transformers`,
   `scikit-learn`, `fastapi`. No TRL, Unsloth, Axolotl, LangChain or other wrappers.
5. **[I WRITE THIS] functions belong to the user.** Write the signature, docstring and a test, then
   stop and let the user write the body. Review their version afterwards.
6. **Never invent results.** Every number in the README comes from a run we actually did, saved in
   `results/`. If a run fails or is skipped, write that down.
7. **Small runnable steps.** Run each script on a tiny subset (~64 examples) before the full run.
8. **"Why" questions** get the interview-length answer (3-5 sentences), not an essay.

## Workflow

- **GPU work runs on Google Colab** (free T4, 15 GiB, no bf16 -> use fp16) through
  `notebooks/colab_runner.ipynb`. The notebook stays thin: it clones/pulls this repo and runs scripts.
  Don't move GPU training to a local machine unless the user asks. (Tried on 2026-12-31: the laptop
  only has an Intel Arc 140V, no NVIDIA card. The user chose to stay on Colab before it was tested.)
  - **Work loop:** edit and test on the laptop -> push to `main` -> in Colab, rerun the clone/pull cell
    (new session: run every cell from the top) -> run the script, ~64 examples first -> the user pastes
    the output or error back here -> fix and push again. Never edit code in Colab.
  - When a new GPU script is ready, add a cell for it to the notebook in the same push. The user must
    reopen the notebook from GitHub to see new cells; pulling only updates the scripts.
  - Checkpoints go to Drive (`CKPT_DIR` in the notebook). Result JSON files must be copied back into
    `results/` on the laptop and committed.
- **The user works on two laptops, each with its own local clone and its own local Claude session.**
  GitHub `main` is the only sync point between the laptops and Colab. Chat history does not carry
  over between laptops; this file (rules + Status) and the commits carry the context instead.
  - **Start of every session:** run `git pull`, then read the Status section below and say where we are.
  - **End of every session** (or when the user says they're stopping): update the Status section with
    what was done, decisions made and the exact next step, then commit and push to `main`.
  - Work directly on `main` (no side branches) so the other laptop and Colab always see the latest code.
- CPU-only parts (unit tests, TF-IDF, metrics, int8 model, FastAPI service) can run locally or in a
  cloud session.
- **Commit messages and PR descriptions describe the change only:** no co-author trailers, no
  "generated with" lines and no tool credits. The same goes for code comments, docs and the README.
- The repo is **public**: never commit tokens, `.env` files, datasets or model weights.
  The Hugging Face token lives only in Colab secrets (`HF_TOKEN`).

## Status

- **M0 (setup): done.** `check_setup.py` ran on Colab: Tesla T4, 14.6 GiB visible to torch
  (15,360 MiB in nvidia-smi); torch 2.14.1+cu130, transformers 5.24.1. Qwen3-0.6B: 596,049,920
  params, 1.11 GiB in fp16, peak 1.13 GiB for one forward pass; 28 layers, hidden 1024, 16 heads,
  8 KV heads (GQA), vocab 151,936; pad token `<|endoftext|>`, padding side right (switch to left for
  batched scoring in M2). All versions are pinned in `requirements.txt`.
  Checkpoint answered: T4 / 14.6 GiB; 0.6B x 2 bytes ~= 1.19 GB = 1.11 GiB.
- **M1 (data): in progress.** Done in `src/data.py`: load, clean, dedupe, drop leaked rows, and
  `stratified_split` (to practise: rewrite it from memory before the interview). `tests/test_data.py`: 11 tests pass.
  - Labels are 0 = safe, 1 = injection in both datasets. The cards don't say; checked by reading rows.
  - Final rows: train 8123 (113 duplicates removed), test 2013 (11 duplicates, 36 leaked),
    ood 657 (0 duplicates, 5 leaked). Injection share: 30.0% / 31.3% / 39.4%.
  - Trying the split on train (10%, seed 42) gives 7311 train / 812 validation, both 30.0% injection.
    `load_clean()` now applies it as the last step and returns `(train, val, test, ood, report)`.
    `python -m src.data` was rerun on the real data and prints these same counts.
  - Golden set: `tests/golden.jsonl`, 200 rows of the cleaned test set (63 injection, 31.5%), frozen.
    It stores row number + label + SHA-256, not the prompts (public repo, no license on the xTRam1 card).
    `load_golden(test)` returns the prompts and stops if any row changed. Used in M12.
  - Overlap check: no exact overlap between train, val and test/OOD. One prompt is in both test and OOD
    (harmless: never trained on). One train/val pair differs only in case or spacing (kept).
  - Token lengths (train, `python -m src.data --lengths`): Qwen 50/90/95/99% = 31/196/392/904, longest
    3284; DistilBERT 33/200/392/919, longest 4811. `max_length=512` cuts 2.9% of prompts and 5.3% of
    injections for both. 512 is DistilBERT's hard limit. Recommended 512; the user hasn't decided yet.
  - Known limits: only exact duplicates are caught; 2 train texts appear with both labels
    (first copy kept, not decided yet).
  - `FINE_TUNING_STEPS.txt` is the user's reusable fine-tuning guide. Steps 5-9 are outlines: fill
    each one in when we finish it.
- **Handoff notes for the next session:**
  - Explanations that worked: plain words, a tiny worked example with real numbers, loops unrolled
    into separate lines, and what each variable holds at each step.
  - Already explained: train / validation / test / OOD / golden set and how they differ, leakage and
    `drop_leaked`, the removal table, and `stratified_split` line by line (with a 10-row example).
  - Edit `notebooks/colab_runner.ipynb` locally and push it; Colab only runs it.
- **Local setup on each laptop:** `.venv` is git-ignored, so create it once per machine with
  datasets, pandas, pytest and transformers at the versions in `requirements.txt`.
- **Next step (M1):** agree on `max_length` with the user, add it to `src/data.py` and fill in step 5 of
  `FINE_TUNING_STEPS.txt`; then the M1 checkpoint questions.

Update this section at the end of each milestone.
