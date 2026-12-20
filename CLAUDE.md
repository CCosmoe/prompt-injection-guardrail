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
  Don't move GPU training to a local machine unless the user asks.
- **GitHub is the sync point** between the user's laptops, cloud sessions and Colab:
  `git pull` before starting work, commit and push when stopping.
- CPU-only parts (unit tests, TF-IDF, metrics, int8 model, FastAPI service) can run locally or in a
  cloud session.
- The repo is **public**: never commit tokens, `.env` files, datasets or model weights.
  The Hugging Face token lives only in Colab secrets (`HF_TOKEN`).

## Status

- M0 (setup): repo skeleton, requirements, `scripts/check_setup.py` and the Colab runner are done.
  Waiting on a successful Colab run of `check_setup.py`, then the M0 checkpoint questions.
  Colab gave a Tesla T4 with 15,360 MiB.

Update this section at the end of each milestone.
