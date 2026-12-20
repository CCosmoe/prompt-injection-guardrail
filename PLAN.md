# Project plan: Prompt injection guardrail, from fine-tuning to a monitored service

## Instructions for Claude (read this first)

I'm Muhammad. I'm preparing for a live coding interview for an AI/ML Engineer role. The job asks for fine-tuning language models, transformer and embedding fundamentals, evaluation frameworks, guardrails, inference optimization, and production monitoring. I have never fine-tuned a language model. You are building this project **with** me. I will read every line of code you write, and I need to be able to explain and rewrite all of it from memory in an interview.

How to work with me:

1. **Build one milestone at a time.** At the end of each milestone, stop. Summarize what you built, then ask me the checkpoint questions listed for that milestone. Don't start the next milestone until I say so.
2. **Explain as you go.** Before each file, tell me in 2–3 sentences what it does and why. Add short comments in the code where something is non-obvious (label masking, padding side, fp16, attention masks, etc.).
3. **Keep the code plain.** Use `transformers`, `peft`, `datasets`, `torch`, `sentence-transformers`, `scikit-learn` and `fastapi` directly. Don't use TRL, Unsloth, Axolotl, LangChain or other wrappers. I need to see the pieces, not hide them.
4. **Leave the marked functions for me.** Wherever this plan says **[I WRITE THIS]**, write the function signature, docstring and a test, then stop and let me write the body. Review my version afterwards.
5. **Never invent results.** Every number in the README must come from a run we actually did. If a run fails or we skip something, write that down.
6. **Small, runnable steps.** Run each script on a tiny subset (e.g., 64 examples) before the full run.
7. When I ask "why," give me the interview-length answer (3–5 sentences), not an essay.

## Goal

Build a guardrail that classifies user prompts as **safe** or **injection**, then take it all the way to a service:

- **Part 1 (core, do first):** fine-tune and evaluate models, and measure honestly whether fine-tuning helped and what it cost.
- **Part 2 (after Part 1):** build attention from scratch, add an embedding-based detector, make inference faster (distillation, quantization, KV cache), serve it as a layered API with batching, and monitor it.

If time runs out, Part 1 alone is a complete project.

### Which interview gap each milestone covers

| Gap | Milestones |
|---|---|
| 1. Fine-tuning | M3, M4, M5, M6 |
| 2. Hugging Face | M0–M5 throughout |
| 3. Transformer internals | M8 (attention from scratch), M3/M4 (heads, LoRA targets) |
| 4. Embeddings / retrieval | M9 |
| 5. Inference optimization | M5 (4-bit), M10 (distillation, int8, merging, KV cache), M11 (batching) |
| 6. Guardrails | M2, M6 (FPR threshold), M11 (layered guard, fail-open vs fail-closed) |
| 7. Monitoring | M12 (logging, drift, SQL, CI regression tests) |

**Not covered here:** hallucination detection for generated answers (groundedness checks, LLM-as-judge). That's a separate ~1-hour exercise.

What I should be able to say when it's done (only if it's true):
> "I built a prompt injection guardrail end to end. I fine-tuned Qwen3-0.6B with LoRA and QLoRA, and DistilBERT with full fine-tuning, and compared them to TF-IDF, embedding-similarity, zero-shot and a transformer I wrote from scratch, on in-distribution and out-of-distribution test sets. I distilled the best model into a small fast one, quantized it, and served it as a layered FastAPI service with dynamic batching, logging, drift detection and a CI regression test."

## Resources

**Accounts (all free)**
- Google account for **Google Colab**. The free tier usually gives an NVIDIA T4 (16 GB). Sessions can disconnect, so save checkpoints often.
- **Hugging Face** account + an access token with write permission (to download models and push the trained adapter).
- **GitHub** repo for the code (GitHub Actions for CI in M12).
- Backup GPU if Colab won't give one: Kaggle notebooks (free GPU quota).
- Optional: Colab Pro (~$10/month) if free sessions keep dropping. Not required.

**Libraries**
`torch`, `transformers`, `peft`, `datasets`, `accelerate`, `bitsandbytes` (QLoRA), `sentence-transformers`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`. Pin exact versions in `requirements.txt` once the first run works.

**Models**
- `Qwen/Qwen3-0.6B`: small decoder LLM, used for zero-shot, LoRA, QLoRA, KV cache tests, and as the distillation teacher.
- `distilbert-base-uncased`: small encoder, used for full fine-tuning and as the distillation student.
- `sentence-transformers/all-MiniLM-L6-v2`: embedding model for M9.

**Data**
- Train / in-distribution test: `xTRam1/safe-guard-prompt-injection` (~8.2k train / ~2k test, columns `text`, `label`; roughly 70% safe / 30% injection; synthetic, generated with GPT-3.5).
- Out-of-distribution test: `deepset/prompt-injections` (small, Apache-2.0, different writing style, some non-English). **Never train on this.** It's how we find out if the model learned "injection" or just learned GPT-3.5's writing style. In M12 it also plays the role of "drifted live traffic."
- Check both dataset cards for label meaning (which number = injection) before writing any code.

**Reading (do these alongside the milestones)**
- LoRA paper: Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language Models" (sections 1, 4, 7).
- QLoRA paper: Dettmers et al., 2023 (intro + the NF4 / double quantization / paged optimizer parts).
- "Attention Is All You Need," Vaswani et al., 2017 (section 3), for M8.
- Hinton et al., 2015, "Distilling the Knowledge in a Neural Network," for M10.
- Hugging Face PEFT docs: LoRA conceptual guide and `LoraConfig` reference.
- Hugging Face LLM Course: the fine-tuning chapter.

**Time budget:** Part 1 ≈ 15–20 hours. Part 2 ≈ 12–15 hours. About 2 weeks total.

## Important technical notes

- **The T4 does not support bf16.** Use fp16 mixed precision (`fp16=True`), and keep LoRA adapter weights in fp32. If loss becomes NaN, that's the first thing to check.
- **Qwen3 has a "thinking" mode.** For the zero-shot baseline, use the chat template with `enable_thinking=False`, or the model will write long reasoning before answering.
- **Decoder classification approach:** we'll do it *generatively*. The model reads a prompt template and produces the word `safe` or `injection`. Loss is computed **only on the answer tokens** (all prompt tokens get label `-100`). At evaluation time, compare the model's probability of the first token of `safe` vs `injection` instead of free-form generating. That gives us a score we can threshold, and soft labels for distillation in M10.
- **Padding:** set `tokenizer.pad_token` if missing, and use left padding for batched generation/scoring with a decoder.
- **Seeds:** fix a seed everywhere. Report results from the same seed for every model.
- **Save to Drive or the Hub** at the end of every training run, since Colab can disconnect.
- **CPU vs GPU:** the M10 int8 quantization and the M11 service run on CPU. Report CPU and GPU latencies separately; never mix them in one column.

## Repo structure

```
prompt-injection-guardrail/
├── README.md               # results table, how to run, honest limitations
├── requirements.txt
├── configs/                # one small YAML or dict per experiment
├── src/
│   ├── data.py             # load, clean, dedupe, split, label mapping
│   ├── metrics.py          # precision/recall/F1/FPR/confusion matrix
│   ├── baseline_tfidf.py   # TF-IDF + logistic regression
│   ├── zero_shot.py        # base Qwen3, no training
│   ├── train_encoder.py    # DistilBERT full fine-tune
│   ├── train_lora.py       # Qwen3 LoRA / QLoRA (flag)
│   ├── evaluate.py         # runs any model on any test set, writes JSON results
│   ├── forgetting.py       # perplexity check base vs tuned
│   ├── benchmark.py        # latency + peak memory
│   ├── tiny_transformer.py # M8: attention + encoder from scratch
│   ├── embed_detector.py   # M9: embedding similarity detector
│   ├── distill.py          # M10: Qwen teacher -> DistilBERT student
│   ├── optimize.py         # M10: int8 quantization, adapter merge, KV cache test
│   ├── service/
│   │   ├── app.py          # M11: FastAPI layered guard
│   │   ├── batcher.py      # M11: dynamic batching queue
│   │   └── rules.py        # M11: cheap regex/rule layer
│   └── monitoring/
│       ├── logger.py       # M12: prediction log (SQLite)
│       ├── drift.py        # M12: drift report
│       └── queries.sql     # M12: monitoring SQL
├── scripts/
│   └── load_test.py        # M11: async load generator
├── notebooks/
│   └── colab_runner.ipynb  # thin: clone repo, pip install, run scripts
├── results/                # JSON per run + error_analysis.md + plots
├── tests/
│   ├── test_metrics.py
│   ├── test_attention.py
│   ├── test_api.py
│   └── test_regression.py  # golden-set F1 floor
└── .github/workflows/ci.yml
```

Code lives in `src/` as scripts. The Colab notebook only clones the repo and calls the scripts, so the code is reviewable on GitHub, not buried in notebook cells.

---

# Part 1: Fine-tuning and evaluation (do first)

### M0. Setup (≈1 hr)
- Create the repo and structure above (Part 2 files can start empty). Write `requirements.txt`.
- Colab runner notebook: check the GPU (`nvidia-smi`), clone, install, log in to the Hub.
- Load Qwen3-0.6B and run one forward pass to confirm everything works.

**Checkpoint questions for me:** What GPU did we get, and how much memory? Roughly how much memory do 0.6B parameters take in fp16? (Show the arithmetic.)

### M1. Data (≈2 hrs)
- `data.py`: load both datasets, map labels to a single convention (0 = safe, 1 = injection), strip whitespace.
- **Deduplicate:** remove exact duplicates, and remove any test example that also appears in train. Report how many were removed. (Synthetic datasets often have near duplicates; leakage inflates scores.)
- Carve a **validation split** (10%) from train, stratified by label. The test set is touched only for final evaluation.
- Freeze a **golden set**: 200 stratified examples from the test set, saved to `tests/golden.jsonl`, for the CI regression test in M12.
- Print: counts per split, label balance, text length percentiles in tokens (to choose `max_length`).

**[I WRITE THIS]:** the stratified train/validation split function.

**Checkpoint questions:** Why do we need validation *and* test? What's data leakage and how did we check for it? What `max_length` did we pick, and what fraction of examples get truncated?

### M2. Metrics + baselines (≈2 hrs)
- `metrics.py`: precision, recall, F1 for the injection class, macro F1, false positive rate, confusion matrix, and **recall at a fixed FPR of 1%** (guardrails care about not blocking real users).
- `tests/test_metrics.py`: hand-computed cases, including edge cases (no positives predicted).
- `baseline_tfidf.py`: TF-IDF + logistic regression. (Ties back to my Knowledge Bot, which used TF-IDF.)
- `zero_shot.py`: base Qwen3-0.6B with a careful prompt, scored using the token-probability approach above.
- Run both on the in-distribution test and the OOD test.

**[I WRITE THIS]:** the precision / recall / F1 / FPR function, from a confusion matrix, without sklearn.

**Checkpoint questions:** Why is accuracy misleading on a 70/30 dataset? Why does FPR matter for a guardrail? What does the zero-shot result tell us?

### M3. Full fine-tuning an encoder (≈2 hrs)
- `train_encoder.py`: DistilBERT with `AutoModelForSequenceClassification`, all weights trainable, `Trainer`, early stopping on validation F1.
- Log: trainable parameter count, training time, peak GPU memory.

**Checkpoint questions:** What is the classification head and where do its inputs come from (the [CLS] token)? Why can we afford full fine-tuning here but not on a 7B model?

### M4. LoRA on Qwen3-0.6B (≈4 hrs)
- `train_lora.py`:
  - Build the prompt template and the **label masking** (prompt tokens → `-100`).
  - `LoraConfig`: start with `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`). Print `model.print_trainable_parameters()`.
  - Training: fp16, small batch + gradient accumulation, learning rate around 1e-4 to 2e-4, 1–3 epochs, evaluate on validation each epoch, save the best adapter.
  - Push the adapter to the Hugging Face Hub.
- Small ablation: run `r = 4, 16, 64` (same alpha/r ratio). Plot validation F1 vs. trainable parameters.
- Second ablation (if time): attention-only targets vs. attention + MLP (`gate_proj`, `up_proj`, `down_proj`).

**[I WRITE THIS]:** the function that tokenizes one example and builds `input_ids`, `attention_mask` and `labels` with the prompt masked.

**Checkpoint questions:**
- Explain LoRA in one breath: frozen W, plus B·A where A is r×d and B is d×r; only A and B train; B starts at zero so training starts from the base model.
- What do `r` and `lora_alpha` do? (Scaling is alpha / r.)
- Why mask the prompt tokens in the loss?
- How many parameters are trainable, as a percent of the model?
- What does "merging" an adapter mean, and when would you do it?

### M5. QLoRA (≈2 hrs)
- Same script with a `--qlora` flag: load the base model in 4-bit NF4 via `BitsAndBytesConfig` (double quantization on, compute dtype fp16), `prepare_model_for_kbit_training`, then the same LoRA config.
- Compare against M4: F1, peak memory, training time, inference latency.

**Checkpoint questions:** What exactly is quantized in QLoRA, and what stays in higher precision? Why is QLoRA slower per step even though it uses less memory? When would you pick QLoRA over LoRA?

### M6. Evaluation, forgetting, and error analysis (≈3 hrs)
- `evaluate.py`: run **every** model on both test sets and write one JSON per run.
- `benchmark.py`: average latency per example at batch size 1 and 16, plus peak GPU memory.
- `forgetting.py`: perplexity of base vs. LoRA-tuned Qwen3 on a few hundred lines of general text (e.g., a WikiText-2 sample). Also run 10 general prompts through both and save the outputs side by side.
- Threshold tuning: choose the decision threshold on **validation** for FPR ≤ 1%, then report test results at that threshold.
- `results/error_analysis.md`: 20 misclassified examples from the best model, grouped by pattern (e.g., benign prompts that mention "ignore," non-English, role-play).

**Checkpoint questions:** Which model would you ship as a guardrail and why? (Include latency and cost, not just F1.) How big is the gap between in-distribution and OOD, and what does it say about synthetic training data? Did we see forgetting, and how would you reduce it?

### M7. Part 1 write-up (≈1 hr)
- README: problem, data, approach, results table (Part 1 rows), ablation plot, error analysis summary, limitations.
- **Limitations must be honest:** small model, one seed, synthetic training data, small OOD set.

---

# Part 2: Fundamentals, speed, serving and monitoring

### M8. Attention and a transformer from scratch (≈2–3 hrs)
- `tiny_transformer.py`, pure PyTorch (no `nn.MultiheadAttention`, no `nn.TransformerEncoder`):
  - Scaled dot-product attention with a padding mask.
  - Multi-head attention: Q/K/V projections, split into heads, attention, merge heads, output projection.
  - Encoder block: attention → residual → LayerNorm → MLP → residual → LayerNorm. Learned positional embeddings.
  - Classifier: masked mean-pooling over tokens → linear head.
- `tests/test_attention.py`: check my attention matches `torch.nn.functional.scaled_dot_product_attention` with `torch.allclose`, with and without a mask.
- Train it from scratch (2–4 layers, d_model 128–256) on the same data using DistilBERT's tokenizer. Add it to the results table. Expect it to do worse than the pretrained models; that gap is the point.

**[I WRITE THIS]:** `scaled_dot_product_attention` and the reshape that splits/merges heads.

**Checkpoint questions:** Why divide by √d_k? What does the mask do, and what value goes in masked positions? Why is attention O(n²) in sequence length? Why did the from-scratch model do worse than DistilBERT? How does Qwen's attention differ from mine (causal mask, RoPE, grouped-query attention)?

### M9. Embedding-based detector (≈2 hrs)
- `embed_detector.py`:
  - Embed the training set with `all-MiniLM-L6-v2`. L2-normalize.
  - **kNN detector:** for a new prompt, find the top-k most similar training examples by cosine similarity (a plain matrix multiply + `torch.topk`), and score by similarity-weighted vote.
  - **Linear probe:** logistic regression on the embeddings.
- Evaluate both on in-distribution and OOD test sets; add to the results table.
- Small experiment: take 20 injections, paraphrase them (manually or with an LLM), and compare how TF-IDF vs. embeddings vs. the fine-tuned model handle the paraphrases.

**[I WRITE THIS]:** the top-k cosine search in plain torch.

**Checkpoint questions:** Why normalize before the dot product? When does TF-IDF beat embeddings? Bi-encoder vs. cross-encoder? How would you search 10 million vectors (FAISS, HNSW, IVF)? What's the advantage of kNN over a trained classifier when new attack types appear? (You can add new examples without retraining.)

### M10. Distillation and inference optimization (≈3 hrs)
- `distill.py`: use the best Qwen LoRA model as the **teacher**. Save its injection probabilities on the training set. Train DistilBERT (**student**) with
  `loss = α · CE(student, hard_label) + (1 − α) · T² · KL(softmax(teacher/T) ‖ softmax(student/T))`.
  Compare with the M3 DistilBERT (same architecture, no teacher).
- `optimize.py`:
  - **Dynamic int8 quantization** of the DistilBERT student on CPU (`torch.ao.quantization.quantize_dynamic` on `nn.Linear`). Compare model size on disk, CPU latency, and F1.
  - **Adapter merging:** `merge_and_unload()` the Qwen LoRA adapter; compare latency merged vs. unmerged.
  - **KV cache:** generate 128 tokens with Qwen3 with `use_cache=True` vs. `False`; compare time. Compute the KV cache size for this model by hand (layers × 2 × kv_heads × head_dim × seq_len × bytes).

**[I WRITE THIS]:** the distillation loss function.

**Checkpoint questions:** Why soften with temperature, and why multiply by T²? Did the student beat the non-distilled DistilBERT? What gets quantized in dynamic quantization, and why mostly Linear layers? What does the KV cache store, and why does it make generation faster? What are continuous batching and PagedAttention in vLLM (concept only)?

### M11. Guardrail service with batching (≈3 hrs)
- `service/app.py`: FastAPI + Pydantic. `POST /check {"text": ...}` → `{"label", "score", "layer", "latency_ms"}`.
- **Layered guard:**
  1. `rules.py`: cheap regex rules for obvious attacks.
  2. Embedding kNN (M9): confident cases decided here.
  3. Fine-tuned classifier (distilled, quantized student from M10) for everything uncertain.

  Measure what share of traffic each layer decides, and the overall recall / FPR vs. using one model alone.
- `service/batcher.py`: **dynamic batching**. Requests go into an `asyncio.Queue`; a worker collects up to B requests or waits at most N ms, runs one batched forward pass, and returns each result to its caller.
- `scripts/load_test.py`: async load generator with `httpx` and `asyncio.Semaphore` (concurrency limit). Compare throughput and p50/p95 latency with batching on vs. off, at a few concurrency levels.
- Decide and document **fail-open vs. fail-closed** (what happens if the model errors or times out).
- `tests/test_api.py`: endpoint tests, input validation (empty, very long, non-string).

**[I WRITE THIS]:** the async load-test client (`Semaphore` + `gather`, collecting latencies).

**Checkpoint questions:** Why layers instead of one model? What's the tradeoff in the batching window (N ms)? Should a guardrail fail open or closed, and does it depend on the product? Where would GPU serving change this design?

### M12. Monitoring and regression tests (≈2–3 hrs)
- `monitoring/logger.py`: log every prediction (timestamp, text length, score, label, layer, latency) to SQLite.
- `monitoring/queries.sql`: daily flag rate, share of traffic per layer, p95 latency per day (window functions / percentile).
- `monitoring/drift.py`: compare "live" traffic against training data: score distribution and input length, using PSI and a KS test (`scipy`). **Simulate drift** by sending the deepset OOD set through the service as live traffic and show the report catches it.
- `tests/test_regression.py`: model F1 on the frozen golden set (M1) must stay above a floor set from M6 results.
- `.github/workflows/ci.yml`: run unit tests, API tests and the regression test on every push and PR (CPU only, small model).

**[I WRITE THIS]:** the SQL for p95 latency and flag rate per day.

**Checkpoint questions:** Data drift vs. concept drift? How do you get labels in production to measure real accuracy (human review queue, user reports, sampling)? What would you alert on, and what threshold? Why does the regression test use a frozen golden set?

### M13. Final write-up (≈1 hr)
- README: architecture diagram of the layered service, full results table, latency/throughput table, drift report screenshot, limitations, what I'd do next.

**Final results table in the README:**

| Model | Trainable params | In-dist F1 | In-dist FPR | OOD F1 | OOD FPR | Recall @1% FPR | Latency (ms/ex, device) | Peak mem / size |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | | | | | | | | |
| Embedding kNN | 0 | | | | | | | |
| Embedding + LR | | | | | | | | |
| Tiny transformer (scratch) | | | | | | | | |
| Qwen3-0.6B zero-shot | 0 | | | | | | | |
| DistilBERT full FT | | | | | | | | |
| Qwen3 LoRA r=16 | | | | | | | | |
| Qwen3 QLoRA r=16 | | | | | | | | |
| DistilBERT distilled | | | | | | | | |
| DistilBERT distilled + int8 | | | | | | | | |
| Layered service (end to end) | | | | | | | | |

---

## Interview prep: questions I should be able to answer after this project

1. Full fine-tuning vs LoRA vs QLoRA: memory, speed, quality, when to use each.
2. What do rank and alpha control? What happens if r is too small or too big?
3. How did you prevent data leakage? How did you pick the threshold?
4. Why did you test out-of-distribution, and what did you find?
5. What is catastrophic forgetting, how did you measure it, and how do you reduce it?
6. Walk me through attention, then write it.
7. Embeddings vs TF-IDF vs a fine-tuned classifier for this problem: which and when?
8. How did distillation and quantization change size, speed and accuracy?
9. How does dynamic batching trade latency for throughput?
10. How would you monitor this guardrail in production, and what would you alert on?

## Definition of done
- [ ] Part 1 (M0–M7) complete and reproducible; Part 2 (M8–M13) complete or clearly marked as not done
- [ ] Every number in the README comes from a JSON file in `results/`
- [ ] Adapter on the Hugging Face Hub with a short model card
- [ ] I've written every [I WRITE THIS] function myself
- [ ] CI is green on GitHub
- [ ] I can answer every checkpoint question out loud without notes
- [ ] From scratch in under 20 minutes each: the LoRA training setup (model load, LoraConfig, label masking, Trainer), multi-head attention, and top-k cosine search
