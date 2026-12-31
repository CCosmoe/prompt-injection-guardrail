# Prompt injection guardrail

Classifies user prompts as **safe** or **injection**: fine-tuning and evaluation (Part 1), then
attention from scratch, embeddings, inference optimization, serving and monitoring (Part 2).

Status: M0 (setup). Results will be added here only from runs saved in `results/`.

## Run
GPU work runs locally through `scripts/run_local.py` (Python 3.11 to 3.13, NVIDIA GPU):

```
python scripts/run_local.py                        # list the steps
python scripts/run_local.py gpu                    # show the GPU, driver and Python version
python scripts/run_local.py install --cuda cu130   # create .venv; pick cu126, cu130 or cu132 for your GPU
python scripts/run_local.py login                  # Hugging Face token, once per machine
python scripts/run_local.py setup                  # load Qwen3-0.6B and run one forward pass
```

Steps marked "not written yet" are placeholders for later milestones.

- Without a GPU: `python -m venv .venv`, `pip install -r requirements.txt`, then `python scripts/check_setup.py`.
- `notebooks/colab_runner.ipynb` is the earlier Colab version, kept for its M0 output.
