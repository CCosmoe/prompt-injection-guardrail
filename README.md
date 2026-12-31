# Prompt injection guardrail

Classifies user prompts as **safe** or **injection**: fine-tuning and evaluation (Part 1), then
attention from scratch, embeddings, inference optimization, serving and monitoring (Part 2).

Status: M0 (setup). Results will be added here only from runs saved in `results/`.

## Run
- Colab: open `notebooks/colab_runner.ipynb`.
- Local (CPU): `python -m venv .venv`, `pip install -r requirements.txt`, then `python scripts/check_setup.py`.
