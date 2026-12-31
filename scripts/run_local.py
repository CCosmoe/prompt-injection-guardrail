"""Local runner for the GPU PC. Does what notebooks/colab_runner.ipynb did on Colab.

It stays thin: every step only calls another script. Run it from anywhere, one step at a time:

    python scripts/run_local.py                         # list the steps
    python scripts/run_local.py gpu                     # GPU, driver and Python version
    python scripts/run_local.py install --cuda cu130    # create .venv, install everything
    python scripts/run_local.py login                   # Hugging Face token (once per machine)
    python scripts/run_local.py setup                   # M0 check on this GPU

Only the standard library is used here, so it works before anything is installed.
Extra arguments are passed on to the script: `run_local.py setup --device cpu`.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
# Windows puts the venv's python in Scripts/, Linux and macOS in bin/.
VENV_PYTHON = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

# The pinned versions all have Windows wheels for these Python versions.
PYTHON_VERSIONS = [(3, 11), (3, 12), (3, 13)]

# step -> (milestone, arguments for python, or None while the script is not written yet).
# When a script is finished, replace its None with the command.
STEPS = {
    "setup": ("M0", ["scripts/check_setup.py"]),
    "data": ("M1", ["-m", "src.data"]),
    "tests": ("M1", ["-m", "pytest", "tests"]),
    "tfidf": ("M2", None),             # src/baseline_tfidf.py
    "zero-shot": ("M2", None),         # src/zero_shot.py
    "train-encoder": ("M3", None),     # src/train_encoder.py
    "train-lora": ("M4", None),        # src/train_lora.py
    "train-qlora": ("M5", None),       # src/train_lora.py --qlora
    "evaluate": ("M6", None),          # src/evaluate.py
    "benchmark": ("M6", None),         # src/benchmark.py
    "forgetting": ("M6", None),        # src/forgetting.py
    "tiny-transformer": ("M8", None),  # src/tiny_transformer.py
    "embed": ("M9", None),             # src/embed_detector.py
    "distill": ("M10", None),          # src/distill.py
    "optimize": ("M10", None),         # src/optimize.py
    "serve": ("M11", None),            # src/service/app.py
    "load-test": ("M11", None),        # scripts/load_test.py
    "drift": ("M12", None),            # src/monitoring/drift.py
}


def run(command: list) -> None:
    """Print a command, run it from the repo root, and stop if it fails."""
    command = [str(part) for part in command]
    print(">", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(result.returncode)


def show_gpu() -> None:
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    try:
        run(["nvidia-smi"])
    except FileNotFoundError:
        sys.exit("nvidia-smi not found: no NVIDIA driver on this machine, or it is not on PATH.")


def install(cuda: str) -> None:
    if not VENV_PYTHON.exists():
        if sys.version_info[:2] not in PYTHON_VERSIONS:
            sys.exit(f"Python {sys.version.split()[0]} won't work with the pinned versions. Use 3.11, 3.12 or 3.13.")
        run([sys.executable, "-m", "venv", VENV])

    # On Windows, `pip install torch` gives the CPU build. The GPU build is on PyTorch's own index.
    # Asking for "+cu130" by name also replaces a CPU build that is already installed.
    torch_pin = re.search(r"^torch==([\w.]+)", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.M).group(1)
    run([VENV_PYTHON, "-m", "pip", "install", f"torch=={torch_pin}+{cuda}",
         "--index-url", f"https://download.pytorch.org/whl/{cuda}"])
    # `torch==2.14.1` in requirements.txt accepts 2.14.1+cu130, so this keeps the GPU build.
    run([VENV_PYTHON, "-m", "pip", "install", "-r", "requirements.txt"])
    run([VENV_PYTHON, "-c", "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"])


def login() -> None:
    # Asks for the token and saves it in the user's home folder, never in this repo.
    run([VENV_PYTHON, "-c", "from huggingface_hub import login; login()"])


def list_steps() -> None:
    print("Machine steps: gpu, install --cuda <build>, login\n\nProject steps:")
    for name, (milestone, command) in STEPS.items():
        print(f"  {milestone:<4} {name:<17} {'ready' if command else 'not written yet'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one project step on this machine.")
    parser.add_argument("step", nargs="?", choices=["gpu", "install", "login", *STEPS])
    parser.add_argument("--cuda", help="PyTorch build for install: cu126, cu130 or cu132")
    args, extra = parser.parse_known_args()  # extra = arguments for the script itself

    if args.step is None:
        list_steps()
    elif args.step == "gpu":
        show_gpu()
    elif args.step == "install":
        if args.cuda is None:
            parser.error("install needs --cuda. Run the gpu step first to see what the driver supports.")
        install(args.cuda)
    elif not VENV_PYTHON.exists():
        sys.exit("No .venv yet. Run the install step first.")
    elif args.step == "login":
        login()
    else:
        milestone, command = STEPS[args.step]
        if command is None:
            sys.exit(f"'{args.step}' is a placeholder: its script gets written in {milestone}.")
        run([VENV_PYTHON, *command, *extra])


if __name__ == "__main__":
    main()
