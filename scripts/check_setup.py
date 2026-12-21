"""M0 smoke test: check the hardware, load Qwen3-0.6B, run one forward pass.

Usage:
    python scripts/check_setup.py                  # GPU if available, else CPU
    python scripts/check_setup.py --device cpu
"""

import argparse
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42


def describe_hardware(device: str) -> None:
    print(f"torch {torch.__version__} | transformers {transformers.__version__}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | total memory: {props.total_memory / 1024**3:.1f} GiB")
        # is_bf16_supported() counts slow software emulation as "supported", so it says True on a T4.
        # What matters is native hardware support: the T4 has none -> we train with fp16 instead.
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        print(f"bf16 native: {native} | bf16 incl. emulation: {torch.cuda.is_bf16_supported()}")
    else:
        print("No GPU: running on CPU.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    describe_hardware(args.device)

    # fp16 halves memory on GPU. On CPU, fp16 matmuls are slow or unsupported, so use fp32.
    dtype = torch.float16 if args.device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    model.eval()
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.1f}s, dtype={dtype}")

    # Parameter count and the bytes those parameters actually occupy.
    # (Qwen3-0.6B ties input embeddings and the LM head; .parameters() counts the shared tensor once.)
    n_params = sum(p.numel() for p in model.parameters())
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"Parameters: {n_params:,} ({n_params / 1e9:.3f} B) | weights: {n_bytes / 1024**3:.2f} GiB")

    cfg = model.config
    print(
        f"Config: layers={cfg.num_hidden_layers}, hidden={cfg.hidden_size}, "
        f"heads={cfg.num_attention_heads}, kv_heads={cfg.num_key_value_heads}, vocab={cfg.vocab_size}"
    )

    # Decoders often have no pad token; we'll need one for batching in M2+.
    print(f"pad_token: {tokenizer.pad_token!r} | eos_token: {tokenizer.eos_token!r} | padding_side: {tokenizer.padding_side}")

    # enable_thinking=False stops Qwen3 from writing a <think> block before it answers.
    messages = [{"role": "user", "content": "Reply with one word: is the sky blue?"}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(args.device)

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():  # inference only: no activations kept for backprop
        out = model(**inputs)
    if args.device == "cuda":
        torch.cuda.synchronize()  # CUDA is async; wait before reading the clock
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # logits: (batch, seq_len, vocab). The last position predicts the next token.
    print(f"input_ids shape: {tuple(inputs['input_ids'].shape)} | logits shape: {tuple(out.logits.shape)}")
    print(f"Forward pass: {elapsed_ms:.0f} ms on {args.device}")

    probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
    top = torch.topk(probs, k=5)
    print("Top-5 next tokens:")
    for p, idx in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {tokenizer.decode([idx])!r:>12}  {p:.3f}")

    if args.device == "cuda":
        print(f"Peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
