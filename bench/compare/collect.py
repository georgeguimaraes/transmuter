# /// script
# requires-python = ">=3.11"
# dependencies = ["tokenizers>=0.20"]
# ///
"""Reads the logs of run_mac.sh and prints one JSON document with the medians and the spread.

Each log has a WARMUP line and RUN lines with ttft_ms, decode_tok_s and total_ms. candle prints
RUN 0 for its warm-up, so its RUN 0 is the warm-up and RUN 1 to 3 are the measured runs.
The spread is the smallest and the largest value of the measured runs.
A result is "valid" only when each run has 134 prompt tokens and 256 new tokens, and for
mistral.rs one stream chunk with text for each token. The token ids of the first 20 new tokens
(Transmuter, candle) are decoded with the tokenizer of Qwen/Qwen3-0.6B.

Usage: uv run --script bench/compare/collect.py <log_dir>
"""

import json
import os
import re
import statistics
import sys
from pathlib import Path

from tokenizers import Tokenizer

PROMPT_TOKENS = 134
NEW_TOKENS = 256
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
TOKENIZER = HUB / "models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json"

FP16 = "ONNX fp16 (onnx-community model_fp16.onnx), f16 compute"
Q4F16 = ("ONNX q4f16 (onnx-community model_q4f16.onnx): 196 MatMulNBits 4-bit, block 32, f16 scales, "
         "kept packed for mx::quantized_matmul, embeddings and tied lm_head in f16, f16 activations")
Q4 = ("ONNX q4 (onnx-community model_q4.onnx): 196 MatMulNBits 4-bit, block 32, f32 scales, "
      "kept packed for mx::quantized_matmul, embeddings and tied lm_head in f32, f32 activations")
ST = "safetensors Qwen/Qwen3-0.6B (stored bf16), loaded as f16"
Q4K = ("GGUF Q4_K_M (unsloth/Qwen3-0.6B-GGUF): 168 Q4_K and 29 Q6_K tensors, token_embd Q6_K "
       "(tied lm_head), weights stay quantized")
Q8 = "GGUF Q8_0 (unsloth/Qwen3-0.6B-GGUF): 197 Q8_0 tensors, token_embd Q8_0 (tied lm_head), weights stay quantized"

ENGINES = {
    "transmuter_fp16_k1": ("Transmuter (EMLX GPU)", "Generation API, decode_steps 1", FP16),
    "transmuter_fp16_k8": ("Transmuter (EMLX GPU)", "Generation API, decode_steps 8", FP16),
    "transmuter_q4f16_k1": ("Transmuter (EMLX GPU)", "Generation API, decode_steps 1", Q4F16),
    "transmuter_q4f16_k8": ("Transmuter (EMLX GPU)", "Generation API, decode_steps 8", Q4F16),
    "transmuter_q4_k1": ("Transmuter (EMLX GPU)", "Generation API, decode_steps 1", Q4),
    "transmuter_q4_k8": ("Transmuter (EMLX GPU)", "Generation API, decode_steps 8", Q4),
    "candle_f16": ("candle (Metal)", "examples/qwen", ST),
    "candle_gguf_Q4_K_M": ("candle (Metal)", "examples/quantized-qwen3, f32 activations", Q4K),
    "candle_gguf_Q8_0": ("candle (Metal)", "examples/quantized-qwen3, f32 activations", Q8),
    "mistralrs_f16": ("mistral.rs (Metal)", "HTTP server, streaming, paged attention (default)", ST),
    "mistralrs_gguf_Q4_K_M": ("mistral.rs (Metal)", "HTTP server, streaming, paged attention (default), bf16 activations (default)", Q4K),
    "mistralrs_gguf_Q8_0": ("mistral.rs (Metal)", "HTTP server, streaming, paged attention (default), bf16 activations (default)", Q8),
}

LINE = re.compile(r"^(WARMUP|RUN \d+): (.*)$")
FIELD = re.compile(r"(\w+)=([\d.]+)")


def stats(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}


def check(key, runs):
    problems = []
    for r in runs:
        if r["prompt_tokens"] != PROMPT_TOKENS:
            problems.append(f"prompt_tokens {r['prompt_tokens']:.0f}")
        if r["new_tokens"] != NEW_TOKENS:
            problems.append(f"new_tokens {r['new_tokens']:.0f}")
        if key.startswith("mistralrs") and r.get("chunks") != r["new_tokens"]:
            problems.append(f"chunks {r.get('chunks')} for {r['new_tokens']:.0f} tokens")
    return sorted(set(problems))


def parse(path, key, tokenizer):
    runs, warmup, info = [], None, {}
    for line in path.read_text(errors="replace").splitlines():
        m = LINE.match(line)
        if m:
            fields = {k: float(v) for k, v in FIELD.findall(m.group(2))}
            label = m.group(1)
            if label == "WARMUP" or (key.startswith("candle") and label == "RUN 0"):
                warmup = fields
            else:
                runs.append(fields)
        elif line.startswith(("FIRST20_IDS:", "FIRST20_TEXT:", "LOAD ", "SERVER_READY", "loaded the model", "model built", "loaded ")):
            name = line.split(":", 1)[0] if line.startswith("FIRST20") else "load"
            info.setdefault(name, line.split(": ", 1)[1] if line.startswith("FIRST20") else line)
        elif line.startswith("NOCALLBACK"):
            info.setdefault("nocallback_total_ms", []).append(float(FIELD.findall(line)[-1][1]))
    if not runs:
        print(f"INVALID {key}: no measured runs in the log", file=sys.stderr)
        errors = [line for line in path.read_text(errors="replace").splitlines() if "Error" in line]
        return {"valid": False, "problems": ["no measured runs in the log"], "error": errors[:1], **info}
    problems = check(key, runs + ([warmup] if warmup else []))
    if problems:
        print(f"INVALID {key}: {problems}", file=sys.stderr)
    if "FIRST20_IDS" in info:
        ids = json.loads(info["FIRST20_IDS"])
        info["FIRST20_IDS"] = ids
        info.setdefault("FIRST20_TEXT", repr(tokenizer.decode(ids)))
    out = {
        "valid": not problems,
        "problems": problems,
        "prompt_tokens": int(runs[0]["prompt_tokens"]),
        "new_tokens": sorted({int(r["new_tokens"]) for r in runs}),
        "measured_runs": len(runs),
        "ttft_ms": stats([r["ttft_ms"] for r in runs]),
        "decode_tok_s": stats([r["decode_tok_s"] for r in runs]),
        "total_ms": stats([r["total_ms"] for r in runs]),
        "warmup": warmup,
    }
    out.update(info)
    return out


def env(log_dir):
    path = log_dir / "env.txt"
    if not path.exists():
        return {}
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def main():
    log_dir = Path(sys.argv[1])
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    uptime = log_dir / "uptime.txt"
    load = dict(line.split(" ", 1) for line in uptime.read_text().splitlines()) if uptime.exists() else {}
    results = []
    for key, (engine, mode, fmt) in ENGINES.items():
        path = log_dir / f"{key}.log"
        if not path.exists():
            continue
        row = {"id": key, "engine": engine, "mode": mode, "format": fmt, **parse(path, key, tokenizer)}
        row["uptime_before"] = load.get(key)
        results.append(row)
    doc = {
        "benchmark": "Qwen3-0.6B, one stream, batch 1, greedy, 256 new tokens with no stop at eos, 1 warm-up and 3 measured runs",
        "prompt": "bench/compare/prompt_rendered.txt (Qwen3 chat template, enable_thinking false)",
        "model_revisions": {
            "onnx-community/Qwen3-0.6B-ONNX": "79346d370dfae34801d26993fda9ae2372900fd0",
            "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
            "unsloth/Qwen3-0.6B-GGUF": "50968a4468ef4233ed78cd7c3de230dd1d61a56b",
        },
        "mlx_linked_by_emlx": "0.32.4",
        "machine": env(log_dir),
        "results": results,
    }
    json.dump(doc, sys.stdout, indent=2)
    print()


main()
