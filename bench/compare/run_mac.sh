#!/bin/bash
# Single-stream decode of Qwen3-0.6B on the GPU of an Apple silicon Mac: Transmuter on EMLX,
# candle on Metal and mistral.rs on Metal. The same rendered prompt (134 tokens), greedy,
# 256 new tokens with no stop at eos, batch 1, 1 warm-up and 3 measured runs for each engine.
# The engines run one after the other, never at the same time.
#
# Requirements:
#   - Run from the root of the Transmuter repository, after `mix deps.get` and `mix compile`.
#   - CANDLE_DIR: a candle 0.11.0 checkout with candle-0.11.0-bench.diff applied, built with
#     `cargo build --release --features metal --example qwen --example quantized-qwen3`.
#   - MISTRALRS_DIR: a mistral.rs v0.9.5 checkout, built for Metal
#     (`cargo build --release --features metal --package mistralrs-cli`).
#   - In the Hugging Face cache: Qwen/Qwen3-0.6B (c1899de289a04d12100db370d81485cdf75e47ca) and
#     the Q4_K_M and Q8_0 files of unsloth/Qwen3-0.6B-GGUF (50968a4468ef4233ed78cd7c3de230dd1d61a56b).
#     Transmuter downloads onnx-community/Qwen3-0.6B-ONNX into ~/.cache/transmuter.
#   - LOCK (optional): a command prefix that holds a machine lock for each engine run, such as
#     "flock $HOME/mac-beam.lock".
#
# Usage: CANDLE_DIR=... MISTRALRS_DIR=... [ONLY="<step ids>"] bench/compare/run_mac.sh [out_dir]
# Then: uv run --script bench/compare/collect.py <out_dir> > bench/compare/results/mac_<chip>.json
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/results/logs}
mkdir -p "$out"
prompt=$here/prompt_rendered.txt
lock=${LOCK:-}
hub=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
snap=$hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
gguf=$hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b
export MISTRALRS_DIR

# The prompt as one argument, with its final newlines.
P="$(cat "$prompt"; echo .)"
P="${P%.}"

lockver() { grep "^  \"$1\": " mix.lock | sed -E "s/.*:$1, \"([^\"]+)\".*/\\1/"; }
{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "chip=$(sysctl -n machdep.cpu.brand_string)"
  echo "memory_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))"
  echo "macos=$(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "transmuter_commit=$(git rev-parse HEAD)"
  echo "elixir=$(elixir --short-version)"
  echo "otp=$(erl -noshell -eval 'io:format("~s", [erlang:system_info(otp_release)]), halt().')"
  echo "nx=$(lockver nx)"
  echo "emlx=$(lockver emlx)"
  echo "mlx_in_cache=$(ls "$HOME/Library/Caches/libmlx" | grep -o '^libmlx-[0-9.]*[0-9]' | sort -u | tr '\n' ' ')"
  echo "candle=$(git -C "$CANDLE_DIR" describe --tags) $(git -C "$CANDLE_DIR" rev-parse HEAD)"
  echo "mistralrs=$("$MISTRALRS_DIR/target/release/mistralrs" --version) $(git -C "$MISTRALRS_DIR" rev-parse HEAD)"
  echo "rustc=$(rustc --version)"
} > "$out/env.txt"

# step <id> <command...>: runs one engine under the lock, with the load average before it.
# ONLY (optional): a space-separated list of the step ids to run, such as "candle_f16".
step() {
  local id=$1
  shift
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $id "* ]]; then return; fi
  echo "== $id"
  echo "$id $(uptime)" >> "$out/uptime.txt"
  $lock "$@" > "$out/$id.log" 2>&1
}

for v in fp16 q4f16 q4; do
  for k in 1 8; do
    step "transmuter_${v}_k$k" env VARIANT=$v DECODE_STEPS=$k RUNS=3 \
      mix run "$here/transmuter_single.exs" "$prompt"
  done
done

# The qwen example reads model.safetensors from the current directory, so it runs in $snap.
step candle_f16 sh -c 'cd "$1" && shift && exec "$@"' sh "$snap" \
  "$CANDLE_DIR/target/release/examples/qwen" --model 3-0.6b --weight-path . --no-chat-template --prompt "$P" --dtype f16 --repeat-penalty 1.0 -n 256 --ignore-eos --runs 4

for q in Q4_K_M Q8_0; do
  step "candle_gguf_$q" "$CANDLE_DIR/target/release/examples/quantized-qwen3" \
    --model "$gguf/Qwen3-0.6B-$q.gguf" --tokenizer "$snap/tokenizer.json" --no-chat-template \
    --prompt "$P" --temperature 0 --repeat-penalty 1.0 -n 256 --ignore-eos --runs 4
done

step mistralrs_f16 "$here/mistralrs_single.sh" "$out/mistralrs_f16" "$prompt" -m "$snap" --dtype f16

for q in Q4_K_M Q8_0; do
  step "mistralrs_gguf_$q" "$here/mistralrs_single.sh" "$out/mistralrs_gguf_$q" "$prompt" \
    -m "$gguf" -f "Qwen3-0.6B-$q.gguf"
done
