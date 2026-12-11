#!/bin/bash
# Serving benchmark of Transmuter against vLLM and mistral.rs on one CUDA GPU (RTX 3060 12 GB),
# with one load generator for all engines: `vllm bench serve` of vLLM 0.34.0, against the
# OpenAI-compatible /v1/completions endpoint of each engine, with streaming.
#
# Workload, the same for each engine: ShareGPT (ShareGPT_V3_unfiltered_cleaned_split.json),
# --seed 0, 512 prompts as raw text (no chat template), 256 output tokens with ignore_eos,
# temperature 0, at most CONCURRENCY (default 64) requests in flight, at the request rates RATES (default 4 8 16 inf).
# Each engine: Qwen3-0.6B fp16, at most SLOTS running sequences, a limit of 1280 tokens for each
# sequence (prompt and output), no prefix cache. The Qwen3 loader of mistral.rs 0.9.5 refuses
# --max-model-len, so mistral.rs runs without that limit. With its automatic KV cache size on this
# GPU, mistral.rs refuses each request ("Memory pressure prevented forward admission", HTTP 503),
# so it runs with --kv-cache 3GiB, as in the earlier runs. A warm-up round of 128 random prompts
# (--dataset-name random, 512 input and 256 output tokens) runs before the measured rounds.
#
# Each engine runs in one job: flock ~/gpu.lock, a systemd scope with MemoryMax=9G and
# MemorySwapMax=2G, and timeout -s KILL. The server and the load generator are in the same scope.
#
# Usage: run_cuda.sh <engine> [label]
#   engine: tm-main (TM_MAIN tree), tm-paged (TM_PAGED tree, kv_cache: :paged), vllm, mistralrs
#   label: the name of the run in OUT (default: the engine)
#   environment: RATES, CONCURRENCY, SLOTS (the most running sequences of each engine, default CONCURRENCY), CAPACITY (Transmuter, default 1280,
#   "none" to let the server choose), EXTRA_XLA_FLAGS, MALLOC_ARENA_MAX (Transmuter, default 2,
#   see "Host memory on CUDA" in guides/backends_and_performance.md), JOB_SECS (default 3600)
#
# Transmuter runs bench/compare/openai_server.exs with IGNORE_EOS=1, DECODE_STEPS=8 and
# DEVICE_MEMORY=11291066368. The contiguous cache of main holds 1280 rows for at most 56 slots
# on this GPU, so its run is: SLOTS=56 run_cuda.sh tm-main tm-main-56.
#
# The results are in OUT/<label>/<rate>.json (the --save-result --save-detailed file of
# `vllm bench serve`), with the logs of the server and of the job. To make results/cuda_rtx3060.json:
#   python3 bench/compare/summarize.py $OUT bench/compare/engines.json bench/compare/results/cuda_rtx3060.json
#
# The runs of results/cuda_rtx3060.json:
#   SLOTS=56 run_cuda.sh tm-main tm-main-56
#   run_cuda.sh tm-paged tm-paged-64
#   run_cuda.sh vllm vllm
#   run_cuda.sh mistralrs mistralrs
#   CONCURRENCY=16 RATES="4 inf" run_cuda.sh <engine> <engine>-c16   (tm-main-c16, tm-paged-c16, vllm-c16, mistralrs-c16)
#   SLOTS=64 CAPACITY=none run_cuda.sh tm-main tm-main-64-default
#   SLOTS=60 RATES=inf run_cuda.sh tm-main tm-main-60   (fails at the start: 60 slots of 1280 rows do not fit)
#   SLOTS=32 run_cuda.sh mistralrs mistralrs-32
#
# The two Transmuter trees (no git checkout on the GPU machine):
#   TM_MAIN: a copy of this branch, with deps and _build copied from a main tree that was compiled
#     with the precompiled xla 0.11.0 archive, then mix deps.get and mix compile (MIX_ENV=dev).
#   TM_PAGED: git archive origin/paged-kv (ab52a6d), with mix.exs (plus the bandit dependency),
#     mix.lock and bench/compare of this branch, deps and _build copied from a paged-kv tree, then
#     mix deps.get and mix compile with XLA_ARCHIVE_PATH set to the locally built xla 0.11.0 archive.
# vLLM runs from the uv cache: uv run --offline --with vllm==0.34.0. mistral.rs is a release build
# of 0.9.5 (cargo build --release -p mistralrs-cli --features cuda) at MRS_BIN.
set -u
TM_MAIN=${TM_MAIN:-$HOME/wt/bench-compare}
TM_PAGED=${TM_PAGED:-$HOME/wt/bench-compare-paged}
OUT=${OUT:-$HOME/wt/bench-compare-out}
SHAREGPT=${SHAREGPT:-$HOME/data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json}
MRS_BIN=${MRS_BIN:-$HOME/wt/candle-bench/mistralrs/target/release/mistralrs}
MRS_SNAPSHOT=${MRS_SNAPSHOT:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}
RATES=${RATES:-4 8 16 inf}
CONCURRENCY=${CONCURRENCY:-64}
SLOTS=${SLOTS:-$CONCURRENCY}
MAX_LEN=1280
PORT=8041
VLLM=(uv run --offline --managed-python --python 3.12 --with vllm==0.34.0 --with aiohttp)

source ~/wt/env.sh
export XDG_RUNTIME_DIR=/run/user/$(id -u) HF_HUB_OFFLINE=1

if [ "$1" != _job ]; then
  engine=$1 label=${2:-$1} dir=$OUT/${2:-$1}
  mkdir -p $dir
  {
    echo "JOB $engine $label $(date -Is) rates: $RATES"
    flock ~/gpu.lock systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=2G \
      timeout -s KILL ${JOB_SECS:-3600} setsid bash $0 _job $engine $label < /dev/null
    echo "JOB_EXIT $? $(date -Is)"
  } > $dir/job.log 2>&1
  exit
fi

# Inside the job: $1 is _job.
engine=$2; label=$3; dir=$OUT/$label

case $engine in
  tm-main | tm-paged)
    tree=$TM_MAIN
    export XLA_TARGET=cuda12 MIX_ENV=dev NVIDIA_TF32_OVERRIDE=0 ELIXIR_ERL_OPTIONS="+sssdcpu 2048"
    export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_backend_extra_options=-nvptx-prec-divf32=2 ${EXTRA_XLA_FLAGS:-}"
    export PORT MODEL=Qwen/Qwen3-0.6B VARIANT=fp16 SLOTS MAX_NEW=256 IGNORE_EOS=1
    export DECODE_STEPS=8 DEVICE_MEMORY=11291066368 MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
    if [ "${CAPACITY:-1280}" = none ]; then unset CAPACITY; else export CAPACITY=${CAPACITY:-1280}; fi
    if [ $engine = tm-paged ]; then
      tree=$TM_PAGED KV_CACHE=paged
      export KV_CACHE XLA_ARCHIVE_PATH=$HOME/.cache/xla/0.11.0/build/xla_extension-0.11.0-x86_64-linux-gnu-cuda12.tar.gz
    fi
    cd $tree
    echo "tree $tree, xla $(cat deps/exla/cache/xla_snapshot.txt), XLA_FLAGS=$XLA_FLAGS"
    env | grep -E '^(SLOTS|CAPACITY|KV_CACHE|DECODE_STEPS|DEVICE_MEMORY|IGNORE_EOS|MAX_NEW|VARIANT|MALLOC_ARENA_MAX)='
    setsid mix run bench/compare/openai_server.exs > $dir/server.log 2>&1 &
    ready_secs=1500 ;;
  vllm)
    cd $OUT
    setsid "${VLLM[@]}" vllm serve Qwen/Qwen3-0.6B --port $PORT --dtype float16 --max-model-len $MAX_LEN \
      --max-num-seqs $SLOTS --gpu-memory-utilization 0.85 --no-enable-prefix-caching > $dir/server.log 2>&1 &
    ready_secs=900 ;;
  mistralrs)
    setsid $MRS_BIN serve -p $PORT -m $MRS_SNAPSHOT --dtype f16 --max-seqs $SLOTS --kv-cache 3GiB \
      --prefix-cache-n 0 --no-ui > $dir/server.log 2>&1 &
    ready_secs=900 ;;
esac
server=$!
trap 'kill -TERM -- -$server 2> /dev/null; sleep 10; kill -KILL -- -$server 2> /dev/null' EXIT

start=$(date +%s)
until curl -sf http://127.0.0.1:$PORT/v1/models > $dir/models.json 2> /dev/null; do
  if ! kill -0 $server 2> /dev/null || [ $(($(date +%s) - start)) -gt $ready_secs ]; then
    echo "SERVER_FAILED after $(($(date +%s) - start)) s"; tail -30 $dir/server.log; exit 3
  fi
  sleep 2
done
served=$(python3 -c "import json; print(json.load(open('$dir/models.json'))['data'][0]['id'])")
echo "READY after $(($(date +%s) - start)) s, served model $served"
rss() { ps -eo pgid=,rss= | awk -v g=$server '$1 == g {s += $2} END {printf "%.0f MiB", s / 1024}'; }
smi() { nvidia-smi --query-gpu=memory.used --format=csv,noheader; }
cgroup=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
peak() { awk '{printf "%.0f MiB", $1 / 1048576}' $cgroup/memory.peak; }
echo "AFTER_START server RSS $(rss), GPU memory $(smi)"

bench=("${VLLM[@]}" vllm bench serve --backend openai --base-url http://127.0.0.1:$PORT
  --endpoint /v1/completions --model Qwen/Qwen3-0.6B --tokenizer Qwen/Qwen3-0.6B
  --served-model-name "$served" --temperature 0 --ignore-eos --max-concurrency $CONCURRENCY --disable-tqdm)

"${bench[@]}" --dataset-name random --random-input-len 512 --random-output-len 256 \
  --num-prompts 128 --request-rate inf --seed 1 > $dir/warmup.log 2>&1
echo "WARMUP exit $? $(grep -E 'Successful|Failed requests|Output token throughput' $dir/warmup.log | tr -s ' ' | tr '\n' ' ')"

for rate in $RATES; do
  "${bench[@]}" --dataset-name sharegpt --dataset-path $SHAREGPT --num-prompts 512 \
    --sharegpt-output-len 256 --seed 0 --request-rate $rate \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
    --save-result --save-detailed --result-dir $dir --result-filename $rate.json > $dir/rate_$rate.log 2>&1
  echo "RATE $rate exit $? server RSS $(rss), scope peak $(peak), GPU memory $(smi): $(grep -E 'Successful|Failed requests|Output token throughput' $dir/rate_$rate.log | tr -s ' ' | tr '\n' ' ')"
  kill -0 $server 2> /dev/null || { echo "SERVER_DIED"; tail -30 $dir/server.log; exit 4; }
done

[ $engine = vllm ] && curl -s http://127.0.0.1:$PORT/metrics | grep -E '^vllm:prefix_cache_(hits|queries)_total' > $dir/prefix_cache.txt
[ $engine = mistralrs ] && grep -o 'Prefix cache hitrate [0-9.]*%' $dir/server.log | sort | uniq -c > $dir/prefix_cache.txt
echo "DONE $(date -Is)"
