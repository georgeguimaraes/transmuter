# Benchmarks against other engines

This guide compares Transmuter with vLLM, mistral.rs, candle and Bumblebee in three parts:

- The throughput of a server under load on a CUDA GPU.
- The decode speed of one stream on an Apple silicon GPU.
- The number of model architectures that each engine runs.

All engines ran Qwen3-0.6B. The scripts, the settings and the raw results are in [`bench/compare`](https://github.com/georgeguimaraes/transmuter/tree/main/bench/compare).

## Summary

- **Serving on CUDA:** vLLM is the fastest engine at each load. At saturation, Transmuter gives 76% of the throughput of vLLM with the contiguous KV cache of the current release, and 73% with the paged KV cache of PR #13.
- **One stream on a Mac:** with 4-bit weights, Transmuter decodes at 125.3 tokens/s, candle at 117.6 and mistral.rs at 121.1. With fp16 weights and `decode_steps: 8`, Transmuter is 12% slower than candle and 19% slower than mistral.rs. With the same weights, the time to the first token of Transmuter is 1 to 16 ms longer than in the other engines.
- **Breadth:** Transmuter runs 97 tested architecture families. Of these 97 families, candle has code for 37, Bumblebee for 25 and mistral.rs for 19.

## Serving on CUDA

![Output tokens per second against the request rate on an RTX 3060](assets/bench_cuda_throughput.svg)

Each engine served the same requests through an OpenAI-compatible HTTP API. One load generator, `vllm bench serve`, sent the requests to each engine:

- GPU: NVIDIA RTX 3060 12 GB, in a VM with 10 GB of RAM.
- Model: Qwen3-0.6B in fp16.
- Requests: 512 ShareGPT prompts (8 to 975 tokens, median 83 tokens). Each request generates exactly 256 tokens, with greedy selection.
- Load: Poisson arrivals at 4, 8 and 16 requests/s, and all requests at the start ("unlimited"). At most 64 requests are in flight.
- The prefix cache is off in all engines.
- A warm-up round ran before the measured rounds, so the results do not include the compilation.

| Engine | Running sequences | tok/s at 4 req/s | tok/s, unlimited | TTFT p50 at 4 req/s | TPOT p50 at 4 req/s |
|---|---|---|---|---|---|
| vLLM 0.34.0 | 64 | 1012 | 3584 | 28 ms | 6.4 ms |
| Transmuter, contiguous KV cache | 56 | 1005 | 2712 | 99 ms | 10.6 ms |
| Transmuter, paged KV cache (PR #13) | 64 | 1001 | 2620 | 113 ms | 12.9 ms |
| mistral.rs 0.9.5 | 32 | 1009 | 1462 (2140 at 16 req/s) | 33 ms | 7.0 ms |

TTFT is the time to the first token. TPOT is the time for each output token after the first token.

At 4 requests/s, all engines keep up with the load. The difference is in the latency: the time for each output token of Transmuter is 1.6 times (contiguous) to 2.0 times (paged) the time of vLLM. At saturation, the number of sequences that run together sets the throughput.

The contiguous KV cache holds 56 sequences of 1280 tokens on this GPU. With 60 sequences, the server does not start. The two KV caches of Transmuter give the same throughput within 4% at each load, and each value is from one run. The paged KV cache runs from the branch of PR #13, which does not have the changes of the current release.

mistral.rs ran with 32 sequences. With 64 sequences, its KV cache of 3 GiB (28,032 tokens) is too small for this workload, and it gave 814 tok/s at saturation. With its automatic KV cache size, mistral.rs refused all requests with HTTP 503 on this GPU.

### Engine settings

- Transmuter: `ContinuousBatching` with `decode_steps: 8`, a capacity of 1280 tokens, `compile_steps: true`, and EXLA. The server is `bench/compare/openai_server.exs`. The model is the ONNX fp16 export `onnx-community/Qwen3-0.6B-ONNX`.
- vLLM: `--dtype float16 --max-model-len 1280 --max-num-seqs 64 --gpu-memory-utilization 0.85`. The model is `Qwen/Qwen3-0.6B`.
- mistral.rs: `--dtype f16 --max-seqs 32 --kv-cache 3GiB`, with FlashInfer and CUDA graphs. The model is `Qwen/Qwen3-0.6B`.
- candle has no OpenAI-compatible server, so it is not in this part.

### Differences between the engines

- Kernels: vLLM uses FlashAttention 2, `torch.compile` and CUDA graphs. Transmuter runs a graph that XLA compiles. With the contiguous KV cache, EXLA runs the attention as the flash attention of cuDNN, with the length of each sequence. The paged branch uses the paged attention of cuDNN for decode.
- Fixed output length: `ContinuousBatching` has no `ignore_eos` option for each request. The Transmuter server starts with `min_new_tokens: 256`, which removes the eos tokens in each step.
- Streaming: Transmuter sends the 8 tokens of a decode loop together. So its inter-token latency is not comparable, and the table gives TPOT.
- Each value is from one run.

## One stream on Apple silicon

![Decode tokens per second on an Apple M2 Pro](assets/bench_mac_decode.svg)

Each engine generated 256 tokens from the same prompt of 134 tokens, with greedy selection and batch size 1:

- Machine: Apple M2 Pro, 16 GB.
- Transmuter: EMLX 0.6.0 on the GPU, with the `Generation` API.
- candle 0.11.0 on Metal, with its `qwen` and `quantized-qwen3` examples.
- mistral.rs 0.9.5 on Metal, with its HTTP server.
- vLLM has no Mac GPU support, so it is not in this part.
- Each value is the median of 3 runs after one warm-up run.
- All rows are from one sweep. The engines ran one after the other, never at the same time.

| Engine | Weights | TTFT | Decode |
|---|---|---|---|
| Transmuter, `decode_steps: 1` | ONNX fp16 | 79.1 ms | 71.3 tok/s |
| Transmuter, `decode_steps: 8` | ONNX fp16 | 76.6 ms | 79.1 tok/s |
| candle | safetensors as f16 | 72.7 ms | 90.0 tok/s |
| mistral.rs | safetensors as f16 | 65.4 ms | 97.5 tok/s |
| Transmuter, `decode_steps: 1` | ONNX q4f16 | 83.1 ms | 106.7 tok/s |
| Transmuter, `decode_steps: 8` | ONNX q4f16 | 81.7 ms | 125.3 tok/s |
| candle | GGUF Q4_K_M | 80.9 ms | 117.6 tok/s |
| mistral.rs | GGUF Q4_K_M | 67.6 ms | 121.1 tok/s |

Decode is the speed after the first token. It does not include the prefill.

The Mac was a desktop with other applications open. In this sweep, the load average was 2.6 to 2.9 for the Transmuter rows and 3.3 to 4.8 for the candle and mistral.rs rows. A second sweep ran right after this sweep, with a load average of 3.9 to 4.8 for the Transmuter rows and 3.2 to 3.6 for the other rows. Its decode values are within 3% for Transmuter and within 7% for candle. Two mistral.rs rows of the second sweep were slower: 87.6 tok/s for f16 and 69.5 tok/s for Q8_0. The values change with the load of the machine, so compare the rows of one sweep only. The second sweep is in `bench/compare/results/mac_m2_pro_repeat.json`.

The 4-bit formats are not the same. The q4f16 export keeps the embeddings and the tied `lm_head` in f16, so Transmuter reads 311 MB of f16 weights for each token. The GGUF Q4_K_M file stores them in 6 bits. The fp16 rows use the same weights in each engine.

`decode_steps: 8` runs 8 decode steps in one compiled loop, so the host starts fewer GPU programs. It gives 11% to 17% more speed in the rows of the table. See "Decode loops" in `Transmuter.Generation`.

## Model breadth

The table counts the architecture families that Transmuter tested, against ONNX Runtime or against a reference pipeline. A family counts for another engine when its source code has the architecture. Nobody ran the other engines on these checkpoints.

| Section | Families | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|
| Language models | 16 | 10 | 11 | 7 |
| Text encoders | 13 | 7 | 0 | 6 |
| Translation and summarization | 3 | 2 | 0 | 2 |
| Speech and audio | 11 | 1 | 0 | 1 |
| Vision | 28 | 8 | 0 | 5 |
| Vision-language | 19 | 7 | 8 | 1 |
| Image generation | 3 | 2 | 0 | 3 |
| Time series and video | 4 | 0 | 0 | 0 |
| All | 97 | 37 | 19 | 25 |

The tested speech, vision and image generation families are not ones that mistral.rs loads, but mistral.rs also loads other speech, diffusion and embedding models. The table has 25 families that are language models or vision language models with a language model decoder: the 16 language models and 9 of the 19 vision-language families. Of these 25 families, mistral.rs has 19.

This table starts from the models of Transmuter, so it does not show the families where the other engines are ahead. For example, candle and mistral.rs have Mistral, Mixtral, Gemma 2 and DeepSeek-V2, and Transmuter has not tested them. [`bench/compare/breadth.md`](https://github.com/georgeguimaraes/transmuter/blob/main/bench/compare/breadth.md) has the full table, each source, and the families that only the other engines have.

## Reproduce

- CUDA: `bench/compare/run_cuda.sh` runs one engine. Its header gives the command of each run. `bench/compare/summarize.py` writes `bench/compare/results/cuda_rtx3060.json`.
- Mac: `bench/compare/run_mac.sh` runs all engines. Then `bench/compare/collect.py` writes `bench/compare/results/mac_m2_pro.json`.
- `bench/compare/charts.py` draws the two charts of this guide from the result files.
