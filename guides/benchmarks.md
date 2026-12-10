# Benchmarks against other engines

This guide compares Transmuter with vLLM, mistral.rs, candle and Bumblebee in three parts:

- The throughput of a server under load on a CUDA GPU.
- The decode speed of one stream on an Apple silicon GPU.
- The number of model architectures that each engine runs.

All engines ran Qwen3-0.6B. The scripts, the settings and the raw results are in [`bench/compare`](https://github.com/georgeguimaraes/transmuter/tree/main/bench/compare).

## Summary

- **Serving on CUDA:** vLLM is the fastest engine at each load. With the paged KV cache of PR #13, Transmuter gives 73% of the throughput of vLLM at saturation. With the contiguous KV cache of the current release, it gives 34%, because only 28 sequences of 1280 tokens fit in the GPU memory.
- **One stream on a Mac:** with 4-bit weights, Transmuter decodes at 111.9 tokens/s, candle at 100.3 and mistral.rs at 109.5. With fp16 weights, Transmuter is 7% slower than candle and 16% slower than mistral.rs. The time to the first token of Transmuter is 12 to 34 ms longer.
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
| Transmuter, paged KV cache (PR #13) | 64 | 1001 | 2620 | 113 ms | 12.9 ms |
| mistral.rs 0.9.5 | 32 | 1009 | 1462 (2140 at 16 req/s) | 33 ms | 7.0 ms |
| Transmuter, contiguous KV cache | 28 | 985 | 1216 | 180 ms | 21.2 ms |

TTFT is the time to the first token. TPOT is the time for each output token after the first token.

At 4 requests/s, all engines keep up with the load. The difference is in the latency: the decode step of Transmuter takes 2.0 times (paged) to 3.3 times (contiguous) as long as the decode step of vLLM. At saturation, the number of sequences that run together sets the throughput. The paged KV cache lets Transmuter run 64 sequences, and it gives 2.15 times the throughput of the contiguous cache.

mistral.rs ran with 32 sequences. With 64 sequences, its KV cache of 3 GiB (28,032 tokens) is too small for this workload, and it gave 814 tok/s at saturation. With its automatic KV cache size, mistral.rs refused all requests with HTTP 503 on this GPU.

### Engine settings

- Transmuter: `ContinuousBatching` with `decode_steps: 8`, a capacity of 1280 tokens, and EXLA. The server is `bench/compare/openai_server.exs`. The model is the ONNX fp16 export `onnx-community/Qwen3-0.6B-ONNX`.
- vLLM: `--dtype float16 --max-model-len 1280 --max-num-seqs 64 --gpu-memory-utilization 0.85`. The model is `Qwen/Qwen3-0.6B`.
- mistral.rs: `--dtype f16 --max-seqs 32 --kv-cache 3GiB`, with FlashInfer and CUDA graphs. The model is `Qwen/Qwen3-0.6B`.
- candle has no OpenAI-compatible server, so it is not in this part.

### Differences between the engines

- Kernels: vLLM uses FlashAttention 2, `torch.compile` and CUDA graphs. Transmuter runs a graph that XLA compiles, and the paged branch uses the paged attention of cuDNN for decode.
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
| Transmuter, `decode_steps: 1` | ONNX fp16 | 94.7 ms | 63.7 tok/s |
| Transmuter, `decode_steps: 8` | ONNX fp16 | 94.0 ms | 72.6 tok/s |
| candle | safetensors as f16 | 81.6 ms | 78.0 tok/s |
| mistral.rs | safetensors as f16 | 70.1 ms | 86.9 tok/s |
| Transmuter, `decode_steps: 1` | ONNX q4f16 | 106.7 ms | 95.0 tok/s |
| Transmuter, `decode_steps: 8` | ONNX q4f16 | 107.0 ms | 111.9 tok/s |
| candle | GGUF Q4_K_M | 88.1 ms | 100.3 tok/s |
| mistral.rs | GGUF Q4_K_M | 72.8 ms | 109.5 tok/s |

Decode is the speed after the first token. It does not include the prefill.

The Mac was a desktop in use during the sweep, and other applications used the GPU too. An earlier sweep with less load gave higher values for all engines: 84.5 tok/s for Transmuter fp16 with `decode_steps: 8`, 93.8 for candle and 95.7 for mistral.rs, and 131.9 tok/s for candle and 132.6 for mistral.rs with Q4_K_M. That sweep has no 4-bit value of Transmuter with `decode_steps: 8`. Compare the rows of one sweep only. The earlier sweep is in `bench/compare/results/mac_m2_pro_first_sweep.json`.

The 4-bit formats are not the same. The q4f16 export keeps the embeddings and the tied `lm_head` in f16, so Transmuter reads 311 MB of f16 weights for each token. The GGUF Q4_K_M file stores them in 6 bits. The fp16 rows use the same weights in each engine.

`decode_steps: 8` runs 8 decode steps in one compiled loop, so the host starts fewer GPU programs. It gives 14% to 18% more speed in these runs. See "Decode loops" in `Transmuter.Generation`.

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
