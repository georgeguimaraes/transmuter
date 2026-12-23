# Performance with Transmuter and vLLM

For a chat application, measure how long users wait for the first token. For a batch job, measure how many output tokens the engine generates per second. A server can keep up with incoming requests and still take longer to start each reply.

We used one NVIDIA RTX 3060 with 12 GB of memory. We ran each HTTP configuration once and each reranking configuration twice. The streaming, offline and MiniLM tests include results from experimental builds. These builds contain changes that are not in the release. Use these measurements to choose what to test in your application. The sample is too small to rank the engines across workloads or hardware.

## Serving chat requests over HTTP

At four requests per second, both servers delivered about 1,000 output tokens per second. The median wait for the first token was 99 ms with Transmuter and 28 ms with vLLM.

After warmup, the client sent 512 ShareGPT prompts to each server at each load. Both servers ran Qwen3-0.6B in FP16 and generated 256 tokens per request. The client allowed up to 64 requests in flight. Both servers completed all 512 requests at each load.

| Request rate | Transmuter tokens/s | vLLM tokens/s | Transmuter first token | vLLM first token |
| --- | ---: | ---: | ---: | ---: |
| 4/s | 1,005 | 1,012 | 99 ms | 28 ms |
| 8/s | 1,965 | 1,987 | 110 ms | 40 ms |
| 16/s | 2,621 | 3,098 | 695 ms | 83 ms |
| Continuous load | 2,712 | 3,584 | 576 ms | 260 ms |

The rates count output tokens across all requests. The last two columns show the median wait for the first token. In the last row, the client kept up to 64 requests in flight without a delay between submissions.

At four requests per second, the client requested only 1,024 output tokens per second. The similar rates show that both engines kept up. The last row shows how much each server delivered when the client always had work ready.

The median hides some long waits. Under continuous load, 99% of requests received their first token within 5.39 seconds with Transmuter and 0.92 seconds with vLLM.

### What affected the results

- Transmuter used EXLA and a contiguous cache for keys and values. We used 56 slots for Transmuter and 64 for vLLM 0.34.0. With 64 slots, Transmuter had room for only 640 tokens per request. The prompt and reply exceeded that limit for 117 requests, so the server rejected them. We excluded that run because it covered only the shorter prompts.
- With the same limit of 16 active requests, Transmuter delivered 1,724 tokens/s and vLLM delivered 1,992 tokens/s under continuous load.
- Transmuter sent up to eight tokens together. The time between network messages depends on how the server groups tokens.
- Both servers used greedy decoding with prefix caching off. The measurements exclude compilation and warmup.

The [recorded HTTP results](https://github.com/georgeguimaraes/transmuter/blob/ea14c1153de5d16cae2e77a0013a4453e1e938fb/bench/compare/results/cuda_rtx3060.json) include the versions, settings and latency distributions. The [benchmark guide](benchmarks.md#serving-on-cuda) describes the model exports and the test scripts.

## Streaming with four clients

We tested GPT-2 in FP32 on the same RTX 3060. Each client submitted its next prompt when the previous reply finished. We used the same input token IDs for both engines. The clients called the engines directly. We measured the time until the client received the first nonempty text.

| Output tokens per client per reply | Experimental Transmuter tokens/s | vLLM tokens/s | Transmuter first text | vLLM first text |
| --- | ---: | ---: | ---: | ---: |
| 64 for each client | 1,195 | 1,775 | 19 ms | 18 ms |
| 8, 16, 32 and 64 | 503 | 855 | 31 ms | 10 ms |

Each case had one warmup pass and four measured passes of 32 requests. The table shows median throughput across passes and median time to first text across requests. Both engines returned the same text for all 256 measured requests.

Transmuter used Xenova/gpt2 with four slots and `compile_steps: true`. Startup took 138 seconds. No model segment compiled during the requests. We used an earlier vLLM 0.34.0 run with openai-community/gpt2. Both engines used greedy decoding with prefix caching off.

The client with the longest replies kept working after the other clients finished. This left fewer requests to process together. With mixed reply lengths, the median completion time was 132 ms for Transmuter and 62 ms for vLLM.

## Offline generation with experimental changes

These trials used a local Transmuter build with experimental changes to attention, batching and cache storage. These rates apply only to the experimental build.

Both engines received the same token IDs for each model. All 64 prompts were available in advance. We grouped them by length into four batches of 16. Each prompt contained 64, 96, 128 or 192 tokens. Each reply contained 32 tokens.

| Model | Precision | Transmuter tokens/s | vLLM tokens/s |
| --- | --- | ---: | ---: |
| GPT-2 | FP16 | 6,593 | 5,900 |
| Qwen2.5-0.5B | BF16 | 2,369 | 2,213 |
| Qwen3-0.6B | BF16 | 1,772 | 1,782 |

After warmup, each engine ran three passes. The table shows the combined rate for the last two passes. They include prompt processing and generation. They exclude tokenization, HTTP, model loading and compilation. A live server must decide how long to wait for more requests before it can group them.

Precision also affected the text. In Transmuter, changing only the GPT-2 cache from FP32 to FP16 raised throughput from 5,860 to 6,593 tokens/s. Nine of 64 replies changed.

We also checked whether each engine repeated its replies with the same settings. For the 64 grouped GPT-2 prompts, vLLM changed 10 replies between the first two passes in BF16 and one in FP16. Transmuter repeated all 64 replies at both precisions. These counts measure repeatability. Check the quality of the replies separately.

## Concurrent MiniLM requests

Four callers can keep at most four requests in flight when each caller waits for a reply. A server that pads every batch to 16 rows then spends most of its work on padding.

We tested all-MiniLM-L6-v2 for embeddings and MS MARCO MiniLM L6 v2 for classification. Each classification request scored one query and document pair. Each client called the engine directly. The table gives requests per second across two runs in opposite order. The timer included tokenization and conversion of the results to host values. It excluded HTTP, startup and warmup.

| Task | Callers | Transmuter at [9647ed5](https://github.com/georgeguimaraes/transmuter/commit/9647ed5) | Experimental Transmuter | vLLM 0.34.0 |
| --- | ---: | ---: | ---: | ---: |
| Embedding | 4 | 568 | 1,301 | 795 |
| Embedding | 16 | 2,878 | 5,228 | 2,088 |
| Classification | 4 | 744 | 1,328 | 678 |
| Classification | 16 | 3,917 | 4,639 | 2,090 |

Both engines used FP32 and accepted up to 32 tokens per input. Transmuter used a 1 ms batch timeout. The baseline used 16 rows of 32 tokens. The experimental build selected 4, 8 or 16 rows. It could also use 16 tokens for embeddings or 24 for classification. These extra shapes cost compilation time.

With four embedding callers, the experimental build reached 1,282 requests/s at a fixed length of 32 tokens. Adding the shorter length raised that rate by only 1.5%. With 16 callers, the same change raised throughput from 3,894 to 5,228 requests/s. Test both the number of callers and the mix of input lengths you expect in production.

## Reranking short documents

One caller asked MS MARCO MiniLM L6 v2 to rank 1, 3, 5, 8, 12 or 16 documents per request. Both engines used FP32 and a limit of 32 tokens per query and document pair. Each run covered 600 calls after warmup. The timer included tokenization, scoring and sorting.

| Configuration | Mean documents/s |
| --- | ---: |
| Transmuter at [9647ed5](https://github.com/georgeguimaraes/transmuter/commit/9647ed5), fixed batch of 16 | 1,519 |
| Experimental Transmuter, fixed batch of 16 | 1,873 |
| Experimental Transmuter, batches of 1, 4, 8 or 16 | 2,467 |
| vLLM 0.34.0 | 993 |

The experimental build selected the smallest batch that fit each request. This reduced the work on padding for short lists. For 16 documents, the two experimental configurations took about 4 ms per call. Both engines returned the same document order.

Preparing four batch sizes added about two seconds to startup. At these rates, it would take about 2,000 to 2,500 calls to recover that cost. This estimate applies to one caller with this mix of request sizes.

## Measure your workload

1. Select prompts and reply lengths that represent your traffic.
2. Use the same prompts, precision, decoding settings and concurrency limits for both engines.
3. Measure the first request separately to include startup costs.
4. Repeat the test after warmup at your usual request rate and under continuous load.
5. Record the median and the 99th percentile of the time to the first token.
6. Count failed requests.
7. Check output quality on the same examples.

Use the [CUDA benchmark script](https://github.com/georgeguimaraes/transmuter/blob/ea14c1153de5d16cae2e77a0013a4453e1e938fb/bench/compare/run_cuda.sh) to reproduce the HTTP workload. See [Backends and performance](backends_and_performance.md) for memory settings and batch sizes.
