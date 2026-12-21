# Backends and performance

This guide explains the available Nx backends, how to choose a compute type, and how to manage memory.

## Choosing a backend

Pass the `:backend` option to `Transmuter.load!/2` to move the model weights to the backend on load:

```elixir
model = Transmuter.load!(source, backend: EMLX.Backend)
```

Pass `compiler:` to `Transmuter.compile/3` to compile with that backend.

### EMLX

EMLX runs on Apple silicon (M-series). It uses the Metal GPU, or the CPU with `device: :cpu`. Add it to your dependencies:

```elixir
{:emlx, "~> 0.6"}
```

Use EMLX for:
- Apple silicon Macs
- Models with `MatMulNBits` (4-bit or 8-bit quantized weights), which EMLX keeps packed on the GPU for fast matmul

Set the device explicitly when needed:

```elixir
model = Transmuter.load!(source, backend: {EMLX.Backend, device: :gpu})
run = Transmuter.compile(model, inputs, compiler: EMLX, device: :gpu)
```

On EMLX, the normalization and attention operators run as the fused kernels of `EMLX.Fast`. This applies when EMLX compiles the model and when the model runs eagerly on `EMLX.Backend`:

- `RMSNormalization`, `SimplifiedLayerNormalization`, `SkipSimplifiedLayerNormalization`, `LayerNormalization`, `SkipLayerNormalization` and `EmbedLayerNormalization` use one normalization kernel.
- `Attention`, `GroupQueryAttention`, `MultiHeadAttention` and the `com.microsoft` `Attention` use one attention kernel. Attention with a softcap keeps the Nx operations, because the kernel has no softcap.

In a decode step, the attention kernel does not read the keys and values after the key length of each row, when the KV buffers have less than 1024 rows on an M2 Pro. So the step reads the live rows and not the whole buffers. From 1024 rows, MLX runs a two-pass kernel that reads all keys and values and skips only the computation of the free rows. For Qwen3-0.6B fp16 with 8 rows of about 200 tokens on an M2 Pro, a decode step takes 24.8 ms at 512 rows, 27.8 ms at 1024 rows and 30.8 ms at 2048 rows.

The fused kernels change the last bits of the results. On an Apple silicon GPU, the fused normalization makes a decode step of Qwen3-0.6B q4 about 0.6 ms faster, and the fused attention makes it 1.3 ms faster again (12.7 ms to 11.4 ms). The vision encoder of Ministral 3 3B takes 298 ms instead of 364 ms for a 448x448 image.

Many exports write RMSNorm, LayerNorm and the attention core as separate operators, such as `Pow`, `ReduceMean`, `Sqrt`, `Softmax` and `MatMul`. When the model loads, `Transmuter.Fusion` replaces these subgraphs with `SimplifiedLayerNormalization`, `LayerNormalization` and an attention operator. These operators then also use the fused kernels. A subgraph changes only when the replacement computes the same function. The load option `fuse: false` keeps the graph as it is. On an Apple silicon GPU:

- The decode step of SmolLM2 135M q4 (onnx-community export) takes 7.8 ms instead of 8.6 ms.
- all-MiniLM-L6-v2 embeds 128 tokens in 2.34 ms instead of 2.57 ms, and a batch of 8 in 9.15 ms instead of 10.0 ms.
- bert-base-uncased embeds 128 tokens in 10.5 ms instead of 11.5 ms, and a batch of 8 in 58.4 ms instead of 64.2 ms.

EMLX runs the calls of all processes without an `EMLX.CommandQueue` on one worker thread, one after the other. So a started serving (see `Transmuter.Serving`) and a `Transmuter.ContinuousBatching` server each run on a queue of their own, on the device of their EMLX compiler. The GPU then runs their calls side by side. On an M2 Pro, a ContinuousBatching server of SmolLM2-360M q4 with 8 busy rows makes 353 tokens/s. A started bge-small-en-v1.5 serving gets one embedding call each 50 ms at the same time:

| | p50 | p95 | tokens/s |
|---|---|---|---|
| One worker for both | 33.0 ms | 44.0 ms | 328 |
| A queue for each | 8.1 ms | 10.1 ms | 352 |

When the GPU has no other work, an embedding call takes 4.7 ms.

### 4-bit and 8-bit weights on the EMLX CPU and on other backends

On the GPU, `Transmuter.EMLX` keeps the `MatMulNBits` weights packed, and `mx::quantized_matmul` reads them. On the CPU (`device: :cpu`), MLX runs `mx::quantized_matmul` on one thread. So on the CPU, `Transmuter.EMLX` dequantizes these weights once, when the model loads, and each matmul runs in the BLAS of the CPU (OpenBLAS on Linux, Accelerate on macOS) on all cores.

Every other backend, such as EXLA on the CPU or on CUDA, does the same: a model loaded with a `:backend` dequantizes each `MatMulNBits` weight once, on the device, when the model loads. The weight becomes an `{N, K}` float tensor in the `:compute_type` of the load, or else in the type of the scales (f32 in a q4 export, f16 in a q4f16 export), with the math of the graph, so the outputs are the same as the dequantize in the graph. A model loaded without a backend dequantizes the weights in the graph on each call. See the EXLA section below for the memory and the speed of both.

The float weights take the memory of an fp32 export: 8 times the memory of the 4-bit weights, about 4 bytes per weight. The 106M `MatMulNBits` weights of SmolLM2 135M take about 425 MB instead of about 66 MB. The 85M weights of the SmolVLM 256M vision encoder take about 340 MB instead of about 53 MB. A 4B q4 model needs about 16 GB. With `compute_type: :f16` or `:bf16`, these weights and the other f32 params take 2 bytes per weight, the memory of an fp16 export: on EXLA CUDA, Qwen3-1.7B q4 takes 3.45 GB instead of 6.9 GB. Phi-4-mini q4 then takes 8.05 GB. A q4 export thus saves only download size on these backends. When memory is the limit, use the q8 export (`model_quantized.onnx`). Its `MatMulInteger` weights stay 8-bit integers.

On a Linux runner with 4 vCPUs and OpenBLAS (packed weights against float weights):

| Work | Packed | Float |
| --- | --- | --- |
| SmolLM2 135M q4, one decode step | 109.7 ms | 75.2 ms |
| SmolLM2 135M q4, prompt and first token | 3435 ms | 600 ms |
| SmolVLM 256M q4 vision encoder, one 512x512 tile | 57.5 s | 3.8 s |
| SmolVLM 256M q4 vision encoder, 13 tiles | not measured | 40.9 s |
| Peak memory, SmolLM2 135M q4 (two servings) | 881 MB | 1279 MB |
| Peak memory, SmolVLM 256M q4 vision encoder | 423 MB | 716 MB |

`bench/q4_matmul.exs` times the 210 `MatMulNBits` weights of SmolLM2 135M alone, eagerly. On an Apple M2 Pro CPU with Accelerate, packed weights take 33.3 ms for 1 row, 998 ms for 64 rows and 16647 ms for 1024 rows. Float weights take 26.3 ms, 46.1 ms and 382 ms. The quantized matmul uses one core on macOS too, so the rule does not depend on the operating system. With f16 weights (the scales of a q4f16 export), packed weights take 42.7 ms for 1 row and 1532 ms for 64 rows, and float weights take 56.4 ms and 85.0 ms.

### EXLA

EXLA uses XLA and runs on NVIDIA GPUs (CUDA) or on the CPU. Add it to your dependencies:

```elixir
{:exla, "~> 1.1"}
```

Use EXLA for:
- NVIDIA GPU servers
- CPU-only deployments

```elixir
# CUDA
model = Transmuter.load!(source, backend: {EXLA.Backend, client: :cuda})
run = Transmuter.compile(model, inputs, compiler: EXLA, client: :cuda)

# CPU
model = Transmuter.load!(source, backend: {EXLA.Backend, client: :host})
run = Transmuter.compile(model, inputs, compiler: EXLA, client: :host)
```

On NVIDIA GPUs of the Ampere generation and later, XLA computes the f32 matrix products in TF32 by default. TF32 keeps 10 bits of the mantissa, so the results differ from ONNX Runtime by about 1e-3. Also, XLA compiles the f32 division on the GPU as `div.full`, which can differ from the correctly rounded result by up to 2 units in the last place. For f32 precision, set these environment variables before the BEAM starts:

```bash
NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_backend_extra_options=-nvptx-prec-divf32=2"
```

The last option makes the f32 division correctly rounded. A small error of a division can change a result: Grounding DINO marks a box as valid when `(index + 0.5) / size` is above 0.01 and below 0.99, and on its 50x50 level the border cells are exactly 0.01 and 0.99. With `div.full`, 97 boxes on the border become valid, `TopK` selects 56 other boxes of the 900, and the Grounding DINO test fails. On an RTX 3060, the division option did not make the tests slower. Without the first two settings, 15 tests that compare with reference values fail. `System.put_env/2` in a running BEAM does not set these options, also when it runs before EXLA starts.

XLA also changes some divisions to a multiplication by the reciprocal, which can differ from the division by 1 unit in the last place. On every device, XLA does this for a division by a constant. On the CPU, XLA also does this for a division by a broadcast value, such as the `size` of Grounding DINO. The fast math options of the CPU do not stop it, and `--xla_disable_hlo_passes=algsimp` stops it only with all other algebraic simplifications of XLA. So with EXLA on the CPU, Grounding DINO gets the same 97 valid boxes as with `div.full`, and the score of one box of its test is 0.7166 instead of 0.7223.

A model loaded with `backend: {EXLA.Backend, client: :cuda}` dequantizes its `MatMulNBits` weights once, when it loads (see the section above). The graph of a model loaded without a backend unpacks the weights on each call, and XLA then holds f32 copies of them as temporary buffers. Qwen3-1.7B q4 (`onnx-community/Qwen3-1.7B-ONNX`) on an RTX 3060, with a prompt of 128 tokens and greedy decoding, both runs with the same text:

| Weights | Weights on the device | Temporary buffers of XLA | Prefill of 128 tokens | Decode step |
| --- | --- | --- | --- | --- |
| Dequantized in the graph (no backend at load) | 2.0 GiB | 3.1 to 3.5 GiB | 119 ms | 40.7 ms |
| Dequantized at load | 6.4 GiB | 4 to 14 MiB | 100 ms | 26.4 ms |

The load takes 4.6 s instead of 2.0 s, and the peak allocation of EXLA during the load is 7.7 GB.

#### GPU memory for continuous batching

Start with the EXLA defaults. The CUDA client reserves 90% of GPU memory when it starts (`preallocate: true`, `memory_fraction: 0.9`). On a dedicated GPU, a larger pool can help if the KV cache leaves too little room for temporary buffers during prefill.

For example, on a 12 GB RTX 3060, we used a 92% pool for Qwen3-0.6B in FP16 with XLA 0.12. All 64 slots processed 1,024 prompt tokens and generated 256 tokens each. This run also used smaller prefill steps. We did not measure the minimum fraction.

To use the same pool size, set the CUDA client options in `config/runtime.exs` before the client starts. Keep the entries for any other clients that your application uses.

```elixir
import Config

config :exla, :clients,
  cuda: [platform: :cuda, preallocate: true, memory_fraction: 0.92],
  host: [platform: :host]
```

Restart the application after you change the settings. The pool applies to all models that use this CUDA client. The `:device_memory` option of `Transmuter.ContinuousBatching` sets the server budget in bytes. Increasing that budget does not enlarge the EXLA pool.

On a shared GPU, leave room for other processes. Reduce `:slots` to use less cache memory per server. Set `preallocate: false` to let the pool grow on demand up to its limit.

#### Persistent compilation cache with EXLA

EXLA can load compiled programs from disk when you restart the VM. Set `:cache` in `:defn_options` to a file prefix in a private directory.

```elixir
cache = Path.expand("~/.cache/transmuter/exla/host/model")

Transmuter.Text.text_embedding({:hf, "Xenova/all-MiniLM-L6-v2"},
  backend: {EXLA.Backend, client: :host},
  defn_options: [compiler: EXLA, client: :host, cache: cache],
  compile: [batch_size: 1, sequence_length: [16, 64, 128]]
)
```

The first run saves each compiled graph segment in a separate file. Use the same prefix on the next start. A new input shape can require another compilation. Each start still loads the model weights.

Load only cache files that you trust. Use a separate directory for each backend version and device type. For CUDA, change both `:host` entries to `:cuda` and the directory to `cuda`. EMLX does not accept this option.

To measure the effect, run this command twice from the Transmuter repository. Start with a new file prefix.

```sh
MIX_ENV=test TRANSMUTER_TEST_BACKEND=exla TRANSMUTER_TEST_DEVICE=cpu mix run bench/startup_cache.exs ~/.cache/transmuter/exla/host/bench
```

Check `segments` for misses on the first run and hits on the second. Compare the sum of `init_ms` and `first_ms`. Some work can move from initialization to the first call. The benchmark reports the model load time separately in `model_ms`. If the output digests differ, check the numerical difference. Separate CUDA compilations can round values differently.

#### Host memory on CUDA

On CUDA, each compiled function that stays alive keeps about 19 MiB of host memory in XLA and in the CUDA driver. No option of XLA frees most of this memory. A `Transmuter.ContinuousBatching` server with `compile_steps: true` keeps one compiled function for each shape of step (see "Compiles" in `Transmuter.ContinuousBatching`), so its host memory grows with the number of shapes. Also, glibc keeps the memory that the compiles free in many arenas, so the RSS grows more than the live memory. Two settings decrease the RSS:

- `--xla_gpu_enable_command_buffer=` in `XLA_FLAGS` stops the CUDA graphs of XLA. In a short test, the decode speed did not change.
- `MALLOC_ARENA_MAX=2` limits the number of glibc arenas. The compiles take 24% to 49% more time.

```bash
MALLOC_ARENA_MAX=2 NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_backend_extra_options=-nvptx-prec-divf32=2 --xla_gpu_enable_command_buffer="
```

The table shows the RSS after `compile_steps: true` for SmolLM2-135M with 2 slots, on an RTX 3060 with EXLA 1.1.0. Each value is from one run. Three runs with the default settings at a capacity of 1024 rows gave 4990 MiB to 5195 MiB.

| Setting | Capacity 1024 (132 compiles): RSS, compile time | Capacity 4096 (252 compiles): RSS, compile time |
| --- | --- | --- |
| Default | 5195 MiB, 52.9 s | 7339 MiB, 83.2 s |
| `--xla_gpu_enable_command_buffer=` | 4736 MiB, 42.4 s | not measured |
| `MALLOC_ARENA_MAX=2` | 3568 MiB, 65.4 s | 5220 MiB, 123.9 s |
| Both | 3222 MiB, 65.7 s | 4818 MiB, 120.9 s |

### Nx.BinaryBackend (CPU, no compilation)

`Nx.BinaryBackend` runs computations in Elixir on the CPU. It has no compilation step. Use it for testing and for models that are too small to benefit from a GPU.

```elixir
model = Transmuter.load!(source)  # params stay on Nx.BinaryBackend by default
outputs = Transmuter.run(model, model.params, inputs)
```

## Compute types

By default, Transmuter runs half-precision exports (`model_fp16.onnx` or `model_bf16.onnx`) in native f16 or bf16. The weights use half the memory of an fp32 export.

With `compute_type: :f32`, Transmuter converts the f16 and bf16 weights to f32 when the model loads. ONNX Runtime on the CPU also computes half-precision graphs in f32, so the results match. The f32 weights use as much memory as an fp32 export:

```elixir
model = Transmuter.load!(source, compute_type: :f32)
```

In native f16, precision-sensitive operators (sums, normalizations, softmax, attention scores) compute in f32. On EMLX, the fused kernels of the normalizations and of attention take the f16 or bf16 values and accumulate in f32. Other operators cast their inputs to f32 and their outputs back to f16 or bf16. This matches the precision behavior of standard transformer libraries. Many fp16 decoder exports compute RMSNorm as `Pow`, `ReduceMean`, `Add`, `Sqrt`, `Div` and `Mul`. `Pow` overflows to infinity in f16 for values above 256, and the normalized values become 0. `Transmuter.Fusion` replaces this subgraph with `SimplifiedLayerNormalization`, which runs in f32. A normalization that it does not recognize still overflows. With `fuse: false`, the fp16 export of SmolLM2 135M gives logits of 0.

Native f16 can also drift in a deep graph, because each intermediate value is stored in f16. The fp16 vision encoder of Qwen2-VL 2B has 32 blocks. Against ONNX Runtime on the CPU, the relative L2 error of its output is 0.027 in native f16 and 0.006 with `compute_type: :f32`. With `fuse: false`, its LayerNorm overflows in native f16 and the relative error is 0.76.

For a deep half-precision graph, compare the native output with a `compute_type: :f32` run. On an Apple silicon GPU, the fp16 export of SmolLM2 135M gives the same 128 greedy tokens in f32 and in native f16. A decode step takes 10.3 ms in f32 and 9.1 ms in native f16, and the peak memory is 692 MB in f32 and 463 MB in native f16.

## Dynamic 8-bit quantization

The q8 exports (`model_quantized.onnx`) quantize the activations when the model runs, with `DynamicQuantizeLinear`. This operator takes one scale and one zero point from the minimum and the maximum of the whole tensor. In a batch, the tensor holds every row, so the padding rows and the other inputs change the scale of each input. An input in a batch can then give results that are different from its results alone.

Transmuter computes these operators as ONNX Runtime does, so a batch gives the results of ONNX Runtime on the same batch. When the results of an input must not depend on the batch, use a batch size of 1, or a q4 or fp32 variant.

The q8 results are also sensitive to very small float differences. Each `DynamicQuantizeLinear` puts its input values in 256 buckets. A difference of one float rounding step can move a value to the next bucket, and the next `MatMulInteger` multiplies that difference by the weights. Each block adds new differences, and activations with large outliers make the buckets wider. The output of a deep q8 graph thus changes when a sum is computed in a different order.

ONNX Runtime shows the same effect against itself. These numbers compare the outputs of the q8 vision encoder of SmolVLM 256M on one image (13 tiles):

| Comparison | Mean abs difference | Max abs difference |
| --- | --- | --- |
| ONNX Runtime `ORT_ENABLE_ALL` against `ORT_DISABLE_ALL` | 0.512 | 11.06 |
| Transmuter on EMLX against `ORT_DISABLE_ALL` | 0.504 | 8.60 |
| Transmuter on EMLX against `ORT_ENABLE_ALL` | 0.506 | 8.90 |

The mean absolute value of the output is 3.72. With the exact inputs that ONNX Runtime gives each node, the `DynamicQuantizeLinear`, `MatMulInteger` and `ConvInteger` nodes of Transmuter give the same bits as ONNX Runtime. The other nodes differ by less than 0.000003 relative. The q8 encoder of vit-gpt2 shows the same pattern: 0.0151 mean abs difference between the two ONNX Runtime levels, and 0.0175 for Transmuter, on a mean abs value of 0.198.

Thus a q8 model does not give the same output in two runtimes, or in one runtime with two optimization levels. Compare a q8 model with its own noise, not with a float model. The generated text can change after some tokens. For outputs that agree with ONNX Runtime to float precision, use the fp32 variant, or a q4 variant (`MatMulNBits` quantizes only the weights). On the same image, the max abs difference between Transmuter and ONNX Runtime is 0.0002 for the q4 vision encoder of SmolVLM 256M.

## Memory management with EMLX

EMLX maintains two caches of its own that grow with new shapes.

### Freed-buffer cache

MLX keeps freed buffers in a reuse cache. The shapes can change from call to call, such as image sizes, audio lengths or batch sizes. Then this cache can grow until it uses almost all of the memory. Set a limit with `EMLX.set_cache_limit/1`:

```elixir
EMLX.set_cache_limit(1_000_000_000)  # 1 GB
```

Call this before loading or running the model. Without a limit, a Kokoro TTS service with many different audio lengths grew to 11.7 GB on a 16 GB Mac and slowed from 0.87 s to 22.5 s per call.

Transmuter does not set this limit for you. The limit applies to all MLX code in the BEAM, so your application must choose it.

### Compiled function cache

`EMLX.CompileCache` keeps each compiled function. Configure `max_items` for it in the `:emlx` application config:

```elixir
# config/config.exs
config :emlx, EMLX.CompileCache, max_items: 128
```

EMLX also keeps each compiled MLX program without a configurable limit.

### Transmuter compile cache

Transmuter's own cache (managed by `Transmuter.compile/3`) is per-process. The compiled segments are in `:persistent_term`, so a read does not copy them. An ETS table keeps only the keys and the time of use of the segments. Both belong to the process that called `Transmuter.compile/3`, such as an `Nx.Serving` process. When that process exits, Transmuter erases the segments, and the model compiles its segments again on each call.

Use `:cache_size` to balance memory and recompilation cost:

```elixir
run = Transmuter.compile(model, inputs, compiler: EMLX, cache_size: 32)
```

## Choosing a serving batch size

Set `compile: [batch_size: n]` to set the number of rows in a model batch. Count the rows that concurrent callers can supply. A classification request with one input uses one row. A [cross-encoder ranking request](pipelines.md#reranking) uses one row per document.

With eight callers and five documents per request, up to 40 rows can arrive together. Try 20 rows if memory is limited. Try 40 rows if all eight callers stay active. At lower traffic, measure how long callers wait for a batch.

These results use `Xenova/ms-marco-MiniLM-L-6-v2` on an Apple M2 Pro GPU with EMLX. The serving used 32 tokens per row and a 2 ms batch timeout.

| Task | Rows | Requests/s | 95th percentile latency (ms) | Peak memory (MiB) | Full batches |
|---|---:|---:|---:|---:|---:|
| Reranking | 4 | 308 | 28.79 | 111.6 | 2,560 of 2,560 |
| Reranking | 8 | 362 | 22.20 | 134.9 | 1,280 of 1,280 |
| Reranking | 16 | 548 | 17.78 | 174.2 | 623 of 655 |
| Reranking | 20 | 584 | 14.56 | 196.0 | 512 of 512 |
| Reranking | 32 | 402 | 20.94 | 261.5 | 8 of 512 |
| Reranking | 40 | 652 | 13.10 | 305.3 | 256 of 256 |
| Classification | 4 | 1,472 | 5.75 | 110.8 | 512 of 512 |
| Classification | 8 | 1,954 | 4.69 | 134.9 | 256 of 256 |

At 32 rows, only eight batches filled before the timeout. At 20 rows, all batches filled and the serving used less memory. The document order and classification label stayed the same across sizes. Score differences were below 0.000004.

Run the benchmark from the project root. Change `BATCH_SIZE` for each run. Use `BENCH_TASK=text_classification` for classification.

```sh
MIX_ENV=test DEVICE=metal BENCH_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 \
  BENCH_TASK=text_ranking BATCH_SIZE=20 CALLERS=8 LENGTHS=32 \
  WINDOWS=4 ITERATIONS=32 mix run bench/serving_batches.exs
```

Run the sizes in ascending order and then in descending order. Exclude window zero. Each timed window contains 256 requests. Divide the total request count by the total elapsed time in seconds. The `LOAD` lines report times in microseconds. The table gives the median of the eight window latency percentiles and the highest `PEAK` reading in MiB.

## Benchmarks

These results are from an Apple silicon GPU:

| Model | Without compilation | First call | Later calls |
|---|---|---|---|
| Kokoro, 7.0 s of audio | 2.3 s | 2.3 s | 0.28 s |
| Kokoro, 20.2 s of audio | 13.9 s | 10.6 s | 0.84 s |
| Kokoro, 26.6 s of audio | 25.8 s | 11.4 s | 1.11 s |
| Faster R-CNN 12, the same image | 33.8 s | 6.5 s | 0.35 s |

Compilation pays off after a small number of calls. For services that call the same shapes repeatedly, the compiled path is 10x to 100x faster than eager execution.
