# Transmuter ⚗️

Transmuter runs Hugging Face [ONNX](https://onnx.ai) models on any Nx backend, with no per-architecture code. Use EMLX on Apple silicon, or EXLA on CUDA or on the CPU.

An ONNX file contains a graph of operators. An operator is one small, standard computation, such as `MatMul`, `Conv`, `Softmax`, `Add` or `Reshape`. Each operator has inputs, outputs and attributes, for example the kernel size of a `Conv`. The ONNX standard defines about 200 operators, and a model connects a few hundred to a few thousand of them. When a model is exported, the exporter traces its forward pass and writes these operators to the file.

Transmuter implements each operator one time, as Nx operations. It then runs a model by running its graph, operator by operator. So Transmuter does not port model architectures. A new architecture needs no new Elixir code. It needs only operators that Transmuter already has.

## The gap

Elixir has three ways to run Hugging Face models today. Each way has a limit:

- **Bumblebee** runs models with great accuracy on all Nx backends. But a person must port each architecture to Axon by hand, and a port takes weeks of work and review. Hugging Face gets new architectures faster than people can port them.
- **Ortex** runs ONNX models with ONNX Runtime. But it runs outside of Nx: you cannot put it in a `defn` function, it has no Apple silicon GPU path, and it is in maintenance mode.
- **axon_onnx** changed ONNX graphs into Axon models. It stopped in 2024. It set all shapes when it loaded a model, and many ONNX graphs need shapes that change.

Transmuter fills this gap. It runs the exported graph directly as Nx operations, so:

- Models that Bumblebee does not have run with no new code. Examples are SAM, Depth Anything, Grounding DINO, OWLv2, Florence-2, RF-DETR, Kokoro and Stable Diffusion.
- The result is plain Nx. It runs on EMLX and EXLA, it works with `Nx.Serving`, and `Nx.Defn.grad` can differentiate it.
- Shapes are set when the function compiles, not when the model loads. Thus decoders with a KV cache and graphs with `If` branches work.

When a model has no ONNX file on Hugging Face, export it one time with [Optimum](https://huggingface.co/docs/optimum/exporters/onnx/usage_guides/export_a_model). In the 300 most downloaded transformers models, 62% of downloads already have an ONNX file on Hugging Face.

## Installation

```elixir
def deps do
  [
    {:transmuter, "~> 3.0"},
    {:emlx, "~> 0.6"},
    {:tokenizers, "~> 0.5"}
  ]
end
```

Use `{:exla, "~> 1.1"}` instead of EMLX for CUDA. Transmuter needs Nx 1.1, and EMLX 0.6 or EXLA 1.1. The `Transmuter.Text` servings need `tokenizers`. To read image files for the `Transmuter.Vision` servings, add `{:stb_image, "~> 1.0"}`. Chat templates need `{:otera, "~> 0.1"}`, which renders Jinja templates in pure Elixir.

With EMLX, set a cache limit when your application starts:

```elixir
EMLX.set_cache_limit(1_000_000_000)  # 1 GB
```

MLX keeps freed buffers in a cache, and without a limit the cache can use almost all of the memory. Transmuter does not set this limit for you. See [Memory management with EMLX](guides/backends_and_performance.md#memory-management-with-emlx).

## Example

`Transmuter.Text` gives servings that take text, as in Bumblebee. A serving loads the ONNX file, the tokenizer and the configuration of a Hugging Face repository, and returns an `Nx.Serving`:

```elixir
opts = [backend: EMLX.Backend, defn_options: [compiler: EMLX]]

serving = Transmuter.Text.text_embedding({:hf, "Xenova/all-MiniLM-L6-v2"}, opts)
Nx.Serving.run(serving, "The cat sat on the mat.")
#=> %{embedding: #Nx.Tensor<f32[384] ...>}

serving = Transmuter.Text.generation({:hf, "onnx-community/Qwen3-0.6B-ONNX"}, opts)
Nx.Serving.run(serving, %{messages: [%{role: "user", content: "What is the capital of France?"}], seed: 7})
#=> %{results: [%{text: "<think>\n...</think>\n\nThe capital of France is **Paris, France**.",
#=>               token_summary: %{input: 15, output: 167, padding: 0}}]}
```

The tasks:

- [`Transmuter.Text`](https://hexdocs.pm/transmuter/Transmuter.Text.html)
  - [`text_embedding`](https://hexdocs.pm/transmuter/Transmuter.Text.html#text_embedding/2): MiniLM, BGE, EmbeddingGemma and Qwen3-Embedding
  - [`text_classification`](https://hexdocs.pm/transmuter/Transmuter.Text.html#text_classification/2): DistilBERT and other sequence classifiers
  - [`text_ranking`](https://hexdocs.pm/transmuter/Transmuter.Text.html#text_ranking/2): MS MARCO cross-encoders and Qwen3-Reranker
  - [`zero_shot_entity_recognition`](https://hexdocs.pm/transmuter/Transmuter.Text.html#zero_shot_entity_recognition/2): GLiNER (span and token models)
  - [`zero_shot_classification`](https://hexdocs.pm/transmuter/Transmuter.Text.html#zero_shot_classification/3): DistilBERT MNLI and other NLI models
  - [`token_classification`](https://hexdocs.pm/transmuter/Transmuter.Text.html#token_classification/2): BERT NER
  - [`fill_mask`](https://hexdocs.pm/transmuter/Transmuter.Text.html#fill_mask/2): DistilRoBERTa
  - [`question_answering`](https://hexdocs.pm/transmuter/Transmuter.Text.html#question_answering/2): DistilBERT SQuAD
  - [`generation`](https://hexdocs.pm/transmuter/Transmuter.Text.html#generation/2): SmolLM2, SmolLM3, Qwen3 and Gemma 3
  - [`text_to_text`](https://hexdocs.pm/transmuter/Transmuter.Text.html#text_to_text/2): T5 and Marian, and NLLB and M2M100 for translation between many languages
- [`Transmuter.Vision`](https://hexdocs.pm/transmuter/Transmuter.Vision.html)
  - [`image_classification`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#image_classification/2): ViT
  - [`image_embedding`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#image_embedding/2): CLIP, SigLIP and SigLIP2
  - [`zero_shot_image_classification`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#zero_shot_image_classification/3): CLIP, SigLIP and SigLIP2
  - [`image_to_text`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#image_to_text/2): ViT-GPT2, TrOCR and Florence-2
  - [`image_text_to_text`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#image_text_to_text/2): chats about images with SmolVLM, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Ministral 3, Gemma 3 and LLaVA
  - [`object_detection`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#object_detection/2): DETR, YOLOS, RT-DETR and RF-DETR
  - [`zero_shot_object_detection`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#zero_shot_object_detection/3): OWL-ViT, OWLv2 and Grounding DINO
  - [`depth_estimation`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#depth_estimation/2): Depth Anything
  - [`image_segmentation`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#image_segmentation/2): Segformer
  - [`background_removal`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#background_removal/2): ORMBG
  - [`mask_generation`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#mask_generation/2): SAM, SAM 2 and the SAM 3 tracker, with point and box prompts
  - [`image_to_image`](https://hexdocs.pm/transmuter/Transmuter.Vision.html#image_to_image/2): Swin2SR super resolution
- [`Transmuter.Audio`](https://hexdocs.pm/transmuter/Transmuter.Audio.html)
  - [`speech_to_text`](https://hexdocs.pm/transmuter/Transmuter.Audio.html#speech_to_text/2): Whisper
  - [`audio_classification`](https://hexdocs.pm/transmuter/Transmuter.Audio.html#audio_classification/2): AST and wav2vec2
  - [`zero_shot_audio_classification`](https://hexdocs.pm/transmuter/Transmuter.Audio.html#zero_shot_audio_classification/3): CLAP
  - [`text_to_speech`](https://hexdocs.pm/transmuter/Transmuter.Audio.html#text_to_speech/2): VITS and SpeechT5

The results have the shapes of Bumblebee or of Python transformers, and their values match the pipelines of Python transformers. The text of `image_text_to_text` matches ONNX Runtime on the same files. See the [Pipelines guide](guides/pipelines.md).

## Tensors

For a model that has no serving, give tensors to the graph:

```elixir
model = Transmuter.load!({:hf, "Xenova/all-MiniLM-L6-v2", "onnx/model.onnx"}, backend: EMLX.Backend)

inputs = %{
  "input_ids" => Nx.tensor([[101, 7592, 2088, 102]]),
  "attention_mask" => Nx.tensor([[1, 1, 1, 1]]),
  "token_type_ids" => Nx.tensor([[0, 0, 0, 0]])
}

run = Transmuter.compile(model, inputs, compiler: EMLX)
%{"last_hidden_state" => hidden} = run.(inputs)

# Sentence embedding: mean of the token vectors, then L2 normalization.
mask = Nx.new_axis(inputs["attention_mask"], -1)
embedding = Nx.sum(Nx.multiply(hidden, mask), axes: [1]) |> Nx.divide(Nx.sum(mask, axes: [1]))
embedding = Nx.divide(embedding, Nx.LinAlg.norm(embedding, axes: [1], keep_axes: true))
```

The export sets the names of the inputs and outputs. `model.inputs` and `model.outputs` show them. For this export, `model.outputs` is `["last_hidden_state"]`.

Transmuter runs the graph that is in the file, and nothing more. The graph of all-MiniLM-L6-v2 stops at the token vectors, because sentence-transformers adds the pooling outside of the model. Thus the example above does the pooling. `Transmuter.Text.text_embedding/2` does the tokenization, the pooling and the batching for you.

`Transmuter.compile/3` compiles the model for the shapes of the inputs, and compiles other shapes on their first call. `Transmuter.run/4` runs the graph without compilation, or inside `Nx.Defn.jit/2` and `Nx.Defn.value_and_grad/2`. The [Getting started](guides/getting_started.md) guide shows both.

## Backends

- **EMLX** runs on Apple silicon, on the Metal GPU or on the CPU. On the GPU, the 4-bit and 8-bit `MatMulNBits` weights stay packed as MLX quantized tensors.
- **EXLA** runs on NVIDIA GPUs with CUDA, or on the CPU. On these devices, 4-bit and 8-bit weights become float weights when the model loads.

Half-precision exports run in native f16 or bf16 by default. `compute_type: :f32` runs them in f32, as ONNX Runtime on the CPU does. The [Backends and performance](guides/backends_and_performance.md) guide gives the options, the memory and the benchmarks of each backend.

## Performance

We served Qwen3-0.6B on one NVIDIA RTX 3060. At four requests per second, both servers kept up with the incoming traffic. The median wait for the first token was 99 ms with Transmuter and 28 ms with vLLM. Under continuous load, Transmuter generated 2,712 output tokens per second and vLLM generated 3,584.

These figures describe one workload on one GPU. Use them as a starting point for your own tests. The [performance guide](guides/performance.md) compares the two engines under different loads and explains what to measure.

For concurrent requests, [choose a serving batch size](guides/backends_and_performance.md#choosing-a-serving-batch-size) that fits the workload. With eight callers on an M2 Pro, MiniLM reranked 584 requests per second with 20 rows and 308 with four. Each request scored five documents.

## Guides

- [Getting started](guides/getting_started.md): load a model, and run it with tensors, eagerly or compiled.
- [Pipelines](guides/pipelines.md): the servings, the text tasks and text generation.
- [Vision and multimodal](guides/vision_and_multimodal.md): the image tasks, vision language models and image models with tensors.
- [Speech and audio](guides/speech_and_audio.md): speech recognition, audio classification, text-to-speech and Kokoro.
- [Language models with a KV cache](guides/language_models.md): decoder exports, a static KV cache and quantized exports.
- [Compiling and graph breaks](guides/graph_breaks.md): graph breaks, static inputs and the view of the graph.
- [Backends and performance](guides/backends_and_performance.md): EMLX and EXLA, compute types, memory and benchmarks.
- [Performance with Transmuter and vLLM](guides/performance.md) covers HTTP serving, offline generation and latency.
- [Benchmarks against other engines](guides/benchmarks.md): serving throughput against vLLM and mistral.rs, decode speed against candle, and model breadth.
- [Telemetry in production](guides/telemetry.md): the events and the metrics for an application.
- [Distributed nodes](guides/distributed.md): call models on the nodes of an Erlang cluster.
- [Supported operators and data types](guides/supported_operators.md): the operators, the data types and the values that are not tensors.
- [Tested models](guides/tested_models.md): the models that Transmuter runs, and their results against ONNX Runtime.

## Coverage

Transmuter supports all 203 operators of the ONNX standard domain, and the ONNX Runtime contrib operators that Hugging Face exports use, including the mixture-of-experts operators `MoE` and `QMoE`. The [Tested models](guides/tested_models.md) guide lists the models that the tests and `bench/coverage` compare with ONNX Runtime, and the results.

## License

Apache-2.0
