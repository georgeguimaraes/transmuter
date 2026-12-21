# Pipelines

A serving takes text, images or audio and gives results. It does the tokenization or the preprocessing, the batching and the steps after the model, such as pooling and softmax. This guide shows what all servings have in common, and the text tasks of `Transmuter.Text`. The [Vision and multimodal](vision_and_multimodal.md) guide shows the image tasks, and the [Speech and audio](speech_and_audio.md) guide shows the audio tasks.

## Installation

The text servings need `{:tokenizers, "~> 0.5"}`, see [Installation](../README.md#installation). Chat templates need `{:otera, "~> 0.1"}`. [Otera](https://hex.pm/packages/otera) renders Jinja templates in pure Elixir, with the same output as `apply_chat_template` of Python transformers.

The examples in this guide do not show the backend options. Without them, the model runs on `Nx.BinaryBackend`, which is very slow. Add `backend: EMLX.Backend, defn_options: [compiler: EMLX]` on Apple silicon, or the EXLA options on other machines. See [Backends and performance](backends_and_performance.md).

## What a serving loads

A serving loads a Hugging Face repository: the ONNX file, `tokenizer.json`, and the configuration files. You do not give a file name:

```elixir
serving = Transmuter.Text.text_classification({:hf, "Xenova/distilbert-base-uncased-finetuned-sst-2-english"})
```

A local directory with the same files also works:

```elixir
serving = Transmuter.Text.text_classification("/models/sst2")
```

ONNX exports keep each file in variants, for example `onnx/model.onnx` (fp32) and `onnx/model_q4.onnx` (4-bit weights). The serving selects a variant in this order:

1. The `:variant` option, such as `variant: :q4`.
2. The `dtype` in the `transformers.js_config` block of `config.json`.
3. The default of the task: fp32 for encoders and `:q4` for generation, when the repository has the file.
4. fp32, then the other variants.

## Tasks

| Function | Input | Result |
|---|---|---|
| `text_embedding/2` | text | `%{embedding: tensor}` |
| `text_classification/2` | text, or a `{text, text_pair}` tuple | `%{predictions: [%{label: label, score: score}]}` |
| `text_ranking/2` | `%{query: query, documents: documents}` | `%{results: [%{index: index, score: score}]}` |
| `zero_shot_classification/3` | text | `%{predictions: [%{label: label, score: score}]}` |
| `token_classification/2` | text | `%{entities: [%{start: start, end: end, label: label, score: score, phrase: phrase}]}` |
| `zero_shot_entity_recognition/2` | `%{text: text, labels: labels}` | `%{entities: [%{start: start, end: end, label: label, score: score, phrase: phrase}]}` |
| `fill_mask/2` | text with `[MASK]` | `%{predictions: [%{score: score, token: token}]}` |
| `question_answering/2` | `%{question: question, context: context}` | `%{results: [%{text: text, start: start, end: end, score: score}]}` |
| `generation/2` | text, or `%{messages: messages}` | `%{results: [%{text: text, token_summary: summary}]}` |
| `text_to_text/2` | text | `%{results: [%{text: text, token_summary: summary}]}` |

Each function also takes a list of inputs and then gives a list of results. The results have the shapes of Bumblebee. Their values match the pipelines of Python transformers and sentence-transformers, and the tests of Transmuter check this for each task.

### Embeddings

```elixir
serving = Transmuter.Text.text_embedding({:hf, "Xenova/bge-small-en-v1.5"})
%{embedding: embedding} = Nx.Serving.run(serving, "The cat sat on the mat.")
```

A sentence-transformers model gives its pooling, its normalization and its maximum length in `1_Pooling/config.json`, `modules.json` and `sentence_bert_config.json`. ONNX exports often do not have these files. The serving then reads them from the `base_model` in the model card. For example, `Xenova/bge-small-en-v1.5` gets CLS pooling and L2 normalization from `BAAI/bge-small-en-v1.5`. Without these files, the embedding is the mean of the token embeddings.

The serving raises an error when `modules.json` has a module that Transmuter does not run, such as a `Dense` layer. Set `:output_pool` and `:embedding_processor` to use the model without these modules.

### Classification

```elixir
serving = Transmuter.Text.text_classification({:hf, "Xenova/ms-marco-MiniLM-L-6-v2"})

Nx.Serving.run(serving, [
  {"How many people live in Berlin?", "Berlin has a population of 3,520,031 registered inhabitants."},
  {"How many people live in Berlin?", "New York City is famous for the Metropolitan Museum of Art."}
])
```

The labels come from `id2label` in `config.json`. The scores are a softmax, a sigmoid for a model with one label or with multi-label classification, and the logits for regression.

### Reranking

```elixir
serving = Transmuter.Text.text_ranking({:hf, "Xenova/ms-marco-MiniLM-L-6-v2"})

Nx.Serving.run(serving, %{
  query: "How many people live in Berlin?",
  documents: [
    "New York City is famous for the Metropolitan Museum of Art.",
    "Berlin has a population of 3,520,031 registered inhabitants."
  ]
})
#=> %{results: [%{index: 1, score: 8.76}, %{index: 0, score: -11.25}]}
```

The scores are those of `CrossEncoder.rank` of sentence-transformers. The serving reads the sentence-transformers files of the model, or of the `base_model` in the model card, as for embeddings. A causal language model with a `LogitScore` module, such as `onnx-community/Qwen3-Reranker-0.6B-ONNX`, scores the text of its chat template with the logits of "yes" and "no". When the final projection has an unshared weight and no bias, the serving can compute only the scores for the requested tokens.

For a cross-encoder, each query and document pair takes one batch row. With five documents per query, a batch of 20 rows can hold four complete requests. Start a serving to combine requests from concurrent callers.

```elixir
serving =
  Transmuter.Text.text_ranking({:hf, "Xenova/ms-marco-MiniLM-L-6-v2"},
    compile: [batch_size: 20, sequence_length: 32],
    backend: {EMLX.Backend, device: :gpu},
    defn_options: [compiler: EMLX, device: :gpu]
  )

{:ok, _pid} = Nx.Serving.start_link(name: Ranker, serving: serving, batch_timeout: 2)

Nx.Serving.batched_run(Ranker, %{
  query: "Where is Berlin?",
  documents: ["Berlin is in Germany.", "Paris is in France."]
})
```

The timeout is in milliseconds. Choose a sequence length that fits the query and document together. The [batch size measurements](backends_and_performance.md#choosing-a-serving-batch-size) use short text.

### Zero-shot classification

```elixir
serving =
  Transmuter.Text.zero_shot_classification(
    {:hf, "Xenova/distilbert-base-uncased-mnli"},
    ["urgent", "phone", "tablet"]
  )

Nx.Serving.run(serving, "My iphone is broken and I need it fixed today!")
```

You give the labels when you build the serving. A natural language inference (NLI) model compares the text with the hypothesis of each label, such as "This example is phone.". Set `:hypothesis_template` to change the hypothesis. The scores add up to 1. With `multi_label: true`, the model scores each label alone, so more than one label can have a high score.

Each label is one row of the batch. A text with 5 labels uses 5 rows of `:batch_size`.

### Question answering

```elixir
serving = Transmuter.Text.question_answering({:hf, "Xenova/distilbert-base-cased-distilled-squad"})

Nx.Serving.run(serving, %{
  question: "Where is the Eiffel Tower?",
  context: "The Eiffel Tower is a wrought-iron lattice tower in Paris."
})
#=> %{results: [%{text: "Paris", start: 52, end: 57, score: ...}]}
```

The answer is a part of the context, and `start` and `end` are byte offsets in the context. A long context becomes windows of 384 tokens that overlap by 128 tokens, as in Python transformers. A different `:sequence_length` in `:compile` changes the length of the windows. Each window is one row of the batch. Spans with the same text add their scores, also from different windows, and the text with the highest score is the answer.

### Named entities

```elixir
serving = Transmuter.Text.token_classification({:hf, "Xenova/bert-base-NER"}, aggregation: :same)
Nx.Serving.run(serving, "Hugging Face Inc. is a company based in New York City.")
#=> %{entities: [%{label: "ORG", phrase: "Hugging Face Inc", start: 0, end: 16, ...}, ...]}
```

`start` and `end` are byte offsets in the text, so `binary_part(text, start, end - start)` gives the span.

### Entities of your labels

```elixir
serving = Transmuter.Text.zero_shot_entity_recognition({:hf, "onnx-community/gliner_small-v2.1"})

Nx.Serving.run(serving, %{
  text: "Cristiano Ronaldo plays for Al Nassr.",
  labels: ["person", "organization"]
})
#=> %{entities: [%{label: "person", phrase: "Cristiano Ronaldo", start: 0, end: 17, ...}, ...]}
```

A GLiNER model finds the entities of the labels that you give, and each input can have its own labels. The steps follow gliner in Python. Span models and token models (such as `knowledgator/gliner-pii-small-v1.0`) both run. `:threshold` sets the lowest score, `flat_ner: false` keeps an entity inside another entity, and `multi_label: true` lets a span have more than one label.

### Generation

```elixir
serving =
  Transmuter.Text.generation({:hf, "onnx-community/Qwen3-0.6B-ONNX"},
    max_new_tokens: 512,
    template_options: [enable_thinking: false]
  )

Nx.Serving.run(serving, %{messages: [%{role: "user", content: "Write a haiku about Elixir."}]})
```

Messages go through the chat template of the repository (see `Transmuter.ChatTemplate`). A string input does not. The settings of `generation_config.json` apply, such as sampling with `temperature`, `top_k` and `top_p`. The options override them. Give `:seed` in the input or as an option to get the same text again.

The logits processors of Python transformers that read the tokens of a row also apply: `no_repeat_ngram_size`, `min_length`, `min_new_tokens`, `forced_bos_token_id` and `forced_eos_token_id`. They count the tokens as Python does. `min_length` and the n-grams include the prompt, and `min_new_tokens` counts only the new tokens. `Transmuter.Generation` gives the rule of each processor.

The serving works with any decoder export that has a KV cache. It reads the shape of the cache from the graph:

- Exports with GroupQueryAttention that counts the valid rows from the values of the attention mask, such as the `onnx-community` exports of Qwen3 and SmolLM2, write the cache in place.
- Exports that declare `position_ids` keep the cache in a buffer with masked free rows.
- Merged decoders without `position_ids`, such as `Xenova/gpt2`, also keep the cache in a buffer. `Transmuter.Generation.MergedDecoder` gives their positions the valid rows of the buffer.
- Other decoders, such as Gemma 4 E2B, where a node reads the cache, grow the cache by one row for each token. Each cache length is a new shape, which compiles on its first step and stays cached. So the first request is slower.

`Transmuter.Generation` describes the three modes of the cache.

The prompt runs in parts with a power-of-two length, and each new token is a part of length 1. So a small number of compiled shapes covers all prompt lengths.

#### Streaming

Set `stream: true` to get the text in chunks as the tokens arrive:

```elixir
serving = Transmuter.Text.generation({:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, stream: true)

serving
|> Nx.Serving.run(%{messages: [%{role: "user", content: "Write a haiku about Elixir."}]})
|> Enum.each(&IO.write/1)
```

The serving returns a stream of strings. Consume the stream in the process that called the serving. The chunks join to the text of a serving without `:stream`. The serving decodes the text with the rule of Bumblebee and of `TextStreamer` in Python transformers:

- A chunk ends before the last space of the pending text, so a token that changes the space before it does not change a chunk that is already out.
- A newline or a CJK character ends a chunk at once.
- A character of several byte-level tokens, such as an emoji, comes out only when all of its tokens are there.

Set `stream_done: true` to get `{:done, %{token_summary: summary}}` after the last chunk. With `:stream`, the input must be one input, not a list. `text_to_text/2`, `Transmuter.Vision.image_to_text/2` and `Transmuter.Vision.image_text_to_text/2` take the same options. `Transmuter.Audio.speech_to_text/2` does not stream, because it merges the windows of long audio only at the end.

#### Batches

Set `compile: [batch_size: n]` to generate for up to `n` inputs in one loop. The inputs come from a list, or from concurrent calls to `Nx.Serving.batched_run/2`. Each step of the loop runs the model once for all rows. On a GPU, a batch gives more tokens per second in total:

| Model | `batch_size: 1` | `batch_size: 4` | `batch_size: 8` |
|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (q4) | 128 tokens/s | 337 tokens/s | 529 tokens/s |
| `onnx-community/Qwen3-0.6B-ONNX` (q4) | 86 tokens/s | 199 tokens/s | 268 tokens/s |
| `Xenova/gpt2` (fp32) | 166 tokens/s | 401 tokens/s | 497 tokens/s |

The table shows the total tokens per second of 16 concurrent requests to a started serving with `batch_timeout: 10`, with greedy selection and up to 128 new tokens for each request. The values are the median of 5 runs with EMLX on an Apple M2 Pro GPU, from `bench/generation_throughput.exs`. The prompts of `Xenova/gpt2` have 7 different lengths. A batch runs until its longest row stops, so the gain is smaller when the lengths of the answers are very different.

The prompts of a batch can have different lengths. Each row has its own length in the KV cache, its own positions, its own sampling key and its own stop at the eos token. A row that stops gets padding tokens until the batch ends. When fewer inputs than `n` arrive, padding rows fill the batch. With greedy selection, and with sampling from a seed, each input gives the same text as when it runs alone.

The mode of the KV cache decides how the rows share the cache:

- When GroupQueryAttention writes the cache in place, the attention mask of each row tells the operator how many rows of the cache are valid. The operator writes the new keys and values of each row after its valid rows.
- With `position_ids`, all rows of a step write their new rows at one place in the buffer, after the rows of the earlier steps. A row with fewer tokens than the step leaves gap rows there. The attention mask of each row hides its gap rows and the free rows.
- A decoder that grows its cache gets its positions from the length of the cache, which is the same for all rows.

A decoder that grows its cache needs one length for all rows. For such a decoder, the serving runs a group for each prompt length, one group after the other, and each step of a group runs all rows of the batch. So a batch is faster only for the prompts that have the same length. A merged decoder of optimum runs the prompt of each length as one step on its branch without cache (see "Merged decoders" in `Transmuter.Generation`). When it reads its positions from a table, as `Xenova/gpt2` does, the rows of all prompt lengths then decode together, while the sum of the prompt lengths and the new tokens fits the static tables of the decoder. Other merged decoders, such as M2M100 and Whisper, run a group for each prompt length. The prompts of text-to-text and speech-to-text have one length, so all their rows run as one group. With streaming, the rows of a later group get their first token when the groups before it finish.

Prompts of up to 4096 tokens go into the same batch. A longer prompt goes into a batch with prompts of the same power-of-two width.

#### Continuous batching

A serving of `Transmuter.Text.generation/2` runs each batch until its longest row ends. A request that arrives during a batch waits for the whole batch, and the rows that end early stay empty. `Transmuter.ContinuousBatching` is a server that gives a free row to a waiting request at the next step:

```elixir
children = [
  {Transmuter.ContinuousBatching,
   name: MyGen, source: {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, slots: 8}
]

Supervisor.start_link(children, strategy: :one_for_one)

Transmuter.ContinuousBatching.run(MyGen, %{messages: [%{role: "user", content: "Hi"}]})
```

With `task: Transmuter.Vision.ImageTextToText`, the server takes the chats of `Transmuter.Vision.image_text_to_text/2`. A worker process of the server runs the processor and the vision encoder on the images of one request at a time, so the running rows do not wait for them.

`run/3` returns the same result as `Nx.Serving.batched_run/2`, and `stream/3` returns the same chunks as a serving with `stream: true`. A request gives the same text as alone. The server takes decoders that write the cache in place. It raises at the start for a merged decoder, a decoder that grows its cache and beam search. A decoder in `:append` compacts its buffers when the rows of its steps pass them. The module documentation gives the reasons.

Requests that arrive over time, at 0.8 and 1.2 times what 8 rows can give, get their first token much sooner from the server, with about the same tokens per second:

| Model, on CUDA | Requests/s | Serving: tokens/s, first token p50 | Server: tokens/s, first token p50 |
|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (q4) | 1.61 | 300.6 tokens/s, 1391 ms | 313.7 tokens/s, 65 ms |
| `onnx-community/Qwen3-0.6B-ONNX` (q4) | 0.68 | 160.0 tokens/s, 3144 ms | 172.4 tokens/s, 176 ms |
| `onnx-community/Qwen3-0.6B-ONNX` (q4) | 1.03 | 242.4 tokens/s, 5188 ms | 238.5 tokens/s, 2300 ms |

The table shows 48 requests with greedy selection and up to 256 new tokens, with 8 rows on an RTX 3060 with EXLA, from `bench/continuous_batching.exs`. A warm round of the same requests at the same times comes first, so the values do not include the first compiles.

All rows of a group have the KV cache of its longest row, so the device memory sets the largest `:capacity` that the server can keep. Without `:capacity`, the server takes the largest capacity up to 4096 rows that fits `:device_memory`, and it logs the capacity that it takes. Without `:device_memory`, the server takes the limit of the allocator that EXLA reports on CUDA. For Qwen3-0.6B q4 with 8 slots on an RTX 3060, `device_memory: trunc(10.6 * 2 ** 30)` gives 2048 rows. The EXLA host client and EMLX report no limit, so without `:device_memory` and `:capacity` the capacity is 4096, and with `compile_steps: true` the start fails with an `ArgumentError` that gives the bytes. See "Device memory" in `Transmuter.ContinuousBatching`.

If the CUDA server runs out of memory during startup or prefill, see [GPU memory for continuous batching](backends_and_performance.md#gpu-memory-for-continuous-batching).

#### Beam search

Set `:num_beams` to keep the best `n` sequences at each step and return the best one at the end:

```elixir
serving = Transmuter.Text.generation({:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, num_beams: 3)
```

The default is `num_beams` of `generation_config.json`, else 1, as in Python transformers. `:strategy` does not change it, so a model with `num_beams` in its configuration, such as Marian, runs beam search by default. Give `num_beams: 1` for greedy selection. `:length_penalty` and `:early_stopping` work as in Python transformers, and their defaults also come from the configuration. Beam search takes greedy selection, not sampling, and it does not stream, because a later step can change the earlier tokens of the best sequence.

The beams of an input are rows of the batch, so the decoder compiles for `batch_size * num_beams` rows. The encoder of an encoder-decoder model runs once for each input. The text is the same as the `generate` function of Python transformers 4.57 with the same `num_beams`. All tasks that generate text take these options.

### Translation and other text-to-text tasks

```elixir
serving = Transmuter.Text.text_to_text({:hf, "Xenova/opus-mt-en-de"})
Nx.Serving.run(serving, "The house is wonderful.")
```

The serving runs an encoder-decoder model, such as T5 or Marian. The repository must have `onnx/encoder_model.onnx` and `onnx/decoder_model_merged.onnx`. The serving does these steps:

1. It encodes the text and pads it to a length of `:compile`, as the other text tasks.
2. It runs the encoder once.
3. It starts the decoder from `decoder_start_token_id`. The first step of the decoder computes the cross-attention cache from the outputs of the encoder. The later steps use this cache again.

T5 takes the task in the text, for example `"translate English to German: The house is wonderful."`. A Marian model translates one language pair, and its tokenizer encodes the text with `source.spm`, as `MarianTokenizer` of Python transformers.

The settings of `generation_config.json` apply, as for `generation/2`. As in Python transformers, `num_beams` of the configuration gives beam search, so Marian runs 4 beams by default. The text is the same as the `generate` function of transformers with the same `num_beams`.

#### NLLB and M2M100

```elixir
serving =
  Transmuter.Text.text_to_text({:hf, "Xenova/nllb-200-distilled-600M"},
    source_language_token: "eng_Latn",
    target_language_token: "fra_Latn"
  )

Nx.Serving.run(serving, "The house is wonderful.")
```

NLLB and M2M100 translate between many languages, and each language has a token in the tokenizer: `"eng_Latn"` and `"fra_Latn"` for NLLB, `"__en__"` and `"__fr__"` for M2M100. The serving does what the `translation` pipeline of transformers does with `src_lang` and `tgt_lang`:

1. The source language token goes at the start of the text, in the place of the language token in the template of the post-processor of `tokenizer.json`. The text then ends with `</s>`.
2. The id of the target language token is `forced_bos_token_id`, so the first new token of the decoder is the target language token.

Without `:source_language_token`, the text gets the language token of `tokenizer.json`, which is English. Without `:target_language_token`, the decoder does not get a forced token.

## Options of all tasks

- `:compile`: `:batch_size` (the default is 1) and, for text, `:sequence_length`, an integer or a list of lengths (the default is `[32, 64, 128, 256, 512]`, limited to the maximum length of the model). The serving compiles the model for each length and pads each input to the smallest length that fits. Inputs longer than the largest length are truncated. Generation and speech-to-text use only `:batch_size`, and they do not truncate the prompt.
- `:backend` and `:compute_type`: options of `Transmuter.load!/2`.
- `:defn_options`: options of `Transmuter.compile/3`, such as `compiler: EMLX`.
- `:variant`, `:cache_dir`, `:revision` and `:offline`: see above and `Transmuter.Hub`.
- `:model`, `:tokenizer` and `:featurizer`: a model, a tokenizer and a featurizer that you loaded yourself.

## Run a serving in your application

`Nx.Serving.run/2` compiles the model on each call. In an application, start the serving under your supervision tree. It then compiles once, when it starts:

```elixir
children = [
  {Nx.Serving,
   serving:
     Transmuter.Text.text_embedding({:hf, "Xenova/all-MiniLM-L6-v2"},
       compile: [batch_size: 8, sequence_length: [64, 256]],
       backend: EMLX.Backend,
       defn_options: [compiler: EMLX]
     ),
   name: MyApp.Embedding,
   batch_timeout: 50}
]
```

Then call it from any process:

```elixir
Nx.Serving.batched_run(MyApp.Embedding, "The cat sat on the mat.")
```

Concurrent calls go into batches of up to 8 inputs, and each batch runs one compiled shape.
