defmodule Transmuter.GenerationTest do
  use ExUnit.Case, async: true

  # Beam search. The references come from the generate function of Python transformers with
  # num_beams, see the beam search section of test/support/pipeline_references.py. Each case
  # gives another text than greedy selection, or another text than another row of its table.
  @moduletag :hub
  @moduletag timeout: 900_000
  @moduletag ci_partition: 11

  @opts [
    backend: Transmuter.TestBackend.backend(),
    defn_options: Transmuter.TestBackend.compiler_opts()
  ]

  alias Transmuter.{Audio, Generation, Text}
  alias Transmuter.Onnx.{AttributeProto, NodeProto, TensorProto, ValueInfoProto}
  alias Transmuter.Vision.ImageTextToText

  # The best beam of "What is 2 + 2?" ends with eos at the eighth token while the other
  # beams still run. Greedy selection gives "2 + 2 is a classic arithmetic operation that
  # can be" and " with the printing press. The first printing press was the first".
  @tag ci_partition: 10
  test "beam search matches transformers in each mode of the KV cache" do
    chat = %{messages: [%{role: "user", content: "What is 2 + 2?"}]}

    for {repo, input, expected} <- [
          {"HuggingFaceTB/SmolLM2-135M-Instruct", chat, "2 + 2 = 4."},
          {"onnx-community/SmolLM2-135M-Instruct-ONNX", chat, "2 + 2 = 4."},
          {"Xenova/gpt2", "The history of the printing press begins",
           " with the invention of the printing press. The printing press was"}
        ] do
      opts = [variant: :fp32, num_beams: 3, max_new_tokens: 12] ++ @opts
      serving = Text.generation({:hf, repo}, opts)
      assert %{results: [%{text: ^expected}]} = Nx.Serving.run(serving, input)
    end
  end

  @tag ci_partition: 9
  test "length_penalty and early_stopping change the text as in transformers" do
    chat = %{messages: [%{role: "user", content: "Say yes or no."}]}

    for {opts, expected} <- [
          {[], "Yes"},
          {[length_penalty: 2.0], "Yes."},
          {[length_penalty: 2.0, early_stopping: :never],
           "I am ready to assist you with any question or request you may have."}
        ] do
      opts = [variant: :fp32, num_beams: 3, max_new_tokens: 16] ++ opts ++ @opts
      serving = Text.generation({:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, opts)
      assert %{results: [%{text: ^expected}]} = Nx.Serving.run(serving, chat)
    end

    # The two inputs run as one batch. Greedy selection gives "frog is very small and has
    # bright colors . it lives near streams and eats insects ." and "Le temps est agréable
    # aujourd'hui, et nous sommes à pied jusqu'au parc." As the text2text-generation pipeline,
    # the text keeps the spaces of the tokens (clean_up_tokenization_spaces=False).
    inputs = [
      "summarize: Scientists found a new species of frog in the rainforest. The frog is very small and has bright colors. It lives near streams and eats insects.",
      "translate English to French: The weather is nice today, so we walk to the park."
    ]

    for {opts, expected} <- [
          {[],
           [
             "the frog is very small and has bright colors . it lives near streams and eats insects .",
             "Le temps est agréable aujourd'hui, et nous sommes en train de marcher jusqu'au parc."
           ]},
          {[early_stopping: true],
           [
             "frog is very small and has bright colors . it lives near streams and eats insects .",
             "Le temps est agréable aujourd'hui, donc nous sommes à pied jusqu'au parc."
           ]},
          {[length_penalty: -1.0],
           [
             "the frog lives near streams and eats insects .",
             "Le temps est agréable aujourd'hui, donc nous sommes à pied jusqu'au parc."
           ]}
        ] do
      opts = [num_beams: 3, max_new_tokens: 48, compile: [batch_size: 2]] ++ opts ++ @opts
      serving = Text.text_to_text({:hf, "Xenova/t5-small"}, opts)
      assert Enum.map(Nx.Serving.run(serving, inputs), &hd(&1.results).text) == expected
    end
  end

  # Marian takes 4 beams, bad_words_ids, forced_eos_token_id and renormalize_logits from its
  # generation_config.json. Greedy selection gives "Transmuter führt ONNX-Modelle auf jedem
  # Nx-Backend aus, ohne Code für jede Architektur." With 5 new tokens, the fifth token of
  # each beam is the forced eos token.
  test "Marian takes beam search from its generation_config.json" do
    sentence =
      "Transmuter runs ONNX models on any Nx backend, with no code for each architecture."

    for {opts, expected} <- [
          {[max_new_tokens: 64],
           "Transmuter läuft ONNX-Modelle auf jedem Nx-Backend, ohne Code für jede Architektur."},
          {[max_new_tokens: 5], "Transmuter führt"}
        ] do
      serving = Text.text_to_text({:hf, "Xenova/opus-mt-en-de"}, opts ++ @opts)
      assert %{results: [%{text: ^expected}]} = Nx.Serving.run(serving, sentence)
    end
  end

  # Greedy selection gives " Mr. Quilter est le passé de la classe de la ville, et nous sommes
  # glad de bienvenue son gosse-boule." The timestamps of whisper-tiny.en come from the
  # processor of the timestamps on the rows of the beams.
  test "beam search transcribes as transformers" do
    audio = Nx.from_binary(File.read!("test/fixtures/librispeech_0.f32"), :f32)
    opts = [num_beams: 3] ++ @opts

    serving = Audio.speech_to_text({:hf, "onnx-community/whisper-base"}, [language: "fr"] ++ opts)

    assert %{chunks: [%{text: text}]} = Nx.Serving.run(serving, audio)

    assert text ==
             " Mr. Quilter est le passé de la classe de la ville, et nous sommes glad d'en welcoming ses gosses."

    serving =
      Audio.speech_to_text({:hf, "Xenova/whisper-tiny.en"}, [timestamps: :segments] ++ opts)

    assert %{chunks: [%{start_timestamp_seconds: +0.0, end_timestamp_seconds: 5.44, text: text}]} =
             Nx.Serving.run(serving, audio)

    assert text ==
             " Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."
  end

  # The fourth input runs in a partial batch with two padding rows, and gpt2 runs a group for
  # each prompt length. The rows of the beams of each prompt follow each other.
  @tag ci_partition: 10
  test "a batch with beams gives the text of each prompt alone" do
    questions = [
      "What is the capital of France?",
      "What is 2 + 2?",
      "Say yes or no.",
      "Write a long poem about the sea and the wind, in three verses."
    ]

    chats = for q <- questions, do: %{messages: [%{role: "user", content: q}]}

    for {repo, inputs} <- [
          {"onnx-community/SmolLM2-135M-Instruct-ONNX", chats},
          {"Xenova/gpt2", questions}
        ] do
      opts = [variant: :fp32, num_beams: 3, max_new_tokens: 12] ++ @opts
      single = Text.generation({:hf, repo}, opts)
      batched = Text.generation({:hf, repo}, [compile: [batch_size: 3]] ++ opts)
      alone = for input <- inputs, do: Nx.Serving.run(single, input)
      assert Nx.Serving.run(batched, inputs) == alone
    end
  end

  # no_repeat_ngram_size reads the tokens of each row on the device, where each step writes
  # its new token after the tokens of the row. In a batch whose prompts have different
  # lengths, each row gets its tokens alone, also with beams, whose tokens move with their
  # rows, and no row repeats a 3-gram of its prompt and new tokens. In gpt2, the prompt of each
  # length runs as its own step, and the rows of the other lengths have no token in it.
  @tag ci_partition: 10
  test "no_repeat_ngram_size gives each row of a batch its tokens alone, also with beams" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    prompts = [[504, 3575, 282, 4649, 314, 504, 3575], [504, 2365], [42, 43, 44, 45, 46]]

    for {repo, model} <- [{repo, model}, gpt2()], num_beams <- [1, 2] do
      ctx =
        Generation.context(repo, model,
          no_repeat_ngram_size: 3,
          max_new_tokens: 24,
          num_beams: num_beams
        )

      batch = Generation.compile(ctx, 3 * num_beams, @opts[:defn_options])
      single = Generation.compile(ctx, num_beams, @opts[:defn_options])
      tokens = Generation.generate(batch, prompts, [0, 0, 0])

      assert tokens == Enum.flat_map(prompts, &Generation.generate(single, [&1], [0]))

      for {prompt, new} <- Enum.zip(prompts, tokens) do
        ngrams = Enum.chunk_every(prompt ++ Enum.map(new, &hd/1), 3, 1, :discard)
        assert Enum.uniq(ngrams) == ngrams
      end
    end

    # A row of more than 256 tokens does not fit the first places of the tokens, so they grow
    # with the buffers of the cache. min_new_tokens keeps the row from ending before that.
    ctx =
      Generation.context(repo, model,
        no_repeat_ngram_size: 3,
        max_new_tokens: 260,
        min_new_tokens: 260
      )

    [new] =
      Generation.generate(Generation.compile(ctx, 1, @opts[:defn_options]), [hd(prompts)], [0])

    ngrams = Enum.chunk_every(hd(prompts) ++ Enum.map(new, &hd/1), 3, 1, :discard)

    assert length(new) == 260
    assert Enum.uniq(ngrams) == ngrams
  end

  # The log-probabilities of the tokens, from the token log-probabilities sections of
  # test/support/pipeline_references.py. ONNX Runtime on the same exports gives each value
  # within 1.3e-4 for gpt2 and 1.2e-4 for whisper-tiny.en on the CPU of EXLA.
  # compute_transition_scores of the PyTorch models with normalize_logits=True gives the same
  # tokens, and values up to 2.5e-4 (gpt2) and 4.6e-4 (whisper-tiny.en) from those of
  # Transmuter. These differences are
  # already in the first token and are the same for greedy selection and beams, which select
  # in different functions, so they come from the logits. The log-softmax of EXLA is within
  # 3e-6 of f64. Python also gives the value of the eos token, which the text does not have.
  # Sampling takes the tokens of Transmuter on EXLA with seed 7, and Python gives their values
  # after the temperature and top-k. A stream gives the values of all its tokens in the done
  # event, so it needs stream_done: true.
  @tag ci_partition: 10
  test "token_logprobs match transformers for greedy selection, beams and sampling" do
    prompt = "The history of the printing press begins"
    gpt2 = [variant: :fp32, max_new_tokens: 8, token_logprobs: true] ++ @opts

    greedy =
      {[-0.722505, -0.811622, -2.300688, -0.463317, -1.118775, -1.638226, -1.721262, -0.92038],
       [-0.722308, -0.811518, -2.300612, -0.463239, -1.118658, -1.638176, -1.721224, -0.920297]}

    for {opts, text, expected} <- [
          {[], " with the printing press. The first printing", greedy},
          {[num_beams: 2], " with the invention of the printing press in",
           {[-0.722505, -0.811622, -2.490965, -0.074146, -0.631518, -0.865999, -0.023429] ++
              [-1.084662],
            [-0.722321, -0.811528, -2.490889, -0.074013, -0.631451, -0.865934, -0.023328] ++
              [-1.084462]}},
          {[strategy: :sampling, temperature: 0.7, top_k: 5, seed: 7],
           " with the first printing presses.\n\n",
           {[-0.28989, -0.083239, -1.974234, -0.033321, -2.342517, -0.945498, -1.874403] ++
              [-0.000142],
            [-0.289905, -0.083239, -1.974146, -0.033321, -2.342534, -0.945499, -1.874423] ++
              [-0.000142]}}
        ] do
      serving = Text.generation({:hf, "Xenova/gpt2"}, opts ++ gpt2)

      assert %{results: [%{text: ^text, token_logprobs: logprobs}]} =
               Nx.Serving.run(serving, prompt)

      assert_logprobs(logprobs, expected)
    end

    serving = Text.generation({:hf, "Xenova/gpt2"}, [stream: true, stream_done: true] ++ gpt2)
    assert {:done, %{token_logprobs: logprobs}} = serving |> Nx.Serving.run(prompt) |> Enum.at(-1)
    assert_logprobs(logprobs, greedy)

    assert_raise ArgumentError, ~r/needs stream_done: true/, fn ->
      Text.generation({:hf, "Xenova/gpt2"}, [stream: true] ++ gpt2)
    end

    audio = Nx.from_binary(File.read!("test/fixtures/librispeech_0.f32"), :f32)

    expected =
      {[-0.075897, -0.032374, -0.283304, -0.085364, -0.007146, -0.008866, -0.005784] ++
         [-0.221374, -0.002404, -0.003975, -0.262812, -0.069947, -0.599032, -0.00657] ++
         [-0.002136, -0.270061, -0.002165, -0.003492, -0.001052, -0.026898, -0.464047] ++
         [-0.125146],
       [-0.075686, -0.03204, -0.28328, -0.085126, -0.006954, -0.008703, -0.005566] ++
         [-0.221347, -0.002253, -0.003812, -0.262625, -0.069761, -0.598903, -0.006324] ++
         [-0.002064, -0.26986, -0.002081, -0.00336, -0.001017, -0.026686, -0.463964] ++
         [-0.124798]}

    for num_beams <- [1, 2] do
      opts = [num_beams: num_beams, token_logprobs: true] ++ @opts
      serving = Audio.speech_to_text({:hf, "Xenova/whisper-tiny.en"}, opts)
      assert %{chunks: [%{token_logprobs: logprobs}]} = Nx.Serving.run(serving, audio)
      assert_logprobs(logprobs, expected)
    end
  end

  # Within 2e-4 of ONNX Runtime and 1e-3 of PyTorch.
  defp assert_logprobs(logprobs, {onnxruntime, pytorch}) do
    for {expected, tolerance} <- [{onnxruntime, 2.0e-4}, {pytorch, 1.0e-3}] do
      assert length(logprobs) == length(expected)
      assert logprobs |> Enum.zip_with(expected, &abs(&1 - &2)) |> Enum.max() < tolerance
    end
  end

  # The branch with cache of the merged Whisper decoder has no causal mask, so a step of several
  # tokens there gives wrong logits, also in ONNX Runtime. The prompts of a new group run as one
  # step on the branch without cache, which has the causal mask. The decoder prompts have 7, 10
  # and 12 tokens. The references are ONNX Runtime with the prompt as one step without cache and
  # each new token as one step with cache, greedy and without logits processors, see the
  # speech-to-text section of test/support/pipeline_references.py. The log-probabilities show
  # wrong logits, also when the tokens do not change. The count of the compiled calls shows the
  # one prompt step.
  test "a merged decoder runs its prompt as one step on the branch without cache" do
    {repo, encoder, decoder} =
      Transmuter.Serving.load_encoder_decoder!({:hf, "Xenova/whisper-tiny.en"}, @opts)

    featurizer = Audio.SpeechToText.featurizer(repo)
    audio = Nx.from_binary(File.read!("test/fixtures/librispeech_0.f32"), :f32)

    audio =
      audio |> Nx.pad(0.0, [{0, featurizer.n_samples - Nx.size(audio), 0}]) |> Nx.new_axis(0)

    features =
      Audio.SpeechToText.features(
        audio,
        featurizer.filters,
        featurizer.window,
        featurizer.hop_length
      )

    encode = Transmuter.compile(encoder, %{"input_features" => features}, @opts[:defn_options])
    %{"last_hidden_state" => hidden} = encode.(%{"input_features" => features})

    opts = [max_new_tokens: 12, token_logprobs: true]

    ctx =
      Generation.context(%{repo | generation_config: %{}}, decoder, opts, [
        "encoder_hidden_states"
      ])

    ctx = Generation.compile(ctx, 2, @opts[:defn_options])
    hidden = Nx.concatenate([hidden, hidden])
    start = [50_257, 50_362, 1770, 13, 2264, 346, 353]

    cases = [
      {start, [318, 262, 46_329, 286, 262, 3504, 6097, 11, 290, 356, 389, 9675],
       [-0.0092, -0.0068, -0.2222, -0.0025, -0.0041, -0.2631] ++
         [-0.0701, -0.604, -0.0067, -0.0022, -0.2702, -0.0022]},
      {start ++ [318, 262, 46_329],
       [286, 262, 3504, 6097, 11, 290, 356, 389, 9675, 284, 7062, 465],
       [-0.0025, -0.0041, -0.2631, -0.0701, -0.604, -0.0067] ++
         [-0.0022, -0.2702, -0.0022, -0.0036, -0.0011, -0.0271]},
      {start ++ [318, 262, 46_329, 286, 262],
       [3504, 6097, 11, 290, 356, 389, 9675, 284, 7062, 465, 21_443, 13],
       [-0.2631, -0.0701, -0.604, -0.0067, -0.0022, -0.2702] ++
         [-0.0022, -0.0036, -0.0011, -0.0271, -0.4642, -0.1263]}
    ]

    check = fn tokens, ids, logprobs ->
      assert Enum.map(tokens, &hd/1) == ids

      for {[_id, logprob], expected} <- Enum.zip(tokens, logprobs) do
        assert_in_delta logprob, expected, 1.0e-3
      end
    end

    for {prompt, ids, logprobs} <- cases do
      {[tokens, []], calls} =
        count_calls(fn ->
          Generation.generate(ctx, [prompt, []], [0, 0], %{"encoder_hidden_states" => hidden})
        end)

      check.(tokens, ids, logprobs)
      # One step of the prompt and 11 steps of new tokens. The prompt step gives the
      # cross-attention cache, so the request needs no call of the cross function.
      assert calls == 1 + 11
    end

    # Rows with prompts of 7 and 12 tokens run in one group, with the shorter prompt padded in
    # the first step, and each row gives its tokens alone.
    [{short, short_ids, short_logprobs}, _, {long, long_ids, long_logprobs}] = cases

    [first, second] =
      Generation.generate(ctx, [short, long], [0, 0], %{"encoder_hidden_states" => hidden})

    check.(first, short_ids, short_logprobs)
    check.(second, long_ids, long_logprobs)
  end

  # The merged Whisper decoder takes the length of its cache from the shape of the past. In
  # :append, a row with 5, 9 or 440 valid cache rows in a buffer of 512 rows gets the logits of
  # the cache of exact length: the positions read the table of 448 rows at the valid rows, not
  # at the capacity, and the key mask hides the free rows, also with the heads in the batch.
  test "a merged decoder takes a buffer with its position offset and key mask" do
    model =
      Transmuter.load!({:hf, "Xenova/whisper-tiny.en", "onnx/decoder_model_merged.onnx"},
        backend: @opts[:backend],
        outputs: &Generation.outputs/1
      )

    repo = %{generation_config: %{}, config: %{"eos_token_id" => 50_256}}
    ctx = Generation.context(repo, model, [], ["encoder_hidden_states"])
    assert ctx.mode == :append

    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    flag = &%{"use_cache_branch" => Nx.tensor([&1], type: :u8, backend: Nx.BinaryBackend)}
    run = &Transmuter.run(&1, &1.params, Map.take(&2, &1.inputs), &3)

    hidden =
      Nx.iota({1, 1500, 384}, type: :f32, backend: @opts[:backend])
      |> Nx.remainder(17)
      |> Nx.subtract(8)
      |> Nx.divide(8)

    rows =
      for prompt <- [Enum.to_list(100..104), Enum.to_list(200..208), Enum.to_list(300..739)] do
        {inputs, _static} = Generation.prompt_inputs(model, 1, length(prompt))

        inputs =
          Map.merge(inputs, %{"input_ids" => host.([prompt]), "encoder_hidden_states" => hidden})

        first = run.(model, inputs, flag.(0))

        past =
          for {"present." <> name, value} <- first,
              into: %{},
              do: {"past_key_values." <> name, value}

        step = Map.merge(past, %{"input_ids" => host.([[50]]), "encoder_hidden_states" => hidden})
        {past, length(prompt), run.(model, step, flag.(1))["logits"]}
      end

    # Each row runs alone in a buffer of 512 rows, as generation runs the rows of one length.
    static = flag.(1)

    for {past, length, alone} <- rows do
      buffers =
        for name <- ctx.cache, into: %{} do
          free = if name in ctx.buffers, do: 512 - length, else: 0
          {name, Nx.pad(past[name], 0.0, [{0, 0, 0}, {0, 0, 0}, {0, free, 0}, {0, 0, 0}])}
        end

      step =
        Map.merge(buffers, %{
          "input_ids" => host.([[50]]),
          "encoder_hidden_states" => hidden,
          "transmuter.position_offset" => host.(length - 512),
          "transmuter.logit_index" => host.([[[0]]]),
          "transmuter.key_mask" =>
            host.([List.duplicate(1, length) ++ List.duplicate(0, 512 - length) ++ [1]])
        })

      logits = run.(ctx.model, step, static)["logits"]
      diff = Nx.subtract(logits[0], alone[0]) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
      assert diff < 1.0e-3
    end
  end

  # The cross function gives the cross-attention cache of the branch without cache from the
  # outputs of the encoder alone. The tokens give only the batch size, so a template token
  # in place of the prompt keeps the cache.
  test "the cross function of a merged decoder gives its cross-attention cache" do
    for {repo, length} <- [{"Xenova/opus-mt-en-de", 7}, {"Xenova/whisper-tiny.en", 1500}] do
      model =
        Transmuter.load!({:hf, repo, "onnx/decoder_model_merged.onnx"},
          backend: @opts[:backend],
          outputs: &Generation.outputs/1
        )

      cross = Transmuter.Generation.MergedDecoder.cross(model)
      {_type, [_batch, _length, hidden]} = model.input_types["encoder_hidden_states"]
      host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)

      encoder = %{
        "encoder_hidden_states" =>
          Nx.iota({1, length, hidden}, type: :f32, backend: @opts[:backend])
          |> Nx.remainder(17)
          |> Nx.subtract(8)
          |> Nx.divide(8),
        "encoder_attention_mask" => host.([List.duplicate(1, length)])
      }

      {inputs, static} = Generation.prompt_inputs(model, 1, 3)
      inputs = Map.merge(inputs, Map.put(encoder, "input_ids", host.([[5, 9, 14]])))
      full = Transmuter.run(model, model.params, Map.take(inputs, model.inputs), static)

      given = Map.put(encoder, "input_ids", host.([[0]]))
      outputs = Transmuter.run(cross, cross.params, Map.take(given, cross.inputs))

      assert Enum.sort(cross.outputs) ==
               full |> Map.keys() |> Enum.filter(&(&1 =~ ".encoder.")) |> Enum.sort()

      for name <- cross.outputs do
        diff = Nx.subtract(outputs[name], full[name]) |> Nx.abs() |> Nx.reduce_max()
        assert Nx.to_number(diff) < 1.0e-6
      end
    end
  end

  # A merged decoder whose position offset is one value for each row runs its prompts on the
  # branch with cache, and decodes all rows in one group. The branch with cache of gpt2 has a
  # causal table, so a step takes up to 64 tokens of each prompt, and 3 prompts of 30, 12 and
  # 5 tokens give the greedy tokens of a cache of exact length in 1 prompt step and 39 decode
  # steps. With one token of each prompt in a step, the same run takes 30 prompt steps, and
  # with one group for each length, 3 groups of 40 steps.
  @tag ci_partition: 5
  test "a merged decoder with an offset for each row decodes prompts of different lengths together" do
    {repo, model} = gpt2()

    prompts =
      for {length, row} <- [{30, 1}, {12, 2}, {5, 3}],
          do: for(i <- 1..length, do: rem(i * 37 * row, 50_000))

    ctx = Generation.context(repo, model, strategy: :greedy, max_new_tokens: 40)
    ctx = Generation.compile(ctx, 3, @opts[:defn_options])
    {rows, calls} = count_calls(fn -> Generation.generate(ctx, prompts, [0, 0, 0]) end)

    for {tokens, prompt} <- Enum.zip(rows, prompts) do
      assert Enum.map(tokens, &hd/1) == exact_greedy(model, prompt, 40)
    end

    assert calls == 1 + 39
  end

  # The result of `fun` and the compiled calls that it made.
  defp count_calls(fun) do
    pid = self()
    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :call, :stop],
      fn _event, _measurements, _metadata, _config -> if self() == pid, do: send(pid, :call) end,
      nil
    )

    result = fun.()
    :telemetry.detach(id)
    {result, receive_calls()}
  end

  defp receive_calls do
    receive do
      :call -> 1 + receive_calls()
    after
      0 -> 0
    end
  end

  # The position offset is one value for each row when the value that takes it at each read
  # has the batch on axis 0, or takes it as a new axis 0 until the batch (see MergedDecoder).
  # gpt2 reads a table at [1, n] positions, and moonshine casts [1, 1, n] positions for its
  # rotary angles. The relative bias of T5 reads the [K] positions of the keys, which take the
  # batch through the bias until the mask of each attention.
  test "a merged decoder gets a position offset for each row when its reads have the batch" do
    for repo <- ["Xenova/gpt2", "Xenova/t5-small", "onnx-community/moonshine-base-ONNX"] do
      source = {:hf, repo, "onnx/decoder_model_merged.onnx"}
      rewritten = source |> Transmuter.load!() |> Generation.MergedDecoder.rewrite(1)
      offset = rewritten.input_types["transmuter.position_offset"]
      assert offset == {:s64, ["batch_size", 1]}, repo
    end
  end

  # A merged decoder that reads the position of each new token from a static table keeps its
  # buffer within the table, as with the causal table of GPT-2 below. A step at a buffer of C
  # rows reads its first new token at C + k, the index of the read, so the buffer has at most
  # rows - k - 1 rows. Marian reads Gather(table, Range(L, L + T)) of 512 rows, so k is 0, and
  # Florence-2 adds the offset 2 of BART to that range on a table of 1026 rows, so k is 2. A
  # position past the table would read a clamped row on EXLA.
  test "a merged decoder keeps its buffer within its position table" do
    for {repo, max_capacity} <- [
          {"Xenova/opus-mt-en-de", 511},
          {"onnx-community/Florence-2-base-ft", 1023}
        ] do
      rewritten =
        {:hf, repo, "onnx/decoder_model_merged.onnx"}
        |> Transmuter.load!(backend: Nx.BinaryBackend)
        |> Generation.MergedDecoder.rewrite(1)

      assert rewritten[:max_capacity] == max_capacity, repo
    end
  end

  # The GPT-2 export slices a causal table of 1024 rows at the length of its cache. Its rows
  # bound the buffer and the positions: 900 + 32 tokens take a buffer of 1023 rows, not 1024,
  # and give the greedy tokens of the cache of exact length, and 900 + 132 tokens raise at the
  # step that does not fit. They do not bound the keys of a step: the prompt of 900 tokens runs
  # on the branch with cache in a step of 512 tokens at 1023 rows, which reads 1535 keys of the
  # causal table that the rewrite extends.
  test "a merged decoder keeps its buffer within its causal table" do
    {repo, model} = gpt2()
    prompt = for i <- 1..900, do: rem(i * 37, 50_000)
    ctx = Generation.context(repo, model, max_new_tokens: 32)
    assert {ctx.mode, ctx.max_capacity} == {:append, 1023}

    [tokens] =
      Generation.generate(Generation.compile(ctx, 1, @opts[:defn_options]), [prompt], [0])

    assert Enum.map(tokens, &hd/1) == exact_greedy(model, prompt, 32)

    long = Generation.context(repo, model, max_new_tokens: 132)
    long = Generation.compile(long, 1, @opts[:defn_options])

    assert_raise ArgumentError, ~r/the 1023 rows/, fn ->
      Generation.generate(long, [prompt], [0])
    end
  end

  # A merged decoder whose rows cannot join runs its prompts on the branch without cache, and
  # the prompt step of each length writes its own rows of the buffer of GPT-2. So the rows of a
  # group are the sum of its prompt lengths and the new tokens. GPT-2 gets one more cache entry
  # that no attention reads: the branch without cache makes it from the tokens, and the branch
  # with cache keeps it. So its cache reads other values than the outputs of an encoder, and
  # its rows cannot join. Prompts of 600, 500
  # and 400 tokens with 16 new tokens need 1515 rows in one group, more than the 1023 rows of
  # the causal table. So 600 runs alone, and 500 and 400 run as a group of 915 rows: 1 + 15 and
  # 2 + 15 steps, and each prompt gives the tokens that it gives alone.
  @tag ci_partition: 5
  test "a merged decoder whose rows cannot join starts a new group when the prompts do not fit" do
    {repo, model} = gpt2()
    {extra, present} = {"past_key_values.extra.key", "present.extra.key"}
    node = &%NodeProto{op_type: &1, name: &2, input: &3, output: [&4], attribute: &5}
    axes = &%AttributeProto{name: "axes", type: :INTS, ints: &1}

    # The branch without cache makes the entry from the tokens, and the branch with cache gives an
    # empty present, so the entry keeps its value, as a cross-attention cache that does not come
    # from an encoder.
    branch = fn
      graph, "then_branch" ->
        shape = %TensorProto{dims: [4], data_type: 7, int64_data: [1, 1, 0, 1]}

        nodes = [
          node.("Constant", "extra_shape", [], "extra_shape", [
            %AttributeProto{name: "value", type: :TENSOR, t: shape}
          ]),
          node.("ConstantOfShape", "extra", ["extra_shape"], present, [])
        ]

        %{
          graph
          | node: graph.node ++ nodes,
            output: graph.output ++ [%ValueInfoProto{name: present}]
        }

      graph, "else_branch" ->
        nodes = [
          node.("Unsqueeze", "extra_axes", ["input_ids"], "extra_ids", [axes.([1, 3])]),
          node.("Cast", "extra", ["extra_ids"], present, [
            %AttributeProto{name: "to", type: :INT, i: 1}
          ])
        ]

        %{
          graph
          | node: graph.node ++ nodes,
            output: graph.output ++ [%ValueInfoProto{name: present}]
        }
    end

    nodes =
      Enum.map(model.nodes, fn
        node = %{op_type: "If"} ->
          attribute = Enum.map(node.attribute, &%{&1 | g: branch.(&1.g, &1.name)})
          %{node | output: node.output ++ [present], attribute: attribute}

        node ->
          node
      end)

    model = %{
      model
      | nodes: nodes,
        inputs: model.inputs ++ [extra],
        input_types:
          Map.put(model.input_types, extra, {:f32, ["batch_size", 1, "past_sequence_length", 1]}),
        outputs: model.outputs ++ [present]
    }

    prompts = gpt2_prompts([600, 500, 400])
    ctx = Generation.context(repo, model, max_new_tokens: 16)
    assert Generation.cannot_join(ctx) =~ "reads other values than the outputs of the encoder"
    single = Generation.compile(ctx, 1, @opts[:defn_options])
    ctx = Generation.compile(ctx, 3, @opts[:defn_options])
    {rows, calls} = count_calls(fn -> Generation.generate(ctx, prompts, [0, 0, 0]) end)

    for {tokens, prompt} <- Enum.zip(rows, prompts) do
      assert tokens == hd(Generation.generate(single, [prompt], [0]))
    end

    assert calls == 1 + 15 + 2 + 15
  end

  # A request with beams takes the rows of one slot, and its prompt runs in the steps of the
  # group as a prompt without beams does (see "Beam search"). So each row of GPT-2 counts only
  # its own rows, and prompts of 600, 500 and 400 tokens with 16 new tokens share one group,
  # although their sum is more than the 1023 rows of the causal table: 3 prompt steps and 15
  # steps of new tokens. Each prompt gives the tokens that it gives alone.
  test "the beams of a merged decoder share one group when each row fits its causal table" do
    {repo, model} = gpt2()
    prompts = gpt2_prompts([600, 500, 400])
    ctx = Generation.context(repo, model, num_beams: 2, max_new_tokens: 16)
    single = Generation.compile(ctx, 1, @opts[:defn_options])
    ctx = Generation.compile(ctx, 3, @opts[:defn_options])
    {rows, calls} = count_calls(fn -> Generation.generate(ctx, prompts, [0, 0, 0]) end)

    for {tokens, prompt} <- Enum.zip(rows, prompts) do
      assert tokens == hd(Generation.generate(single, [prompt], [0]))
    end

    assert calls == 3 + 15
  end

  # When requests can join, each row of GPT-2 runs its prompt on the branch with cache and
  # counts only its own rows, so prompts of 600, 500 and 400 tokens share one group. The first
  # step takes 512 tokens of each prompt, the smallest width that holds the shortest prompt,
  # and ends the prompts of 500 and 400 tokens. The other two rows then take a new token in
  # each step, so the prompt of 600 tokens takes 64 and then 24 tokens. The write offset ends
  # at 655 rows: 3 prompt steps and 15 steps of new tokens, and each row gives the greedy
  # tokens of the cache of exact length.
  @tag ci_partition: 5
  test "the rows of a merged decoder share one group when each row fits its causal table" do
    {repo, model} = gpt2()
    prompts = gpt2_prompts([600, 500, 400])
    ctx = Generation.context(repo, model, strategy: :greedy, max_new_tokens: 16)
    ctx = Generation.compile(ctx, 3, @opts[:defn_options])
    {rows, calls} = count_calls(fn -> Generation.generate(ctx, prompts, [0, 0, 0]) end)

    for {tokens, prompt} <- Enum.zip(rows, prompts) do
      assert Enum.map(tokens, &hd/1) == exact_greedy(model, prompt, 16)
    end

    assert calls == 3 + 15
  end

  defp gpt2_prompts(lengths) do
    for {length, row} <- Enum.with_index(lengths, 1),
        do: for(i <- 1..length, do: rem(i * 37 * row, 50_000))
  end

  # A merged decoder that the rewrite moves to :append starts at 32 rows, and other decoders
  # at 256 rows. In GPT-2, a batch of 3 prompts of 30 tokens takes 64 rows (the prompt and a
  # margin of 16 rows), which grow to 128 rows at the step of the 65th row, and each row gives
  # the greedy tokens of the cache of exact length. In SmolLM2, prompts of 240 tokens take 256
  # rows, which grow by 64 rows to 320 rows, not to the next power of two. The capacities are
  # those of the compiled steps, with the first one from Generation.compile/3.
  test "the buffers start at the capacity of the decoder and grow when a step does not fit" do
    {repo, model} = gpt2()
    prompts = for row <- 1..3, do: for(i <- 1..30, do: rem(i * 37 * row, 50_000))
    {rows, capacities} = capacities(repo, model, prompts)
    assert capacities == [32, 64, 128]

    for {tokens, prompt} <- Enum.zip(rows, prompts) do
      assert Enum.map(tokens, &hd/1) == exact_greedy(model, prompt, 40)
    end

    opts = [outputs: &Generation.outputs/1, variant: :q4] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :q4)
    prompts = for row <- 1..2, do: for(i <- 1..240, do: rem(i * 37 * row, 49_000))
    assert {_rows, [256, 320]} = capacities(%{repo | generation_config: %{}}, model, prompts)
  end

  # In :in_place, GroupQueryAttention counts the valid rows of each row from the mask, so a
  # growth must keep the rows and the mask of each row. A prompt of 240 tokens takes 256 rows,
  # which grow to 320 rows. In a batch with a prompt of 500 tokens, the buffer starts at 640
  # rows and does not grow, and the prompt gives the same tokens.
  test "a growth of the buffers in :in_place keeps the tokens of each row" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{}}
    assert Generation.context(repo, model, []).mode == :in_place
    prompt = for i <- 1..240, do: rem(i * 37, 49_000)
    long = for i <- 1..500, do: rem(i * 53, 49_000)

    assert {[grown], [256, 320]} = capacities(repo, model, [prompt])
    assert {[fits, _long], [256, 640]} = capacities(repo, model, [prompt, long])
    assert Enum.map(grown, &hd/1) == Enum.map(fits, &hd/1)
  end

  # A move frees each buffer of the cache right after the call that reads it, while the call
  # can still run on the device. Each buffer that it gives must equal the same rows of the
  # buffers before the move bit for bit: a growth in :in_place from 256 to 384 rows pads each
  # buffer and the tokens with zeros, in two steps, and a compaction in :append from 320 to 256
  # rows takes the valid rows of each row to its front and keeps the first 256 rows. The
  # buffers before the move are free after it.
  test "a move of the buffers one at a time keeps each buffer bit for bit" do
    for {source, mode, from, to} <- [
          {"HuggingFaceTB/SmolLM2-135M-Instruct", :in_place, 256, 384},
          {"onnx-community/SmolLM2-135M-Instruct-ONNX", :append, 320, 256}
        ] do
      opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
      {repo, model, _tokenizer} = Transmuter.Serving.load!({:hf, source}, opts, :fp32)
      ctx = Generation.context(%{repo | generation_config: %{}}, model, [])
      assert ctx.mode == mode
      ctx = Generation.compile(ctx, 3, @opts[:defn_options])
      group = Generation.open(ctx, 3, from)
      assert group.state.capacity == from
      Generation.release(Map.values(Map.take(group.state.cache, ctx.buffers)), [])

      filled = fn tensor, i ->
        shape = Nx.shape(tensor)
        iota = Nx.iota(shape, type: Nx.type(tensor), backend: ctx.backend)
        Nx.add(iota, i * Nx.size(shape))
      end

      cache =
        ctx.buffers
        |> Enum.with_index(1)
        |> Map.new(fn {name, i} -> {name, filled.(group.state.cache[name], i)} end)

      history = filled.(group.state.history, 0)
      valid = [[{200, 20}, {0, 40}], [{0, 150}], []]
      state = %{group.state | cache: Map.merge(group.state.cache, cache), history: history}
      group = %{group | state: %{state | valid: valid, used: 220}, done: [false, false, false]}

      # The rows of each row after the move: all rows in :in_place, and the valid rows in
      # :append, in their order, with row 0 after them, as in compact/3.
      index =
        for ranges <- valid do
          rows = for {start, n} <- Enum.reverse(ranges), row <- start..(start + n - 1)//1, do: row
          if mode == :append, do: rows ++ List.duplicate(0, from - length(rows)), else: []
        end

      resize = fn tensor, axis ->
        if to > from do
          padding = List.duplicate({0, 0, 0}, Nx.rank(tensor))
          Nx.pad(tensor, 0, List.replace_at(padding, axis, {0, to - from, 0}))
        else
          Nx.slice_along_axis(tensor, 0, to, axis: axis)
        end
      end

      expected =
        Map.new(cache, fn {name, buffer} ->
          taken =
            if mode == :append,
              do:
                Nx.stack(
                  for {rows, b} <- Enum.with_index(index),
                      do: Nx.take(buffer[b], Nx.tensor(rows), axis: 1)
                ),
              else: buffer

          {name, resize.(taken, 2)}
        end)

      expected_history = resize.(history, 1)
      moved = Generation.move(ctx, group, to)
      assert moved.state.capacity == to

      for {name, buffer} <- expected do
        assert Nx.to_binary(moved.state.cache[name]) == Nx.to_binary(buffer), name
      end

      assert Nx.to_binary(moved.state.history) == Nx.to_binary(expected_history)

      freed? = &(Nx.backend_deallocate(&1) == :already_deallocated)

      assert Enum.all?([history | Map.values(cache)], freed?)

      Generation.release([expected_history | Map.values(expected)], [])
      Generation.finish(moved)
    end
  end

  # The step of a growth is a quarter of the power of two below the rows, at least 64 rows. An
  # answer of 600 tokens to a prompt of 10 tokens grows by 64 rows up to 512 rows, and then by
  # 128 rows, so it compiles 6 capacities. Steps of 64 rows would compile 7, and powers of two
  # 3, with steps that run at up to twice the rows that they need. A group opened for 1 to 256
  # rows has the smallest capacity, and the step changes after each power of two. A group
  # needs a compiled context.
  @tag ci_partition: 4
  test "the buffers grow by a quarter of the power of two below their rows" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    prompt = for i <- 1..10, do: rem(i * 37, 49_000)
    limits = [max_new_tokens: 600, min_new_tokens: 600]

    assert {[tokens], [256, 320, 384, 448, 512, 640]} =
             capacities(%{repo | generation_config: %{}}, model, [prompt], limits)

    assert length(tokens) == 600

    ctx = Generation.context(%{repo | generation_config: %{}}, model, [])

    assert_raise ArgumentError, ~r/needs a context from compile/, fn ->
      Generation.open(ctx, 1)
    end

    ctx = Generation.compile(ctx, 1, @opts[:defn_options])

    for {rows, capacity} <- [
          {1, 256},
          {256, 256},
          {257, 320},
          {512, 512},
          {513, 640},
          {1025, 1280}
        ] do
      group = Generation.open(ctx, 1, rows)
      assert group.state.capacity == capacity, inspect(rows)
      Generation.finish(group)
    end
  end

  # In :append, all rows of a step write at one offset, so the parts of prompts of 229, 31 and
  # 4 tokens leave gap rows in the shorter rows. The middle row ends early, at a token of its
  # own answer that the longest row does not give. The longest row then runs its 40 steps and
  # needs 269 rows, so the step that does not fit moves the valid rows to the front of buffers
  # of 320 rows. Each row gives the tokens that it gives alone, where it has no gap rows.
  @essay "The printing press changed Europe in the fifteenth century. Before it, scribes copied each book by hand, and a single copy of a long text could take months. Johannes Gutenberg combined movable metal type, an oil-based ink and a screw press adapted from wine making. His workshop in Mainz printed a Bible around 1455, and within fifty years presses ran in more than two hundred cities. Books became cheaper, and more people learned to read. Scholars could compare identical copies of a text, so errors were easier to find and correct. Pamphlets spread news and arguments quickly, and the Reformation used them to reach ordinary readers. Printers also standardized spelling and grammar, because they wanted their books to sell in many regions. Over time, the press helped science, as researchers shared tables, maps and drawings that stayed the same in every copy. Newspapers appeared in the seventeenth century, and by the nineteenth century steam-powered presses printed thousands of pages each hour. Today historians still debate how fast these changes came, but most agree that the press made knowledge easier to keep. In the next part of this essay, we look at"
  @fox "A fox lived near a wide river at the edge of an old forest. Every morning she walked along the bank and watched the water. One day she saw"
  @tag ci_partition: 10
  test "rows of :append keep their tokens with gap rows, a row that ends early and a growth" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{}}
    assert Generation.context(repo, model, []).mode == :append

    prompts =
      for text <- [@essay, @fox, "Once upon a time"] do
        {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
        Transmuter.Tokenizer.ids(tokenizer, encoding)
      end

    assert Enum.map(prompts, &length/1) == [229, 31, 4]
    [long, middle, _short] = prompts
    {[answer], _capacities} = capacities(repo, model, [middle])
    {[other], _capacities} = capacities(repo, model, [long])
    other = Enum.map(other, &hd/1)
    eos = answer |> Enum.map(&hd/1) |> Enum.drop(4) |> Enum.find(&(&1 not in other))
    repo = %{repo | generation_config: %{"eos_token_id" => eos}}

    {rows, capacities} = capacities(repo, model, prompts)
    alone = for prompt <- prompts, do: hd(elem(capacities(repo, model, [prompt]), 0))

    assert rows == alone
    assert length(hd(rows)) == 40
    assert length(Enum.at(rows, 1)) < 40
    assert capacities == [256, 320]
  end

  # A request joins a running group with admit/4: its prompt runs in the same steps as the
  # next tokens of the other rows. The key of a row folds the number of new tokens of the
  # row, so a request that joins at a later step gives the tokens that it gives alone, with
  # greedy selection and with sampling. A row that ends early is free for the next request,
  # which also gives its tokens alone. Both cache modes of buffers run the same requests.
  @tag ci_partition: 10
  test "requests that join a running group give the tokens that they give alone" do
    sources = [
      {{:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}, :append},
      {{:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, :in_place}
    ]

    for {source, mode} <- sources,
        opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts,
        {repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :fp32),
        strategy <- [:greedy, :sampling] do
      repo = %{repo | generation_config: %{}}
      ctx = Generation.context(repo, model, strategy: strategy, max_new_tokens: 10)
      assert ctx.mode == mode

      [fox, story, rainbow] =
        for text <- [@fox, "Once upon a time", "Explain how a rainbow forms."] do
          {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
          Transmuter.Tokenizer.ids(tokenizer, encoding)
        end

      single = Generation.compile(ctx, 1, @opts[:defn_options])

      alone = fn prompt, seed ->
        single |> Generation.generate([prompt], [seed]) |> hd() |> Enum.map(&hd/1)
      end

      request = &%{row: &1, prompt: &2, seed: &3, budget: &4}
      ctx = Generation.compile(ctx, 2, @opts[:defn_options])

      # The fox runs alone for 3 steps, then the story joins. The story ends after 4 tokens,
      # and the rainbow takes its row while the fox still runs.
      group =
        ctx |> Generation.open(2) |> then(&Generation.admit(ctx, &1, [request.(0, fox, 7, 10)]))

      group = Enum.reduce(1..3, group, fn _step, group -> Generation.next(ctx, group) end)
      group = Generation.admit(ctx, group, [request.(1, story, 11, 4)])
      group = run_until(ctx, group, &Enum.at(&1.done, 1))
      story_tokens = row_tokens(group, 1)
      group = Generation.admit(ctx, group, [request.(1, rainbow, 13, 10)])
      group = run_until(ctx, group, &Enum.all?(&1.done))

      assert row_tokens(group, 0) == alone.(fox, 7)
      assert story_tokens == Enum.take(alone.(story, 11), 4)
      assert row_tokens(group, 1) == alone.(rainbow, 13)
    end
  end

  # A decoder with a recurrent state: the short convolution of LFM2 (past_conv). The references
  # are the greedy tokens of ONNX Runtime on this export, see test/support/pipeline_references.py.
  # Each prompt gives them alone, in a batch, in decode loops and when it joins a running row. A
  # prompt of one token gives them in a row that an earlier request used, whose state the
  # admission sets to zero. The short convolution of the larger LFM2 exports zeroes its inputs
  # with the last columns of the attention mask. The tiny export does not read the mask, so the
  # test adds that read. In the layout of ONNX, these columns are 1 for the tokens of the step,
  # so the tokens stay those of ONNX Runtime. The tiny Granite 4.0 H export gives the same tokens
  # without its state, so the test does not use it.
  @tag ci_partition: 10
  test "a decoder with a recurrent state gives the tokens of ONNX Runtime" do
    source = "onnx-internal-testing/tiny-random-Lfm2ForCausalLM"
    repo = Transmuter.Repo.load!({:hf, source})
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    opts = [outputs: &Generation.outputs/1, backend: @opts[:backend]]
    model = repo |> Transmuter.Repo.load_component!("model", :fp32, opts) |> mask_conv()
    prompts = [first, second] = [[1, 37, 74, 111, 148], [1, 41, 82, 123, 164, 205, 246, 287, 328]]
    first_tokens = [33_320, 60_239, 1123, 13_334, 16_302, 60_977, 48_362, 30_437]
    second_tokens = [41_645, 41_173, 60_239, 27_014, 54_627, 63_324, 41_645, 65_531]
    ids = &Enum.map(&1, fn row -> Enum.map(row, fn token -> hd(token) end) end)

    compile = fn steps ->
      ctx = Generation.context(repo, model, max_new_tokens: 8, decode_steps: steps)
      assert ctx.states == ["past_conv.1"] and ctx.widths.with_cache == [1]
      assert "transmuter.token_mask" in ctx.model.inputs
      Generation.compile(ctx, 2, @opts[:defn_options])
    end

    ctx = compile.(1)
    assert ids.(Generation.generate(ctx, [first, []], [0, 0])) == [first_tokens, []]
    assert ids.(Generation.generate(ctx, prompts, [0, 0])) == [first_tokens, second_tokens]

    assert ids.(Generation.generate(compile.(4), prompts, [0, 0])) == [
             first_tokens,
             second_tokens
           ]

    request = &%{row: &1, prompt: &2, seed: 0, budget: 8}
    group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, first)])
    group = Enum.reduce(1..3, group, fn _step, group -> Generation.next(ctx, group) end)
    group = Generation.admit(ctx, group, [request.(1, second)])
    group = run_until(ctx, group, &Enum.at(&1.done, 0))
    assert row_tokens(group, 0) == first_tokens

    # Row 1 still runs. The convolution of a prompt of one token reads the state of its row, so
    # a state that the admission did not set to zero gives other tokens.
    group = Generation.admit(ctx, group, [request.(0, [1])])
    group = run_until(ctx, group, &Enum.all?(&1.done))
    assert row_tokens(group, 0) == [5570, 38_892, 45_625, 27_809, 62_419, 5570, 19_449, 52_591]
    assert row_tokens(group, 1) == second_tokens
    Generation.finish(group)
  end

  # The read of the mask before the short convolution of the larger LFM2 exports: the inputs of
  # the convolution take the last columns of the mask, as many as the tokens of the step.
  defp mask_conv(model) do
    index =
      Enum.find_index(
        model.nodes,
        &match?(%{op_type: "Concat", input: ["past_conv." <> _, _]}, &1)
      )

    concat = Enum.at(model.nodes, index)
    s64 = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    gnode = &%NodeProto{op_type: &1, name: hd(&3), input: &2, output: &3}

    reads = [
      gnode.("Shape", ["input_ids"], ["mask.shape"]),
      gnode.("Gather", ["mask.shape", "mask.one"], ["mask.length"]),
      gnode.("Neg", ["mask.length"], ["mask.start"]),
      gnode.("Unsqueeze", ["mask.start", "mask.axis0"], ["mask.starts"]),
      gnode.("Slice", ~w(attention_mask mask.starts mask.end mask.axis1), ["mask.tokens"]),
      %{
        gnode.("Cast", ["mask.tokens"], ["mask.float"])
        | attribute: [%AttributeProto{name: "to", type: :INT, i: 1}]
      },
      gnode.("Unsqueeze", ["mask.float", "mask.axis1"], ["mask.columns"]),
      gnode.("Mul", [Enum.at(concat.input, 1), "mask.columns"], ["mask.inputs"])
    ]

    constants = %{
      "mask.one" => s64.(1),
      "mask.axis0" => s64.([0]),
      "mask.axis1" => s64.([1]),
      "mask.end" => s64.([2 ** 62])
    }

    concat = %{concat | input: List.replace_at(concat.input, 1, "mask.inputs")}
    nodes = model.nodes |> List.replace_at(index, concat) |> List.insert_at(index, reads)
    %{model | nodes: List.flatten(nodes), static: Map.merge(model.static, constants)}
  end

  # By default in :in_place, the prompt of a new row runs in the steps of the group: each step
  # combines decode tokens and up to two chunks. The first step takes both 5 and 23 tokens.
  # The next two steps take 256 and 44. The first 64 tokens of the prompt of 300 tokens go
  # into the store from its row, which starts at the first row of the buffers. Then 2 prompts
  # start with this stored prefix and run only the 9 and 40 tokens after it. Each row gives
  # the tokens and the log-probabilities of its prompt alone, with greedy selection and with
  # sampling.
  @tag ci_partition: 10
  test "new prompts run in ragged steps with the rows that run and give the tokens of each prompt" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{}}
    prompt = fn n, k -> for i <- 1..n, do: rem(i * 37 + k * 101, 49_000) + 100 end
    [running | others] = for {n, k} <- [{30, 1}, {5, 2}, {23, 3}, {300, 4}], do: prompt.(n, k)
    prefix = Enum.take(List.last(others), 64)
    prefixed = for {n, k} <- [{9, 5}, {40, 6}], do: prefix ++ prompt.(n, k)

    for strategy <- [:greedy, :sampling] do
      ctx =
        Generation.context(repo, model,
          strategy: strategy,
          max_new_tokens: 12,
          token_logprobs: true
        )

      assert "transmuter.chunk_row" in ctx.model.inputs
      single = Generation.compile(ctx, 1, @opts[:defn_options])
      alone = &(single |> Generation.generate([&1], [&2]) |> hd())
      ctx = Generation.compile(ctx, 8, @opts[:defn_options])
      request = &%{row: &1, prompt: &2, seed: &1 + 3, budget: 12}

      group = Generation.admit(ctx, Generation.open(ctx, 8), [request.(0, running)])
      group = Generation.next(ctx, group)
      new_rows = for {p, row} <- Enum.zip(others, 1..3), do: request.(row, p)
      group = Generation.admit(ctx, group, new_rows)
      first? = fn rows -> &Enum.all?(rows, fn row -> Enum.at(&1.ids, row) != [] end) end
      {group, steps} = steps_until(ctx, group, first?.(1..3))
      assert {steps, length(Enum.at(group.ids, 0))} == {3, 4}, inspect({strategy, steps})

      store = Generation.prefix_store(ctx, 1, 512)
      store = Generation.store_prefix(ctx, group, store, 3, 0, 64)

      with_prefix =
        for {p, row} <- Enum.zip(prefixed, 4..5),
            do: Map.put(request.(row, p), :prefix, %{store: store, slot: 0, size: 64})

      group = Generation.admit(ctx, group, with_prefix)
      {group, steps} = steps_until(ctx, group, first?.(4..5))
      assert steps == 1, inspect(strategy)
      group = run_until(ctx, group, &Enum.all?(&1.done))

      for {p, row} <- Enum.zip([running | others] ++ prefixed, 0..5) do
        expected = alone.(p, row + 3)
        got = Generation.row_tokens(group, row)
        assert Enum.map(got, &hd/1) == Enum.map(expected, &hd/1), inspect({strategy, row})

        for {[_id, a], [_id2, b]} <- Enum.zip(got, expected),
            do: assert_in_delta(a, b, 1.0e-4, inspect({strategy, row}))
      end

      Generation.finish(group)
      Generation.release(Map.values(store), [])
    end
  end

  # The token of the chunk row follows its padded prompt. Up to 128 tokens fit in the
  # initial buffers. The next width needs 257 rows, so the buffers grow to 320 rows.
  @tag ci_partition: 10
  test "a joining prompt grows the buffers only when its padded chunk and token need it" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    ctx = Generation.context(repo, model, max_new_tokens: 6)
    prompt = fn n, k -> for i <- 1..n, do: rem(i * k, 49_000) + 100 end
    short = prompt.(10, 37)
    single = Generation.compile(ctx, 1, @opts[:defn_options])
    alone = &(single |> Generation.generate([&1], [0]) |> hd() |> Enum.map(fn [id] -> id end))
    ctx = Generation.compile(ctx, 2, @opts[:defn_options])
    request = &%{row: &1, prompt: &2, seed: 0, budget: 6}

    cases = [{65, 129, 256}, {128, 133, 256}, {129, 257, 320}, {256, 261, 320}]

    for {tokens, needed, capacity} <- cases do
      long = prompt.(tokens, 53)
      joining = request.(1, long)
      group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, short)])
      group = Generation.next(ctx, group)
      assert group.state.capacity == 256
      assert Generation.rows_needed(ctx, group, [joining]) == needed
      group = Generation.next(ctx, Generation.admit(ctx, group, [joining]))
      assert {group.state.capacity, length(Enum.at(group.ids, 1))} == {capacity, 1}
      group = run_until(ctx, group, &Enum.all?(&1.done))
      assert row_tokens(group, 0) == alone.(short)
      assert row_tokens(group, 1) == alone.(long)
      Generation.finish(group)
    end
  end

  # In :in_place, each row writes from the first row of the buffers, so its valid rows start
  # there, also when it joins a group that runs, whose write offset is past them. A prompt of
  # 70 tokens joins a row that runs, in the steps of joins, and the first 64 rows of its row go
  # into the store. A later prompt starts with that prefix and gives the tokens that it gives
  # alone. With ragged_prompts: false, the prompt runs in joins.
  @tag ci_partition: 10
  test "a prefix stored from a row that joined a running group gives the tokens of its prompt" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    prompt = fn n, k -> for i <- 1..n, do: rem(i * 37 + k * 101, 49_000) + 100 end
    [running, joining] = [prompt.(30, 1), prompt.(70, 2)]
    prefixed = Enum.take(joining, 64) ++ prompt.(9, 3)

    ctx =
      Generation.context(repo, model,
        max_new_tokens: 6,
        ragged_prompts: false
      )

    assert ctx.mode == :in_place
    single = Generation.compile(ctx, 1, @opts[:defn_options])
    alone = &(single |> Generation.generate([&1], [0]) |> hd() |> Enum.map(fn [id] -> id end))
    ctx = Generation.compile(ctx, 3, @opts[:defn_options])
    request = &%{row: &1, prompt: &2, seed: 0, budget: 6}

    group = Generation.admit(ctx, Generation.open(ctx, 3), [request.(0, running)])
    group = run_until(ctx, group, &(length(Enum.at(&1.ids, 0)) == 2))
    group = Generation.admit(ctx, group, [request.(1, joining)])
    group = run_until(ctx, group, &(Enum.at(&1.ids, 1) != []))
    store = Generation.prefix_store(ctx, 1, 512)
    store = Generation.store_prefix(ctx, group, store, 1, 0, 64)
    prefix = %{store: store, slot: 0, size: 64}
    group = Generation.admit(ctx, group, [Map.put(request.(2, prefixed), :prefix, prefix)])
    group = run_until(ctx, group, &Enum.all?(&1.done))
    assert row_tokens(group, 2) == alone.(prefixed)
    Generation.finish(group)
    Generation.release(Map.values(store), [])
  end

  # A request with a stored prefix starts its row after the prefix, so the rows that it needs
  # count its chunks from there (see rows_needed/3). A prompt of 300 tokens with a prefix of
  # 128 runs the other 172 tokens in one chunk of 256 while row 0 runs, which writes up to row
  # 385 (128 + 256 + 1). Its chunks from row 0 would write only 321 rows. The request then
  # gives the tokens that it gives alone.
  @tag ci_partition: 10
  test "the rows that a request needs count its chunks from its stored prefix" do
    {ctx, single, request} = ragged_context(%{"eos_token_id" => -1})
    prompt = fn n, k -> for i <- 1..n, do: rem(i * 37 + k * 101, 49_000) + 100 end
    [running, prefixed] = [prompt.(20, 1), prompt.(300, 2)]
    store = Generation.prefix_store(ctx, 1, 512)
    first = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, prefixed, 6)])
    first = run_until(ctx, first, &(Enum.at(&1.ids, 0) != []))
    store = Generation.store_prefix(ctx, first, store, 0, 0, 128)
    Generation.finish(first)

    group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, running, 12)])
    group = Generation.next(ctx, group)
    joining = Map.put(request.(1, prefixed, 2), :prefix, %{store: store, slot: 0, size: 128})
    assert Generation.rows_needed(ctx, group, [joining]) == 385
    group = run_until(ctx, Generation.admit(ctx, group, [joining]), &Enum.all?(&1.done))
    alone = single |> Generation.generate([prefixed], [0]) |> hd() |> Enum.map(&hd/1)
    assert row_tokens(group, 1) == Enum.take(alone, 2)
    Generation.finish(group)
    Generation.release(Map.values(store), [])
  end

  # A chunk takes only the widths whose padded rows fit the largest capacity after its row
  # (see plan/4). With 1024 rows, a prompt of 1000 tokens joins a row that runs in chunks of
  # 256, 256, 256, 128 and 64 up to row 960, then of 16, and its last chunk writes up to row
  # 1009. With chunks of 256 only, its last chunk would need 1025 rows, and the request would
  # wait for the group to end. It gives the tokens that it gives alone.
  @tag ci_partition: 10
  test "a chunk near the largest capacity takes a width that fits" do
    {ctx, single, request} = ragged_context(%{"eos_token_id" => -1})
    ctx = %{ctx | max_capacity: 1024}
    prompt = fn n, k -> for i <- 1..n, do: rem(i * 37 + k * 101, 49_000) + 100 end
    [running, long] = [prompt.(20, 1), prompt.(1000, 3)]
    group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, running, 30)])
    group = Generation.next(ctx, group)
    assert Generation.rows_needed(ctx, group, [request.(1, long, 4)]) == 1009
    group = Generation.admit(ctx, group, [request.(1, long, 4)])
    group = run_until(ctx, group, &(Enum.at(&1.ids, 1) != []))
    assert length(Enum.at(group.ids, 0)) == 9
    group = run_until(ctx, group, &Enum.at(&1.done, 1))
    alone = single |> Generation.generate([long], [0]) |> hd() |> Enum.map(&hd/1)
    assert row_tokens(group, 1) == Enum.take(alone, 4)
    Generation.finish(group)
  end

  test "an unfinished prompt fits after a ragged step near the capacity" do
    {ctx, _, request} = ragged_context(%{"eos_token_id" => -1})
    ctx = Generation.fit_prompt_width(%{ctx | max_capacity: 1280}, 2, 0, 1_000_000)
    requests = [request.(0, List.duplicate(4, 1210), 2), request.(1, List.duplicate(5, 1278), 2)]
    group = Generation.open(ctx, 2)
    assert Generation.rows_needed(ctx, group, requests) == 1279
    running = request.(0, List.duplicate(4, 1210), 16)
    mixed = [running, List.last(requests)]
    assert Generation.rows_needed(ctx, group, mixed) == 1279
    group = Generation.admit(ctx, group, mixed)
    group = run_until(ctx, group, &Enum.all?(&1.done))
    assert length(row_tokens(group, 1)) == 2
    Generation.finish(group)
  end

  # Row 2 already has 256 keys. It needs room for the padded chunk and its
  # extra token, even though only 44 real tokens remain. Row 1 starts at zero.
  @tag ci_partition: 10
  test "the second chunk limits the shared width and the admission counts both writes" do
    {ctx, single, request} = ragged_context(%{"eos_token_id" => -1}, 3)
    prompts = for n <- [10, 155, 300], do: Enum.to_list(1..n)
    [running, joining, long] = Enum.with_index(prompts, &request.(&2, &1, 6))

    expected =
      for prompt <- prompts do
        single |> Generation.generate([prompt], [0]) |> hd() |> Enum.take(6) |> Enum.map(&hd/1)
      end

    for {capacity, needed, taken} <- [{384, 321, 64}, {1024, 385, 128}] do
      ctx = %{ctx | max_capacity: capacity}
      group = Generation.next(ctx, Generation.admit(ctx, Generation.open(ctx, 3), [running]))
      group = Generation.next(ctx, Generation.admit(ctx, group, [long]))
      assert group.state.lengths == [11, 0, 256]
      assert Generation.rows_needed(ctx, group, [joining]) == needed
      group = Generation.next(ctx, Generation.admit(ctx, group, [joining]))
      assert group.state.lengths == [12, taken, 300]
      group = run_until(ctx, group, &Enum.all?(&1.done))
      assert Enum.map(0..2, &row_tokens(group, &1)) == expected
      Generation.finish(group)
    end
  end

  defp ragged_context(generation_config, rows \\ 2) do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: generation_config}
    ctx = Generation.context(repo, model, max_new_tokens: 30)
    single = Generation.compile(ctx, 1, @opts[:defn_options])
    request = &%{row: &1, prompt: &2, seed: 0, budget: &3}
    {Generation.compile(ctx, rows, @opts[:defn_options]), single, request}
  end

  # An incremental loop runs up to 4 steps in one call, and stops each row in the graph at an eos
  # token or at its budget. The rows get their first tokens in calls of 1, 2 and 4 steps, one
  # row stops at an eos token inside a call, and 10 new tokens are not a multiple of 4. The
  # loops give the tokens and the log-probabilities of one step for each call, in both cache
  # modes of buffers, with greedy selection and with sampling.
  @tag ci_partition: 10
  test "decode loops give the tokens and log-probabilities of one step for each call" do
    sources = [
      {{:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}, :append},
      {{:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, :in_place}
    ]

    for {source, mode} <- sources,
        opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts,
        {repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :fp32),
        strategy <- [:greedy, :sampling] do
      prompts =
        for text <- [@fox, "Once upon a time", "Explain how a rainbow forms."] do
          {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
          Transmuter.Tokenizer.ids(tokenizer, encoding)
        end

      generate = fn config, steps, delivery ->
        repo = %{repo | generation_config: config}
        opts = [strategy: strategy, max_new_tokens: 10, token_logprobs: true]
        ctx = Generation.context(repo, model, [decode_steps: steps] ++ opts)
        assert ctx.mode == mode
        ctx = Generation.compile(ctx, 3, @opts[:defn_options], delivery)
        Generation.generate(ctx, prompts, [7, 11, 13])
      end

      [_fox, story, _rainbow] = generate.(%{}, 1, :incremental)
      config = %{"eos_token_id" => story |> Enum.map(&hd/1) |> Enum.at(5)}
      steps = generate.(config, 1, :incremental)

      assert_same_steps(generate.(config, 4, :incremental), steps)

      # After prefill, a batch runs six steps and then three. The story ends inside the first loop.
      assert_same_steps(generate.(config, 6, :batch), steps)
      assert Enum.any?(steps, &(length(&1) < 10))
    end
  end

  # A decoder that takes inputs_embeds runs the nodes of its embedding model in the decode
  # loop, before its own nodes. The rows of different prompt lengths give the tokens and the
  # log-probabilities of one step for each call.
  test "a decode loop runs the embedding model of a decoder with :embed" do
    source = "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration"
    repo = Transmuter.Repo.load!({:hf, source})
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    model_opts = Keyword.take(@opts, [:backend])
    outputs = [outputs: &Generation.outputs/1]

    model =
      Transmuter.Repo.load_component!(repo, "decoder_model_merged", :fp32, outputs ++ model_opts)

    embed = Transmuter.Repo.load_component!(repo, "embed_tokens", :fp32, model_opts)
    prompts = for {n, row} <- [{5, 1}, {12, 2}, {20, 3}], do: for(i <- 1..n, do: i * 37 * row)

    generate = fn steps ->
      opts = [strategy: :greedy, max_new_tokens: 10, token_logprobs: true, decode_steps: steps]
      ctx = Generation.context(repo, model, [embed: embed, image_token: -1] ++ opts)
      ctx = Generation.compile(ctx, length(prompts), @opts[:defn_options])
      Generation.generate(ctx, prompts, [0, 0, 0])
    end

    assert_same_steps(generate.(4), generate.(1))
  end

  # The timestamp processor of Whisper runs in the decode loop, in a while loop of the
  # compiled call, and gives the chunks and the log-probabilities of one step for each call.
  test "the timestamps of Whisper in a decode loop give the chunks of one step for each call" do
    audio = Nx.from_binary(File.read!("test/fixtures/librispeech_0.f32"), :f32)

    transcribe = fn steps ->
      opts = [timestamps: :segments, token_logprobs: true, decode_steps: steps] ++ @opts
      serving = Audio.speech_to_text({:hf, "Xenova/whisper-tiny.en"}, opts)
      Nx.Serving.run(serving, audio)
    end

    {logprobs, chunks} =
      transcribe.(4).chunks |> Enum.map(&Map.pop(&1, :token_logprobs)) |> Enum.unzip()

    {step_logprobs, steps} =
      transcribe.(1).chunks |> Enum.map(&Map.pop(&1, :token_logprobs)) |> Enum.unzip()

    assert chunks == steps
    assert_close_logprobs(List.flatten(logprobs), List.flatten(step_logprobs))
  end

  # The onnxruntime-genai export of DeepSeek-R1-Distill-Qwen builds its causal mask as a
  # [seq, seq] triangle that an Expand broadcasts to [batch, 1, seq, past + seq] and adds to a
  # mask of [seq, past + seq], which holds only for a step of one token or a step without a
  # past. The tiny Phi-3 gets that sum before an output, so a trace of a step of 2 tokens on a past of 1 row fails at load, and the
  # steps on the branch with cache take one token. The prompts then run one token in each step
  # and give the tokens of the decoder without the Expand.
  test "a decoder whose steps of several tokens fail on a past takes steps of one token" do
    source = {:hf, "Xenova/tiny-random-Phi3ForCausalLM"}
    opts = [outputs: &Generation.outputs/1] ++ Keyword.take(@opts, [:backend])
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    [past | _] = Enum.filter(model.inputs, &String.starts_with?(&1, "past_key_values."))

    triangle = [
      %NodeProto{
        op_type: "Shape",
        name: "ids_shape",
        input: ["input_ids"],
        output: ["ids_shape"]
      },
      %NodeProto{op_type: "Shape", name: "past_shape", input: [past], output: ["past_shape"]},
      %NodeProto{
        op_type: "Slice",
        name: "seq",
        input: ["ids_shape", "one", "two"],
        output: ["seq"]
      },
      %NodeProto{
        op_type: "Slice",
        name: "past_len",
        input: ["past_shape", "two", "three"],
        output: ["past_len"]
      },
      %NodeProto{op_type: "Add", name: "total", input: ["seq", "past_len"], output: ["total"]},
      %NodeProto{
        op_type: "Concat",
        name: "square",
        input: ["seq", "seq"],
        output: ["square"],
        attribute: [%AttributeProto{name: "axis", type: :INT, i: 0}]
      },
      %NodeProto{
        op_type: "ConstantOfShape",
        name: "causal",
        input: ["square"],
        output: ["causal"]
      },
      %NodeProto{
        op_type: "Concat",
        name: "wide",
        input: ["seq", "total"],
        output: ["wide"],
        attribute: [%AttributeProto{name: "axis", type: :INT, i: 0}]
      },
      %NodeProto{
        op_type: "Expand",
        name: "expand",
        input: ["causal", "wide"],
        output: ["expanded"]
      },
      %NodeProto{
        op_type: "ConstantOfShape",
        name: "padding",
        input: ["wide"],
        output: ["padding"]
      },
      %NodeProto{op_type: "Add", name: "bias", input: ["padding", "expanded"], output: ["bias"]}
    ]

    shape = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)

    static =
      Map.merge(model.static, %{
        "one" => shape.([1]),
        "two" => shape.([2]),
        "three" => shape.([3])
      })

    expanded = %{
      model
      | nodes: model.nodes ++ triangle,
        static: static,
        outputs: model.outputs ++ ["bias"]
    }

    generate = fn model ->
      ctx = Generation.context(repo, model, strategy: :greedy, max_new_tokens: 8)

      {ctx.widths.with_cache,
       ctx
       |> Generation.compile(2, @opts[:defn_options])
       |> Generation.generate([[5, 9, 13, 17], [7, 11]], [0, 0])}
    end

    {widths, rows} = generate.(model)
    {one, expanded_rows} = generate.(expanded)

    assert length(widths) > 1
    assert one == [1]
    assert expanded_rows == rows
  end

  # In :append, all rows of a step write at one offset, so a group that lives on passes the
  # rows of all its steps. The fox runs 100 steps. The essay of 229 tokens ends after 30 tokens
  # at 259 rows, and its row stays ended. The third row takes a new prompt every 4 tokens, so
  # the steps pass about 900 rows. While the essay runs, the buffers grow to 320 rows. The
  # prompts of the third row join in steps of 16 rows, which fit next to its 259 rows, so the
  # buffers do not grow more. When a step does not fit after the essay ends, the compaction moves the valid rows of each running row to the
  # front and leaves the rows of the essay, so the buffers go back to 256 rows for the fox and
  # its 131 rows. Each request gives the tokens that it gives alone.
  @tag ci_partition: 10
  test "a compaction keeps the buffers of :append at the rows of the longest running row" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    ctx = Generation.context(repo, model, max_new_tokens: 100)
    assert ctx.mode == :append

    [fox, essay, rainbow] =
      for text <- [@fox, @essay, "Explain how a rainbow forms."] do
        {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
        Transmuter.Tokenizer.ids(tokenizer, encoding)
      end

    short = Enum.take(fox, 9)
    single = Generation.compile(ctx, 1, @opts[:defn_options])
    alone = &(single |> Generation.generate([&1], [0]) |> hd() |> Enum.map(fn [id] -> id end))
    alone = Map.new([fox, essay, rainbow, short], &{&1, alone.(&1)})
    request = &%{row: &1, prompt: &2, seed: 0, budget: &3}
    ctx = Generation.compile(ctx, 3, @opts[:defn_options])

    {{group, answers}, capacities} =
      compiled_capacities(fn ->
        group = Generation.open(ctx, 3)
        group = Generation.admit(ctx, group, [request.(0, fox, 100), request.(1, essay, 30)])

        Enum.reduce_while(Stream.cycle([rainbow, short]), {group, []}, fn prompt,
                                                                          {group, answers} ->
          if Enum.at(group.done, 0) do
            {:halt, {group, answers}}
          else
            group = Generation.admit(ctx, group, [request.(2, prompt, 4)])
            group = run_until(ctx, group, &Enum.at(&1.done, 2))
            {:cont, {group, [{prompt, row_tokens(group, 2)} | answers]}}
          end
        end)
      end)

    assert row_tokens(group, 0) == alone[fox]
    assert row_tokens(group, 1) == Enum.take(alone[essay], 30)
    assert length(answers) > 20
    for {prompt, tokens} <- answers, do: assert(tokens == Enum.take(alone[prompt], 4))
    assert capacities == [256, 320]
    assert group.state.capacity == 256
  end

  # A request that joins writes its prompt parts at the write offset, so a join can pass the
  # capacity. The first row has a prompt of 200 tokens, which runs in one step of 256 tokens, so
  # it writes 56 rows of padding. The first step of one token does not fit, so a compaction drops
  # these rows, and after 52 steps of one token the offset is 252 of 256 rows. The prompt of 20
  # tokens that joins then runs in a step of 32 rows at that offset, so its admission compacts
  # the buffers into 320 rows (the 252 valid rows of the first row, 32 rows and 36 free rows),
  # and the step does not move them again. Each row gives the tokens that it gives alone.
  @tag ci_partition: 10
  test "a request that joins past the capacity compacts the buffers before its prompt" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    ctx = Generation.context(repo, model, max_new_tokens: 60)

    [long, joining] =
      for {text, count} <- [{@essay, 200}, {@fox, 20}] do
        {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
        tokenizer |> Transmuter.Tokenizer.ids(encoding) |> Enum.take(count)
      end

    single = Generation.compile(ctx, 1, @opts[:defn_options])
    alone = &(single |> Generation.generate([&1], [0]) |> hd() |> Enum.map(fn [id] -> id end))
    request = &%{row: &1, prompt: &2, seed: 0, budget: &3}
    ctx = Generation.compile(ctx, 2, @opts[:defn_options])

    {group, capacities} =
      compiled_capacities(fn ->
        group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, long, 60)])
        group = Enum.reduce(1..53, group, fn _step, group -> Generation.next(ctx, group) end)
        assert {group.state.used, group.state.capacity} == {252, 256}
        assert group.state.used + length(joining) > group.state.capacity
        group = Generation.admit(ctx, group, [request.(1, joining, 10)])
        assert {group.state.used, group.state.capacity} == {252, 320}
        group = Generation.next(ctx, group)
        assert {group.state.used, group.state.capacity} == {284, 320}
        run_until(ctx, group, &Enum.all?(&1.done))
      end)

    assert row_tokens(group, 0) == alone.(long)
    assert row_tokens(group, 1) == Enum.take(alone.(joining), 10)
    assert capacities == [256, 320]
  end

  # A merged decoder with one position offset for each row (gpt2) takes requests when its
  # rows have ended. The group lives on for 13 rounds of two prompts of 30 and 25 tokens and
  # 30 new tokens each, which pass about 1100 rows, more than the 1023 rows of the causal
  # table of gpt2. The compactions keep the buffers at 128 rows or fewer, and each round gives
  # the tokens of each prompt alone.
  @tag ci_partition: 10
  test "a compaction lets a group of gpt2 pass the rows of its causal table" do
    {repo, model} = gpt2()
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    ctx = Generation.context(repo, model, max_new_tokens: 30)

    prompts =
      for {n, row} <- [{30, 1}, {25, 2}], do: for(i <- 1..n, do: rem(i * 37 * row, 50_000))

    single = Generation.compile(ctx, 1, @opts[:defn_options])
    alone = for prompt <- prompts, do: single |> Generation.generate([prompt], [0]) |> hd()
    ctx = Generation.compile(ctx, 2, @opts[:defn_options])

    requests =
      for {prompt, row} <- Enum.with_index(prompts),
          do: %{row: row, prompt: prompt, seed: 0, budget: 30}

    {group, capacities} =
      compiled_capacities(fn ->
        Enum.reduce(1..13, Generation.open(ctx, 2), fn _round, group ->
          group = run_until(ctx, Generation.admit(ctx, group, requests), &Enum.all?(&1.done))

          for row <- [0, 1],
              do: assert(row_tokens(group, row) == Enum.map(Enum.at(alone, row), &hd/1))

          group
        end)
      end)

    assert group.state.capacity <= 128
    assert Enum.max(capacities) <= 128
  end

  # Beam search reorders the rows of the cache at each step. The merged decoder of Marian has
  # a position offset for each row and starts at 32 rows in :append, so an answer of more
  # than 32 tokens compacts the buffers of the beams into 64 rows. Its tokens equal those of
  # the same decoder with a cache of exact length, which a Shape node of the past outside the
  # If keeps in :grow.
  @lighthouse "The old lighthouse stood at the end of the pier, and every night its lamp turned slowly over the dark water, so the fishermen trusted it more than their maps, until one winter the keeper did not come back from the town."
  @tag ci_partition: 10
  test "beam search keeps its tokens across a compaction of the buffers" do
    {repo, encoder, decoder} =
      Transmuter.Serving.load_encoder_decoder!({:hf, "Xenova/opus-mt-en-de"}, @opts)

    tokenizer = Transmuter.Serving.tokenizer(repo, [])
    {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, @lighthouse)
    ids = Transmuter.Tokenizer.ids(tokenizer, encoding)
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    mask = host.([List.duplicate(1, length(ids))])
    inputs = %{"input_ids" => host.([ids]), "attention_mask" => mask}
    %{"last_hidden_state" => states} = Transmuter.run(encoder, encoder.params, inputs)
    given = %{"encoder_hidden_states" => states, "encoder_attention_mask" => mask}
    start = repo.config["decoder_start_token_id"]

    [past | _] = Enum.filter(decoder.inputs, &String.starts_with?(&1, "past_key_values."))
    reads = %NodeProto{op_type: "Shape", name: "reads", input: [past], output: ["length"]}
    exact = %{decoder | nodes: decoder.nodes ++ [reads]}

    generate = fn decoder ->
      ctx = Generation.context(repo, decoder, [num_beams: 2, max_new_tokens: 80], Map.keys(given))
      compiled = Generation.compile(ctx, 1, @opts[:defn_options])
      {ctx.mode, Generation.generate(compiled, [[start]], [0], given)}
    end

    {{mode, [tokens]}, capacities} = compiled_capacities(fn -> generate.(decoder) end)
    assert mode == :append
    assert length(tokens) > 32
    assert capacities == [32, 64]
    assert generate.(exact) == {:grow, [tokens]}
  end

  # Marian reads its positions from a table at Range(L, L + n), and the positions add to the
  # token embeddings, which have the batch first. So the rewrite gives it a position offset for
  # each row, and decoder prompts of 1 and 3 tokens run in one group: the shorter row has gap
  # rows and another valid length at each step. Each row gives the tokens that it gives alone,
  # with log-probabilities within 1e-4. The tokens alone do not show a shift of the positions of
  # a row by a few rows, so the log-probabilities are part of the check.
  @tag ci_partition: 10
  test "a merged decoder whose positions meet the tokens takes an offset for each row" do
    {repo, encoder, decoder} =
      Transmuter.Serving.load_encoder_decoder!({:hf, "Xenova/opus-mt-en-de"}, @opts)

    tokenizer = Transmuter.Serving.tokenizer(repo, [])
    {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, @lighthouse)
    ids = Transmuter.Tokenizer.ids(tokenizer, encoding)
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    mask = host.([List.duplicate(1, length(ids))])
    inputs = %{"input_ids" => host.([ids]), "attention_mask" => mask}
    %{"last_hidden_state" => states} = Transmuter.run(encoder, encoder.params, inputs)
    given = %{"encoder_hidden_states" => states, "encoder_attention_mask" => mask}
    repo = %{repo | generation_config: Map.put(repo.generation_config, "num_beams", 1)}
    assert_rows_alone(repo, decoder, given, repo.config["decoder_start_token_id"])
  end

  # moonshine takes its rotary positions from a float cast of [1, 1, n] positions, and keeps a
  # prefix of its causal mask, which compares the positions of L with the key index. The rows
  # of the prefix are rows of the buffer, the same for each row, so the rewrite gives moonshine
  # a position offset for each row, and decoder prompts of 1 and 3 tokens run in one group with
  # gap rows, as for Marian. The encoder outputs are a fixed pattern.
  @tag ci_partition: 10
  test "a merged decoder with a prefix of its causal mask takes an offset for each row" do
    decoder =
      Transmuter.load!(
        {:hf, "onnx-community/moonshine-base-ONNX", "onnx/decoder_model_merged.onnx"},
        backend: @opts[:backend],
        outputs: &Generation.outputs/1
      )

    states =
      Nx.iota({1, 40, 416}, type: :f32, backend: @opts[:backend])
      |> Nx.remainder(17)
      |> Nx.subtract(8)
      |> Nx.divide(8)

    repo = %{generation_config: %{}, config: %{"eos_token_id" => -1}}
    assert_rows_alone(repo, decoder, %{"encoder_hidden_states" => states}, 1)
  end

  # Decoder prompts of 1 and 3 tokens of `decoder` run in one group: the shorter row has gap
  # rows and another valid length at each step. Each row gives the tokens that it gives alone,
  # with log-probabilities within 1e-4.
  defp assert_rows_alone(repo, decoder, given, start) do
    opts = [max_new_tokens: 20, token_logprobs: true]
    ctx = Generation.context(repo, decoder, opts, Map.keys(given))
    assert {:s64, ["batch_size", 1]} = ctx.model.input_types["transmuter.position_offset"]

    generate = fn prompts ->
      rows = length(prompts)

      inputs =
        Map.new(given, fn {name, tensor} ->
          {name, Nx.concatenate(List.duplicate(tensor, rows))}
        end)

      compiled = Generation.compile(ctx, rows, @opts[:defn_options])
      Generation.generate(compiled, prompts, List.duplicate(0, rows), inputs)
    end

    [answer] = generate.([[start]])
    long = [start | answer |> Enum.take(2) |> Enum.map(&hd/1)]

    rows = generate.([[start], long])

    for {row, alone} <- Enum.zip(rows, [answer, hd(generate.([long]))]) do
      assert Enum.map(row, &hd/1) == Enum.map(alone, &hd/1)
      diff = Enum.zip_with(row, alone, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
      assert diff < 1.0e-4, "#{diff}"
    end
  end

  # A request of Marian joins a running group with the outputs of its own encoder. The cross
  # function writes its cross-attention cache into its row, and its encoder outputs and mask
  # pad to the encoder capacity of the group with rows of zeros, which the mask hides. The fox
  # (32 rows) starts the group at 32 encoder rows, and the longer source moves it to 128 while
  # the fox runs. Each row gives the tokens of a context without the cross function, which runs the
  # prompt on the branch without cache with the exact encoder outputs, and log-probabilities
  # within 1e-4.
  @tag ci_partition: 10
  test "a request of a merged decoder joins a running group with its own encoder outputs" do
    {repo, ctx, encode} = marian(max_new_tokens: 20, token_logprobs: true)
    [fox, long] = Enum.map([@fox, String.duplicate(@lighthouse <> " ", 2)], encode)
    start = repo.config["decoder_start_token_id"]

    old = Generation.compile(%{ctx | cross: nil}, 1, @opts[:defn_options])
    alone = for given <- [fox, long], do: hd(Generation.generate(old, [[start]], [0], given))

    ctx = Generation.compile(ctx, 2, @opts[:defn_options])
    request = &%{row: &1, prompt: [start], seed: 0, budget: 20, inputs: &2}
    group = ctx |> Generation.open(2) |> then(&Generation.admit(ctx, &1, [request.(0, fox)]))
    assert group.state.encoder_capacity == 32
    group = Enum.reduce(1..3, group, fn _step, group -> Generation.next(ctx, group) end)
    group = Generation.admit(ctx, group, [request.(1, long)])
    assert group.state.encoder_capacity == 128
    group = run_until(ctx, group, &Enum.all?(&1.done))

    for {expected, row} <- Enum.with_index(alone) do
      tokens = Generation.row_tokens(group, row)
      assert Enum.map(tokens, &hd/1) == Enum.map(expected, &hd/1)
      diff = Enum.zip_with(tokens, expected, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
      assert diff < 1.0e-4, "#{diff}"
    end
  end

  # The branch with cache of Whisper reads no encoder mask, so its rows keep their encoder
  # outputs without rows of zeros, and all rows of a group have the 1500 rows of the encoder.
  # A request with a prompt of 7 tokens joins a running row at a later step. That branch has no
  # causal mask, so the prompt runs one token in each step next to the running row. Each row
  # gives the tokens of a context without the cross function, with log-probabilities within
  # 1e-4. The encoder outputs are fixed values in place of audio, so the test needs no encoder.
  # Such outputs can give eos as the first token, so min_new_tokens keeps 6 tokens in each row.
  @tag ci_partition: 10
  test "a request of Whisper joins a running group with encoder outputs of the same length" do
    model =
      Transmuter.load!({:hf, "Xenova/whisper-tiny.en", "onnx/decoder_model_merged.onnx"},
        backend: @opts[:backend],
        outputs: &Generation.outputs/1
      )

    repo = %{generation_config: %{}, config: %{"eos_token_id" => 50_256}}
    opts = [max_new_tokens: 6, min_new_tokens: 6, token_logprobs: true]
    ctx = Generation.context(repo, model, opts, ["encoder_hidden_states"])

    [first, second] =
      for divisor <- [17, 23] do
        hidden =
          Nx.iota({1, 1500, 384}, type: :f32, backend: @opts[:backend])
          |> Nx.remainder(divisor)
          |> Nx.subtract(8)
          |> Nx.divide(8)

        %{"encoder_hidden_states" => hidden}
      end

    prompts = [[50_257, 50_362], [50_257, 50_362, 1770, 13, 2264, 346, 353]]
    old = Generation.compile(%{ctx | cross: nil}, 1, @opts[:defn_options])

    alone =
      for {given, prompt} <- Enum.zip([first, second], prompts),
          do: hd(Generation.generate(old, [prompt], [0], given))

    ctx = Generation.compile(ctx, 2, @opts[:defn_options])
    request = &%{row: &1, prompt: Enum.at(prompts, &1), seed: 0, budget: 6, inputs: &2}
    group = ctx |> Generation.open(2) |> then(&Generation.admit(ctx, &1, [request.(0, first)]))
    group = Enum.reduce(1..3, group, fn _step, group -> Generation.next(ctx, group) end)
    group = Generation.admit(ctx, group, [request.(1, second)])
    assert group.state.encoder_capacity == 1500
    group = run_until(ctx, group, &Enum.all?(&1.done))

    for {expected, row} <- Enum.with_index(alone) do
      tokens = Generation.row_tokens(group, row)
      assert Enum.map(tokens, &hd/1) == Enum.map(expected, &hd/1)
      diff = Enum.zip_with(tokens, expected, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
      assert diff < 1.0e-4, "#{diff}"
    end
  end

  # After compile_steps with the inputs of one request, Marian requests whose sources have
  # uneven lengths join a group and compile nothing: the encoder capacities are powers of two,
  # so the steps, the cross function and the writes of a row have one shape for each.
  @tag ci_partition: 10
  test "requests with encoder outputs of uneven lengths compile nothing after compile_steps" do
    {repo, ctx, encode} = marian(max_new_tokens: 6)
    start = repo.config["decoder_start_token_id"]
    texts = [@fox, @lighthouse, @fox <> " " <> @lighthouse, @essay]
    [first | rest] = Enum.map(texts, encode)
    ctx = Generation.compile(%{ctx | max_capacity: 128}, 2, @opts[:defn_options])
    Generation.compile_steps(ctx, 2, first)
    id = make_ref()
    pid = self()

    :telemetry.attach_many(
      id,
      [[:transmuter, :segment, :compile, :stop], [:exla, :compilation]],
      fn event, _measurements, _metadata, _config -> if self() == pid, do: send(pid, event) end,
      nil
    )

    request = &%{row: &1, prompt: [start], seed: 0, budget: 6, inputs: &2}
    group = ctx |> Generation.open(2) |> then(&Generation.admit(ctx, &1, [request.(0, first)]))

    group =
      rest
      |> Enum.with_index()
      |> Enum.reduce(group, fn {given, i}, group ->
        group = Generation.next(ctx, group)
        group = run_until(ctx, group, &Enum.at(&1.done, rem(i + 1, 2)))
        Generation.admit(ctx, group, [request.(rem(i + 1, 2), given)])
      end)

    Generation.finish(run_until(ctx, group, &Enum.all?(&1.done)))
    :telemetry.detach(id)
    refute_received [_ | _]
    assert group.state.encoder_capacity == 256
  end

  # compile_steps compiles the first step of a new group at the capacity that the admission of
  # its prompt and the step of its first part give it. Prompts at the lengths where the width of
  # the first step or the capacity changes each start a new group and compile nothing.
  @tag ci_partition: 10
  test "the first steps of new groups at the boundary lengths compile nothing after compile_steps" do
    {repo, ctx, encode} = marian(max_new_tokens: 2)
    start = repo.config["decoder_start_token_id"]
    inputs = encode.(@fox)
    ctx = Generation.compile(%{ctx | max_capacity: 128}, 2, @opts[:defn_options])
    Generation.compile_steps(ctx, 2, inputs)
    id = make_ref()
    pid = self()

    :telemetry.attach_many(
      id,
      [[:transmuter, :segment, :compile, :stop], [:exla, :compilation]],
      fn event, _measurements, _metadata, _config -> if self() == pid, do: send(pid, event) end,
      nil
    )

    for length <- [1, 16, 17, 32, 33, 48, 49, 64, 65] do
      prompt = [start | List.duplicate(100, length - 1)]
      request = %{row: 0, prompt: prompt, seed: 0, budget: 2, inputs: inputs}
      group = Generation.admit(ctx, Generation.open(ctx, 2), [request])
      Generation.finish(Generation.next(ctx, group))
    end

    :telemetry.detach(id)
    refute_received [_ | _]
  end

  # The context of the merged Marian decoder and a function that encodes a text into the
  # inputs of the decoder for it.
  defp marian(opts) do
    {repo, encoder, decoder} =
      Transmuter.Serving.load_encoder_decoder!({:hf, "Xenova/opus-mt-en-de"}, @opts)

    tokenizer = Transmuter.Serving.tokenizer(repo, [])
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)

    encode = fn text ->
      {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
      ids = Transmuter.Tokenizer.ids(tokenizer, encoding)
      mask = host.([List.duplicate(1, length(ids))])
      inputs = %{"input_ids" => host.([ids]), "attention_mask" => mask}
      %{"last_hidden_state" => states} = Transmuter.run(encoder, encoder.params, inputs)
      %{"encoder_hidden_states" => states, "encoder_attention_mask" => mask}
    end

    repo = %{repo | generation_config: Map.put(repo.generation_config, "num_beams", 1)}
    given = ["encoder_hidden_states", "encoder_attention_mask"]
    {repo, Generation.context(repo, decoder, opts, given), encode}
  end

  # The capacities of the buffers in the steps that `fun` compiles, and the result of `fun`. The
  # cross-attention cache of an encoder-decoder model is not a buffer.
  defp compiled_capacities(fun) do
    id = make_ref()
    pid = self()

    handler = fn _event, _measurements, metadata, _config ->
      for {"past_key_values." <> name, {{_batch, _heads, capacity, _dim}, _type}} <-
            metadata.shapes,
          not String.contains?(name, "encoder"),
          self() == pid,
          do: send(pid, {:capacity, capacity})
    end

    :telemetry.attach(id, [:transmuter, :segment, :compile, :stop], handler, nil)
    result = fun.()
    :telemetry.detach(id)
    {result, received_capacities()}
  end

  # With ragged_prompts: false, the prompts of new rows join the steps of the group, and a row
  # that decodes takes a new token in each step of a join. A prompt of 37 tokens joins in one
  # step of 64 tokens. A prompt of 600 tokens joins in steps of at most 64 tokens (9 steps of
  # 64 and one of 24).
  # Alone, in an idle group, it runs in steps of 512 and 88 tokens: each part is at most the
  # largest width, and the last part pads to the width of 128 that holds it. So the row that
  # decodes gets 10 tokens during the join. The prompt of 600 tokens is longer
  # than the 256 rows of the buffers, so the admit grows them before it writes the tokens of
  # the prompt. Each row gives the tokens that it gives alone, with greedy selection and with
  # sampling. The rows run 80 tokens and the joins 16, with no eos before, so the row that
  # decodes runs through both joins.
  @tag ci_partition: 10
  test "a row that decodes takes a new token in each step of a join" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{}}
    {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, "Once upon a time")
    story = Transmuter.Tokenizer.ids(tokenizer, encoding)
    short = for i <- 1..37, do: rem(i * 37, 49_000)
    long = for i <- 1..600, do: rem(i * 53, 49_000)

    for strategy <- [:greedy, :sampling] do
      limits = [max_new_tokens: 80, min_new_tokens: 80]
      ctx = Generation.context(repo, model, [strategy: strategy, ragged_prompts: false] ++ limits)
      single = Generation.compile(ctx, 1, @opts[:defn_options])
      alone = &(single |> Generation.generate([&1], [&2]) |> hd() |> Enum.map(fn [id] -> id end))
      ctx = Generation.compile(ctx, 2, @opts[:defn_options])
      request = &%{row: &1, prompt: &2, seed: &3, budget: &4}

      idle = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, long, 13, 16)])
      {idle, steps} = steps_until(ctx, idle, &(Enum.at(&1.ids, 0) != []))
      assert steps == 2
      Generation.finish(idle)

      group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, story, 7, 80)])
      group = run_until(ctx, group, &(length(Enum.at(&1.ids, 0)) == 2))

      group = Generation.admit(ctx, group, [request.(1, short, 11, 16)])
      {group, steps} = steps_until(ctx, group, &(Enum.at(&1.ids, 1) != []))
      assert {steps, length(Enum.at(group.ids, 0))} == {1, 3}
      group = run_until(ctx, group, &Enum.at(&1.done, 1))
      short_tokens = row_tokens(group, 1)

      group = Generation.admit(ctx, group, [request.(1, long, 13, 16)])
      before = length(Enum.at(group.ids, 0))
      {group, steps} = steps_until(ctx, group, &(Enum.at(&1.ids, 1) != []))
      assert {steps, length(Enum.at(group.ids, 0))} == {10, before + 10}
      group = run_until(ctx, group, &Enum.all?(&1.done))

      assert row_tokens(group, 0) == alone.(story, 7), inspect(strategy)
      assert short_tokens == Enum.take(alone.(short, 11), 16), inspect(strategy)
      assert row_tokens(group, 1) == Enum.take(alone.(long, 13), 16), inspect(strategy)
    end
  end

  # Each row of a step reads the logits at its own last token. Prompts of 1, 4 and 16 tokens
  # run in one step of 16 tokens, so their last tokens are at positions 0, 3 and 15, and each
  # row gives the greedy tokens that it gives alone. The decoder gets the gather before its
  # lm_head. The same decoder with the num_logits_to_keep of the Gemma 3 exports before its
  # lm_head and a Reshape after it gets no gather, so it keeps all positions and the selection
  # reads each row at its offset.
  test "the rows of a step read the logits at their own last token" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{}}
    prompts = for n <- [1, 4, 16], do: for(i <- 1..n, do: rem(i * 53, 49_000))

    for {model, gather?} <- [{model, true}, {keeps_logits(model), false}] do
      {ctx, _log} =
        ExUnit.CaptureLog.with_log(fn -> Generation.context(repo, model, max_new_tokens: 8) end)

      assert "transmuter.logit_index" in ctx.model.inputs == gather?
      batch = Generation.compile(ctx, 3, @opts[:defn_options])
      single = Generation.compile(ctx, 1, @opts[:defn_options])
      alone = for prompt <- prompts, do: hd(Generation.generate(single, [prompt], [0]))
      assert Generation.generate(batch, prompts, [0, 0, 0]) == alone, inspect(gather?)
    end
  end

  # A decoder with num_logits_to_keep: a Slice keeps the last positions of the hidden states
  # before the node that gives the logits, as in the Gemma 3 exports, and a Reshape after that
  # node stops the walk of keep_last_logits/1.
  defp keeps_logits(model) do
    node = &%NodeProto{op_type: &1, name: hd(&3), input: &2, output: &3}
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    index = Enum.find_index(model.nodes, &("logits" in &1.output))
    lm_head = Enum.at(model.nodes, index)
    [hidden | rest] = lm_head.input

    nodes = [
      node.("Neg", ["num_logits_to_keep"], ["keep.neg"]),
      node.("Reshape", ["keep.neg", "keep.one"], ["keep.starts"]),
      node.("Slice", [hidden, "keep.starts", "keep.ends", "keep.axes"], ["keep.hidden"]),
      %{lm_head | input: ["keep.hidden" | rest], output: ["keep.scores"]},
      node.("Reshape", ["keep.scores", "keep.shape"], ["logits"])
    ]

    constants = %{
      "keep.one" => host.([1]),
      "keep.ends" => host.([2_147_483_647]),
      "keep.axes" => host.([1]),
      "keep.shape" => host.([0, 0, -1])
    }

    %{
      model
      | nodes: model.nodes |> List.replace_at(index, nodes) |> List.flatten(),
        static: Map.merge(model.static, constants),
        inputs: model.inputs ++ ["num_logits_to_keep"],
        input_types: Map.put(model.input_types, "num_logits_to_keep", {:s64, []})
    }
  end

  # A row that runs its prompt in parts counts the tokens of its prompt that are left. Row 0
  # (1200 tokens of prompt) ends 2 steps after a prompt of 1000 tokens joins, which writes 64
  # tokens in each of these steps. The first of these steps compacts the buffers into 1536 rows
  # (row 0 at 1202 rows, a step of 64 rows and 16 free rows). After row 0 ends, shrink/2 moves
  # them to 1280 rows, the capacity of the 1000 rows that the joining row needs and 64 rows. If
  # it counted only the 128 rows written, it would compact into 256 rows and grow again in the
  # next steps. Each row gives the tokens that it gives alone.
  @tag ci_partition: 10
  test "a row with a part of its prompt left keeps the buffers that its prompt needs" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{}}
    ctx = Generation.context(repo, model, max_new_tokens: 8, min_new_tokens: 8)
    assert ctx.mode == :append

    [long, joining] =
      for {n, k} <- [{1200, 37}, {1000, 53}], do: for(i <- 1..n, do: rem(i * k, 49_000))

    single = Generation.compile(ctx, 1, @opts[:defn_options])
    alone = &(single |> Generation.generate([&1], [0]) |> hd() |> Enum.map(fn [id] -> id end))
    ctx = Generation.compile(ctx, 2, @opts[:defn_options])
    request = &%{row: &1, prompt: &2, seed: 0, budget: &3}

    step =
      &Generation.shrink(ctx, Generation.next(ctx, &1), fn _from, _to, _steps, _path -> true end)

    group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, long, 4)])
    group = run_until(ctx, group, &(length(Enum.at(&1.ids, 0)) == 2))
    group = Generation.admit(ctx, group, [request.(1, joining, 8)])
    group = group |> step.() |> step.()
    assert {Enum.at(group.done, 0), length(Enum.at(group.left, 1))} == {true, 1000 - 128}
    assert group.state.capacity == 1280

    group = run_until(ctx, group, &Enum.all?(&1.done))
    assert row_tokens(group, 0) == Enum.take(alone.(long), 4)
    assert row_tokens(group, 1) == alone.(joining)
  end

  # With ragged_prompts: false, the prompts run in joins.
  # A row can end early, here with a cancel as with an eos token, and then the next step can
  # be wider than the steps that the admission planned: no row takes a new token, so a prompt
  # with 512 tokens left takes a step of 512. The largest capacity is 2048 rows. In the first
  # group, the ended row 0 is at about 1700 rows: it writes the padding of the step from its
  # first row, so the step fits. In the second group, the ended row 0 is short, and row 1, with
  # its prompt almost run, is at 1664 rows: the step takes 256 tokens, the smallest width that
  # holds the 136 tokens left of row 1, and it fits the 384 rows that are left after row 1.
  # Each row that runs to its end gives the tokens that it gives alone, in :in_place and in
  # :append.
  @tag ci_partition: 10
  test "a step after a row that ends early fits the largest capacity" do
    for source <- [
          {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"},
          {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
        ] do
      opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
      {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
      repo = %{repo | generation_config: %{}}
      ctx = Generation.context(repo, model, max_new_tokens: 40, ragged_prompts: false)
      ctx = %{ctx | max_capacity: 2048}
      prompt = fn n, k -> for i <- 1..n, do: rem(i * k, 49_000) end
      single = Generation.compile(ctx, 1, @opts[:defn_options])

      alone = fn prompt, count ->
        single
        |> Generation.generate([prompt], [0])
        |> hd()
        |> Enum.take(count)
        |> Enum.map(&hd/1)
      end

      ctx = Generation.compile(ctx, 3, @opts[:defn_options])
      request = &%{row: &1, prompt: &2, seed: 0, budget: &3}
      left = &length(Enum.at(&1.left, &2))
      running = &(length(Enum.at(&1.ids, 0)) >= 2)

      [long, joining] = [prompt.(1700, 37), prompt.(700, 53)]
      group = Generation.admit(ctx, Generation.open(ctx, 3), [request.(0, long, 40)])
      group = run_until(ctx, group, running)
      group = Generation.admit(ctx, group, [request.(1, joining, 4)])
      group = Generation.next(ctx, group)
      assert left.(group, 1) >= 512
      group = run_until(ctx, Generation.cancel(group, 0), &Enum.all?(&1.done))
      assert row_tokens(group, 1) == alone.(joining, 4), inspect(source)

      [short, near, joining] = [prompt.(20, 41), prompt.(1800, 37), prompt.(1100, 53)]
      group = Generation.admit(ctx, Generation.open(ctx, 3), [request.(0, short, 40)])
      group = run_until(ctx, group, running)
      group = Generation.admit(ctx, group, [request.(1, near, 4)])
      group = run_until(ctx, group, &(left.(&1, 1) <= 712))
      group = Generation.admit(ctx, group, [request.(2, joining, 4)])
      group = run_until(ctx, group, &(left.(&1, 1) <= 136))
      assert {Enum.at(group.done, 0), left.(group, 2) >= 512} == {false, true}
      before = left.(group, 2)
      group = Generation.next(ctx, Generation.cancel(group, 0))
      assert left.(group, 2) == before - 256
      group = run_until(ctx, group, &Enum.all?(&1.done))
      assert row_tokens(group, 1) == alone.(near, 4), inspect(source)
      assert row_tokens(group, 2) == alone.(joining, 4), inspect(source)
    end
  end

  # A group of 2 rows takes 6 chats with 1 to 6 images. Each chat joins the row of the chat
  # before the last, which ends there, also in the middle of its prompt, while the other row
  # runs. Each chat writes its features into the slot of its row, so the features of the group
  # keep one shape over all joins, and the cursor of each row starts at its slot. The context
  # has a largest capacity of 512 rows, as in a server, so each slot has 512 rows. When no row
  # has a part of its prompt left, the group has no features. A row that ends before its prompt
  # has run takes no more steps. These chats join in ragged steps.
  @tag ci_partition: 10
  test "each row of a group reads its image features from its own slot" do
    source = {:hf, "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration"}
    variant = %{vision_encoder: :fp32, embed_tokens: :fp32, decoder_model_merged: :fp32}
    image = StbImage.read_file!("test/fixtures/cats.png")

    chats = fn task ->
      prepare = task.prepare.(@opts[:defn_options])

      for count <- 1..6 do
        images = List.duplicate(%{type: "image", image: image}, count)
        content = [%{type: "text", text: @fox} | images]
        [run] = task.preprocess.(%{messages: [%{role: "user", content: content}]})

        tensors = Map.new(run.tensors, fn {name, tensor} -> {name, Nx.new_axis(tensor, 0)} end)

        %{image_features: [features]} = prepare.(tensors, [run.prompt])
        %{prompt: run.prompt, seed: 0, budget: 4, features: features}
      end
    end

    opts = [variant: variant, strategy: :greedy, max_new_tokens: 4]
    {ctx, _tokenizer, task} = ImageTextToText.task(source, opts ++ @opts)
    ctx = Generation.compile(%{ctx | max_capacity: 512}, 2, @opts[:defn_options])
    requests = chats.(task)
    assert "transmuter.chunk_row" in ctx.model.inputs

    # The first two positions of a ragged step are for the decoding rows.
    # A zero in either padding position must not take the image feature.
    merge = fn embeddings, features, indices, mask ->
      send(self(), {:image_mask, Nx.to_flat_list(mask)})
      ctx.merge.(embeddings, features, indices, mask)
    end

    zero = %{ctx | image_token: 0, merge: merge}
    image = %{hd(requests) | prompt: [0, 7]} |> Map.put(:row, 1)
    running = %{row: 0, prompt: [7], seed: 0, budget: 4}
    group = Generation.next(zero, Generation.admit(zero, Generation.open(zero, 2), [running]))
    joined = Generation.next(zero, Generation.admit(zero, group, [image]))
    assert_received {:image_mask, [0, 0, 1, 0 | _]}
    Generation.finish(joined)

    {group, shapes} =
      requests
      |> Enum.with_index()
      |> Enum.reduce({Generation.open(ctx, 2), []}, fn {request, index}, {group, shapes} ->
        row = rem(index, 2)

        group =
          Generation.admit(ctx, Generation.cancel(group, row), [Map.put(request, :row, row)])

        {slots, _hidden} = shape = Nx.shape(group.state.features)
        assert {start, _end} = Enum.at(group.state.cursors, row)
        assert start == row * div(slots, 2)
        group = group |> then(&Generation.next(ctx, &1)) |> then(&Generation.next(ctx, &1))
        {group, [shape | shapes]}
      end)

    assert [{1024, _hidden}] = Enum.uniq(shapes)

    group = run_until(ctx, group, &Enum.all?(&1.left, fn left -> left == [] end))
    assert group.state.features == nil

    group = group |> Generation.cancel(0) |> Generation.cancel(1)

    rows =
      for {request, row} <- Enum.with_index(Enum.take(requests, 2)),
          do: Map.put(request, :row, row)

    group = Generation.next(ctx, Generation.cancel(Generation.admit(ctx, group, rows), 0))
    assert Enum.at(group.state.lengths, 0) == 0
  end

  # The first row ends its prompt in the first step, and the test gives it the image token as
  # its new token, while the second row still has image tokens left. The new image token keeps
  # its embedding, as alone, where the group has no features after the prompt. It does not
  # take the features after those of its prompt, which are the features of the second row.
  @tag ci_partition: 10
  test "a new image token of a row takes no image features" do
    source = {:hf, "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration"}
    variant = %{vision_encoder: :fp32, embed_tokens: :fp32, decoder_model_merged: :fp32}
    opts = [variant: variant, strategy: :greedy, max_new_tokens: 4, token_logprobs: true]
    {ctx, _tokenizer, task} = ImageTextToText.task(source, opts ++ @opts)
    prepare = task.prepare.(@opts[:defn_options])
    image = %{type: "image", image: StbImage.read_file!("test/fixtures/cats.png")}

    [short, long] =
      for {content, row} <- [
            {[image, %{type: "text", text: "What is this?"}], 0},
            {[%{type: "text", text: @fox <> " " <> @fox}, image], 1}
          ] do
        [run] = task.preprocess.(%{messages: [%{role: "user", content: content}]})

        tensors = Map.new(run.tensors, fn {name, tensor} -> {name, Nx.new_axis(tensor, 0)} end)

        %{image_features: [features]} = prepare.(tensors, [run.prompt])
        %{row: row, prompt: run.prompt, seed: 0, budget: 4, features: features}
      end

    image_token = &%{&1 | new: List.replace_at(&1.new, 0, ctx.image_token)}
    logprob = &(&1.logprobs |> hd() |> List.flatten() |> hd())

    single = Generation.compile(ctx, 1, @opts[:defn_options])
    group = Generation.admit(single, Generation.open(single, 1), [short])
    group = run_until(single, group, &(hd(&1.new) != nil))
    alone = logprob.(Generation.next(single, image_token.(group)))

    ctx = Generation.compile(ctx, 2, @opts[:defn_options])
    group = Generation.next(ctx, Generation.admit(ctx, Generation.open(ctx, 2), [short, long]))
    assert hd(group.new) != nil
    assert ctx.image_token in Enum.at(group.left, 1)
    assert_in_delta logprob.(Generation.next(ctx, image_token.(group))), alone, 1.0e-4
  end

  # Each step writes its width at the length of each row (see step_width/1), so the rows that
  # a request needs count the widths, not only its tokens. With 32 new tokens:
  # - In a cache of 512 rows, a row with a prompt of 456 tokens is at 465 rows after 10 new
  #   tokens, and a request of 10 tokens that joins it needs a step of 64 rows there, so 529
  #   rows, more than 512. The count of tokens gives 506. In :in_place, the request runs in a
  #   ragged step, where the row that runs writes one token, so it needs the 487 rows of that
  #   row.
  # - In a cache of 1000 rows, a prompt of 965 tokens runs in parts of 512, 384 and 64 tokens,
  #   each the largest width that fits the rows that are left, and ends with a part of 5
  #   tokens at 960 rows, which writes 64 rows, so 1024 rows.
  # - In a cache of 512 rows, a prompt of 450 tokens alone runs in one step of 512, which
  #   writes 512 rows. It runs to its end and gives the tokens that it gives alone.
  # Both modes of buffers give the same counts.
  @tag ci_partition: 10
  test "the rows that a request needs count the width of each step" do
    sources = [
      {{:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, :in_place},
      {{:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}, :append}
    ]

    for {source, mode} <- sources do
      opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
      {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
      repo = %{repo | generation_config: %{"eos_token_id" => -1}}
      ctx = Generation.context(repo, model, max_new_tokens: 32)
      assert ctx.mode == mode
      prompt = &for(i <- 1..&1, do: rem(i * 37, 49_000) + 100)
      request = &%{row: &1, prompt: prompt.(&2), seed: 0, budget: 32}
      ctx = %{ctx | max_capacity: 512}
      batch = Generation.compile(ctx, 2, @opts[:defn_options])

      group = Generation.admit(batch, Generation.open(batch, 2), [request.(0, 456)])
      group = run_until(batch, group, &(length(Enum.at(&1.ids, 0)) == 10))
      # A prompt of 40 tokens joins in a step of width 64, which writes 64 rows after the 466
      # rows of the running row, or in a ragged step in :in_place.
      needed = if mode == :in_place, do: 487, else: 529
      assert Generation.rows_needed(batch, group, [request.(1, 40)]) == needed

      # The copy starts at zero in :in_place and after the running row in :append.
      store = Generation.prefix_store(batch, 1, 64)
      store = Generation.store_prefix(batch, group, store, 0, 0, 64)
      prefix = %{store: store, slot: 0, size: 64}
      joining = Map.put(request.(1, 70), :prefix, prefix)
      assert Generation.rows_needed(batch, group, [joining]) == needed

      group =
        if needed <= batch.max_capacity do
          next = Generation.next(batch, Generation.admit(batch, group, [joining]))
          assert next.state.lengths == [466, 70]
          next
        else
          group
        end

      Generation.release(Map.values(store), [])
      Generation.finish(group)

      # After 960 tokens only 40 positions remain. The last five tokens run
      # one at a time in :in_place and at width 16 in :append.
      wide = %{batch | max_capacity: 1000}
      short = %{request.(0, 965) | budget: 4}
      rows = if mode == :in_place, do: 968, else: 976
      assert Generation.rows_needed(wide, Generation.open(batch, 2), [short]) == rows

      single = Generation.compile(ctx, 1, @opts[:defn_options])
      alone = single |> Generation.generate([prompt.(450)], [0]) |> hd() |> Enum.map(&hd/1)
      group = Generation.open(batch, 2)
      assert Generation.rows_needed(batch, group, [request.(0, 450)]) == 512
      group = Generation.admit(batch, group, [request.(0, 450)])
      group = run_until(batch, group, &Enum.all?(&1.done))
      assert row_tokens(group, 0) == alone, inspect(mode)
    end
  end

  defp steps_until(ctx, group, done?, steps \\ 0) do
    if done?.(group),
      do: {group, steps},
      else: steps_until(ctx, Generation.next(ctx, group), done?, steps + 1)
  end

  defp run_until(ctx, group, done?) do
    if done?.(group), do: group, else: run_until(ctx, Generation.next(ctx, group), done?)
  end

  defp row_tokens(group, row), do: group.ids |> Enum.at(row) |> Enum.reverse()

  # The merged T5 decoder reads the positions of all keys for its relative bias, and the
  # rewrite takes them from the key mask of each row. Row 0 ends early, at a token of its own
  # answer that row 1 does not give, so its key mask has fewer valid rows for the later steps
  # of row 1. Each row gives the tokens that it gives alone.
  @tag ci_partition: 10
  test "the relative bias of T5 takes the positions of the active rows" do
    {repo, encoder, decoder} =
      Transmuter.Serving.load_encoder_decoder!({:hf, "Xenova/t5-small"}, @opts)

    tokenizer = Transmuter.Serving.tokenizer(repo, [])

    ids =
      for text <- [
            "translate English to German: The house is wonderful.",
            "summarize: Scientists found a new species of frog in the rainforest. It is small."
          ] do
        {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, text)
        Transmuter.Tokenizer.ids(tokenizer, encoding)
      end

    width = ids |> Enum.map(&length/1) |> Enum.max()
    pad = &(&1 ++ List.duplicate(&2, width - length(&1)))
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    mask = host.(for row <- ids, do: pad.(List.duplicate(1, length(row)), 0))
    inputs = %{"input_ids" => host.(Enum.map(ids, &pad.(&1, 0))), "attention_mask" => mask}
    %{"last_hidden_state" => states} = Transmuter.run(encoder, encoder.params, inputs)
    given = %{"encoder_hidden_states" => states, "encoder_attention_mask" => mask}
    row = fn i -> Map.new(given, fn {k, t} -> {k, Nx.slice_along_axis(t, i, 1, axis: 0)} end) end

    generate = fn repo, rows ->
      inputs = if rows == [0, 1], do: given, else: row.(hd(rows))
      ctx = Generation.context(repo, decoder, [max_new_tokens: 40], Map.keys(given))
      assert ctx.mode == :append
      ctx = Generation.compile(ctx, length(rows), @opts[:defn_options])
      starts = List.duplicate([0], length(rows))
      Generation.generate(ctx, starts, List.duplicate(0, length(rows)), inputs)
    end

    # Without an eos token, each row gives 40 tokens.
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}
    [answer] = generate.(repo, [0])
    [other] = generate.(repo, [1])
    other = Enum.map(other, &hd/1)
    eos = answer |> Enum.map(&hd/1) |> Enum.drop(4) |> Enum.find(&(&1 not in other))
    repo = %{repo | generation_config: %{"eos_token_id" => eos}}

    rows = generate.(repo, [0, 1])
    alone = for i <- [0, 1], do: hd(generate.(repo, [i]))

    assert rows == alone
    assert length(hd(rows)) < 40
    assert length(Enum.at(rows, 1)) == 40
  end

  # The positions of the relative bias of T5 count the valid rows of each row, so gap rows
  # do not move them. One step of 2 new tokens for 2 rows in a buffer of 32 rows, where row 0
  # has 4 valid rows and then 3 gap rows of noise and row 1 has 7 valid rows, gives the logits
  # of each row alone with a cache of exact length. The union of the key masks of the rows
  # counts the gap rows of row 0 as valid, and moves the positions of its new tokens.
  @tag ci_partition: 10
  test "the relative bias of T5 counts the valid rows of each row with gap rows" do
    model =
      Transmuter.load!({:hf, "Xenova/t5-small", "onnx/decoder_model_merged.onnx"},
        backend: @opts[:backend],
        outputs: &Generation.outputs/1
      )

    repo = %{generation_config: %{}, config: %{"eos_token_id" => -1}}
    given = ["encoder_hidden_states", "encoder_attention_mask"]
    ctx = Generation.context(repo, model, [], given)
    assert {:s64, ["batch_size", 1]} = ctx.model.input_types["transmuter.position_offset"]

    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    flag = &%{"use_cache_branch" => Nx.tensor([&1], type: :u8, backend: Nx.BinaryBackend)}
    run = &Transmuter.run(&1, &1.params, Map.take(&2, &1.inputs), &3)

    encoder = %{
      "encoder_hidden_states" =>
        Nx.iota({1, 12, 512}, type: :f32, backend: @opts[:backend])
        |> Nx.remainder(17)
        |> Nx.subtract(8)
        |> Nx.divide(8),
      "encoder_attention_mask" => host.([List.duplicate(1, 12)])
    }

    rows =
      for {prompt, tokens} <- [
            {[0, 400, 500, 600], [77, 88]},
            {[0, 401, 501, 601, 701, 801, 901], [99, 111]}
          ] do
        {inputs, _static} = Generation.prompt_inputs(model, 1, length(prompt))

        first =
          run.(model, Map.merge(inputs, Map.put(encoder, "input_ids", host.([prompt]))), flag.(0))

        past =
          for {"present." <> name, value} <- first,
              into: %{},
              do: {"past_key_values." <> name, value}

        step = Map.merge(past, Map.put(encoder, "input_ids", host.([tokens])))
        logits = run.(model, step, flag.(1))["logits"]
        {past, length(prompt), tokens, logits[0][-1]}
      end

    capacity = 32
    noise = &Nx.broadcast(Nx.tensor(5.0, backend: @opts[:backend]), &1)

    buffers =
      for name <- ctx.cache, into: %{} do
        parts =
          for {{past, _length, _tokens, _logits}, i} <- Enum.with_index(rows) do
            if name in ctx.buffers do
              {b, h, _rows, d} = Nx.shape(past[name])
              valid = if i == 0, do: Nx.concatenate([past[name], noise.({b, h, 3, d})], axis: 2)
              valid = valid || past[name]
              free = capacity - Nx.axis_size(valid, 2)
              Nx.pad(valid, 0.0, [{0, 0, 0}, {0, 0, 0}, {0, free, 0}, {0, 0, 0}])
            else
              past[name]
            end
          end

        {name, Nx.concatenate(parts, axis: 0)}
      end

    mask = &(List.duplicate(1, &1) ++ List.duplicate(0, capacity - &1) ++ [1, 1])

    step =
      Map.merge(buffers, %{
        "input_ids" => host.(Enum.map(rows, &elem(&1, 2))),
        "encoder_hidden_states" =>
          Nx.concatenate(List.duplicate(encoder["encoder_hidden_states"], 2)),
        "encoder_attention_mask" =>
          Nx.concatenate(List.duplicate(encoder["encoder_attention_mask"], 2)),
        "transmuter.position_offset" => host.(for {_, l, _, _} <- rows, do: [l - capacity]),
        "transmuter.logit_index" => host.([[[1]], [[1]]]),
        "transmuter.key_mask" => host.(for {_, l, _, _} <- rows, do: mask.(l))
      })

    logits = run.(ctx.model, step, flag.(1))["logits"]

    for {{_past, _length, _tokens, alone}, i} <- Enum.with_index(rows) do
      diff = Nx.subtract(logits[i][0], alone) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
      assert diff < 1.0e-4, "row #{i}: #{diff}"
    end
  end

  # The Qwen3-MoE and Gemma 3 exports of onnxruntime-genai count the valid rows of
  # GroupQueryAttention from the length of the attention mask. Generation gives them the sum of
  # the mask, so they run in :in_place. The same decoder with one more node that reads the
  # length of the cache, which no position uses, stays in :grow, where requests cannot join a
  # running group. The first layer gets a window
  # of 8 rows, which the prompts of 5, 12 and 20 tokens and their 16 new tokens pass. In a
  # batch, each row gives its tokens alone, and the tokens of :grow with log-probabilities
  # within 1e-4.
  @tag ci_partition: 10
  test "GroupQueryAttention that counts its rows from the mask length runs in :in_place" do
    for {source, component} <- [
          {"onnx-internal-testing/tiny-random-Qwen3MoeForCausalLM", "model"},
          {"onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration",
           "decoder_model_merged"}
        ] do
      repo = Transmuter.Repo.load!({:hf, source})
      repo = %{repo | generation_config: %{"eos_token_id" => -1}}
      model_opts = Keyword.take(@opts, [:backend])
      outputs = [outputs: &Generation.outputs/1]
      model = Transmuter.Repo.load_component!(repo, component, :fp32, outputs ++ model_opts)

      embed =
        if component == "decoder_model_merged",
          do: [
            embed: Transmuter.Repo.load_component!(repo, "embed_tokens", :fp32, model_opts),
            image_token: repo.config["image_token_index"]
          ],
          else: []

      window = %AttributeProto{name: "local_window_size", type: :INT, i: 8}
      first = Enum.find_index(model.nodes, &(&1.op_type == "GroupQueryAttention"))

      model =
        update_in(model.nodes, fn nodes ->
          List.update_at(nodes, first, fn node ->
            attributes = Enum.reject(node.attribute, &(&1.name == window.name))
            %{node | attribute: [window | attributes]}
          end)
        end)

      [past | _] = Enum.filter(model.inputs, &String.starts_with?(&1, "past_key_values."))
      reads = %NodeProto{op_type: "Shape", name: "reads", input: [past], output: ["length"]}
      grow = %{model | nodes: model.nodes ++ [reads]}

      context = fn model ->
        opts = [strategy: :greedy, max_new_tokens: 16, token_logprobs: true] ++ embed
        Generation.context(repo, model, opts)
      end

      generate = fn model, prompts ->
        ctx = Generation.compile(context.(model), length(prompts), @opts[:defn_options])
        Generation.generate(ctx, prompts, List.duplicate(0, length(prompts)))
      end

      assert context.(model).mode == :in_place
      assert Generation.joins?(context.(model))

      # A value of the mask that reaches the queries puts the batch of the buffers in a value
      # of the tokens, so the decoder runs its prompts in the steps of its rows.
      gqa = Enum.at(model.nodes, first)
      cast = %AttributeProto{name: "to", type: :INT, i: 1}

      mixing = [
        %NodeProto{
          op_type: "ReduceSum",
          input: ~w(attention_mask mix.axes),
          output: ["mix.rows"]
        },
        %NodeProto{op_type: "Cast", input: ["mix.rows"], output: ["mix.cast"], attribute: [cast]},
        %NodeProto{op_type: "Add", input: [hd(gqa.input), "mix.cast"], output: ["mix.q"]}
      ]

      mixed = %{
        model
        | nodes:
            List.insert_at(model.nodes, first, mixing)
            |> List.flatten()
            |> List.replace_at(first + length(mixing), %{gqa | input: ["mix.q" | tl(gqa.input)]}),
          static: Map.put(model.static, "mix.axes", Nx.tensor([1], backend: Nx.BinaryBackend))
      }

      assert ExUnit.CaptureLog.capture_log([level: :debug], fn ->
               refute "transmuter.chunk_row" in context.(mixed).model.inputs, source
             end) =~ "reads a value of class :mixed at input 0"

      assert ExUnit.CaptureLog.capture_log([level: :debug], fn ->
               assert context.(grow).mode == :grow
               refute Generation.joins?(context.(grow))
             end) =~ "because Shape reads reads the cache or its length"

      prompts = for {n, row} <- [{5, 1}, {12, 2}, {20, 3}], do: for(i <- 1..n, do: i * 37 * row)
      rows = generate.(model, prompts)
      assert Enum.map(rows, &length/1) == [16, 16, 16]
      assert rows |> Enum.map(fn row -> Enum.map(row, &hd/1) end) |> Enum.uniq() |> length() > 1

      for {row, prompt} <- Enum.zip(rows, prompts) do
        tokens = Enum.map(row, &hd/1)
        assert Enum.map(hd(generate.(model, [prompt])), &hd/1) == tokens, source
        [exact] = generate.(grow, [prompt])
        assert Enum.map(exact, &hd/1) == tokens, source
        diff = Enum.zip_with(row, exact, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
        assert diff < 1.0e-4, "#{source}: #{diff}"
      end

      # The prompt of 20 tokens joins the row of 5 tokens that runs, in a ragged step, where
      # the op takes the attention bias of the graph for each token by its row.
      ctx = Generation.compile(context.(model), 2, @opts[:defn_options])
      assert "transmuter.chunk_row" in ctx.model.inputs, source
      [short, _, long] = prompts
      request = &%{row: &1, prompt: &2, seed: 0, budget: 16}
      group = Generation.admit(ctx, Generation.open(ctx, 2), [request.(0, short)])
      group = Generation.next(ctx, Generation.next(ctx, group))
      group = Generation.admit(ctx, group, [request.(1, long)])
      group = run_until(ctx, group, &Enum.all?(&1.done))

      for {prompt, row} <- [{short, 0}, {long, 1}] do
        [expected] = generate.(model, [prompt])
        got = Generation.row_tokens(group, row)
        assert Enum.map(got, &hd/1) == Enum.map(expected, &hd/1), source
        diff = Enum.zip_with(got, expected, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
        assert diff < 1.0e-4, "#{source}: #{diff}"
      end

      Generation.finish(group)
    end
  end

  # The rows of a decode loop against those of one step for each call: the same tokens, and
  # log-probabilities within 1e-4. The loop is another compiled program, so on CUDA its
  # log-probabilities move by about 1e-6. A later fork shows as a token difference.
  defp assert_same_steps(rows, steps) do
    assert Enum.map(rows, &Enum.map(&1, fn token -> hd(token) end)) ==
             Enum.map(steps, &Enum.map(&1, fn token -> hd(token) end))

    assert_close_logprobs(
      Enum.flat_map(rows, &Enum.map(&1, fn [_id, logprob] -> logprob end)),
      Enum.flat_map(steps, &Enum.map(&1, fn [_id, logprob] -> logprob end))
    )
  end

  defp assert_close_logprobs(logprobs, expected) do
    assert length(logprobs) == length(expected)
    diff = logprobs |> Enum.zip_with(expected, &abs(&1 - &2)) |> Enum.max(fn -> 0.0 end)
    assert diff < 1.0e-4, "the log-probabilities differ by #{diff}"
  end

  # Generates 40 tokens for each prompt, and gives the rows and the capacities of the buffers
  # in the compiled steps.
  defp capacities(repo, model, prompts, opts \\ [max_new_tokens: 40]) do
    id = make_ref()
    pid = self()

    handler = fn _event, _measurements, metadata, _config ->
      for {"past_key_values." <> _, {{_batch, _heads, capacity, _dim}, _type}} <- metadata.shapes,
          self() == pid,
          do: send(pid, {:capacity, capacity})
    end

    :telemetry.attach(id, [:transmuter, :segment, :compile, :stop], handler, nil)
    ctx = Generation.context(repo, model, [strategy: :greedy] ++ opts)
    ctx = Generation.compile(ctx, length(prompts), @opts[:defn_options])
    rows = Generation.generate(ctx, prompts, List.duplicate(0, length(prompts)))
    :telemetry.detach(id)
    {rows, received_capacities()}
  end

  defp received_capacities do
    receive do
      {:capacity, capacity} -> Enum.uniq(Enum.sort([capacity | received_capacities()]))
    after
      0 -> []
    end
  end

  defp gpt2 do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    {repo, model, _tokenizer} = Transmuter.Serving.load!({:hf, "Xenova/gpt2"}, opts, :fp32)
    {%{repo | generation_config: %{}}, model}
  end

  # The greedy tokens of a GPT-2 merged decoder as loaded, with a cache of exact length: the
  # prompt without cache, then one token at a time.
  defp exact_greedy(model, prompt, count) do
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    cache = Enum.filter(model.inputs, &String.starts_with?(&1, "past_key_values."))
    zero = Nx.tensor(0.0, backend: @opts[:backend])
    placeholder = Map.new(cache, &{&1, Nx.broadcast(zero, {1, 12, 1, 64})})

    step = fn tokens, past, length, branch ->
      flag = Nx.tensor([branch], type: :u8, backend: Nx.BinaryBackend)
      mask = host.([List.duplicate(1, length)])
      inputs = Map.merge(past, %{"input_ids" => host.([tokens]), "attention_mask" => mask})
      outputs = Transmuter.run(model, model.params, inputs, %{"use_cache_branch" => flag})
      token = outputs["logits"][[0, -1]] |> Nx.argmax() |> Nx.to_number()

      past =
        for {"present." <> name, value} <- outputs,
            into: %{},
            do: {"past_key_values." <> name, value}

      {token, past}
    end

    {first, past} = step.(prompt, placeholder, length(prompt), 0)

    {rest, _last} =
      Enum.map_reduce(
        (length(prompt) + 1)..(length(prompt) + count - 1)//1,
        {first, past},
        fn length, {token, past} ->
          {next, past} = step.([token], past, length, 1)
          {next, {next, past}}
        end
      )

    [first | rest]
  end

  test "beam search raises with sampling and with a stream" do
    repo = {:hf, "Xenova/gpt2"}

    assert_raise ArgumentError, ~r/strategy: :greedy/, fn ->
      Text.generation(repo, [variant: :fp32, num_beams: 3, strategy: :sampling] ++ @opts)
    end

    assert_raise ArgumentError, ~r/stream: true/, fn ->
      Text.generation(repo, [variant: :fp32, num_beams: 3, stream: true] ++ @opts)
    end
  end

  # In :grow, each length of the cache is a shape of the step. The prompt of 2 tokens runs as
  # one step on the branch without cache. Each shape compiles one program, which also selects
  # the token, and a second request compiles nothing. The prompt of 1 token has the shape of
  # the step that the compile of the context gives, and its later steps have the lengths of the
  # first request, so it compiles nothing either.
  @tag ci_partition: 10
  test "each shape of a step compiles one program, with the selection in it" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    {repo, model, _tokenizer} = Transmuter.Serving.load!({:hf, "Xenova/gpt2"}, opts, :fp32)
    id = make_ref()
    pid = self()

    handler = fn _event, _measurements, metadata, _config ->
      if self() == pid and metadata.compiled do
        inputs = for {name, shape} <- metadata.shapes, name in model.inputs, do: {name, shape}
        send(pid, {:compiled, Map.new(inputs)})
      end
    end

    :telemetry.attach(id, [:transmuter, :segment, :compile, :stop], handler, nil)
    on_exit(fn -> :telemetry.detach(id) end)

    ctx = Generation.context(repo, model, strategy: :greedy, max_new_tokens: 4)
    ctx = Generation.compile(ctx, 1, @opts[:defn_options])
    request = fn prompt -> Generation.generate(ctx, [prompt], [0]) end

    first = request.([464, 3290])
    compiled = flush()
    assert request.([464, 3290]) == first
    request.([464])
    assert flush() == []

    assert length(compiled) > 2
    assert compiled == Enum.uniq(compiled)
  end

  defp flush do
    receive do
      {:compiled, shapes} -> [shapes | flush()]
    after
      0 -> []
    end
  end
end

defmodule Transmuter.GenerationBitsTest do
  use ExUnit.Case, async: true

  import ExUnit.CaptureLog

  alias Transmuter.{Generation, GraphBreaks}
  alias Transmuter.Onnx.{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto}

  # The lm_head computes the logits of one position of each row, at the position that the
  # input transmuter.logit_index gives, through the softcap of Gemma. An export that declares
  # num_logits_to_keep gets the same gather. A Reshape after the lm_head, or another reader of
  # a value on the way to the logits, leaves the graph as it is.
  test "the context keeps the logits of one position of each row before the lm_head" do
    node = &%NodeProto{op_type: &1, name: &1, input: &2, output: &3}
    host = &Nx.tensor(&1, backend: Nx.BinaryBackend)

    softcap = [
      node.("Gather", ["embed", "input_ids"], ["hidden"]),
      node.("MatMul", ["hidden", "lm_head"], ["scores"]),
      node.("Div", ["scores", "cap"], ["scaled"]),
      node.("Tanh", ["scaled"], ["capped"]),
      node.("Mul", ["capped", "cap"], ["logits"])
    ]

    model = %{
      nodes: softcap,
      params: %{"embed" => Nx.iota({5, 3}, type: :f32), "lm_head" => Nx.iota({3, 4}, type: :f32)},
      static: %{"cap" => host.(30.0)},
      inputs: ["input_ids", "position_ids"],
      input_types: %{
        "input_ids" => {:s64, [1, "length"]},
        "position_ids" => {:s64, [1, "length"]}
      },
      outputs: ["logits"],
      opset: 17,
      backend: nil,
      compute_type: nil
    }

    repo = %{generation_config: %{}, config: %{"eos_token_id" => 0}}
    inputs = %{"input_ids" => host.([[1, 4, 2]])}
    %{"logits" => all} = Transmuter.run(model, model.params, inputs)

    %{model: kept} = Generation.context(repo, model, [])
    assert "transmuter.logit_index" in kept.inputs
    at = &Map.put(inputs, "transmuter.logit_index", host.([[[&1]]]))

    for position <- [2, 1, 0] do
      expected = all[[.., position..position]]
      assert Transmuter.run(kept, kept.params, at.(position))["logits"] == expected
    end

    flat = %{
      model
      | nodes: [node.("Reshape", ["capped", "shape"], ["logits"]) | Enum.drop(softcap, -1)],
        static: Map.put(model.static, "shape", host.([1, -1, 4]))
    }

    declared = %{
      model
      | inputs: model.inputs ++ ["num_logits_to_keep"],
        input_types: Map.put(model.input_types, "num_logits_to_keep", {:s64, []})
    }

    shared = %{model | nodes: softcap ++ [node.("Identity", ["scores"], ["copy"])]}

    # A merged decoder gives the logits from an If, whose branches each get a cut. A branch
    # can give its value the name of the If output, as in the exports of optimum.
    branch = fn nodes ->
      %GraphProto{node: nodes, output: [%ValueInfoProto{name: hd(List.last(nodes).output)}]}
    end

    merged = fn cache_branch ->
      if_node = %{
        node.("If", ["use_cache_branch"], ["logits"])
        | attribute: [
            %AttributeProto{name: "then_branch", type: :GRAPH, g: branch.(cache_branch)},
            %AttributeProto{
              name: "else_branch",
              type: :GRAPH,
              g: branch.([node.("MatMul", ["hidden", "lm_head"], ["logits"])])
            }
          ]
      }

      %{
        model
        | nodes: [hd(softcap), if_node],
          inputs: model.inputs ++ ["use_cache_branch"],
          input_types: Map.put(model.input_types, "use_cache_branch", {:u8, [1]})
      }
    end

    cached = [
      node.("MatMul", ["hidden", "lm_head"], ["cached_scores"]),
      node.("Div", ["cached_scores", "cap"], ["cached"])
    ]

    merged_model = merged.(cached)
    %{model: kept} = Generation.context(repo, merged_model, [])

    for flag <- [0, 1], position <- [2, 1, 0] do
      static = %{"use_cache_branch" => Nx.tensor([flag], type: :u8, backend: Nx.BinaryBackend)}
      %{"logits" => all} = Transmuter.run(merged_model, model.params, inputs, static)
      expected = all[[.., position..position]]
      assert Transmuter.run(kept, kept.params, at.(position), static)["logits"] == expected

      # The static input selects the branch, and the gather keeps the shapes, so the graph
      # does not break.
      compiler = Transmuter.TestBackend.compiler_opts()
      {compiled, segments} = GraphBreaks.run_once(kept, at.(position), static, compiler)
      assert [%{start: 0, stop: :end}] = segments
      compiled = Nx.backend_transfer(compiled["logits"], Nx.BinaryBackend)
      assert Nx.to_number(Nx.all_close(compiled, expected)) == 1
    end

    flat_branch = merged.([node.("Reshape", ["hidden", "shape"], ["cached"])])
    flat_branch = %{flat_branch | static: flat.static}

    # A branch value with the name of a static value of the outer graph is not static.
    shadowed = merged.([node.("Identity", ["hidden"], ["cap"]) | cached])

    for {model, op} <- [
          {flat, "Reshape"},
          {shared, "MatMul"},
          {flat_branch, "Reshape"},
          {shadowed, "Div"}
        ] do
      log = capture_log(fn -> assert Generation.context(repo, model, []).model == model end)
      assert log =~ "stops at #{op}"
    end

    %{model: kept_declared} = Generation.context(repo, declared, [])
    assert "num_logits_to_keep" in kept_declared.inputs
    assert "transmuter.logit_index" in kept_declared.inputs

    # The vocabulary size is the last dimension of the logits, else the vocab_size of the
    # configuration.
    typed = Map.put(model, :output_types, %{"logits" => {:f32, ["batch", "length", 4]}})
    symbolic = Map.put(model, :output_types, %{"logits" => {:f32, ["batch", "length", "vocab"]}})
    configured = %{repo | config: Map.put(repo.config, "vocab_size", 6)}

    assert Generation.context(configured, typed, []).vocab == 4
    assert Generation.context(configured, symbolic, []).vocab == 6
    assert Generation.context(repo, symbolic, []).vocab == nil
  end

  # A decoder in the form of the Apertus export: GroupQueryAttention counts its rows from the
  # length of the mask, and the positions come from the length of the past, Range(L, L + n),
  # cast to a float for a sinusoid that the embeddings add. In a batch of 3 prompts of 5, 12
  # and 20 tokens, each row gives the greedy tokens of the same decoder without a cache,
  # computed with Nx, and log-probabilities within 1e-4. The prompt of 20 tokens and its 16 new
  # tokens grow the buffers from 32 to 64 rows. The forms:
  #
  #   * rank_1 - the cast of the [n] positions takes the offset {batch, 1}, which gives them the
  #     batch as a new axis 0, and the Unsqueeze and the sinusoid after it take that axis until
  #     the sum with the embeddings, so the decoder runs in :in_place.
  #   * export - the cast reads [1, 1, n] positions, whose axis 0 is the batch, so the offset is
  #     {batch, 1, 1}.
  #   * column - the cast reads [n, 1] positions, so the offset is {batch, 1, 1}, one axis more
  #     than the positions, and the batch is a new axis 0 for each rank.
  #   * gathered - the sinusoid comes from a static table, as the rotary table of the GPT-J
  #     exports: GatherElements reads the table that Expand and Tile repeat to the batch of the
  #     [1, n] positions, at the positions that Expand and Tile repeat on the last axis. The
  #     load reads it as a Gather of the table at the positions (see Transmuter.Fusion), so the
  #     offset is {batch, 1}.
  #   * reshaped - a Reshape to a static shape after the cast stops the lift, so the decoder
  #     keeps a cache of exact length (:grow).
  #   * sliced - the length of the past comes from a Shape with start 2, which the rewrite does
  #     not follow, so the decoder runs in :grow. Its first step sees a past of 0 rows from the
  #     attention mask, not the placeholder row of the cache (see MergedDecoder.past_length/1).
  #   * unknown - the tokens have no declared shape and another input is not a tensor, so the
  #     positions have no dims, the lift stops at the sum with the embeddings, and the decoder
  #     runs in :grow.
  #   * summed_reshaped and summed_sliced - the reshaped and sliced forms with a
  #     GroupQueryAttention that counts its rows from the values of the mask, which still run in
  #     :grow.
  #
  # In :in_place, the rows of the prompts join one group, and one step of 2 tokens for 2 rows
  # gives the logits of each row alone (see assert_step_alone/1). In :grow, the prompts of
  # each length run in a group of their own.
  for {form, mode} <- [
        rank_1: :in_place,
        export: :in_place,
        column: :in_place,
        gathered: :in_place,
        reshaped: :grow,
        sliced: :grow,
        unknown: :grow,
        summed_reshaped: :grow,
        summed_sliced: :grow
      ] do
    test "a decoder without an If takes positions from the length of its past, #{form} form" do
      assert_apertus_form(unquote(form), unquote(mode))
    end
  end

  # The output of the attention has the shape of its queries, so a Slice whose end comes from
  # that shape, as the halves of the heads of Apertus, does not read the past. A node that reads
  # a slice of the shape of the past keeps the decoder in :grow. A Concat of the cache would read
  # the placeholder row of :grow as a valid row, so its context raises and names the node.
  test "a decoder without an If that reads its cache keeps :grow or raises at the load" do
    model = apertus_form(:rank_1)
    reads = %{gnode("Shape", ["past_key_values.0.key"], ["reads"]) | attribute: [int("start", 2)]}
    grow = %{model | nodes: model.nodes ++ [reads]}

    assert capture_log([level: :debug], fn -> assert apertus_context(grow).mode == :grow end) =~
             "because Shape reads reads the cache or its length"

    sliced = apertus_form(:sliced)
    past = "past_key_values.0.key"
    concat = %{gnode("Concat", [past, past], ["doubled"]) | attribute: [int("axis", 2)]}
    doubled = %{sliced | nodes: sliced.nodes ++ [concat], outputs: sliced.outputs ++ ["doubled"]}

    assert_raise ArgumentError, ~r/because Concat doubled reads the values of the cache/, fn ->
      apertus_context(doubled)
    end
  end

  defp assert_apertus_form(form, mode) do
    ctx = apertus_context(apertus_form(form))
    assert ctx.mode == mode
    refute Generation.MergedDecoder.key_mask() in ctx.model.inputs
    assert Generation.joins?(ctx) == (mode == :in_place)

    if mode == :in_place do
      offset = ctx.model.input_types[Generation.MergedDecoder.position_offset()]
      assert offset == {:s64, ["batch_size", 1]}
      assert_step_alone(ctx.model)
    end

    prompts =
      for {n, row} <- [{5, 1}, {12, 2}, {20, 3}], do: for(i <- 1..n, do: rem(i * 37 * row, 50))

    ctx = Generation.compile(ctx, 3, Transmuter.TestBackend.compiler_opts())
    rows = Generation.generate(ctx, prompts, [0, 0, 0])

    for {row, prompt} <- Enum.zip(rows, prompts) do
      expected = apertus_greedy(prompt)
      assert Enum.map(row, &hd/1) == Enum.map(expected, &hd/1)
      diff = Enum.zip_with(row, expected, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
      assert diff < 1.0e-4, "#{diff}"
    end

    # In a ragged step, the position offset has a value for each token, so the two prompts
    # that join the running row take the positions of their own rows.
    if "transmuter.chunk_row" in ctx.model.inputs do
      [short, medium, long] = prompts
      request = &%{row: &1, prompt: &2, seed: 0, budget: 16}
      group = Generation.admit(ctx, Generation.open(ctx, 3), [request.(0, short)])
      group = Generation.next(ctx, Generation.next(ctx, group))
      group = Generation.admit(ctx, group, [request.(1, long), request.(2, medium)])
      group = group |> Stream.iterate(&Generation.next(ctx, &1)) |> Enum.find(&Enum.all?(&1.done))

      for {prompt, row} <- [{short, 0}, {long, 1}, {medium, 2}] do
        expected = apertus_greedy(prompt)
        got = Generation.row_tokens(group, row)
        assert Enum.map(got, &hd/1) == Enum.map(expected, &hd/1), inspect({form, row})
        diff = Enum.zip_with(got, expected, fn [_, a], [_, b] -> abs(a - b) end) |> Enum.max()
        assert diff < 1.0e-4, "#{form} row #{row}: #{diff}"
      end

      Generation.finish(group)
    end
  end

  test "a smaller prompt step keeps every token of a full context" do
    ctx = apertus_context(apertus_form(:rank_1))
    ctx = %{ctx | max_capacity: 1024, growth_limit: 0}
    ctx = Generation.compile(ctx, 2, Transmuter.TestBackend.compiler_opts())
    assert ctx.key_windows?
    prompts = for n <- [1003, 1008], do: for(i <- 1..n, do: rem(i * 37, 50))
    assert Generation.fit_prompt_width(ctx, 2, 0, 1_000_000_000) == ctx
    reference = Generation.generate(ctx, prompts, [0, 0])

    small = Generation.fit_prompt_width(ctx, 2, 0, 1_000_000)
    assert Enum.max(small.widths.with_cache) == 64
    assert small.max_capacity == 1024
    Generation.compile_steps(small, 2)
    actual = Generation.generate(small, prompts, [0, 0])

    for {row, expected} <- Enum.zip(actual, reference) do
      assert length(row) == 16
      assert Enum.map(row, &hd/1) == Enum.map(expected, &hd/1)
      assert Enum.all?(Enum.zip(row, expected), fn {[_, a], [_, b]} -> abs(a - b) < 1.0e-4 end)
    end
  end

  test "decode loops cross the short KV read width without moving or recompiling the buffers" do
    prompts = for n <- [501, 503], do: for(i <- 1..n, do: rem(i * 37, 50))
    ctx = apertus_context(apertus_form(:rank_1))
    opts = Transmuter.TestBackend.compiler_opts()
    reference = ctx |> Generation.compile(2, opts) |> Generation.generate(prompts, [0, 0])

    ctx =
      Generation.compile(%{ctx | max_capacity: 1024, growth_limit: 0, decode_steps: 4}, 2, opts)

    assert ctx.key_windows?
    loop = ctx.run_steps[4]
    pid = self()

    observe = fn inputs, static ->
      if self() == pid do
        width = Nx.axis_size(inputs["attention_mask"], 1)
        capacity = Nx.axis_size(inputs["past_key_values.0.key"], 2)
        past = inputs["transmuter.loop.lengths"] |> Nx.to_flat_list() |> Enum.max()
        send(pid, {:window, past, width, capacity})
      end

      loop.(inputs, static)
    end

    ctx = put_in(ctx.run_steps[4], observe)
    Generation.compile_steps(ctx, 2)
    assert_received {:window, _, 512, 1024}
    assert_received {:window, _, 1024, 1024}

    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :segment, :compile, :stop],
      fn _, _, _, _ ->
        if self() == pid, do: send(pid, id)
      end,
      nil
    )

    on_exit(fn -> :telemetry.detach(id) end)
    rows = Generation.generate(ctx, prompts, [0, 0])
    refute_received ^id

    # The four-step loop first ends at 510. Its next call needs 514 keys.
    assert_received {:window, 506, 512, 1024}
    assert_received {:window, 510, 1024, 1024}

    for {row, expected} <- Enum.zip(rows, reference) do
      assert Enum.map(row, &hd/1) == Enum.map(expected, &hd/1)
      assert Enum.all?(Enum.zip(row, expected), fn {[_, a], [_, b]} -> abs(a - b) < 1.0e-4 end)
    end
  end

  test "the decoder keeps the full mask for a bias or another reader of the mask width" do
    ctx = apertus_context(apertus_form(:rank_1))
    model = ctx.model

    biased =
      replace_nodes(model, fn
        %{op_type: "GroupQueryAttention"} = node ->
          [%{node | input: Enum.take(node.input, 7) ++ ["", "", "", "bias"]}]

        other ->
          [other]
      end)

    biased = put_in(biased.static["bias"], host([0.0]))
    width = %{model | outputs: model.outputs ++ ["mask_shape"]}

    key = Generation.MergedDecoder.key_mask()
    types = Map.put(model.input_types, key, model.input_types["attention_mask"])
    extra = %{model | inputs: [key | model.inputs], input_types: types}

    for decoder <- [biased, width, extra] do
      compiled =
        Generation.compile(%{ctx | model: decoder}, 1, Transmuter.TestBackend.compiler_opts())

      refute compiled.key_windows?
    end
  end

  defp apertus_context(model) do
    repo = %{generation_config: %{}, config: %{"eos_token_id" => -1, "vocab_size" => 50}}
    Generation.context(repo, model, max_new_tokens: 16, token_logprobs: true)
  end

  defp gnode(op, inputs, outputs),
    do: %NodeProto{op_type: op, name: hd(outputs), input: inputs, output: outputs}

  defp int(name, value), do: %AttributeProto{name: name, type: :INT, i: value}

  defp host(value), do: Nx.tensor(value, backend: Nx.BinaryBackend)

  defp apertus_params do
    weight = &(Nx.iota(&1, type: :f32, backend: Nx.BinaryBackend) |> Nx.multiply(&2) |> Nx.sin())
    freq = host([[1.0, 0.5, 0.25, 0.125, 0.06, 0.03, 0.015, 0.008]])

    %{
      "embed" => weight.({50, 8}, 0.7),
      "wq" => weight.({8, 8}, 1.3),
      "wk" => weight.({8, 4}, 2.1),
      "wv" => weight.({8, 4}, 0.9),
      "wo" => weight.({8, 50}, 1.7),
      "freq" => freq,
      "freq_column" => Nx.reshape(freq, {1, 8, 1})
    }
  end

  defp apertus_form(:rank_1) do
    past = ["past_key_values.0.key", "past_key_values.0.value"]

    attention = %{
      gnode("GroupQueryAttention", ~w(q k v) ++ past ++ ~w(seqlens_k total_length), [
        "attended",
        "present.0.key",
        "present.0.value"
      ])
      | attribute: [int("num_heads", 2), int("kv_num_heads", 1)]
    }

    nodes = [
      gnode("Gather", ["embed", "input_ids"], ["hidden"]),
      gnode("Shape", [hd(past)], ["past_shape"]),
      gnode("Gather", ["past_shape", "two"], ["past"]),
      gnode("Shape", ["input_ids"], ["ids_shape"]),
      gnode("Gather", ["ids_shape", "one"], ["new"]),
      gnode("Gather", ["ids_shape", "zero"], ["batch"]),
      gnode("Add", ["past", "new"], ["end"]),
      gnode("Range", ["past", "end", "one"], ["positions"]),
      %{gnode("Cast", ["positions"], ["float_positions"]) | attribute: [int("to", 1)]},
      gnode("Unsqueeze", ["float_positions", "axis_1"], ["column"]),
      gnode("Mul", ["column", "freq"], ["angles"]),
      gnode("Sin", ["angles"], ["wave"]),
      gnode("Add", ["hidden", "wave"], ["input"]),
      gnode("MatMul", ["input", "wq"], ["q"]),
      gnode("MatMul", ["input", "wk"], ["k"]),
      gnode("MatMul", ["input", "wv"], ["v"]),
      gnode("Shape", ["attention_mask"], ["mask_shape"]),
      gnode("Gather", ["mask_shape", "one"], ["total"]),
      gnode("Sub", ["total", "one"], ["last"]),
      gnode("Unsqueeze", ["last", "axis_0"], ["last_row"]),
      gnode("Unsqueeze", ["batch", "axis_0"], ["batch_shape"]),
      gnode("Expand", ["last_row", "batch_shape"], ["seqlens"]),
      %{gnode("Cast", ["seqlens"], ["seqlens_k"]) | attribute: [int("to", 6)]},
      %{gnode("Cast", ["total"], ["total_length"]) | attribute: [int("to", 6)]},
      attention,
      gnode("Shape", ["attended"], ["attended_shape"]),
      gnode("Gather", ["attended_shape", "two"], ["width"]),
      gnode("Unsqueeze", ["width", "axis_0"], ["width_end"]),
      gnode("Slice", ["attended", "axis_0", "width_end", "axis_2"], ["kept"]),
      gnode("MatMul", ["kept", "wo"], ["logits"])
    ]

    cache_type = {:f32, ["batch", 1, "past", 4]}

    %{
      nodes: nodes,
      params: apertus_params(),
      static: %{
        "zero" => host(0),
        "one" => host(1),
        "two" => host(2),
        "axis_0" => host([0]),
        "axis_1" => host([1]),
        "axis_2" => host([2])
      },
      inputs: ["input_ids", "attention_mask"] ++ past,
      input_types:
        Map.merge(Map.new(past, &{&1, cache_type}), %{
          "input_ids" => {:s64, ["batch", "length"]},
          "attention_mask" => {:s64, ["batch", "total"]}
        }),
      outputs: ["logits", "present.0.key", "present.0.value"],
      opset: 17,
      backend: nil,
      compute_type: nil
    }
  end

  # The positions of the export: an Unsqueeze on axis 0 gives [1, n], an Unsqueeze on axis 1
  # gives [1, 1, n], and a MatMul with the frequencies [1, 8, 1] gives the angles.
  defp apertus_form(:export) do
    rotary = [
      gnode("Unsqueeze", ["positions", "axis_0"], ["position_ids"]),
      gnode("Unsqueeze", ["position_ids", "axis_1"], ["position_column"]),
      %{gnode("Cast", ["position_column"], ["float_positions"]) | attribute: [int("to", 1)]},
      gnode("MatMul", ["freq_column", "float_positions"], ["frequencies"]),
      %{
        gnode("Transpose", ["frequencies"], ["angles"])
        | attribute: [%AttributeProto{name: "perm", type: :INTS, ints: [0, 2, 1]}]
      },
      gnode("Sin", ["angles"], ["wave"])
    ]

    replace_nodes(apertus_form(:rank_1), fn
      %{name: "float_positions"} -> rotary
      %{name: name} when name in ["column", "angles", "wave"] -> []
      other -> [other]
    end)
  end

  # The cast after the Unsqueeze on axis 1, so the value that takes the offset is [n, 1].
  defp apertus_form(:column) do
    replace_nodes(apertus_form(:rank_1), fn
      %{name: "float_positions"} ->
        [
          gnode("Unsqueeze", ["positions", "axis_1"], ["position_column"]),
          %{gnode("Cast", ["position_column"], ["column"]) | attribute: [int("to", 1)]}
        ]

      %{name: "column"} ->
        []

      other ->
        [other]
    end)
  end

  # The sinusoid of 128 positions as a table, read as the GPT-J export reads its rotary table.
  defp apertus_form(:gathered) do
    concat = &%{gnode("Concat", &1, [&2]) | attribute: [int("axis", 0)]}
    ones = %TensorProto{dims: [1], data_type: 7, int64_data: [1]}

    filled = fn sizes, out ->
      value = %AttributeProto{name: "value", type: :TENSOR, t: ones}

      [
        gnode("Shape", [sizes], [out <> "_size"]),
        %{gnode("ConstantOfShape", [out <> "_size"], [out]) | attribute: [value]}
      ]
    end

    rotary =
      [
        gnode("Unsqueeze", ["positions", "axis_0"], ["token_positions"]),
        gnode("Shape", ["token_positions"], ["token_shape"]),
        gnode("Gather", ["token_shape", "zero"], ["token_batch"]),
        gnode("Unsqueeze", ["token_batch", "axis_0"], ["token_rows"]),
        concat.(["token_rows", "axis_1", "axis_1"], "table_repeats")
      ] ++
        filled.("table_repeats", "table_ones") ++
        [
          gnode("Expand", ["sinusoid", "table_ones"], ["table_3d"]),
          gnode("Tile", ["table_3d", "table_repeats"], ["table_rows"]),
          gnode("Unsqueeze", ["token_positions", "last_axis"], ["position_column"]),
          gnode("Shape", ["table_rows"], ["table_shape"]),
          gnode("Gather", ["table_shape", "two"], ["table_width"]),
          gnode("Unsqueeze", ["table_width", "axis_0"], ["width_row"]),
          concat.(["axis_1", "axis_1", "width_row"], "index_repeats")
        ] ++
        filled.("index_repeats", "index_ones") ++
        [
          gnode("Expand", ["position_column", "index_ones"], ["index_3d"]),
          gnode("Tile", ["index_3d", "index_repeats"], ["position_index"]),
          %{
            gnode("GatherElements", ["table_rows", "position_index"], ["wave"])
            | attribute: [int("axis", 1)]
          }
        ]

    model =
      replace_nodes(apertus_form(:rank_1), fn
        %{name: "float_positions"} -> rotary
        %{name: name} when name in ["column", "angles", "wave"] -> []
        other -> [other]
      end)

    rows = Nx.iota({128, 1}, type: :f32, backend: Nx.BinaryBackend)
    sinusoid = Nx.sin(Nx.multiply(rows, model.params["freq"]))
    static = Map.put(model.static, "last_axis", host([-1]))

    # The load reads the table with a Gather (see Transmuter.Fusion), from the extents of the
    # table and the values of the static shapes.
    shapes =
      for {name, t} <- static do
        dims = Tuple.to_list(Nx.shape(t))
        %TensorProto{name: name, dims: dims, data_type: 7, int64_data: Nx.to_flat_list(t)}
      end

    table = %TensorProto{name: "sinusoid", dims: [128, 8], data_type: 1}
    graph = %GraphProto{node: model.nodes, initializer: [table | shapes]}

    %{
      model
      | nodes: Transmuter.Fusion.graph(graph, model.opset).node,
        params: Map.put(model.params, "sinusoid", sinusoid),
        static: static
    }
  end

  # A Reshape to a static shape in place of the Unsqueeze on axis 1.
  defp apertus_form(:reshaped) do
    model =
      replace_nodes(apertus_form(:rank_1), fn
        %{name: "column"} -> [gnode("Reshape", ["float_positions", "column_shape"], ["column"])]
        other -> [other]
      end)

    %{model | static: Map.put(model.static, "column_shape", host([-1, 1]))}
  end

  # The length of the past from a Shape with start 2.
  defp apertus_form(:sliced) do
    replace_nodes(apertus_form(:rank_1), fn
      %{name: "past_shape"} = shape -> [%{shape | attribute: [int("start", 2)]}]
      %{name: "past"} -> [gnode("Gather", ["past_shape", "zero"], ["past"])]
      other -> [other]
    end)
  end

  defp apertus_form(:unknown) do
    model = apertus_form(:rank_1)
    types = model.input_types |> Map.put("input_ids", {:s64, []}) |> Map.put("sequence", nil)
    %{model | input_types: types}
  end

  # GroupQueryAttention that counts its rows from ReduceSum(attention_mask) - 1.
  defp apertus_form(summed) when summed in [:summed_reshaped, :summed_sliced] do
    form = if summed == :summed_reshaped, do: :reshaped, else: :sliced

    replace_nodes(apertus_form(form), fn
      %{name: "seqlens"} ->
        [
          %{
            gnode("ReduceSum", ["attention_mask", "axis_1"], ["mask_rows"])
            | attribute: [int("keepdims", 0)]
          },
          gnode("Sub", ["mask_rows", "one"], ["seqlens"])
        ]

      other ->
        [other]
    end)
  end

  defp replace_nodes(model, fun), do: %{model | nodes: Enum.flat_map(model.nodes, fun)}

  # The greedy tokens and log-probabilities of 16 steps of the decoder over all tokens of a
  # row, without a cache.
  defp apertus_greedy(prompt) do
    params = apertus_params()

    exact = fn tokens ->
      count = length(tokens)
      positions = Nx.iota({count, 1}, type: :f32, backend: Nx.BinaryBackend)

      input =
        Nx.add(
          Nx.take(params["embed"], host(tokens)),
          Nx.sin(Nx.multiply(positions, params["freq"]))
        )

      [k, v] = for w <- ["wk", "wv"], do: Nx.dot(input, params[w])
      causal = Nx.greater(Nx.iota({count, count}, axis: 1), Nx.iota({count, count}, axis: 0))

      heads =
        for head <- [0, 1] do
          q = Nx.slice_along_axis(Nx.dot(input, params["wq"]), head * 4, 4, axis: 1)

          scores =
            Nx.select(
              causal,
              Nx.Constants.neg_infinity(:f32),
              Nx.divide(Nx.dot(q, Nx.transpose(k)), 2)
            )

          weights = Nx.exp(Nx.subtract(scores, Nx.reduce_max(scores, axes: [1], keep_axes: true)))
          Nx.dot(Nx.divide(weights, Nx.sum(weights, axes: [1], keep_axes: true)), v)
        end

      Nx.dot(Nx.concatenate(heads, axis: 1), params["wo"])[-1]
    end

    {_tokens, row} =
      Enum.reduce(1..16, {prompt, []}, fn _step, {tokens, row} ->
        logits = exact.(tokens)
        token = logits |> Nx.argmax() |> Nx.to_number()
        shifted = Nx.subtract(logits, Nx.reduce_max(logits))
        logprob = Nx.to_number(Nx.subtract(shifted[token], Nx.log(Nx.sum(Nx.exp(shifted)))))
        {tokens ++ [token], row ++ [[token, logprob]]}
      end)

    row
  end

  # One step of 2 tokens for 2 rows with 0 and 3 rows of cache in a buffer of 8 rows gives the
  # logits of each row alone, so the offset of each row reaches only its own positions. A step
  # whose tokens are as many as its rows shows an offset that takes the axis of the tokens.
  defp assert_step_alone(model) do
    host = &Nx.tensor(&1, type: :s64, backend: Nx.BinaryBackend)
    capacity = 8

    inputs = fn rows ->
      pasts = Enum.map(rows, &elem(&1, 0))

      cache =
        Nx.broadcast(Nx.tensor(0.0, backend: Nx.BinaryBackend), {length(rows), 1, capacity, 4})

      %{
        "input_ids" => host.(Enum.map(rows, &elem(&1, 1))),
        "attention_mask" =>
          host.(
            for p <- pasts, do: List.duplicate(1, p + 2) ++ List.duplicate(0, capacity - p - 2)
          ),
        "past_key_values.0.key" => cache,
        "past_key_values.0.value" => cache,
        "transmuter.position_offset" => host.(for p <- pasts, do: [p - capacity]),
        "transmuter.logit_index" => host.(for _ <- rows, do: [[1]]),
        "transmuter.chunk_row" => host.([0])
      }
    end

    run = &Transmuter.run(model, model.params, Map.take(inputs.(&1), model.inputs))["logits"]
    rows = [{0, [3, 7]}, {3, [11, 13]}]
    batch = run.(rows)

    for {row, i} <- Enum.with_index(rows) do
      diff =
        Nx.subtract(batch[i], run.([row])[0]) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

      assert diff < 1.0e-5, "row #{i}: #{diff}"
    end
  end

  # The selection gives f32 values as the integers of their bits. NaN and the infinities have
  # no float in Elixir, so they come back as the atoms of Nx.to_list/1.
  test "from_bits/1 and to_bits/1 give every f32 value and its bits" do
    for {bits, value} <- [
          {0x3FC00000, 1.5},
          {-0x40800000, -1.0},
          {0x00000001, 1.401298464324817e-45},
          {0x7F800000, :infinity},
          {-0x800000, :neg_infinity},
          {0x7FC00000, :nan}
        ] do
      assert Generation.from_bits(bits) == value
      assert Generation.to_bits(value) == bits
    end

    assert Generation.from_bits([0x7F800001, -1]) == [:nan, :nan]
  end

  # A step frees the device tensors that it owns, except one whose buffer a kept tensor
  # shares. A host tensor has no device buffer to free.
  test "release/2 frees the dead device tensors that no kept tensor shares" do
    backend = Transmuter.TestBackend.backend()
    [dead, shared] = for value <- [1.0, 2.0], do: Nx.tensor([value], backend: backend)
    host = Nx.tensor([3.0], backend: Nx.BinaryBackend)

    assert Generation.release([dead, shared, host], [shared]) == :ok
    assert freed?(dead)
    refute freed?(shared)
    refute freed?(host)
  end

  test "top-p counts every tie at the top-k cutoff and keeps the original token positions" do
    inf = :neg_infinity

    # The highest token has more than half the mass with two runners-up but less with four.
    logits =
      Nx.tensor([
        [1.0, 0.0, 2.0, 1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 3.0, 1.0, 1.0, 0.0, 1.0],
        [inf, 1.0, inf, inf, inf, 1.0, inf]
      ])

    filter =
      Nx.Defn.jit(
        fn rows ->
          rows |> Nx.vectorize(:rows) |> Generation.sampling_scores(3, 0.5) |> Nx.devectorize()
        end,
        Transmuter.TestBackend.compiler_opts()
      )

    assert Nx.to_list(filter.(logits)) == [
             [1.0, inf, 2.0, 1.0, 1.0, inf, 1.0],
             [inf, inf, 3.0, inf, inf, inf, inf],
             [inf, 1.0, inf, inf, inf, 1.0, inf]
           ]
  end

  # The two stages of largest/2 give the values and indices of Nx.top_k, in the compiled
  # programs of the test backend. Ties take the lower index first in one chunk and across
  # chunks. The last chunk of a row of 5123 values (chunks of 128) has 3 values, fewer than
  # k = 8, and its padding has the smallest value, as do the -inf values of a row with 2 finite
  # values. With k = 300, the chunks have 512 values, and a row of 200 values is one chunk.
  test "largest/2 gives the values and indices of Nx.top_k" do
    opts = Transmuter.TestBackend.compiler_opts()
    {random, _key} = Nx.Random.normal(Nx.Random.key(7), shape: {2, 5123})
    top = Nx.reduce_max(random)
    put = fn tensor, at, value -> Nx.put_slice(tensor, [0, at], Nx.broadcast(value, {2, 1})) end
    min = Nx.Constants.min_finite(:f32)
    masked = Nx.broadcast(min, {2, 5123}) |> put.(5, 1.0) |> put.(5121, 2.0) |> put.(1700, 1.0)

    inf =
      Nx.broadcast(Nx.Constants.neg_infinity(:f32), {2, 5123}) |> put.(7, 1.0) |> put.(5122, 1.0)

    for {tensor, k} <- [
          {random, 8},
          {random |> put.(100, top) |> put.(101, top) |> put.(102, top), 8},
          {random |> put.(100, top) |> put.(2600, top) |> put.(5120, top), 8},
          {masked, 8},
          {inf, 8},
          {random, 300},
          {Nx.slice_along_axis(random, 0, 200, axis: 1), 150}
        ] do
      tensor = Nx.backend_transfer(tensor, Transmuter.TestBackend.backend())
      {values, indices} = Nx.Defn.jit(&Generation.largest(&1, k), opts).(tensor)
      {expected, at} = Nx.Defn.jit(&Nx.top_k(&1, k: k), opts).(tensor)
      assert Nx.to_flat_list(values) == Nx.to_flat_list(expected)
      assert Nx.to_flat_list(indices) == Nx.to_flat_list(at)
    end
  end

  # A read of a freed tensor raises, with the error of the backend.
  defp freed?(tensor) do
    Nx.to_flat_list(tensor)
    false
  rescue
    _error -> true
  end
end

defmodule Transmuter.GenerationMemoryTest do
  # The device memory is shared by all processes, so this test runs alone. It has no
  # :ci_partition tag, so it runs in EXLA partition 1.
  use ExUnit.Case, async: false

  @moduletag :hub
  @moduletag timeout: 900_000

  @opts [
    backend: Transmuter.TestBackend.backend(),
    defn_options: Transmuter.TestBackend.compiler_opts()
  ]

  import Transmuter.TestBackend

  alias Transmuter.Generation

  # On EMLX, the outputs of a call are lazy. A decode step writes the new rows of the KV cache
  # into the buffers of the step before only because generation releases the old buffers
  # (release/2) before it reads an output. A read before that release makes MLX copy the whole
  # cache in each call: 4.5 ms for each call at 470 MB for Qwen3-0.6B fp16 on the GPU of a Mac.
  # So the device pointers of the cache buffers stay the same over the steps of one token
  # (decode_steps 1) and over decode loops (decode_steps 4). MLX sometimes gives one buffer a
  # new pointer, 1 of 540 in a run of SmolLM2-135M, so the test counts each buffer of 6 calls. In the
  # control, the call reads its outputs before it returns, and no buffer keeps its pointer.
  needs(:emlx)

  test "the decode steps write the KV cache in place on EMLX" do
    opts = [outputs: &Generation.outputs/1, variant: :fp32] ++ @opts
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :fp32)
    repo = %{repo | generation_config: %{"eos_token_id" => -1}}

    pointers =
      &Map.new(&1.state.cache, fn {name, t} -> {name, EMLX.tensor_data_ptr(t.data.ref)} end)

    # The fraction of the buffers that keep their pointer in 6 calls, after the prompt step and
    # the first loops of a new row (1, 2 and 4 steps).
    kept = fn ctx, k ->
      request = %{row: 0, prompt: [1, 9690, 198, 2683, 314], seed: 0, budget: 40}
      group = Generation.admit(ctx, Generation.open(ctx, 1), [request])
      group = Enum.reduce(1..4, group, fn _call, group -> Generation.next(ctx, group, k) end)

      {group, kept} =
        Enum.reduce(1..6, {group, []}, fn _call, {group, kept} ->
          before = pointers.(group)
          group = Generation.next(ctx, group, k)
          {group, kept ++ for({name, pointer} <- pointers.(group), do: pointer == before[name])}
        end)

      Generation.finish(group)
      Enum.count(kept, & &1) / length(kept)
    end

    read = fn run ->
      fn inputs, static ->
        outputs = run.(inputs, static)
        for {_name, t = %Nx.Tensor{}} <- outputs, do: EMLX.eval(t.data.ref)
        outputs
      end
    end

    for k <- [1, 4] do
      opts = [strategy: :greedy, max_new_tokens: 40, decode_steps: k]
      ctx = Generation.compile(Generation.context(repo, model, opts), 1, @opts[:defn_options])
      loops = ctx.run_steps && Map.new(ctx.run_steps, fn {steps, run} -> {steps, read.(run)} end)
      control = %{ctx | run: read.(ctx.run), run_steps: loops}
      assert kept.(ctx, k) >= 0.9, "decode_steps #{k}"
      assert kept.(control, k) == 0.0, "decode_steps #{k}"
    end
  end

  # Generation frees the device tensors that it makes: the dead cache of each step, and the
  # cache and the rest of the state of a group when it ends. So after a request, the client
  # holds what it held before, within a margin for its own buffers.
  test "a request leaves no device memory, with greedy selection and with beams" do
    opts = [outputs: &Generation.outputs/1, variant: :q4] ++ @opts
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    {repo, model, _tokenizer} = Transmuter.Serving.load!(source, opts, :q4)
    allocated = fn -> allocated(@opts[:backend]) end

    for num_beams <- [1, 2] do
      ctx = Generation.context(repo, model, max_new_tokens: 8, num_beams: num_beams)
      ctx = Generation.compile(ctx, 2 * num_beams, @opts[:defn_options])
      request = fn -> Generation.generate(ctx, [[1, 9690, 198], [1, 9690, 198, 2683]], [0, 0]) end

      request.()

      # A garbage collection would free dropped tensors too, so the request runs in a process
      # with a heap large enough that it does not collect.
      test = self()

      Process.spawn(
        fn ->
          before = allocated.()
          request.()
          send(test, {:left, allocated.() - before})
        end,
        min_heap_size: 10_000_000
      )

      assert_receive {:left, left}, 300_000
      assert left < 4_000_000
    end
  end

  defp allocated({EXLA.Backend, opts}) do
    client = EXLA.Client.fetch!(Keyword.fetch!(opts, :client))
    EXLA.Client.get_memory_statistics(client).allocated
  end

  defp allocated({EMLX.Backend, _opts}), do: EMLX.memory_info().active_memory
end

defmodule Transmuter.GenerationCapacityTest do
  use ExUnit.Case, async: true

  alias Transmuter.Generation

  # A decoder of 14 layers with f32 caches of 8 heads of 128: 8 rows hold 917,536 bytes for
  # each position. Its widest matmul gives 1024 f32 values for each token. The temporaries of
  # the step of 512 tokens of 8 rows: two outputs of that matmul for each of its 4096 tokens,
  # 33,554,432 bytes, and one chunk of scores in f32, at most 268,435,456 bytes, with the output
  # of its dot, half of that: 402,653,184 bytes.
  @names for layer <- 0..13, kind <- ["key", "value"], do: "past_key_values.#{layer}.#{kind}"
  @ctx %{
    min_capacity: 256,
    max_capacity: 4096,
    growth_limit: nil,
    cache: @names,
    buffers: @names,
    query_heads: 8,
    matmul_bytes: 4096,
    model: %{input_types: Map.new(@names, &{&1, {:f32, ["batch", 8, "length", 128]}})},
    widths: %{with_cache: [1, 64, 512], without_cache: [1, 2, 4, 8, 16, 32, 64, 512]}
  }
  @live 1_000_000_000
  @scores_chunk 402_653_184

  # A growth holds the buffers at the capacity and at the capacity before it (see peak/4).
  test "the largest capacity is the largest one whose peak fits 95% of the device memory" do
    growth = @live + 917_536 * (1792 + 2048)

    # The step at 2048 rows needs less than the growth into it, so the growth decides.
    assert @live + 917_536 * 2048 + 2 * 4096 * 4096 + @scores_chunk < growth
    assert Generation.largest_capacity(@ctx, 8, @live, growth / 0.95) == 2048
    assert Generation.largest_capacity(@ctx, 8, @live, growth / 0.95 - 1) == 1792
    assert Generation.largest_capacity(@ctx, 8, @live, 1.0e12) == 4096
    assert Generation.largest_capacity(@ctx, 8, @live, nil) == 4096
  end

  # The growth limit is the largest capacity whose buffers fit with the buffers at the largest
  # capacity, 0 when none fits, and nil without a limit.
  test "the growth limit is the largest capacity that a growth to the largest one fits" do
    ctx = %{@ctx | max_capacity: 2048}
    limit = (@live + 917_536 * (512 + 2048)) / 0.95
    assert Generation.growth_limit(ctx, 8, @live, limit) == 512
    assert Generation.growth_limit(ctx, 8, @live, limit - 1) == 448
    assert Generation.growth_limit(ctx, 8, @live, 1.0e12) == 1792
    assert Generation.growth_limit(ctx, 8, @live, (@live + 917_536 * 2048) / 0.95) == 0
    assert Generation.growth_limit(ctx, 8, @live, nil) == nil
  end

  # The step decides when its temporaries are large: a wide matmul, or the f32 copy of a bf16
  # cache (14 layers of bf16 caches hold 458,784 bytes for each position of 8 rows, and their
  # f32 copy 917,504 bytes).
  test "the step peak decides the capacity when the temporaries of the widest step are large" do
    wide = %{@ctx | matmul_bytes: 200_000}
    step = @live + 917_536 * 2048 + 2 * 4096 * 200_000 + @scores_chunk
    assert @live + 917_536 * (1792 + 2048) < step
    assert Generation.largest_capacity(wide, 8, @live, step / 0.95) == 2048
    assert Generation.largest_capacity(wide, 8, @live, step / 0.95 - 1) == 1792

    types = Map.new(@names, &{&1, {:bf16, ["batch", 8, "length", 128]}})
    bf16 = %{@ctx | model: %{input_types: types}}
    step = @live + (458_784 + 917_504) * 2048 + 2 * 4096 * 4096 + @scores_chunk
    assert @live + 458_784 * (1792 + 2048) < step
    assert Generation.largest_capacity(bf16, 8, @live, step / 0.95) == 2048
    assert Generation.largest_capacity(bf16, 8, @live, step / 0.95 - 1) == 1792
  end

  # The error of a capacity that does not fit gives the estimate and the budget that the
  # choice uses, so its estimate is larger than its budget.
  test "the error of a capacity that does not fit gives an estimate above its budget" do
    limit = @live + 1000
    error = catch_error(Generation.largest_capacity(@ctx, 8, @live, limit))

    [estimate, live, budget] =
      Regex.run(
        ~r/a :capacity of 256 rows with 8 :slots needs about (\d+) bytes of device memory with the (\d+) bytes in use, and the budget is (\d+) bytes, 95% of the :device_memory of #{limit} bytes/,
        error.message,
        capture: :all_but_first
      )
      |> Enum.map(&String.to_integer/1)

    assert live == @live
    assert budget == round(0.95 * limit)
    assert estimate > budget
  end
end
