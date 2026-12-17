defmodule Transmuter.Text.TextRanking do
  @moduledoc """
  The text ranking task. See `Transmuter.Text.text_ranking/2`.

  The scores follow `CrossEncoder.rank` of sentence-transformers. The query and the document are a pair of texts, or messages of the chat template. A sequence classification model scores the text with its one label. A causal language model, such as Qwen3-Reranker, scores it with the `LogitScore` module: the logit of a "yes" token minus the logit of a "no" token, at the last token of the text.
  """

  alias Transmuter.{ChatTemplate, Generation, Hub, Repo, Serving, Tokenizer}

  @modules ~w(Transformer LogitScore)

  # The pairs that sentence-transformers renders to check that a chat template carries the
  # query and the document.
  @probes [{"alpha", "bravo"}, {"charlie", "bravo"}, {"alpha", "foxtrot"}]

  @doc false
  def text_ranking(source, opts) do
    opts =
      Keyword.validate!(
        opts,
        Serving.options() ++ [:prompt, :scores_function, :top_k, :prefix_length]
      )

    repo = Repo.load!(source, Keyword.take(opts, [:variant | Hub.options()]))
    # Each document is one row, so the tokenizer does not split a text into windows.
    tokenizer = Tokenizer.configure(Serving.tokenizer(repo, opts), stride: nil)
    ranking = ranking(repo, tokenizer, opts)
    width = opts[:prefix_length]

    unless is_nil(width) or (is_integer(width) and width > 0),
      do: raise(ArgumentError, "expected :prefix_length to be a positive integer")

    share? =
      width != nil and ranking.logit_score != nil and causal?(repo) and
        not match?(%{pad_direction: :left}, opts[:tokenizer])

    outputs = if share?, do: &Generation.outputs/1, else: ["logits"]

    model =
      opts[:model] ||
        Repo.load_component!(
          repo,
          "model",
          :fp32,
          [outputs: outputs] ++ Keyword.take(opts, [:backend, :compute_type])
        )

    {model, score} = scorer(model, ranking)
    {model, opts} = if share?, do: with_prefix(model, opts, width), else: {model, opts}
    top_k = opts[:top_k]

    opts =
      [max_length: ranking.max_length, encode_options: ranking.encode_options]
      |> Keyword.merge(opts)

    Serving.text(
      repo,
      model,
      tokenizer,
      [fixed_output: true] ++ opts,
      fn outputs, inputs ->
        scores =
          case inputs["attention_mask"] do
            %Nx.Tensor{shape: {batch, groups, length}} = mask ->
              flat = score.(outputs["logits"], Nx.reshape(mask, {:auto, length}))
              Nx.reshape(Serving.scores(flat, ranking.scores_function), {batch, groups})

            mask ->
              score.(outputs["logits"], mask) |> Serving.scores(ranking.scores_function)
          end

        %{score: scores}
      end,
      fn rows, _items ->
        results =
          rows
          |> Enum.with_index(&%{index: &2, score: Nx.to_number(&1.score)})
          |> Enum.sort_by(& &1.score, :desc)

        %{results: if(top_k, do: Enum.take(results, top_k), else: results)}
      end,
      &validate(&1, ranking.sequence)
    )
  end

  # The optional path needs a causal decoder with explicit positions and a growing
  # cache. Keep the normal forward for classifiers and exports without a cache.
  defp with_prefix(model, opts, width) do
    past = Generation.cache_inputs(model)
    pairs = for "past_key_values." <> key = name <- past, do: {name, "present." <> key}

    compatible? =
      pairs != [] and Enum.sort(model.inputs -- past) == ~w(attention_mask input_ids position_ids) and
        Enum.all?(pairs, &cache_pair?(model, &1))

    opts =
      if compatible? do
        # Keep full vocabulary outputs bounded to one model batch.
        opts =
          case model.output_types["logits"] do
            {_, [_, _, classes]} when classes in [1, 2] ->
              Keyword.put(opts, :pack_batch, &pack(&1, &2, width))

            _ ->
              opts
          end

        Keyword.put(opts, :wrap_batch, &prefix_batch(&1, &2, &3, &4, pairs, width))
      else
        opts
      end

    {%{model | outputs: ["logits"]}, opts}
  end

  # Nx.Serving sends a full batch to one partition without splitting it. Pack
  # consecutive model batches on a second axis so the cache stays in that task.
  defp pack(tensors, batch, width) do
    {rows, length} = Nx.shape(tensors["input_ids"])

    if batch > 1 and rows > batch and length > width and
         shared?(tensors, rows, width) do
      padding = Integer.mod(-rows, batch)

      Map.new(tensors, fn {name, t} ->
        padded = Nx.pad(t, 0, [{0, padding, 0}, {0, 0, 0}])
        {name, Nx.reshape(padded, {batch, :auto, length})}
      end)
    end
  end

  defp prefix_batch(model, template, options, forward, pairs, width) do
    {batch, length} = Nx.shape(template["input_ids"])

    if batch > 1 and length > width do
      prefill = compile_prefix(model, pairs, batch, width, options)
      suffix = compile_suffix(model, template, pairs, width, options)

      fn inputs, size ->
        ids = inputs["input_ids"]

        # Only pack/3 can add a batch axis. It checked all rows together before
        # Nx.Serving received them. Ordinary batches can mix different callers.
        if Nx.rank(ids) == 3 or (size > 1 and shared?(inputs, size, width)) do
          run_suffixes(ids, batch, width, prefill, suffix)
        else
          forward.(inputs, size)
        end
      end
    else
      forward
    end
  end

  defp run_suffixes(ids, batch, width, prefill, suffix) do
    length = Nx.axis_size(ids, -1)
    ids = Nx.reshape(ids, {:auto, length})
    cache = prefill.(Nx.slice(ids, [0, 0], [1, width]))

    logits =
      for start <- 0..(Nx.axis_size(ids, 0) - 1)//batch do
        tokens = Nx.slice(ids, [start, width], [batch, length - width])
        suffix.(cache, tokens)["logits"]
      end

    %{"logits" => Nx.concatenate(logits)}
  end

  defp cache_pair?(model, {past, present}) do
    with true <- present in model.outputs,
         {type, [_, heads, past_length, dim]} <- model.input_types[past],
         {^type, [_, ^heads, total_length, ^dim]} <- model.output_types[present] do
      not is_integer(past_length) and not is_integer(total_length)
    else
      _ -> false
    end
  end

  # The tokenizer pads on the right. A real token after the prefix leaves the
  # scoring position in the suffix, even for identical or truncated documents.
  defp shared?(%{"input_ids" => ids, "attention_mask" => mask}, size, width) do
    row_bytes = Nx.axis_size(ids, 1) * 8
    rows = for <<row::binary-size(^row_bytes) <- Nx.to_binary(ids)>>, do: row

    :binary.longest_common_prefix(Enum.take(rows, size)) >= width * 8 and
      Nx.to_number(Nx.all(Nx.slice(mask, [0, 0], [size, width + 1]))) == 1
  end

  defp compile_prefix(model, pairs, batch, width, options) do
    model = %{model | outputs: Enum.map(pairs, &elem(&1, 1))}
    {first, _} = Generation.prompt_inputs(model, 1, width)
    template = Map.put(first, "input_ids", Nx.template({1, width}, :s64))

    cache = fn outputs, _ ->
      for {past, present} <- pairs, into: %{} do
        kv = Map.fetch!(outputs, present)
        {past, Nx.broadcast(kv, put_elem(Nx.shape(kv), 0, batch))}
      end
    end

    run = Transmuter.compile(model, template, [tail: {{:ranking_cache, batch}, cache}] ++ options)
    fn ids -> run.(Map.put(first, "input_ids", ids)) end
  end

  defp compile_suffix(model, template, pairs, width, options) do
    {batch, length} = Nx.shape(template["input_ids"])
    # The attention mask covers the past and the suffix. Slice the original
    # positions so that the suffix starts exactly where the cached tokens end.
    inputs = %{
      "attention_mask" => template["attention_mask"],
      "position_ids" =>
        Nx.slice_along_axis(template["position_ids"], width, length - width, axis: 1)
    }

    template =
      for {past, _} <- pairs, into: inputs do
        t = template[past]
        {past, Nx.template(put_elem(Nx.shape(t), 2, width), Nx.type(t))}
      end
      |> Map.put("input_ids", Nx.template({batch, length - width}, :s64))

    run = Transmuter.compile(model, template, options)
    fn kv, ids -> run.(kv |> Map.merge(inputs) |> Map.put("input_ids", ids)) end
  end

  @doc false
  # The steps of the scores of `repo`: `:sequence` takes a query and a document and gives the
  # sequence to encode with `:encode_options`, and `:score` takes the logits and the attention
  # mask of a batch and gives the score of each row, before `:scores_function`.
  def ranking(repo, tokenizer, opts) do
    config = Repo.sentence_transformers(repo, &cross_encoder(&1, repo.opts))
    prompt = Keyword.get(opts, :prompt, config[:prompt])

    # As sentence-transformers, a CrossEncoder takes messages when its modality_config has
    # them, and a model without its files when the tokenizer has a chat template.
    {chat?, logit_score} =
      cond do
        config ->
          {config.chat?, config.logit_score}

        causal?(repo) ->
          {true,
           %{"true_token_id" => id!(tokenizer, "yes"), "false_token_id" => id!(tokenizer, "no")}}

        true ->
          {repo.chat_template != nil, nil}
      end

    input =
      if chat?,
        do:
          chat(
            %{repo | chat_template: config[:template] || repo.chat_template},
            tokenizer,
            prompt
          ),
        else: pair(prompt)

    # The score of a row has no classes, so a softmax does not apply.
    scores_function =
      Keyword.get_lazy(opts, :scores_function, fn -> scores_function(repo, config) end)

    unless scores_function in [:sigmoid, :none] do
      raise ArgumentError,
            "expected :scores_function to be :sigmoid or :none, got: #{inspect(scores_function)}"
    end

    Map.merge(input, %{
      logit_score: logit_score,
      score:
        if(logit_score,
          do: logit_score(logit_score["true_token_id"], logit_score["false_token_id"]),
          else: classifier(repo)
        ),
      scores_function: scores_function,
      max_length: config[:max_length]
    })
  end

  # The configuration of a sentence-transformers CrossEncoder in `source`.
  defp cross_encoder(source, opts) do
    case Hub.json(source, "config_sentence_transformers.json", opts) do
      %{"model_type" => "CrossEncoder"} = config ->
        modules = Hub.json(source, "modules.json", opts) || []
        types = Enum.map(modules, &module_type/1)

        unless types -- @modules == [] do
          raise ArgumentError,
                "#{inspect(source)} has sentence-transformers modules that Transmuter does not run: " <>
                  "#{inspect(types -- @modules)}"
        end

        logit_score = Enum.find(modules, &(module_type(&1) == "LogitScore"))
        transformer = Hub.json(source, "sentence_bert_config.json", opts) || %{}

        template =
          case Hub.fetch(source, "chat_template.jinja", opts) do
            {:ok, path} -> File.read!(path)
            :error -> nil
          end

        %{
          chat?: Map.has_key?(transformer["modality_config"] || %{}, "message"),
          logit_score:
            logit_score && Hub.json(source, Path.join(logit_score["path"], "config.json"), opts),
          template: template,
          prompt: Map.get(config["prompts"] || %{}, config["default_prompt_name"]),
          activation: config["activation_fn"],
          max_length: transformer["max_seq_length"]
        }

      _other ->
        nil
    end
  end

  defp module_type(module), do: module["type"] |> String.split(".") |> List.last()

  defp causal?(repo),
    do: String.ends_with?(List.first(repo.config["architectures"] || []) || "", "ForCausalLM")

  defp id!(tokenizer, token) do
    Tokenizer.token_to_id(tokenizer, token) ||
      raise ArgumentError,
            "the vocabulary has no token #{inspect(token)} to score a causal language model"
  end

  # As sentence-transformers, a prompt goes before the query.
  defp pair(prompt), do: %{sequence: &{"#{prompt}#{&1}", &2}, encode_options: []}

  # As sentence-transformers, the query and the document are messages with the roles "query"
  # and "document", after the prompt as a system message. The chat template adds the special
  # tokens. When truncation cuts a text, the end of the template replaces its last tokens.
  defp chat(repo, tokenizer, prompt) do
    render = fn prompt, query, document ->
      # As in Python, an empty prompt is no prompt.
      system = if prompt in [nil, ""], do: [], else: [%{role: "system", content: prompt}]

      messages =
        system ++ [%{role: "query", content: query}, %{role: "document", content: document}]

      ChatTemplate.render(repo, messages, add_generation_prompt: false)
    end

    [base | renders] =
      Enum.map(@probes, fn {query, document} -> render.(nil, query, document) end)

    dropped =
      for {role, render} <- Enum.zip(["query", "document"], renders), render == base, do: role

    unless dropped == [] do
      raise ArgumentError,
            "the chat template of #{inspect(repo.source)} cannot carry a query and a document: " <>
              "the #{Enum.join(dropped, " and ")} content does not reach the text"
    end

    %{
      sequence: &render.(prompt, &1, &2),
      encode_options: [add_special_tokens: false, suffix: suffix(tokenizer, render, prompt)]
    }
  end

  defp classifier(repo) do
    # transformers gives 2 labels to a configuration without id2label.
    labels = map_size(repo.config["id2label"] || %{"0" => "LABEL_0", "1" => "LABEL_1"})

    unless labels == 1 do
      raise ArgumentError,
            "text ranking needs a model with one label, as CrossEncoder.rank of sentence-transformers, " <>
              "got #{labels} labels in id2label of config.json"
    end

    fn logits, _mask -> logits[[.., 0]] end
  end

  defp scorer(model, %{logit_score: nil, score: score}), do: {model, score}

  defp scorer(model, %{logit_score: config, score: score}) do
    no = config["false_token_id"]
    ids = if no, do: [config["true_token_id"], no], else: [config["true_token_id"]]

    case Transmuter.Fusion.select_logits(model, ids) do
      {:ok, reduced} -> {reduced, logit_score(0, no && 1)}
      :error -> {model, score}
    end
  end

  # The LogitScore module: the logit of the true token minus the logit of the false token, at
  # the last token of each row.
  defp logit_score(yes, no) do
    fn logits, mask ->
      scores =
        if no,
          do: Nx.subtract(logits[[.., .., yes]], logits[[.., .., no]]),
          else: logits[[.., .., yes]]

      # The distance from the right edge is unchanged when the cache removes a prefix.
      last =
        Nx.subtract(Nx.axis_size(logits, 1) - 1, Nx.argmax(Nx.reverse(mask, axes: [1]), axis: 1))

      scores |> Nx.take_along_axis(Nx.new_axis(last, 1), axis: 1) |> Nx.squeeze(axes: [1])
    end
  end

  # The end of the template: the tokens that two texts with different fillers have in common
  # at their end, as sentence-transformers finds it, without padding or truncation.
  defp suffix(tokenizer, render, prompt) do
    tokenizer = Tokenizer.configure(tokenizer, length: nil, stride: nil)

    [first, second] =
      for filler <- ["0", "1 2 3 4"] do
        {_tensors, [[encoding]]} =
          Tokenizer.encode(tokenizer, [render.(prompt, filler, filler)],
            add_special_tokens: false
          )

        Tokenizer.ids(tokenizer, encoding)
      end

    count =
      Enum.zip(Enum.reverse(first), Enum.reverse(second))
      |> Enum.take_while(fn {a, b} -> a == b end)
      |> length()

    if count < min(length(first), length(second)), do: Enum.take(first, -count), else: []
  end

  # As sentence-transformers: the activation_fn of the CrossEncoder, else the activation in
  # config.json, from version 4 or from older versions, else a sigmoid for the one label.
  defp scores_function(repo, config) do
    case config[:activation] ||
           get_in(repo.config, ["sentence_transformers", "activation_fn"]) ||
           repo.config["sbert_ce_default_activation_function"] do
      nil ->
        :sigmoid

      name ->
        case name |> String.split(".") |> List.last() do
          "Identity" ->
            :none

          "Sigmoid" ->
            :sigmoid

          _other ->
            raise ArgumentError, "unsupported activation #{inspect(name)}, set :scores_function"
        end
    end
  end

  defp validate(input = %{query: query, documents: [_ | _] = documents}, sequence)
       when is_binary(query) do
    if Enum.all?(documents, &is_binary/1),
      do: {:ok, Enum.map(documents, &sequence.(query, &1))},
      else: invalid(input)
  end

  defp validate(input, _sequence), do: invalid(input)

  defp invalid(input),
    do: {:error, "expected %{query: string, documents: [string, ...]}, got: #{inspect(input)}"}
end
