# Compare two started servings on a cached causal reranker with EMLX.
# mix run --no-deps-check bench/rerank_prefix.exs equal 128 4 0 64 5 4
# Repeat groups of seven arguments for more cases.
# equal|mixed, padded length, batch size, extra query words, prefix length, samples, documents (2-4).
Logger.configure(level: :warning)
EMLX.set_cache_limit(512_000_000)

defmodule RerankPrefix do
  alias Transmuter.{Generation, Repo, Serving, Tokenizer}
  alias Transmuter.Text.TextRanking

  @backend {EMLX.Backend, device: :gpu}

  def load(source) do
    repo = Repo.load!(source, variant: :q4)
    tokenizer = Serving.tokenizer(repo, [])
    ranking = TextRanking.ranking(repo, tokenizer, [])

    model =
      Repo.load_component!(repo, "model", :q4, backend: @backend, outputs: &Generation.outputs/1)

    %{source: source, tokenizer: tokenizer, ranking: ranking, model: model}
  end

  def encode(ctx, input) do
    texts = Enum.map(input.documents, &ctx.ranking.sequence.(input.query, &1))
    {tensors, _} = Tokenizer.encode(ctx.tokenizer, texts, ctx.ranking.encode_options)
    ids = tensors["input_ids"]
    lengths = Nx.sum(tensors["attention_mask"], axes: [1]) |> Nx.to_flat_list()
    {ids, lengths}
  end

  # Compare complete token ids after truncation and suffix restoration. Keep the
  # last real token of every document in the suffix for scoring.
  def common(ids, lengths) do
    {_, n} = Nx.shape(ids)
    rows = for <<row::binary-size(^n * 8) <- Nx.to_binary(ids)>>, do: row
    min(div(:binary.longest_common_prefix(rows), 8), Enum.min(lengths) - 1)
  end

  defp request(ctx, kind, n, extra, count) do
    documents = [
      "New York City is famous for the Metropolitan Museum of Art.",
      "Berlin has a population of 3,520,031 registered inhabitants.",
      "Berlin is the capital of Germany.",
      "Flights to London take two hours."
    ]

    input = %{
      query: String.duplicate("population ", extra) <> "How many people live in Berlin?",
      documents: Enum.take(documents, count)
    }

    case kind do
      "mixed" ->
        long = String.duplicate("the quick brown fox jumps over the lazy dog ", 120)
        %{input | documents: List.replace_at(input.documents, -1, long)}

      "equal" ->
        {_, sizes} = encode(ctx, input)

        docs =
          Enum.zip_with(input.documents, sizes, fn doc, size ->
            doc <> String.duplicate(" detail", n - size)
          end)

        input = %{input | documents: docs}
        {_, lengths} = encode(ctx, input)
        true = Enum.all?(lengths, &(&1 == n))
        input
    end
  end

  defp verify(actual, expected) do
    true = Enum.map(actual, & &1.index) == Enum.map(expected, & &1.index)
    error = Enum.zip_with(actual, expected, fn x, y -> abs(x.score - y.score) end) |> Enum.max()
    true = error < 0.001
    error
  end

  def event([:transmuter, name, :stop], measures, _, owner),
    do: send(owner, {name, measures.duration})

  defp durations(name, acc \\ []) do
    receive do
      {^name, duration} ->
        durations(name, [System.convert_time_unit(duration, :native, :microsecond) | acc])
    after
      0 -> Enum.reverse(acc)
    end
  end

  defp start(ctx, name, n, rows, width) do
    model = if width, do: ctx.model, else: %{ctx.model | outputs: ["logits"]}

    serving =
      Transmuter.Text.text_ranking(ctx.source,
        variant: :q4,
        model: model,
        backend: @backend,
        defn_options: [compiler: EMLX, device: :gpu],
        prefix_length: width,
        compile: [batch_size: rows, sequence_length: n]
      )

    {:ok, pid} = Nx.Serving.start_link(name: name, serving: serving, batch_timeout: 0)
    {pid, fn input -> Nx.Serving.batched_run(name, input).results end}
  end

  def run(ctx, kind, n, rows, extra, width, samples, count)
      when count in 2..4 and rows > 0 and samples > 0 do
    input = request(ctx, kind, n, extra, count)

    {ids, lengths} =
      encode(%{ctx | tokenizer: Tokenizer.configure(ctx.tokenizer, length: n)}, input)

    IO.puts(
      "#{kind} length=#{n} batch=#{rows} actual=#{inspect(lengths, charlists: :as_lists)} common=#{common(ids, lengths)} prefix=#{width}"
    )

    bytes =
      Enum.sum(
        for name <- Generation.cache_inputs(ctx.model) do
          {type, [_, h, _, d]} = ctx.model.input_types[name]
          Nx.byte_size(Nx.template({1, h, width, d}, type))
        end
      )

    IO.puts("Logical KV bytes per row=#{bytes} per batch=#{bytes * rows}")

    id = make_ref()

    :ok =
      :telemetry.attach_many(
        id,
        [[:transmuter, :compile, :stop], [:transmuter, :call, :stop]],
        &__MODULE__.event/4,
        self()
      )

    fs =
      for {key, w} <- [{Full, nil}, {Shared, width}] do
        {start_us, {pid, f}} = :timer.tc(fn -> start(ctx, key, n, rows, w) end)
        {first_us, result} = :timer.tc(f, [input])

        IO.puts(
          "#{inspect(key)} start=#{start_us} us compile=#{inspect(durations(:compile))} us first=#{first_us} us forwards=#{length(durations(:call))}"
        )

        {key, pid, f, result}
      end

    :telemetry.detach(id)
    [{_, _, _, expected}, {_, _, _, actual}] = fs
    IO.puts("Current ranking #{inspect(expected)}")
    IO.puts("First call max absolute error=#{verify(actual, expected)}")

    times =
      for i <- 1..samples, {key, _, f, _} <- if(rem(i, 2) == 0, do: fs, else: Enum.reverse(fs)) do
        {us, result} = :timer.tc(f, [input])
        {key, us, verify(result, expected)}
      end

    for {key, pid, _, _} <- fs do
      v = Enum.sort(for {^key, us, _} <- times, do: us)
      err = Enum.max(for {^key, _, error} <- times, do: error)

      IO.puts(
        "#{inspect(key)} p50=#{Enum.at(v, div(samples - 1, 2))} us p95=#{Enum.at(v, ceil(samples * 0.95) - 1)} us max absolute error=#{err}"
      )

      Supervisor.stop(pid)
    end
  end
end

args = if System.argv() == [], do: ~w(equal 128 4 0 64 5 4), else: System.argv()
ctx = RerankPrefix.load({:hf, "onnx-community/Qwen3-Reranker-0.6B-ONNX"})

for [kind | params] <- Enum.chunk_every(args, 7) do
  apply(RerankPrefix, :run, [ctx, kind | Enum.map(params, &String.to_integer/1)])
end
