# Run with MIX_ENV=test mix run --no-deps-check bench/text_lengths.exs
# Each list has 16 rows and fills four batches on the EMLX GPU.
# Both settings truncate at 128 tokens. The fixed width reproduces padding to the longest row.
Logger.configure(level: :warning)
Application.put_env(:transmuter, :progress_bar_enabled, false)

alias Transmuter.Text

query = "Where is Berlin?"
counts = [1, 24, 1, 1, 1, 24, 140, 1, 1, 24, 1, 1, 1, 24, 1, 1]
texts = Enum.with_index(counts, fn n, i -> "City #{i} " <> String.duplicate("Berlin ", n) end)
pairs = Enum.map(texts, &{query, &1})
rank = %{query: query, documents: texts}
encoder = {:hf, "Xenova/all-MiniLM-L6-v2"}
classifier = {:hf, "Xenova/ms-marco-MiniLM-L-6-v2"}

for {task, source, input, values} <- [
      {:text_embedding, encoder, texts, fn rows -> Nx.stack(Enum.map(rows, & &1.embedding)) end},
      {:text_classification, classifier, pairs,
       fn rows -> Nx.tensor(Enum.map(rows, &hd(&1.predictions).score)) end},
      {:text_ranking, classifier, rank,
       fn row ->
         row.results |> Enum.sort_by(& &1.index) |> Enum.map(& &1.score) |> Nx.tensor()
       end}
    ] do
  servers =
    for {name, lengths} <- [{Fixed, 128}, {Grouped, [16, 64, 128]}] do
      opts = [
        backend: {EMLX.Backend, device: :gpu},
        defn_options: [compiler: EMLX, device: :gpu],
        compile: [batch_size: 4, sequence_length: lengths]
      ]

      serving = apply(Text, task, [source, opts])
      {:ok, pid} = Nx.Serving.start_link(name: name, serving: serving, batch_timeout: 0)
      {batches, _} = serving.client_preprocessing.(input)

      positions =
        Enum.sum_by(List.wrap(batches), fn batch ->
          {:sequence_length, width} = batch.key
          serving.batch_size * ceil(batch.size / serving.batch_size) * width
        end)

      run = fn -> Nx.Serving.batched_run(name, input) end
      run.()
      inline = fn -> Nx.Serving.run(serving, input) end
      %{pid: pid, run: run, inline: inline, positions: positions, result: values.(run.())}
    end

  [fixed, grouped] = servers

  delta =
    Nx.subtract(fixed.result, grouped.result) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

  if delta > 1.0e-3, do: raise("#{task} differs by #{delta}")

  IO.puts(
    "#{task} fixed #{fixed.positions} positions vs grouped #{grouped.positions} positions, " <>
      "max absolute error #{delta}"
  )

  for {label, call, rounds} <- [{"started", :run, 11}, {"inline", :inline, 3}] do
    times =
      for i <- 1..rounds,
          server <- if(rem(i, 2) == 1, do: servers, else: Enum.reverse(servers)) do
        {us, _} = :timer.tc(server[call])
        {server.pid, us / 1000}
      end

    [a, b] =
      for %{pid: pid} <- servers do
        for({^pid, ms} <- times, do: ms) |> Enum.sort() |> Enum.at(div(rounds, 2))
      end

    IO.puts(
      "#{label} fixed #{a} ms vs grouped #{b} ms (median of #{rounds} calls), " <>
        "#{Float.round(a / b, 2)}x"
    )
  end

  for server <- servers, do: GenServer.stop(server.pid)
end
