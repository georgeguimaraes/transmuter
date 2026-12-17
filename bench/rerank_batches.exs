# Usage: mix run --no-deps-check bench/rerank_batches.exs 256 2 192 8 5
# Arguments: sequence length, batch size, shared tokens, documents and samples.
# Run the same command on both revisions. The first invocation includes compilation.
Logger.configure(level: :warning)
Code.require_file("../test/support/test_backend.exs", __DIR__)
if Transmuter.TestBackend.compiler() == EMLX, do: EMLX.set_cache_limit(512_000_000)

defmodule RerankBatches do
  def calls(_, _, _, pid), do: send(pid, :forward)

  def count(n \\ 0) do
    receive do
      :forward -> count(n + 1)
    after
      0 -> n
    end
  end

  def run(n, b, p, d, samples) do
    source = {:hf, "onnx-community/Qwen3-Reranker-0.6B-ONNX"}

    opts = [
      variant: :q4,
      backend: Transmuter.TestBackend.backend(),
      defn_options: Transmuter.TestBackend.compiler_opts(),
      prefix_length: p,
      compile: [batch_size: b, sequence_length: n]
    ]

    serving = Transmuter.Text.text_ranking(source, opts)

    documents =
      for i <- 1..d,
          do: "Document #{i} has #{i * 12345} people. " <> String.duplicate(" Berlin", n)

    query = String.duplicate("population ", max(p - 64, 0)) <> "How many people live in Berlin?"
    input = %{query: query, documents: documents}

    {start, {:ok, pid}} =
      :timer.tc(fn ->
        Nx.Serving.start_link(name: BenchRanking, serving: serving, batch_timeout: 0)
      end)

    :telemetry.attach(__MODULE__, [:transmuter, :call, :stop], &__MODULE__.calls/4, self())
    run = fn -> Nx.Serving.batched_run(BenchRanking, input).results end
    {cold, results} = :timer.tc(run)
    IO.puts("start_us=#{start} first_us=#{cold} forwards=#{count()} results=#{inspect(results)}")

    times =
      for _ <- 1..samples do
        {us, ^results} = :timer.tc(run)
        {us, count()}
      end

    sorted = Enum.sort(times)

    IO.puts(
      "length=#{n} batch=#{b} prefix=#{p} docs=#{d} warm_us_and_forwards=#{inspect(times)} median=#{inspect(Enum.at(sorted, div(samples, 2)))}"
    )

    :telemetry.detach(__MODULE__)
    Supervisor.stop(pid)
  end
end

args = if System.argv() == [], do: ~w(256 2 192 8 5), else: System.argv()

for group <- Enum.chunk_every(args, 5),
    do: apply(RerankBatches, :run, Enum.map(group, &String.to_integer/1))
