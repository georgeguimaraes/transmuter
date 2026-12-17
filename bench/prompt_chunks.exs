# mix run --no-deps-check bench/prompt_chunks.exs 9 64 65 96 128 129 256 352
# Set GENERATION_SOURCE to a baseline generation.ex to run the same workload on it.
# Set CAPACITY=256 with lengths 96 and 192 to measure joins near the cache limit.
# Use the test backend and device variables. Each length gets one warm round.
Logger.configure(level: :warning)
Code.require_file("../test/support/test_backend.exs", __DIR__)
alias Transmuter.{ContinuousBatching, TestBackend}
if TestBackend.compiler() == EMLX, do: EMLX.set_cache_limit(500_000_000)

if file = System.get_env("GENERATION_SOURCE") do
  Code.compiler_options(ignore_module_conflict: true)
  Code.compile_file(file)
end

defmodule ChunkBench do
  def event(_, m, _, pid), do: send(pid, {:metric, m})

  defp collect(server) do
    # Wait for the step that delivered the last token to finish.
    :sys.get_state(server)
    drain([])
  end

  defp drain(acc) do
    receive do
      {:metric, m} -> drain([m | acc])
    after
      0 -> Enum.reverse(acc)
    end
  end

  defp first(events) do
    [first] = for %{time_to_first_token: t} <- events, do: t
    first
  end

  def trial(server, n) do
    prompt = String.duplicate(" word", n)
    idle = ContinuousBatching.run(server, prompt, max_new_tokens: 1)
    idle_events = collect(server)
    [^n] = for %{prompt_tokens: tokens} <- idle_events, do: tokens

    active =
      Task.async(fn -> Enum.to_list(ContinuousBatching.stream(server, "Once upon a time")) end)

    receive do
      {:metric, %{time_to_first_token: _}} -> :ok
    after
      60_000 -> raise "no first token"
    end

    ^idle = ContinuousBatching.run(server, prompt, max_new_tokens: 1)
    output = Task.await(active, 60_000)
    events = collect(server)
    steps = for %{kv_capacity: _} = m <- events, do: m

    # Each of these steps emits one token of the original stream. Measure from the
    # previous step, including admission and cache moves. Fail if the join missed it.
    gaps =
      for [prev, %{prompts: p, running: r} = m] <- Enum.chunk_every(steps, 2, 1, :discard),
          p > 0 and r > 0,
          do: m.monotonic_time - prev.monotonic_time

    {first(idle_events), first(events), Enum.max(gaps), length(gaps), {idle, output}}
  end

  def median_ms(xs) do
    v = Enum.at(Enum.sort(xs), div(length(xs), 2))
    System.convert_time_unit(v, :native, :microsecond) / 1000
  end
end

[rounds | ns] = System.argv()

{:ok, server} =
  ContinuousBatching.start_link(
    source: {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"},
    slots: 2,
    capacity: String.to_integer(System.get_env("CAPACITY", "512")),
    strategy: :greedy,
    max_new_tokens: 10,
    variant: :q4,
    backend: TestBackend.backend(),
    defn_options: TestBackend.compiler_opts()
  )

true = "transmuter.chunk_row" in :sys.get_state(server).ctx.model.inputs

for tag <- [[:step, :stop], [:request, :admit], [:request, :first_token]] do
  :telemetry.attach(
    make_ref(),
    [:transmuter, :continuous_batching | tag],
    &ChunkBench.event/4,
    self()
  )
end

IO.puts("tokens idle_ttft_ms active_ttft_ms max_join_gap_ms steps output_hash")

for arg <- ns do
  n = String.to_integer(arg)
  ChunkBench.trial(server, n)
  rows = for _ <- 1..String.to_integer(rounds), do: ChunkBench.trial(server, n)
  [output] = Enum.uniq(Enum.map(rows, &elem(&1, 4)))
  [steps] = Enum.uniq(Enum.map(rows, &elem(&1, 3)))
  medians = for i <- 0..2, do: ChunkBench.median_ms(Enum.map(rows, &elem(&1, i)))
  IO.puts(Enum.join([n] ++ medians ++ [steps, :erlang.phash2(output)], " "))
end
