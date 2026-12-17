# Run with mix run bench/decode_loops.exs [budget] [steps] [rounds] [incremental|batch|both].
# Use separate runs for first-call times. Both schedules share the compiler cache.
# Set BENCH_BACKEND to emlx for Metal or exla for CUDA. BENCH_VARIANT defaults to q4.
alias Transmuter.Generation
Logger.configure(level: :warning)
args = System.argv()
budget = String.to_integer(Enum.at(args, 0, "32"))
steps = String.to_integer(Enum.at(args, 1, "8"))
rounds = String.to_integer(Enum.at(args, 2, "5"))

unless budget >= 1 and steps > 1 and rounds >= 1,
  do: raise("Use a positive budget and round count and at least two steps.")

{backend, defn_options} =
  case System.get_env("BENCH_BACKEND", "emlx") do
    "emlx" ->
      {{EMLX.Backend, device: :gpu}, [compiler: EMLX, device: :gpu]}

    "exla" ->
      Application.put_env(:exla, :clients, cuda: [platform: :cuda, preallocate: false])
      {{EXLA.Backend, client: :cuda}, [compiler: EXLA, client: :cuda]}
  end

variant =
  case System.get_env("BENCH_VARIANT", "q4") do
    "q4" -> :q4
    "fp16" -> :fp16
    "fp32" -> :fp32
  end

source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
IO.inspect({source, backend, variant, budget, steps, rounds})
opts = [backend: backend, variant: variant, outputs: &Generation.outputs/1]
{repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :q4)
{:ok, enc} = Tokenizers.Tokenizer.encode(tokenizer.native, "Once upon a time")
prompt = Transmuter.Tokenizer.ids(tokenizer, enc)

compile = fn eos, {k, delivery} ->
  repo = %{repo | generation_config: %{"eos_token_id" => eos}}

  ctx =
    Generation.context(repo, model, strategy: :greedy, max_new_tokens: budget, decode_steps: k)

  Generation.compile(ctx, 1, defn_options, delivery)
end

run = fn ctx -> Generation.generate(ctx, [prompt], [7]) |> hd() end

schedules =
  case Enum.at(args, 3, "both") do
    "both" -> [:incremental, :batch]
    "incremental" -> [:incremental]
    "batch" -> [:batch]
  end

cases = [{1, :incremental} | Enum.map(schedules, &{steps, &1})]
contexts = for key <- cases, do: {key, compile.(-1, key)}
[{_, single} | others] = contexts
{us, expected} = :timer.tc(run, [single])
true = length(expected) == budget
IO.inspect({single.mode, budget, :single_ms, us / 1000, :ids, List.flatten(expected)})

for {key, ctx} <- others do
  trace = fn n, fun ->
    fn inputs, static ->
      send(self(), {:step, n})
      fun.(inputs, static)
    end
  end

  loops = Map.new(ctx.run_steps, fn {k, run} -> {k, trace.(k, run)} end)
  traced = %{ctx | run: trace.(1, ctx.run), run_steps: loops}
  {us, ^expected} = :timer.tc(run, [traced])

  calls =
    Stream.repeatedly(fn ->
      receive do
        {:step, n} -> n
      after
        0 -> nil
      end
    end)
    |> Enum.take_while(& &1)

  IO.inspect({key, :first_ms, us / 1000, :calls, calls}, charlists: :as_lists)
end

measurements =
  for round <- 1..rounds,
      {k, ctx} <- if(rem(round, 2) == 1, do: contexts, else: Enum.reverse(contexts)) do
    {us, ^expected} = :timer.tc(run, [ctx])
    {k, us}
  end

for {k, _} <- contexts do
  times = for {^k, us} <- measurements, do: us / 1000
  sorted = Enum.sort(times)
  median = (Enum.at(sorted, div(rounds, 2)) + Enum.at(sorted, div(rounds - 1, 2))) / 2

  IO.inspect(
    {k, :ms, times, :median_ms, median, :tokens_s, Float.round(budget * 1000 / median, 1)}
  )
end

[eos] = Enum.at(expected, min(3, budget - 1))
prefix = Enum.take_while(expected, &(&1 != [eos]))

for k <- cases do
  ^prefix = run.(compile.(eos, k))
end

IO.inspect({:eos, eos, :exact_prefix, prefix})
