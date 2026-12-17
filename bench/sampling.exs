# BENCH_BACKEND=emlx or exla. Run mix run bench/sampling.exs [vocab] [rows] [rounds] [k] [p].
# Compare the full sort with the production filter. The sample includes Gumbel noise and log-probabilities.
defmodule SamplingBench do
  alias Transmuter.{Generation, Serving}

  def baseline(logits, k, p) do
    {values, _} = Generation.largest(logits, k)
    masked = mask(logits, values[-1])
    mask(masked, cutoff(Nx.sort(masked, direction: :desc), p))
  end

  defp mask(logits, threshold),
    do: Nx.select(Nx.less(logits, threshold), Nx.Constants.neg_infinity(:f32), logits)

  defp cutoff(sorted, p) do
    probabilities = Serving.softmax(sorted)
    before = Nx.subtract(Nx.cumulative_sum(probabilities), probabilities)
    last = before |> Nx.less(p) |> Nx.sum() |> Nx.subtract(1) |> Nx.max(0)
    Nx.take(sorted, last)
  end

  def run(logits, keys, filter, k, p, mode) do
    logits = Nx.vectorize(logits, :rows)
    key = Nx.vectorize(keys, :rows)
    scores = filter.(logits, k, p)

    if mode == :filter do
      Nx.devectorize(scores)
    else
      uniform = Transmuter.Random.uniform(key, 1.0e-10, 1.0, shape: scores.shape, type: :f32)
      gumbel = uniform |> Nx.log() |> Nx.negate() |> Nx.log() |> Nx.negate()
      id = scores |> Nx.add(gumbel) |> Nx.argmax() |> Nx.as_type(:s32)
      bits = Nx.subtract(Nx.take(scores, id), Nx.logsumexp(scores)) |> Nx.bitcast(:s32)
      Nx.stack([id, bits]) |> Nx.devectorize()
    end
  end
end

args = System.argv()

[vocab, rows, rounds, k] =
  for {d, i} <- Enum.with_index([49152, 4, 51, 50]),
      do: String.to_integer(Enum.at(args, i, to_string(d)))

p = String.to_float(Enum.at(args, 4, "0.9"))

unless k > 0 and k < vocab and p < 1.0 and rounds > 0,
  do: raise("Use 0 < k < vocab, p < 1 and positive rounds.")

{backend, opts} =
  case System.get_env("BENCH_BACKEND", "emlx") do
    "emlx" -> {{EMLX.Backend, device: :gpu}, [compiler: EMLX, device: :gpu]}
    "exla" -> {{EXLA.Backend, client: :cuda}, [compiler: EXLA, client: :cuda]}
  end

IO.inspect({backend, vocab, rows, rounds, k, p})
keys = for i <- 1..rows, do: Nx.Random.key(71 * i)
keys = Nx.backend_transfer(Nx.stack(keys), backend)

logits =
  Nx.Defn.jit(
    fn key -> Transmuter.Random.normal(key, 0.0, 2.0, shape: {rows, vocab}, type: :f32) end,
    opts
  ).(Nx.Random.key(42))

for mode <- [:filter, :sample] do
  [base, fast] =
    for filter <- [&SamplingBench.baseline/3, &Transmuter.Generation.sampling_scores/3] do
      Nx.Defn.compile(
        fn x, keys -> SamplingBench.run(x, keys, filter, k, p, mode) end,
        [logits, keys],
        opts
      )
    end

  for x <- [
        logits,
        Nx.round(logits),
        Nx.broadcast(Nx.tensor(1.0, backend: backend), {rows, vocab})
      ] do
    expected = Nx.to_binary(base.(x, keys))
    ^expected = Nx.to_binary(fast.(x, keys))
  end

  IO.puts("#{mode} matched bit for bit on random, rounded and equal logits")

  times =
    for i <- 1..rounds,
        {name, f} <-
          if(rem(i, 2) == 1, do: [base: base, fast: fast], else: [fast: fast, base: base]) do
      {us, _} = :timer.tc(fn -> Nx.to_binary(f.(logits, keys), limit: 1) end)
      {name, us}
    end

  for name <- [:base, :fast] do
    t = Enum.sort(for {^name, us} <- times, do: us)

    IO.inspect(
      {mode, name, :us, Enum.at(t, div(rounds, 2)), :p10, Enum.at(t, div(rounds, 10)), :p90,
       Enum.at(t, div(rounds * 9, 10))}
    )
  end
end
