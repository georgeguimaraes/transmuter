# mix run bench/kv_windows.exs <base generation.ex> <local q4 model directory> <rows> <capacity> [runs]
# Use a capacity of at least 1024. The default is 24 alternating decode steps per path.
# The two contexts share the model weights. Force large buffers as a server can do
# when its memory budget prevents growth. The prompts and cache contents are real.
Logger.configure(level: :warning)
Code.require_file("../test/support/test_backend.exs", __DIR__)
alias Transmuter.TestBackend
if TestBackend.compiler() == EMLX, do: EMLX.set_cache_limit(500_000_000)
alias Transmuter.Generation

[base, path, rows, capacity | rest] = System.argv()
rows = String.to_integer(rows)
capacity = String.to_integer(capacity)
runs = String.to_integer(List.first(rest) || "24")
true = capacity >= 1024 and runs in 1..56 and rows > 0

base
|> File.read!()
|> String.replace("defmodule Transmuter.Generation do", "defmodule FullGeneration do")
|> Code.compile_string(base)

opts = [outputs: &Generation.outputs/1, variant: :q4, backend: TestBackend.backend()]
{repo, model, _} = Transmuter.Serving.load!(Path.expand(path), opts, :q4)
repo = %{repo | generation_config: %{"eos_token_id" => -1}}
budget = runs + 8
opts = [strategy: :greedy, max_new_tokens: budget, token_logprobs: true]
ctx = Generation.context(repo, model, opts)
:in_place = ctx.mode
ctx = %{ctx | growth_limit: 0, max_capacity: capacity}
compiles = :counters.new(1, [])

:telemetry.attach(
  make_ref(),
  [:transmuter, :segment, :compile, :stop],
  fn _, _, meta, counter ->
    if meta.compiled do
      :counters.add(counter, 1, 1)

      for {"attention_mask", {{_, width}, _}} <- meta.shapes,
          do: IO.inspect(width, label: "KV read width")
    end
  end,
  compiles
)

count = fn -> :counters.get(compiles, 1) end
mods = [FullGeneration, Generation]

contexts =
  for mod <- mods, into: %{} do
    before = count.()
    c = mod.compile(ctx, rows, TestBackend.compiler_opts())
    if mod == Generation and not c.key_windows?, do: raise("decoder has no compatible KV windows")
    IO.inspect({mod, :initial, count.() - before})
    {mod, c}
  end

for {label, length} <- [sparse: 128, full: capacity - 64] do
  requests =
    for i <- 0..(rows - 1) do
      ids = for j <- 1..(length - rem(i, 4)), do: 32 + rem(j * 17 + i, 256)
      %{row: i, prompt: ids, seed: 0, budget: budget}
    end

  groups =
    for mod <- mods, into: %{} do
      c = contexts[mod]
      before = count.()
      g = mod.admit(c, mod.open(c, rows), requests)

      g =
        Stream.iterate(g, &mod.next(c, &1)) |> Enum.find(&Enum.all?(&1.left, fn p -> p == [] end))

      ^capacity = g.state.capacity
      pre = count.()
      {cold, g} = :timer.tc(mod, :next, [c, g])
      IO.inspect({label, mod, :first_decode_ms, cold / 1000})
      g = Enum.reduce(1..3, g, fn _, g -> mod.next(c, g) end)
      IO.inspect({label, mod, :prefill_compiles, pre - before, :decode_compiles, count.() - pre})
      {mod, g}
    end

  before = count.()

  {groups, times} =
    for i <- 1..runs,
        mod <- if(rem(i, 2) == 1, do: mods, else: Enum.reverse(mods)),
        reduce: {groups, []} do
      {g, t} ->
        {us, updated} = :timer.tc(mod, :next, [contexts[mod], g[mod]])
        {Map.put(g, mod, updated), [{mod, us / 1000} | t]}
    end

  IO.inspect({:timed_compiles, count.() - before})

  [a, b] =
    for mod <- mods do
      g = groups[mod]
      ^capacity = g.state.capacity
      ms = Enum.sort(for {^mod, t} <- times, do: t)

      IO.inspect(
        {label, mod, :p50_ms, (Enum.at(ms, div(runs - 1, 2)) + Enum.at(ms, div(runs, 2))) / 2,
         :p95_ms, Enum.at(ms, ceil(0.95 * runs) - 1)}
      )

      true = Enum.all?(g.state.lengths, &(&1 <= capacity))
      mod.finish(g)
      Enum.flat_map(0..(rows - 1), &mod.row_tokens(g, &1))
    end

  true = length(a) == length(b) and length(a) == rows * (runs + 5)
  diffs = Enum.zip_with(a, b, fn [x, lp], [y, rp] -> {x != y, abs(lp - rp)} end)

  IO.inspect(
    {label, length(a), :mismatches, Enum.count(diffs, &elem(&1, 0)), :max_logprob_delta,
     Enum.max(Enum.map(diffs, &elem(&1, 1)))}
  )
end
