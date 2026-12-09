# One stream of Qwen3-0.6B (onnx-community/Qwen3-0.6B-ONNX) with Transmuter.Generation on the
# EMLX GPU: batch 1, greedy, exactly 256 new tokens (min_new_tokens = max_new_tokens, so no stop
# at eos). 1 warm-up run, then RUNS (default 3) measured runs in the same process.
#
# The warm-up run includes the compilation (EMLX compiles on the first call). The measured runs
# do not include the load or the compilation.
# Time to first token = from the call of generate/5 to the on_token callback of the first token.
# Decode tokens/s = (tokens - 1) / (time of the last token - time of the first token).
# Total = from the call of generate/5 to its return.
#
# Environment: VARIANT (fp16 or q4f16, default fp16), DECODE_STEPS (default 1), RUNS (default 3).
# Usage: mix run bench/compare/transmuter_single.exs <prompt_rendered.txt>
Logger.configure(level: :warning)
alias Transmuter.Generation

[prompt_file] = System.argv()
variant = String.to_atom(System.get_env("VARIANT", "fp16"))
steps = String.to_integer(System.get_env("DECODE_STEPS", "1"))
runs = String.to_integer(System.get_env("RUNS", "3"))

EMLX.set_cache_limit(1_000_000_000)
backend = {EMLX.Backend, device: :gpu}
defn_options = [compiler: EMLX, device: :gpu]

ms = fn us -> Float.round(us / 1000, 1) end
source = {:hf, "onnx-community/Qwen3-0.6B-ONNX"}
opts = [outputs: &Generation.outputs/1, variant: variant, backend: backend]

{load_us, {repo, model, tokenizer}} =
  :timer.tc(fn -> Transmuter.Serving.load!(source, opts, variant, ["model"]) end)

ctx =
  Generation.context(repo, model,
    strategy: :greedy,
    max_new_tokens: 256,
    min_new_tokens: 256,
    decode_steps: steps
  )

{compile_us, ctx} = :timer.tc(fn -> Generation.compile(ctx, 1, defn_options) end)

{:ok, encoding} =
  Tokenizers.Tokenizer.encode(tokenizer.native, File.read!(prompt_file),
    add_special_tokens: false
  )

prompt = Tokenizers.Encoding.get_ids(encoding)

IO.puts(
  "LOAD #{ms.(load_us)} ms, COMPILE call #{ms.(compile_us)} ms, variant #{variant}, " <>
    "prompt #{length(prompt)} tokens, decode_steps #{steps}, mode #{ctx.mode}"
)

run = fn ->
  me = self()

  on_token = fn %{token: token} ->
    if Enum.any?(Nx.to_flat_list(token), &(&1 >= 0)),
      do: send(me, {:token, System.monotonic_time(:microsecond)})
  end

  start = System.monotonic_time(:microsecond)
  [new] = Generation.generate(ctx, [prompt], [0], %{}, on_token)
  done = System.monotonic_time(:microsecond)

  times =
    Stream.repeatedly(fn ->
      receive do
        {:token, t} -> t
      after
        0 -> nil
      end
    end)
    |> Enum.take_while(& &1)

  n = length(new)
  first = hd(times) - start
  decode = (n - 1) / ((List.last(times) - hd(times)) / 1_000_000)
  {n, first, decode, done - start, Enum.map(new, &hd/1)}
end

line = fn label, {n, first, decode, total, _ids} ->
  IO.puts(
    "#{label}: prompt_tokens=#{length(prompt)} new_tokens=#{n} ttft_ms=#{ms.(first)} " <>
      "decode_tok_s=#{Float.round(decode, 1)} total_ms=#{ms.(total)}"
  )
end

{_, _, _, _, ids} = warm = run.()
line.("WARMUP", warm)
first20 = Enum.take(ids, 20)
IO.puts("FIRST20_IDS: #{inspect(first20)}")
{:ok, text20} = Tokenizers.Tokenizer.decode(tokenizer.native, first20)
IO.puts("FIRST20_TEXT: #{inspect(text20)}")
{:ok, text} = Tokenizers.Tokenizer.decode(tokenizer.native, ids)
IO.puts("TEXT: #{inspect(String.slice(text, 0, 300))}")

for i <- 1..runs, do: line.("RUN #{i}", run.())

# The same runs with no on_token callback, to show the cost of the callback. Only the total.
for i <- 1..runs do
  {us, [new]} = :timer.tc(fn -> Generation.generate(ctx, [prompt], [0]) end)
  IO.puts("NOCALLBACK #{i}: new_tokens=#{length(new)} total_ms=#{ms.(us)}")
end
