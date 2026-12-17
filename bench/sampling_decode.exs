# mix run bench/sampling_decode.exs PATH_TO_BASE_GENERATION_EX [rounds]
# Both decoders use the same loaded weights. Alternate their order on each seed.
Logger.configure(level: :warning)
Code.require_file("../test/support/test_backend.exs", __DIR__)
alias Transmuter.{TestBackend, Generation}
[base | args] = System.argv()
rounds = String.to_integer(List.first(args) || "9")

base
|> File.read!()
|> String.replace("defmodule Transmuter.Generation do", "defmodule BaselineGeneration do")
|> Code.compile_string(base)

source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
opts = [backend: TestBackend.backend(), variant: :q4, outputs: &Generation.outputs/1]
{repo, model, tokenizer} = Transmuter.Serving.load!(source, opts, :q4)
repo = %{repo | generation_config: %{"eos_token_id" => -1}}
{:ok, enc} = Tokenizers.Tokenizer.encode(tokenizer.native, "Once upon a time")
prompt = Transmuter.Tokenizer.ids(tokenizer, enc)

contexts =
  for mod <- [BaselineGeneration, Generation] do
    ctx =
      mod.context(repo, model,
        strategy: :sampling,
        temperature: 0.8,
        top_k: 50,
        top_p: 0.9,
        max_new_tokens: 32,
        token_logprobs: true
      )

    {mod, mod.compile(ctx, 1, TestBackend.compiler_opts(), :batch)}
  end

times =
  for seed <- 0..rounds do
    order = if rem(seed, 2) == 0, do: contexts, else: Enum.reverse(contexts)

    results =
      for {mod, ctx} <- order do
        {us, [tokens]} = :timer.tc(fn -> mod.generate(ctx, [prompt], [seed]) end)
        32 = length(tokens)
        {mod, us, tokens}
      end

    [{_, _, tokens}, {_, _, tokens}] = results
    Map.new(results, fn {mod, us, _} -> {mod, us / 1000} end)
  end

for {mod, _} <- contexts do
  samples = Enum.map(tl(times), &Map.fetch!(&1, mod))
  IO.inspect({mod, :median_ms, Enum.at(Enum.sort(samples), div(rounds, 2)), :samples, samples})
end
