# Run once per VM. Use the same trusted cache path for the cold and warm runs.
# MIX_ENV=test TRANSMUTER_TEST_BACKEND=exla TRANSMUTER_TEST_DEVICE=cpu mix run bench/startup_cache.exs [cache path]
Code.require_file("../test/support/test_backend.exs", __DIR__)
alias Transmuter.TestBackend
Logger.configure(level: :warning)

defmodule StartupBench do
  def record(_event, _measurements, metadata, caller) do
    send(caller, {:segment, metadata.disk_cache})
  end

  def events(acc \\ []) do
    receive do
      {:segment, status} -> events([status | acc])
    after
      0 -> Enum.frequencies(acc)
    end
  end
end

:telemetry.attach(
  make_ref(),
  [:transmuter, :segment, :compile, :stop],
  &StartupBench.record/4,
  self()
)

options = TestBackend.compiler_opts()

options =
  case {TestBackend.compiler(), System.argv()} do
    {_, []} -> options
    {EXLA, [path]} -> Keyword.put(options, :cache, Path.expand(path))
    _ -> raise "Only EXLA accepts a cache path"
  end

{load, serving} =
  :timer.tc(fn ->
    Transmuter.Text.text_embedding({:hf, "Xenova/all-MiniLM-L6-v2"},
      backend: TestBackend.backend(),
      defn_options: options,
      compile: [batch_size: 1, sequence_length: [16, 64, 128]]
    )
  end)

{init, {:ok, _}} =
  :timer.tc(fn ->
    Nx.Serving.start_link(serving: serving, name: Demo, batch_timeout: 1)
  end)

run = fn -> Nx.Serving.batched_run(Demo, "A walk in the park").embedding |> Nx.to_binary() end
{first, data} = :timer.tc(run)
{second, ^data} = :timer.tc(run)

IO.inspect(
  %{
    model_ms: div(load, 1000),
    init_ms: div(init, 1000),
    first_ms: div(first, 1000),
    second_ms: div(second, 1000),
    segments: StartupBench.events(),
    digest: Base.encode16(:crypto.hash(:sha256, data))
  },
  label: "startup"
)
