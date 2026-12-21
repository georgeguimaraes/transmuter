# Run DEVICE=metal mix run bench/serving_batches.exs. Use cpu or cuda for EXLA.
# Set BENCH_MODEL to a repository ID. Use BENCH_TASK to select one task for that model.
# Set BATCH_SIZE to change the number of rows per batch. The default is four.
# Use LENGTHS=16,32 for the MiniLM workloads. The default is 32.
# SPAN reports elapsed time, total batch time and batch p50, p95, p99 and maximum in microseconds.
# Set WINDOWS and ITERATIONS to change the number of timed windows and calls per caller.
# INIT reports startup and first call in microseconds and the digest of the first response.
# PEAK reports the device allocator peak in bytes for EMLX or the EXLA client peak in bytes.
# The larger text models run only when selected. Set CALLERS to change the default of eight.
# Window zero warms the serving.
# LOAD reports the task, model, window, calls, elapsed time in microseconds, 95th percentile
# latency in microseconds, total batches, full batches and maximum absolute error.

Logger.configure(level: :warning)
device = System.fetch_env!("DEVICE")

selected = System.get_env("BENCH_MODEL")
callers = String.to_integer(System.get_env("CALLERS", "8"))
batch_size = String.to_integer(System.get_env("BATCH_SIZE", "4"))
task_filter = System.get_env("BENCH_TASK")
windows = String.to_integer(System.get_env("WINDOWS", "3"))
iterations_override = System.get_env("ITERATIONS")
true = batch_size > 0 and callers > 0 and windows > 0

opts =
  case device do
    "metal" ->
      [backend: {EMLX.Backend, device: :gpu}, defn_options: [compiler: EMLX, device: :gpu]]

    "cpu" ->
      [backend: {EXLA.Backend, client: :host}, defn_options: [compiler: EXLA, client: :host]]

    "cuda" ->
      [backend: {EXLA.Backend, client: :cuda}, defn_options: [compiler: EXLA, client: :cuda]]
  end

alias Transmuter.{Audio, Text, Vision}
sentence = "A cat sits by the window and looks outside."
question = "What is the cat doing?"

ranking = %{
  query: question,
  documents: [
    sentence,
    "Two dogs are playing outside.",
    "The cat is sleeping.",
    "The bus stops at the corner.",
    "A kitten watches birds through the window."
  ]
}

defmodule ServingTraffic do
  def log(_, measure, _, table),
    do:
      :ets.insert(
        table,
        {make_ref(), measure.batch_size,
         System.convert_time_unit(measure.duration, :native, :microsecond)}
      )

  def diff(%{embedding: a}, %{embedding: b}),
    do: Nx.subtract(a, b) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

  def diff(%{results: a}, %{results: b}) do
    true = Enum.map(a, & &1.index) == Enum.map(b, & &1.index)
    Enum.zip_with(a, b, fn x, y -> abs(x.score - y.score) end) |> Enum.max()
  end

  def diff(%{predictions: a}, %{predictions: b}) do
    true = Enum.map(a, & &1.label) == Enum.map(b, & &1.label)
    Enum.zip_with(a, b, fn x, y -> abs(x.score - y.score) end) |> Enum.max()
  end
end

table = :ets.new(:sizes, [:public])

:ok =
  :telemetry.attach(
    :serving_benchmark,
    [:transmuter, :serving, :batch, :stop],
    &ServingTraffic.log/4,
    table
  )

lengths = System.get_env("LENGTHS", "32") |> String.split(",") |> Enum.map(&String.to_integer/1)
short = [compile: [batch_size: batch_size, sequence_length: lengths]]
batch = [compile: [batch_size: batch_size]]

normalized = [embedding_processor: :l2_norm] ++ batch

cases = [
  {Vision, :image_embedding, "Xenova/clip-vit-base-patch32", :image, 10, normalized},
  {Vision, :image_embedding, "Xenova/dinov2-small", :image, 10, normalized},
  {Text, :text_embedding, "Xenova/all-MiniLM-L6-v2", sentence, 48, short},
  {Text, :text_classification, "Xenova/ms-marco-MiniLM-L-6-v2", {question, sentence}, 48, short},
  {Text, :text_ranking, "Xenova/ms-marco-MiniLM-L-6-v2", ranking, 12, short},
  {Vision, :image_classification, "Xenova/vit-base-patch16-224", :image, 10, batch},
  {Vision, :image_classification, "Xenova/convnext-tiny-224", :image, 10, batch},
  {Audio, :audio_classification, "Xenova/ast-finetuned-audioset-10-10-0.4593", :audio, 5, batch}
]

large = [
  {Text, :text_embedding, "onnx-community/embeddinggemma-300m-ONNX", sentence, 8, short},
  {Text, :text_embedding, "onnx-community/Qwen3-Embedding-0.6B-ONNX", sentence, 8,
   [variant: :q4] ++ short},
  {Text, :text_ranking, "onnx-community/Qwen3-Reranker-0.6B-ONNX", ranking, 2,
   [variant: :q4, compile: [batch_size: batch_size, sequence_length: 128]]}
]

runs = if selected, do: Enum.filter(cases ++ large, &(elem(&1, 2) == selected)), else: cases

runs =
  if task_filter, do: Enum.filter(runs, &(Atom.to_string(elem(&1, 1)) == task_filter)), else: runs

if runs == [],
  do: raise("no benchmark for model #{inspect(selected)} and task #{inspect(task_filter)}")

for {module, task, id, data, iterations, model_options} <- runs do
  input =
    case data do
      :image -> StbImage.read_file!("test/fixtures/cats.png")
      :audio -> Nx.from_binary(File.read!("test/fixtures/librispeech_0.f32"), :f32)
      other -> other
    end

  rows = if task == :text_ranking, do: length(input.documents), else: 1
  IO.puts("START #{task} #{id} callers=#{callers} batch_size=#{batch_size}")

  started = System.monotonic_time(:microsecond)
  serving = apply(module, task, [{:hf, id}, model_options ++ opts])
  {:ok, pid} = Nx.Serving.start_link(name: ServingBenchmark, serving: serving, batch_timeout: 2)

  try do
    call = fn -> Nx.Serving.batched_run(ServingBenchmark, input) end
    startup = System.monotonic_time(:microsecond) - started
    {first, reference} = :timer.tc(call)
    digest = Base.encode16(:crypto.hash(:sha256, :erlang.term_to_binary(reference)))
    IO.puts("INIT #{task} #{id} #{startup} #{first} #{digest}")

    if selected && task in [:text_embedding, :image_embedding] do
      IO.puts("VECTOR " <> inspect(Nx.to_flat_list(reference.embedding), limit: :infinity))
    end

    if Map.has_key?(reference, :predictions) do
      IO.puts("PRED " <> inspect(reference.predictions, pretty: false, limit: :infinity))
    end

    if task == :text_ranking do
      true = Enum.sort(Enum.map(reference.results, & &1.index)) == Enum.to_list(0..(rows - 1))
      IO.puts("Ranking reference: " <> inspect(reference.results, pretty: false))
    end

    iterations =
      if iterations_override, do: String.to_integer(iterations_override), else: iterations

    true = iterations > 0

    # A mixed-length call can include copies to fill the last batch.
    {batches, _} = serving.client_preprocessing.(input)
    submitted = Enum.sum_by(List.wrap(batches), & &1.size)
    true = submitted >= rows

    for window <- 0..windows do
      count = if window == 0, do: 2, else: iterations
      :ets.delete_all_objects(table)
      if device == "metal", do: EMLX.reset_peak_memory()

      {elapsed, pairs} =
        :timer.tc(fn ->
          1..callers
          |> Task.async_stream(fn _ -> for _ <- 1..count, do: :timer.tc(call) end,
            max_concurrency: callers,
            timeout: 120_000
          )
          |> Enum.flat_map(fn {:ok, items} -> items end)
        end)

      peak =
        case opts[:backend] do
          {EMLX.Backend, _} ->
            EMLX.memory_info().peak_memory

          {EXLA.Backend, backend} ->
            EXLA.Client.fetch!(backend[:client])
            |> EXLA.Client.get_memory_statistics()
            |> Map.fetch!(:peak)
        end

      IO.puts("PEAK #{task} #{id} #{window} #{peak}")
      {times, results} = Enum.unzip(pairs)
      diff = Enum.map(results, &ServingTraffic.diff(reference, &1)) |> Enum.max()
      true = diff < 1.0e-4
      batches = :ets.tab2list(table)
      sizes = for {_, size, _} <- batches, do: size
      true = Enum.sum(sizes) == length(times) * submitted
      durations = Enum.sort(for {_, _, duration} <- batches, do: duration)

      stats =
        for q <- [0.5, 0.95, 0.99, 1.0], do: Enum.at(durations, ceil(length(durations) * q) - 1)

      IO.puts("SPAN #{window} #{elapsed} #{Enum.sum(durations)} #{Enum.join(stats, " ")}")
      p95 = Enum.at(Enum.sort(times), ceil(length(times) * 0.95) - 1)
      full = Enum.count(sizes, &(&1 == batch_size))

      IO.puts(
        "LOAD #{task} #{id} #{window} #{length(times)} #{elapsed} #{p95} #{length(sizes)} #{full} #{diff}"
      )
    end
  after
    Supervisor.stop(pid)
  end

  :erlang.garbage_collect()
end

IO.puts("FINISHED")
