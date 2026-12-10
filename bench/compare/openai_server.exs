# An OpenAI-compatible HTTP server of Transmuter.ContinuousBatching, so that one load
# generator, such as `vllm bench serve`, can drive Transmuter and other engines in the same way.
#
# Routes: GET /health, GET /v1/models and POST /v1/completions, with and without `stream`.
# A request takes `prompt` (a string, or a list of one string), `max_tokens` (at most MAX_NEW),
# `temperature` (0 or none: the server is greedy), `ignore_eos`, `stream` and
# `stream_options.include_usage`. The server tokenizes the prompt as it is, with no chat
# template. A stream sends one event for each chunk of text of `stream/3`, which can hold more
# than one token, and then a last event with `finish_reason` and, when asked, `usage`.
#
# `stream/3` has no option to continue after eos for one request. With IGNORE_EOS=1, the server
# starts with `min_new_tokens` equal to MAX_NEW, so each row continues after eos until its own
# `max_tokens`. The server then takes only requests with `ignore_eos: true`, and without it only
# requests without `ignore_eos`, so that a request never gets other settings than it asked for.
#
# Environment: PORT (8041), MODEL (the served name, Qwen/Qwen3-0.6B), SOURCE (the Hugging Face
# repository, onnx-community/Qwen3-0.6B-ONNX), VARIANT (fp16), SLOTS (64), MAX_NEW (256),
# IGNORE_EOS, and, when set, DEVICE_MEMORY, DECODE_STEPS, CAPACITY and KV_CACHE. The backend is
# EXLA with CUDA, or the GPU of EMLX when BENCH_BACKEND is emlx.
#
# Usage: mix run bench/compare/openai_server.exs
Logger.configure(level: :warning)

env = &System.get_env/2
int = fn name, default -> String.to_integer(env.(name, default)) end
max_new = int.("MAX_NEW", "256")
ignore_eos? = env.("IGNORE_EOS", "0") == "1"
model = env.("MODEL", "Qwen/Qwen3-0.6B")

device =
  if env.("BENCH_BACKEND", "exla") == "emlx" do
    EMLX.set_cache_limit(1_000_000_000)
    [backend: {EMLX.Backend, device: :gpu}, defn_options: [compiler: EMLX]]
  else
    Application.put_env(:exla, :clients, cuda: [platform: :cuda, preallocate: false])
    [backend: {EXLA.Backend, client: :cuda}, defn_options: [compiler: EXLA, client: :cuda]]
  end

optional =
  for {name, key} <- [
        {"DEVICE_MEMORY", :device_memory},
        {"DECODE_STEPS", :decode_steps},
        {"CAPACITY", :capacity}
      ],
      value = System.get_env(name),
      do: {key, String.to_integer(value)}

optional =
  optional ++ if(kv = System.get_env("KV_CACHE"), do: [kv_cache: String.to_atom(kv)], else: [])

optional = optional ++ if ignore_eos?, do: [min_new_tokens: max_new], else: []

options =
  [
    name: Bench,
    source: {:hf, env.("SOURCE", "onnx-community/Qwen3-0.6B-ONNX")},
    variant: String.to_atom(env.("VARIANT", "fp16")),
    slots: int.("SLOTS", "64"),
    max_queue: 4096,
    compile_steps: true,
    strategy: :greedy,
    max_new_tokens: max_new
  ] ++ optional ++ device

started = System.monotonic_time(:millisecond)
{:ok, _pid} = Transmuter.ContinuousBatching.start_link(options)

IO.puts(
  "READY in #{System.monotonic_time(:millisecond) - started} ms, capacity #{:sys.get_state(Bench).ctx.max_capacity}, " <>
    "options #{inspect(Keyword.drop(options, [:backend, :defn_options]))}"
)

defmodule Bench.Router do
  use Plug.Router

  plug(:match)
  plug(:dispatch)

  get("/health", do: send_resp(conn, 200, "ok"))

  get "/v1/models" do
    json(conn, 200, %{
      object: "list",
      data: [%{id: model(), object: "model", owned_by: "transmuter"}]
    })
  end

  post "/v1/completions" do
    {:ok, body, conn} = read_body(conn, length: 64_000_000)
    request = :json.decode(body)

    case parse(request) do
      {:ok, prompt, max_tokens} ->
        if request["stream"],
          do: stream(conn, request, prompt, max_tokens),
          else: complete(conn, prompt, max_tokens)

      {:error, message} ->
        error(conn, 400, message)
    end
  end

  match(_, do: error(conn, 404, "not found"))

  defp model, do: Application.get_env(:bench, :model)

  defp parse(request) do
    prompt = with [one] <- request["prompt"], do: one

    max_tokens = request["max_tokens"]

    max_tokens =
      if max_tokens in [nil, :null], do: Application.get_env(:bench, :max_new), else: max_tokens

    cond do
      not is_binary(prompt) ->
        {:error, "prompt must be a string or a list of one string"}

      request["temperature"] not in [nil, :null, 0, +0.0] ->
        {:error, "the server is greedy: temperature must be 0"}

      request["ignore_eos"] == true != Application.get_env(:bench, :ignore_eos) ->
        {:error, "ignore_eos must match the IGNORE_EOS of the server"}

      true ->
        {:ok, prompt, max_tokens}
    end
  end

  defp complete(conn, prompt, max_tokens) do
    %{results: [%{text: text, token_summary: summary}]} =
      Transmuter.ContinuousBatching.run(Bench, prompt, max_new_tokens: max_tokens)

    json(conn, 200, %{
      id: id(),
      object: "text_completion",
      model: model(),
      choices: [%{index: 0, text: text, finish_reason: finish(summary, max_tokens)}],
      usage: usage(summary)
    })
  rescue
    error -> rejected(conn, error)
  end

  defp stream(conn, request, prompt, max_tokens) do
    chunks =
      Transmuter.ContinuousBatching.stream(Bench, prompt,
        stream_done: true,
        max_new_tokens: max_tokens
      )

    conn = send_chunked(put_resp_content_type(conn, "text/event-stream"), 200)
    {id, usage?} = {id(), get_in(request, ["stream_options", "include_usage"]) == true}
    event = &%{id: id, object: "text_completion", model: model(), choices: &1}

    Enum.reduce_while(chunks, conn, fn
      {:done, %{token_summary: summary}}, conn ->
        last = [event.([%{index: 0, text: "", finish_reason: finish(summary, max_tokens)}])]
        last = if usage?, do: last ++ [Map.put(event.([]), :usage, usage(summary))], else: last
        {:halt, send_events(conn, last ++ [:done])}

      text, conn ->
        case chunk(conn, events([event.([%{index: 0, text: text, finish_reason: :null}])])) do
          {:ok, conn} -> {:cont, conn}
          {:error, _closed} -> {:halt, conn}
        end
    end)
  rescue
    error -> rejected(conn, error)
  end

  defp send_events(conn, events) do
    case chunk(conn, events(events)) do
      {:ok, conn} -> conn
      {:error, _closed} -> conn
    end
  end

  defp events(events) do
    Enum.map(events, fn
      :done -> "data: [DONE]\n\n"
      event -> ["data: ", :json.encode(event), "\n\n"]
    end)
  end

  defp rejected(conn, error = %ArgumentError{}), do: error(conn, 400, Exception.message(error))

  defp rejected(conn, error = %Transmuter.ContinuousBatching.QueueFullError{}),
    do: error(conn, 429, Exception.message(error))

  defp rejected(_conn, error), do: raise(error)

  defp finish(summary, max_tokens),
    do: if(summary.output >= max_tokens, do: "length", else: "stop")

  defp usage(s),
    do: %{prompt_tokens: s.input, completion_tokens: s.output, total_tokens: s.input + s.output}

  defp id, do: "cmpl-" <> Integer.to_string(System.unique_integer([:positive]))

  defp error(conn, status, message),
    do: json(conn, status, %{error: %{message: message, code: status}})

  defp json(conn, status, map) do
    conn |> put_resp_content_type("application/json") |> send_resp(status, :json.encode(map))
  end
end

Application.put_env(:bench, :model, model)
Application.put_env(:bench, :max_new, max_new)
Application.put_env(:bench, :ignore_eos, ignore_eos?)
{:ok, _} = Bandit.start_link(plug: Bench.Router, port: int.("PORT", "8041"), ip: :loopback)
IO.puts("LISTENING on 127.0.0.1:#{int.("PORT", "8041")}")
Process.sleep(:infinity)
