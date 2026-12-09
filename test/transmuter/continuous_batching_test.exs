defmodule Transmuter.ContinuousBatchingTest.FailingTask do
  @moduledoc false
  # The text generation task, whose :prepare raises on the prompt "boom", as an out-of-memory
  # error of the device in the vision encoder would, and whose :preprocess raises on the
  # input "crash", as a processor would on a bad image.

  alias Transmuter.Text.Generation
  alias Transmuter.Tokenizer

  def options, do: Generation.options()

  def task(source, opts) do
    {ctx, tokenizer, task} = Generation.task(source, opts)

    prepare = fn defn_options ->
      prepare = task.prepare.(defn_options)

      fn tensors, [prompt] ->
        if Tokenizer.decode(tokenizer, prompt) =~ "boom",
          do: raise("out of memory"),
          else: prepare.(tensors, [prompt])
      end
    end

    preprocess = fn
      %{text: "crash"} -> raise "bad image"
      input -> task.preprocess.(input)
    end

    {ctx, tokenizer, %{task | prepare: prepare, preprocess: preprocess}}
  end
end

defmodule Transmuter.ContinuousBatchingTest.BrokenTask do
  @moduledoc false
  # The text generation task, whose :prepare raises when it loads its models.

  alias Transmuter.Text.Generation

  def options, do: Generation.options()

  def task(source, opts) do
    {ctx, tokenizer, task} = Generation.task(source, opts)
    {ctx, tokenizer, %{task | prepare: fn _defn_options -> raise "no encoder" end}}
  end
end

defmodule Transmuter.ContinuousBatchingTest do
  use ExUnit.Case, async: true

  @moduletag :hub
  @moduletag timeout: 900_000
  @moduletag ci_partition: 5

  @opts [
    backend: Transmuter.TestBackend.backend(),
    defn_options: Transmuter.TestBackend.compiler_opts(),
    variant: :fp32
  ]

  alias Transmuter.{Audio, ContinuousBatching, Text, Vision}
  alias Transmuter.ContinuousBatchingTest.{BrokenTask, FailingTask}

  # Costs of a capacity that each shrink pays for, so the servers of the shrink tests do not
  # wait for measured costs.
  @shrink_costs %{slope: 1.0, per_row: 0.0}

  @fox "A fox lived near a wide river at the edge of an old forest. Every morning she walked along the bank and watched the water. One day she saw"

  @museum "The museum opens at nine in the morning, and the guides explain the history of each painting to the visitors. Many visitors stay until the evening, because the collection is very large and the rooms are quiet. On Sundays, the entry is free for children and students, so the halls are often full."

  # librispeech_0 is 5.86 s, one window. librispeech_long is 62.46 s, three windows of 30 s
  # every 20 s.
  @speech Nx.from_binary(File.read!("test/fixtures/librispeech_0.f32"), :f32)
  @long_speech Nx.from_binary(File.read!("test/fixtures/librispeech_long.f32"), :f32)

  # A server of 2 rows gets a long request, and after its first chunk two more requests: the
  # second joins the running batch, and the third takes the row of the first request that
  # ends, while the other row still runs. So two steps admit a request next to a running row.
  # Each request gives the result that it gives alone, with greedy selection and with sampling
  # from a seed.
  test "requests that arrive while a batch runs give the text that they give alone" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}

    for strategy <- [:greedy, :sampling] do
      opts = [strategy: strategy, max_new_tokens: 24] ++ @opts

      [fox, story, rainbow] =
        for {text, seed} <- [
              {@fox, 7},
              {"Once upon a time", 11},
              {"Explain how a rainbow forms.", 13}
            ],
            do: %{text: text, seed: seed}

      single = Text.generation(source, opts)
      alone = for input <- [fox, story, rainbow], do: Nx.Serving.run(single, input)

      server = start_supervised!({ContinuousBatching, [source: source, slots: 2] ++ opts})

      {{fox_text, others}, steps} =
        step_events(server, fn ->
          parent = self()
          ref = make_ref()

          streamer =
            Task.async(fn ->
              server
              |> ContinuousBatching.stream(fox)
              |> Enum.map_join(fn chunk ->
                send(parent, {ref, :chunk})
                chunk
              end)
            end)

          assert_receive {^ref, :chunk}, 60_000
          others = ContinuousBatching.run(server, [story, rainbow])
          {Task.await(streamer, :infinity), others}
        end)

      [%{results: [%{text: text}]} | rest] = alone
      assert {fox_text, others} == {text, rest}, inspect(strategy)
      assert Enum.count(steps, &(&1.admitted == 1 and &1.running == 1)) == 2
      stop_supervised!(ContinuousBatching)
    end
  end

  # A stream and a run of 8 tokens each. Each row emits :start, :admit, :first_token and :stop
  # in that order, with times that add up, and the steps send all 16 tokens. The cache in use
  # is the sum of the lengths of the running rows, at most the rows of the buffers.
  test "each row of a server emits its request events with its times and tokens" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 8, min_new_tokens: 8] ++ @opts
    server = start_supervised!({ContinuousBatching, [source: source, slots: 2] ++ opts})
    names = [[:request, :start], [:request, :admit], [:request, :first_token], [:request, :stop]]

    {_result, events} =
      events([[:step, :stop] | names], fn ->
        stream = Task.async(fn -> Enum.join(ContinuousBatching.stream(server, @fox)) end)
        ContinuousBatching.run(server, "Once upon a time")
        Task.await(stream, :infinity)
      end)

    {steps, requests} = Enum.split_with(events, &match?({[:step, :stop], _, _}, &1))

    for {ref, events} <- Enum.group_by(requests, fn {_name, _m, metadata} -> metadata.request end) do
      assert [[:request, :start], [:request, :admit], [:request, :first_token], [:request, :stop]] ==
               Enum.map(events, &elem(&1, 0)),
             inspect(ref)

      [_start, {_, admit, _}, {_, first, _}, {_, stop, %{result: :done, server: ^server}}] =
        events

      assert admit.prompt_tokens > 0 and admit.prefix_tokens == 0
      assert first.time_to_first_token == stop.time_to_first_token
      assert stop.time_to_first_token >= admit.queue_time + admit.prepare_time
      assert stop.time_to_first_token + 7 * stop.time_per_output_token <= stop.duration
      assert %{output_tokens: 8, prompt_tokens: prompt} = stop
      assert prompt == admit.prompt_tokens
    end

    assert Enum.sum(for {_, step, _} <- steps, do: step.tokens) == 16

    for {_, step, metadata} <- steps do
      assert step.kv_used <= 2 * step.kv_capacity
      assert step.kv_capacity <= step.kv_max_capacity
      assert step.kv_bytes > 2 * step.kv_capacity
      assert step.running == metadata.running
    end
  end

  # A server of 1 row with a queue of 1 request. A stream that must give 200 tokens runs, a
  # second request waits, and a third raises QueueFullError, while the second is in the worker
  # and when it is in the queue. The caller of the stream exits
  # after its first chunk, at step k. The server sees the exit at most 2 steps later, so the
  # waiting request runs in its row and gives its result alone, at most k + 2 + its own steps
  # in total. A row that stays with the stream until its 200 tokens gives more. When the
  # server stops, a waiting caller exits with the reason of the server, and the info of the
  # server leaves :persistent_term.
  test "a server of one row frees the row of a caller that exits, and its queue has a limit" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 200, min_new_tokens: 200] ++ @opts
    alone = Nx.Serving.run(Text.generation(source, opts), "Once upon a time")

    spec = {ContinuousBatching, [source: source, slots: 1, max_queue: 1] ++ opts}
    server = start_supervised!(Supervisor.child_spec(spec, restart: :temporary))

    {_result, own_calls} =
      count_calls(server, fn _calls -> ContinuousBatching.run(server, "Once upon a time") end)

    parent = self()

    {{result, killed_at}, calls} =
      count_calls(server, fn calls ->
        streamer =
          spawn(fn ->
            server
            |> ContinuousBatching.stream(@fox)
            |> Enum.each(fn _chunk -> send(parent, :chunk) end)
          end)

        assert_receive :chunk, 60_000
        %{worker: worker} = :sys.get_state(server)
        id = make_ref()

        :telemetry.attach(
          id,
          [:transmuter, :continuous_batching, :prepare, :start],
          fn _event, _measurements, _metadata, _config ->
            if self() == worker do
              send(parent, {id, :preparing})
              receive do: ({^id, :go} -> :ok)
            end
          end,
          nil
        )

        waiting = Task.async(fn -> ContinuousBatching.run(server, "Once upon a time") end)
        assert_receive {^id, :preparing}, 60_000

        full = fn ->
          assert_raise ContinuousBatching.QueueFullError, ~r/holds 1 requests/, fn ->
            ContinuousBatching.run(server, "Explain how a rainbow forms.", timeout: 60_000)
          end
        end

        {_full, refused} = events([[:refuse]], full)
        assert [{[:refuse], %{count: 1}, %{reason: :queue_full, max_queue: 1}}] = refused
        send(worker, {id, :go})
        :telemetry.detach(id)
        wait_for(fn -> :queue.len(:sys.get_state(server).queue) == 1 end)
        full.()

        {killed_at, stops} =
          events([[:request, :stop]], fn ->
            Process.exit(streamer, :kill)
            killed_at = calls.()

            wait_for(fn ->
              not Enum.any?(Map.values(:sys.get_state(server).rows), & &1.stream?)
            end)

            killed_at
          end)

        # The stream must give 200 tokens, and the server sees the exit at most 2 steps after
        # the first chunk, so the row cannot end before it and its result is :cancelled.
        assert [{_, %{output_tokens: tokens}, %{result: :cancelled, stream: true}} | _] = stops
        assert tokens in 1..199
        {Task.await(waiting, :infinity), killed_at}
      end)

    assert result == alone
    assert calls <= killed_at + 2 + own_calls

    {caller, monitor} = spawn_monitor(fn -> ContinuousBatching.run(server, @fox) end)
    wait_for(fn -> map_size(:sys.get_state(server).rows) == 1 end)
    info = {ContinuousBatching, server}
    assert %{pid: ^server} = :persistent_term.get(info)
    Process.exit(server, :kill)

    assert_receive {:DOWN, ^monitor, :process, ^caller,
                    {:killed, {ContinuousBatching, :run, _args}}},
                   60_000

    # A killed server runs no terminate/2, and its scope still erases its info.
    gone = Task.async(fn -> wait_for(fn -> :persistent_term.get(info, nil) == nil end) end)
    Task.await(gone, 5_000)
  end

  # The server reads its mailbox only between two steps. A step that takes longer than the
  # 5 s of a GenServer call, as a compile of a new shape can, does not end a request that
  # arrives during it: the caller reads the task without the server and waits for its
  # reply. A telemetry handler in the server process makes the first step take 6 s.
  test "a request that arrives during a long step gets its result" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 8] ++ @opts
    alone = Nx.Serving.run(Text.generation(source, opts), "Once upon a time")
    server = start_supervised!({ContinuousBatching, [source: source, slots: 2] ++ opts})
    parent = self()
    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :continuous_batching, :step, :start],
      fn _event, _measurements, _metadata, _config ->
        if self() == server and Process.get(id) == nil do
          Process.put(id, :slept)
          send(parent, {id, :sleeping})
          Process.sleep(6_000)
        end
      end,
      nil
    )

    first = Task.async(fn -> ContinuousBatching.run(server, @fox) end)
    assert_receive {^id, :sleeping}, 60_000
    second = Task.async(fn -> ContinuousBatching.run(server, "Once upon a time") end)
    assert Task.await(second, :infinity) == alone
    Task.await(first, :infinity)
    :telemetry.detach(id)
  end

  # With kv_cache: :paged and :prefix_cache, the server shares the cached blocks of a prompt
  # start in its pool, with no store. The second chat starts with the whole blocks of 16 tokens
  # of the system prompt of the first chat, takes them with no copy, and runs only the rest of
  # its prompt. Each chat gives the text that it gives alone.
  @tag ci_partition: 7
  test "a paged server shares the blocks of the system prompt of an earlier chat" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 16] ++ @opts

    chats =
      for question <- ["Where is the museum?", "When is the entry free?"] do
        %{messages: [%{role: "system", content: @museum}, %{role: "user", content: question}]}
      end

    server = start_supervised!({ContinuousBatching, [source: source, slots: 2] ++ opts})
    alone = for chat <- chats, do: ContinuousBatching.run(server, chat)
    stop_supervised!(ContinuousBatching)

    spec = [source: source, slots: 2, prefix_cache: 512, kv_cache: :paged] ++ opts
    server = start_supervised!({ContinuousBatching, spec})
    first = ContinuousBatching.run(server, hd(chats))

    {second, steps} =
      step_events(server, fn -> ContinuousBatching.run(server, List.last(chats)) end)

    stop_supervised!(ContinuousBatching)
    assert [first, second] == alone
    assert [tokens] = for(%{admitted: 1, prefix_tokens: tokens} <- steps, do: tokens)
    assert tokens >= 64 and rem(tokens, 16) == 0
  end

  # The two chats share a system prompt of more than 64 tokens. The first one stores the whole
  # blocks of its prompt, and the second one reuses the first block: its prompt runs in one
  # step of 64 tokens or fewer, against two without the store. Each chat gives the text of a
  # server without the store, with greedy selection, in :in_place (HuggingFaceTB) and in
  # :append (onnx-community, with position_ids).
  test "a chat reuses the stored prefix of an earlier chat with the same system prompt" do
    opts = [strategy: :greedy, max_new_tokens: 16] ++ @opts

    chats =
      for question <- ["Where is the museum?", "When is the entry free?"] do
        %{messages: [%{role: "system", content: @museum}, %{role: "user", content: question}]}
      end

    for repo <- [
          "HuggingFaceTB/SmolLM2-135M-Instruct",
          "onnx-community/SmolLM2-135M-Instruct-ONNX"
        ] do
      source = {:hf, repo}
      server = start_supervised!({ContinuousBatching, [source: source, slots: 2] ++ opts})
      alone = for chat <- chats, do: ContinuousBatching.run(server, chat)
      stop_supervised!(ContinuousBatching)

      spec = [source: source, slots: 2, prefix_cache: 512] ++ opts
      server = start_supervised!({ContinuousBatching, spec})
      first = ContinuousBatching.run(server, hd(chats))

      {second, steps} =
        step_events(server, fn -> ContinuousBatching.run(server, List.last(chats)) end)

      stop_supervised!(ContinuousBatching)

      assert [first, second] == alone, repo
      assert [64] == for(%{admitted: 1, prefix_tokens: tokens} <- steps, do: tokens), repo
      assert Enum.count(steps, &(&1.prompts > 0)) == 1, repo
    end
  end

  # A request whose prompt and :max_new_tokens need more rows than the capacity never fits, so
  # its caller gets the error when the request comes, also while other rows run. A server of 2
  # rows with 256 rows of cache streams an answer of 150 tokens, and a prompt of more than 256
  # tokens fails before that answer ends. A short request after it runs next to the stream.
  test "a request that never fits fails at once while other rows run" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 150, min_new_tokens: 150] ++ @opts
    spec = [source: source, slots: 2, capacity: 256] ++ opts
    server = start_supervised!({ContinuousBatching, spec})
    parent = self()

    streamer =
      Task.async(fn ->
        server
        |> ContinuousBatching.stream("Why is the sky blue?")
        |> Enum.map_join(fn chunk ->
          send(parent, :chunk)
          chunk
        end)
      end)

    assert_receive :chunk, 60_000

    {_raised, failed} =
      events([[:request, :exception]], fn ->
        assert_raise ArgumentError, ~r/need more than the 256 rows/, fn ->
          ContinuousBatching.run(server, String.duplicate(@fox, 10))
        end
      end)

    assert [{_, %{duration: duration}, %{kind: :error, reason: %ArgumentError{}}}] = failed
    assert duration > 0

    assert Task.yield(streamer, 0) == nil
    assert %{results: [%{text: _text}]} = ContinuousBatching.run(server, "Once upon a time")
    assert is_binary(Task.await(streamer, :infinity))
  end

  # Requests cannot join a running batch of a merged decoder that grows its cache, such as
  # the merged llama2.c, whose rows need one length of the cache, or of beam search, whose rows
  # of a prompt move together. The error names the reason, with the node that reads the cache.
  test "a model whose rows cannot join a running batch raises at the start" do
    source = {:hf, "Xenova/llama2.c-stories15M"}

    merged =
      Transmuter.load!({:hf, "Xenova/llama2.c-stories15M", "onnx/decoder_model_merged.onnx"},
        backend: @opts[:backend],
        outputs: &Transmuter.Generation.outputs/1
      )

    for {source, opts, message} <- [
          {source, [model: merged],
           ~r/cannot join a running batch .* one length of the cache: .*, because \w+ \S+ reads/},
          {{:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, [num_beams: 2],
           ~r/cannot join a running batch of this model: it has num_beams 2/}
        ] do
      assert_raise ArgumentError, message, fn ->
        ContinuousBatching.start_link([source: source] ++ opts ++ @opts)
      end
    end
  end

  # SmolLM2-ONNX runs in :append, where the rows of all steps write at one offset. A server of
  # 2 rows with a cache of at most 256 rows gets a first request, and after its first chunk 11
  # more, about 40 rows each and about 500 rows in all. The rows then end at different steps,
  # so each request joins a running row. The compactions keep the buffers at 256 rows, and each
  # request gives the text that it gives alone.
  test "a server in :append compacts its buffers and gives each request its text alone" do
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    opts = [strategy: :greedy, max_new_tokens: 30] ++ @opts
    texts = [@fox, "Once upon a time", "Explain how a rainbow forms.", "Why is the sky blue?"]
    inputs = for i <- 0..11, do: Enum.at(texts, rem(i, 4))
    single = Text.generation(source, opts)
    alone = Map.new(texts, &{&1, Nx.Serving.run(single, &1)})

    spec =
      {ContinuousBatching, [source: source, slots: 2, max_queue: 12, capacity: 256] ++ opts}

    server = start_supervised!(spec)

    [first | rest] = inputs

    {results, steps} =
      step_events(server, fn ->
        parent = self()
        ref = make_ref()

        streamer =
          Task.async(fn ->
            server
            |> ContinuousBatching.stream(first)
            |> Enum.map_join(fn chunk ->
              send(parent, {ref, :chunk})
              chunk
            end)
          end)

        assert_receive {^ref, :chunk}, 60_000
        others = ContinuousBatching.run(server, rest)
        {Task.await(streamer, :infinity), others}
      end)

    %{results: [%{text: text}]} = alone[first]
    assert results == {text, Enum.map(rest, &alone[&1])}
    assert steps |> Enum.map(& &1.capacity) |> Enum.max() == 256
    assert Enum.count(steps, &(&1.admitted == 1 and &1.running == 1)) == 11
  end

  # A long request, the fox 16 times, makes the buffers grow past 512 rows. Two short requests
  # arrive after its first chunk and run in the other row. When the long request ends, the
  # longest running row and 64 rows fit in 256 rows, so the step moves the buffers to 256 rows
  # (a compaction in :append, a shrink in :in_place), and the steps of the short requests after
  # it run at 256 rows. Each request gives the text that it gives alone, in :in_place
  # (HuggingFaceTB) and in :append (onnx-community, with position_ids).
  test "a server shrinks its buffers after a long request ends" do
    for source <- [
          {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"},
          {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
        ] do
      shrinks_after_long_request(source)
    end
  end

  defp shrinks_after_long_request(source) do
    opts = [strategy: :greedy, max_new_tokens: 30] ++ @opts
    long = String.duplicate(@fox <> " ", 16)
    shorts = ["Once upon a time", "Explain how a rainbow forms."]
    single = Text.generation(source, opts)
    alone = for input <- [long | shorts], do: Nx.Serving.run(single, input)
    spec = [source: source, slots: 2, capacity_costs: @shrink_costs] ++ opts
    server = start_supervised!({ContinuousBatching, spec})

    {{long_text, others}, steps} =
      step_events(server, fn ->
        parent = self()
        ref = make_ref()

        streamer =
          Task.async(fn ->
            server
            |> ContinuousBatching.stream(long)
            |> Enum.map_join(fn chunk ->
              send(parent, {ref, :chunk})
              chunk
            end)
          end)

        assert_receive {^ref, :chunk}, 60_000
        others = ContinuousBatching.run(server, shorts)
        {Task.await(streamer, :infinity), others}
      end)

    [%{results: [%{text: text}]} | rest] = alone
    assert {long_text, others} == {text, rest}, inspect(source)
    capacities = Enum.map(steps, & &1.capacity)
    assert Enum.max(capacities) > 512
    assert List.last(capacities) == 256
    stop_supervised!(ContinuousBatching)
  end

  # A server of 3 rows runs a chat without images. A chat with text before its image joins, and
  # while the image tokens of that chat are left, a chat with another image joins (see
  # join_while_reading/2). So the features of both chats are in the group, and each chat must
  # read its own. Each chat gives
  # the result of image_text_to_text/2 alone, with greedy selection and with sampling from a
  # seed. The random model gives the same text for all chats, so its log-probabilities show
  # which features a chat read. Before them, a chat without images whose text has the image
  # token raises in its caller, as its prompt has image tokens and no features.
  test "chats with images that join a running batch give the result that they give alone" do
    source = {:hf, "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration"}
    variant = %{vision_encoder: :fp32, embed_tokens: :fp32, decoder_model_merged: :fp32}
    image = StbImage.read_file!(Path.expand("../fixtures/cats.png", __DIR__))
    tall = Nx.transpose(StbImage.to_nx(image), axes: [1, 0, 2])

    chats = [
      chat([%{type: "text", text: "What is the capital of France?"}]),
      chat([%{type: "text", text: @fox <> " " <> @fox}, %{type: "image", image: image}]),
      chat([%{type: "image", image: tall}, %{type: "text", text: "What animals are here?"}])
    ]

    literal = chat([%{type: "text", text: "What is <image_soft_token> here?"}])

    for strategy <- [:greedy, :sampling] do
      opts = [variant: variant, strategy: strategy, max_new_tokens: 24, token_logprobs: true]
      opts = Keyword.merge(@opts, opts)

      single = Vision.image_text_to_text(source, opts)
      alone = Enum.map(chats, &Nx.Serving.run(single, Map.put(&1, :seed, 7)))
      spec = [task: Vision.ImageTextToText, source: source, slots: 3] ++ opts
      server = start_supervised!({ContinuousBatching, spec})

      assert_raise ArgumentError, ~r/has 1 image tokens .*, and the images give 0/, fn ->
        ContinuousBatching.run(server, literal)
      end

      results = join_while_reading(server, Enum.map(chats, &Map.put(&1, :seed, 7)))

      for {%{results: [result]}, %{results: [expected]}} <- Enum.zip(results, alone) do
        assert result.text == expected.text
        assert_all_close(result.token_logprobs, expected.token_logprobs)
      end

      stop_supervised!(ContinuousBatching)
    end
  end

  # The worker raises on the request "boom" while a stream runs, as an out-of-memory error of
  # the vision encoder would. The caller of that request gets the exception, and the stream
  # and a later request give the text that they give alone. The preprocess of "crash" raises
  # in its task while another request is in the worker. Only the caller of "crash" gets the
  # exception, and the other request gives its text alone.
  test "an exception of the worker goes to the caller of its request, and the server continues" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 24] ++ @opts
    single = Text.generation(source, opts)
    alone = for text <- [@fox, "Once upon a time"], do: Nx.Serving.run(single, text)
    spec = [task: FailingTask, source: source, slots: 2] ++ opts
    server = start_supervised!({ContinuousBatching, spec})
    parent = self()

    streamer =
      Task.async(fn ->
        server
        |> ContinuousBatching.stream(@fox)
        |> Enum.map_join(fn chunk ->
          send(parent, :chunk)
          chunk
        end)
      end)

    assert_receive :chunk, 60_000

    assert_raise RuntimeError, "out of memory", fn ->
      ContinuousBatching.run(server, "boom")
    end

    assert ContinuousBatching.run(server, "Once upon a time") == Enum.at(alone, 1)

    crash = Task.async(fn -> catch_error(ContinuousBatching.run(server, "crash")) end)
    story = Task.async(fn -> ContinuousBatching.run(server, "Once upon a time") end)
    assert %RuntimeError{message: "bad image"} = Task.await(crash, :infinity)
    assert Task.await(story, :infinity) == Enum.at(alone, 1)

    [%{results: [%{text: text}]} | _rest] = alone
    assert Task.await(streamer, :infinity) == text
  end

  # The worker holds the request of a caller, and the caller exits. The server forgets the
  # request, so it never takes a row when the worker sends it back, and a later request gives
  # its text alone in the only step that admits a request.
  test "a request whose caller exits while it is in the worker never runs" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 8] ++ @opts
    alone = Nx.Serving.run(Text.generation(source, opts), "Once upon a time")
    server = start_supervised!({ContinuousBatching, [source: source, slots: 2] ++ opts})
    %{worker: worker} = :sys.get_state(server)
    parent = self()
    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :continuous_batching, :prepare, :start],
      fn _event, _measurements, _metadata, _config ->
        if self() == worker and Process.put(id, :held) == nil do
          send(parent, {id, :preparing})
          receive do: ({^id, :go} -> :ok)
        end
      end,
      nil
    )

    {caller, monitor} = spawn_monitor(fn -> ContinuousBatching.run(server, @fox) end)
    assert_receive {^id, :preparing}, 60_000
    Process.exit(caller, :kill)
    assert_receive {:DOWN, ^monitor, :process, ^caller, :killed}
    wait_for(fn -> :sys.get_state(server).preparing == %{} end)

    {result, steps} =
      step_events(server, fn ->
        send(worker, {id, :go})
        ContinuousBatching.run(server, "Once upon a time")
      end)

    :telemetry.detach(id)
    assert result == alone
    assert steps |> Enum.map(& &1.admitted) |> Enum.sum() == 1
  end

  # The worker loads the models of :prepare before the server starts, so its error fails the
  # start.
  test "a server whose worker cannot load its models does not start" do
    spec = [task: BrokenTask, source: {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}] ++ @opts
    assert {:error, reason} = start_supervised({ContinuousBatching, spec})
    assert inspect(reason) =~ "no encoder"
  end

  # Without :capacity, the server takes the largest capacity whose peak fits :device_memory,
  # and a :device_memory that no capacity fits fails the start. A :capacity that the caller
  # gives stays, whatever the device memory.
  test "the capacity of a server comes from its :device_memory when no :capacity is given" do
    spec = [source: {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}, slots: 2] ++ @opts
    capacity = fn server -> :sys.get_state(server).ctx.max_capacity end

    assert {:error, reason} = start_supervised({ContinuousBatching, [device_memory: 1] ++ spec})
    assert inspect(reason) =~ "a :capacity of 256 rows with 2 :slots needs about"

    server = start_supervised!({ContinuousBatching, [device_memory: 2 ** 40] ++ spec})
    assert capacity.(server) == 4096
    stop_supervised!(ContinuousBatching)

    server = start_supervised!({ContinuousBatching, [device_memory: 1, capacity: 512] ++ spec})
    assert capacity.(server) == 512
  end

  # With kv_cache: :paged and compile_steps: true, the server compiles the steps of each width
  # of the block table before it starts. A stream and two requests that join it then compile
  # nothing, and each gives the text that it gives alone.
  @tag ci_partition: 7
  test "a paged server compiles nothing after compile_steps and gives each request its text alone" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 40] ++ @opts
    inputs = [@fox, "Once upon a time", "Why is the sky blue?"]
    single = Text.generation(source, opts)
    alone = for input <- inputs, do: hd(Nx.Serving.run(single, input).results).text
    parent = self()
    id = make_ref()

    spec = [source: source, slots: 2, capacity: 512, compile_steps: true, kv_cache: :paged]
    server = start_supervised!({ContinuousBatching, spec ++ opts})

    :telemetry.attach(
      id,
      [:transmuter, :segment, :compile, :stop],
      fn _event, _measurements, metadata, _config ->
        if self() == server, do: send(parent, {id, metadata.shapes})
      end,
      nil
    )

    streamer =
      Task.async(fn ->
        server
        |> ContinuousBatching.stream(hd(inputs))
        |> Enum.map_join(fn chunk ->
          send(parent, {id, :chunk})
          chunk
        end)
      end)

    assert_receive {^id, :chunk}, 60_000
    others = ContinuousBatching.run(server, tl(inputs))
    texts = [Task.await(streamer, :infinity) | Enum.map(others, &hd(&1.results).text)]
    :telemetry.detach(id)
    refute_received {^id, [_ | _]}
    assert texts == alone
  end

  # A server with compile_steps runs one step of each shape before it starts. Then a stream
  # starts in an idle group, where its prompt runs in one part, two requests join it with parts
  # of at most 64 tokens, and the answers of 300 tokens take the buffers from 256 to 384 rows.
  # No step of the server compiles.
  test "a server with compile_steps compiles no step for its requests" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 300, min_new_tokens: 300] ++ @opts
    spec = [source: source, slots: 2, capacity: 512, compile_steps: true] ++ opts
    server = start_supervised!({ContinuousBatching, spec})
    parent = self()
    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :segment, :compile, :stop],
      fn _event, _measurements, metadata, _config ->
        if self() == server, do: send(parent, {id, metadata.shapes})
      end,
      nil
    )

    {_results, steps} =
      step_events(server, fn ->
        streamer =
          Task.async(fn ->
            server
            |> ContinuousBatching.stream(@fox)
            |> Enum.map_join(fn chunk ->
              send(parent, {id, :chunk})
              chunk
            end)
          end)

        assert_receive {^id, :chunk}, 60_000
        others = ContinuousBatching.run(server, ["Once upon a time", "Why is the sky blue?"])
        {Task.await(streamer, :infinity), others}
      end)

    :telemetry.detach(id)
    refute_received {^id, [_ | _]}
    assert steps |> Enum.map(& &1.capacity) |> Enum.max() == 384
    assert Enum.any?(steps, &(&1.admitted > 0 and &1.running > 0))
    stop_supervised!(ContinuousBatching)

    # With a store of prefixes, the second chat reuses the first block of the system prompt of
    # the first one, and the rest of its prompt runs in a step of its own row after that prefix.
    # compile_steps compiles the copies of the prefix and that step too.
    chats =
      for question <- ["Where is the museum?", "When is the entry free?"] do
        %{messages: [%{role: "system", content: @museum}, %{role: "user", content: question}]}
      end

    opts = [strategy: :greedy, max_new_tokens: 16] ++ @opts
    spec = [source: source, slots: 2, capacity: 512, compile_steps: true, prefix_cache: 512]
    server = start_supervised!({ContinuousBatching, spec ++ opts})

    :telemetry.attach(
      id,
      [:transmuter, :segment, :compile, :stop],
      fn _event, _measurements, metadata, _config ->
        if self() == server, do: send(parent, {id, metadata.shapes})
      end,
      nil
    )

    {_results, steps} =
      step_events(server, fn -> for chat <- chats, do: ContinuousBatching.run(server, chat) end)

    :telemetry.detach(id)
    refute_received {^id, [_ | _]}
    assert [64] == for(%{admitted: 1, prefix_tokens: tokens} <- steps, tokens > 0, do: tokens)
  end

  # A merged decoder runs the first step of a group on its branch without cache, and
  # compile_steps compiles that step only at the capacities where a new group starts. So a
  # request that waits while the last running row ends must start a new group. In a server of 1
  # row, the answer of 30 tokens to a prompt of 4 tokens needs 33 rows, so its last step takes
  # the buffers of gpt2 from 32 to 64 rows. The waiting prompt has 17 to 32 tokens, so its step
  # starts at 32 rows (the capacity of a step event is the one before the step). The server
  # opens a new group when no row runs, which resets every group, also the buffers of :in_place
  # and the encoder capacity of the rows. Without it, the group would keep 64 rows, because
  # Generation.shrink/3 leaves room for a step of 64 tokens, and it would run the step at 64
  # rows, a shape that compile_steps does not compile. No step of the server compiles.
  test "a request that waits for the last running row of a merged decoder compiles nothing" do
    source = {:hf, "Xenova/gpt2"}
    waiting = "The old lighthouse stood at the end of the pier, and every night its lamp turned"
    tokenizer = Transmuter.Serving.tokenizer(Transmuter.Repo.load!(source), [])
    {:ok, encoding} = Tokenizers.Tokenizer.encode(tokenizer.native, waiting)
    assert length(Transmuter.Tokenizer.ids(tokenizer, encoding)) in 17..32

    opts = [strategy: :greedy, max_new_tokens: 30, min_new_tokens: 30] ++ @opts
    spec = [source: source, slots: 1, capacity: 256, compile_steps: true] ++ opts
    server = start_supervised!({ContinuousBatching, spec})
    parent = self()
    id = make_ref()

    :telemetry.attach_many(
      id,
      [[:transmuter, :segment, :compile, :stop], [:exla, :compilation]],
      fn event, _measurements, _metadata, _config ->
        if self() == server, do: send(parent, {id, event})
      end,
      nil
    )

    {_results, steps} =
      step_events(server, fn ->
        ContinuousBatching.run(server, ["Once upon a time", waiting])
      end)

    :telemetry.detach(id)
    refute_received {^id, [_ | _]}
    assert [%{capacity: 32}, %{capacity: 32}] = Enum.filter(steps, &(&1.admitted > 0))
  end

  # The new group that the server opens when no row runs starts at the start capacity. In a
  # server of 1 row of SmolLM2, the answer of 300 tokens takes the buffers from 256 rows past
  # 256, and the second request, which waits for it, starts in a new group at 256 rows.
  test "a request that waits for the last running row of :in_place starts at the start capacity" do
    source = {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"}
    opts = [strategy: :greedy, max_new_tokens: 300, min_new_tokens: 300] ++ @opts
    server = start_supervised!({ContinuousBatching, [source: source, slots: 1] ++ opts})

    {_results, steps} =
      step_events(server, fn -> ContinuousBatching.run(server, [@fox, "Once upon a time"]) end)

    assert steps |> Enum.map(& &1.capacity) |> Enum.max() > 256
    assert [%{capacity: 256}, %{capacity: 256}] = Enum.filter(steps, &(&1.admitted > 0))
  end

  # The worker runs the encoder of Marian on each text alone, and each request joins with its
  # outputs. A server of 2 rows gets 6 texts at once: two start a group, and each other text
  # joins a running row when a row ends. The texts pad to 32 and 128 tokens, so a joining
  # text can grow the encoder outputs of the group, or pad to them. Each text gives the
  # translation that it gives alone.
  test "requests of Marian that wait for a row give the text that they give alone" do
    source = {:hf, "Xenova/opus-mt-en-de"}
    opts = [strategy: :greedy, num_beams: 1, max_new_tokens: 64] ++ @opts

    texts = [
      "The house is wonderful.",
      @fox,
      "My brother reads a book every evening.",
      "The weather is cold today, so we stay at home and drink tea.",
      @museum,
      "Transmuter runs ONNX models on any Nx backend."
    ]

    single = Text.text_to_text(source, opts)
    alone = for text <- texts, do: hd(Nx.Serving.run(single, text).results).text

    spec = [source: source, task: Text.TextToText, slots: 2] ++ opts
    server = start_supervised!({ContinuousBatching, spec})

    {results, steps} = step_events(server, fn -> ContinuousBatching.run(server, texts) end)

    assert Enum.map(results, &hd(&1.results).text) == alone
    assert Enum.count(steps, &(&1.admitted > 0 and &1.running > 0)) >= 2
  end

  # Marian has forced_eos_token_id, so the eos token is the last token of the budget of a row.
  # A request with :max_new_tokens of 8 runs next to a request with the 64 tokens of the
  # server, and each one gives the translation of a serving with its own max_new_tokens.
  test "a request of Marian with its own :max_new_tokens gives the text of a serving with it" do
    source = {:hf, "Xenova/opus-mt-en-de"}
    opts = [strategy: :greedy, num_beams: 1] ++ @opts

    translate =
      &hd(Nx.Serving.run(Text.text_to_text(source, opts ++ [max_new_tokens: &1]), &2).results).text

    spec = [source: source, task: Text.TextToText, slots: 2, max_new_tokens: 64] ++ opts
    server = start_supervised!({ContinuousBatching, spec})

    long = Task.async(fn -> ContinuousBatching.run(server, @museum) end)
    short = ContinuousBatching.run(server, @fox, max_new_tokens: 8)

    assert hd(short.results).text == translate.(8, @fox)
    assert hd(Task.await(long, :infinity).results).text == translate.(64, @museum)

    assert_raise ArgumentError, ~r/from 1 to 64/, fn ->
      ContinuousBatching.run(server, @fox, max_new_tokens: 65)
    end
  end

  # The relative bias of T5 reads the positions of all keys, which take a position offset for
  # each row. A server of 2 rows gets 4 texts at once, so the later texts join a running row,
  # and the rows of a step have gap rows. Each text gives the translation and the
  # log-probabilities (within 1e-4) that it gives alone. The bias has the square of the rows of
  # the buffer for each row, so the server has a capacity of 256 rows.
  test "requests of T5 that join a running row give the result that they give alone" do
    source = {:hf, "Xenova/t5-small"}
    opts = [strategy: :greedy, num_beams: 1, max_new_tokens: 32, token_logprobs: true] ++ @opts

    texts = [
      "translate English to German: The house is wonderful.",
      "translate English to German: " <> @fox,
      "translate English to German: My brother reads a book every evening.",
      "translate English to French: The weather is cold today, so we stay at home."
    ]

    single = Text.text_to_text(source, opts)
    alone = for text <- texts, do: hd(Nx.Serving.run(single, text).results)

    spec = [source: source, task: Text.TextToText, slots: 2, capacity: 256] ++ opts
    server = start_supervised!({ContinuousBatching, spec})

    {results, steps} = step_events(server, fn -> ContinuousBatching.run(server, texts) end)

    for {%{results: [result]}, expected} <- Enum.zip(results, alone) do
      assert result.text == expected.text
      assert_all_close(result.token_logprobs, expected.token_logprobs)
    end

    assert Enum.count(steps, &(&1.admitted > 0 and &1.running > 0)) >= 2
  end

  # When no row runs, the server opens a new group, which takes only the encoder outputs of its
  # own rows. In a server of 1 row of Marian, a text of 128 tokens with padding runs first, and
  # a text of 32 tokens waits for it. The second text starts a new group at 32 rows of the
  # encoder. A group that stayed would keep 128 rows, because its encoder capacity does not
  # shrink. The encoder capacity of a step event is the one before the step.
  test "a request that waits for the last running row of Marian starts at its own encoder rows" do
    source = {:hf, "Xenova/opus-mt-en-de"}
    opts = [strategy: :greedy, num_beams: 1, max_new_tokens: 64] ++ @opts
    spec = [source: source, task: Text.TextToText, slots: 1] ++ opts
    server = start_supervised!({ContinuousBatching, spec})

    {_results, steps} =
      step_events(server, fn ->
        ContinuousBatching.run(server, [@museum, "The house is wonderful."])
      end)

    assert steps |> Enum.map(& &1.encoder_capacity) |> Enum.dedup() == [0, 128, 0, 32]
  end

  # A server of 2 rows of Marian with compile_steps, whose rows all give 64 tokens. A text of
  # 128 tokens with padding runs alone first, so the worker has encoded both lengths. Then a
  # text of 32 tokens runs in a new group, and after its first token a text of 128 tokens joins
  # it: this join grows the encoder outputs of the group from 32 to 128 rows and runs the cross
  # function. A text of 32 tokens waits for the first row to end, and then joins the row of 128
  # tokens with its outputs padded to 128 rows. No step, no write of a row and no cross function
  # compiles in the server.
  test "requests of Marian with encoder outputs of uneven lengths compile nothing after compile_steps" do
    source = {:hf, "Xenova/opus-mt-en-de"}
    opts = [strategy: :greedy, num_beams: 1, max_new_tokens: 64, min_new_tokens: 64] ++ @opts
    spec = [source: source, task: Text.TextToText, slots: 2, capacity: 256, compile_steps: true]
    server = start_supervised!({ContinuousBatching, spec ++ opts})
    parent = self()
    id = make_ref()

    :telemetry.attach_many(
      id,
      [[:transmuter, :segment, :compile, :stop], [:exla, :compilation]],
      fn event, _measurements, _metadata, _config ->
        if self() == server, do: send(parent, {id, event})
      end,
      nil
    )

    {_results, steps} =
      step_events(server, fn ->
        ContinuousBatching.run(server, @museum)

        streamer =
          Task.async(fn ->
            server
            |> ContinuousBatching.stream(@fox)
            |> Enum.map_join(fn chunk ->
              send(parent, {id, :chunk})
              chunk
            end)
          end)

        assert_receive {^id, :chunk}, 60_000
        others = ContinuousBatching.run(server, [@museum, "The house is wonderful."])
        {Task.await(streamer, :infinity), others}
      end)

    :telemetry.detach(id)
    refute_received {^id, [_ | _]}
    assert steps |> Enum.map(& &1.encoder_capacity) |> Enum.dedup() == [0, 128, 0, 32, 128]
    assert Enum.count(steps, &(&1.admitted > 0 and &1.running > 0)) == 2
  end

  # A server of tiny Gemma 3 with compile_steps runs chats with 1 and 3 images, whose
  # features have 4 and 12 rows (4 and 16 with the rows of zeros), next to a chat without
  # images and next to each other. The server process compiles nothing: no step, no write of
  # features into a slot and no merge (EXLA reports each compile, EMLX compiles none of them).
  test "chats with images of uneven sizes compile nothing after compile_steps" do
    source = {:hf, "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration"}
    variant = %{vision_encoder: :fp32, embed_tokens: :fp32, decoder_model_merged: :fp32}
    opts = Keyword.merge(@opts, variant: variant, strategy: :greedy, max_new_tokens: 24)
    spec = [task: Vision.ImageTextToText, source: source, slots: 3, capacity: 512]
    server = start_supervised!({ContinuousBatching, spec ++ [compile_steps: true] ++ opts})
    image = StbImage.read_file!(Path.expand("../fixtures/cats.png", __DIR__))
    images = &List.duplicate(%{type: "image", image: image}, &1)
    text = %{type: "text", text: "What is here?"}
    [one, three] = for count <- [1, 3], do: chat(images.(count) ++ [text])
    parent = self()
    id = make_ref()

    :telemetry.attach_many(
      id,
      [[:transmuter, :segment, :compile, :stop], [:exla, :compilation]],
      fn event, _measurements, _metadata, _config ->
        if self() == server, do: send(parent, {id, event})
      end,
      nil
    )

    streamer =
      Task.async(fn ->
        server
        |> ContinuousBatching.stream(chat([text]))
        |> Enum.map_join(fn chunk ->
          send(parent, {id, :chunk})
          chunk
        end)
      end)

    assert_receive {^id, :chunk}, 60_000
    ContinuousBatching.run(server, [one, three, three, one])
    Task.await(streamer, :infinity)
    :telemetry.detach(id)
    refute_received {^id, [_ | _]}
  end

  # compile_steps writes the image features of the example into the slots of each size and
  # merges them, and each write gives new slots. The server frees them and the example, so a
  # garbage collection after the start frees nothing more. Before, tiny Gemma 3 kept 3.9 MB of
  # dead buffers, and Ministral 3 kept 1.5 GB, which a late compile then did not have. The
  # test counts the buffers of a host client of EXLA of its own, which CI also has, so the
  # other tests that run at the same time do not change the count.
  test "the start with compile_steps leaves no dead device buffers in the server" do
    clients = Application.fetch_env!(:exla, :clients)
    Application.put_env(:exla, :clients, Keyword.put(clients, :dead_buffers, platform: :host))
    source = {:hf, "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration"}
    client = [client: :dead_buffers]
    host = [backend: {EXLA.Backend, client}, defn_options: [compiler: EXLA] ++ client]
    opts = [variant: :fp32, strategy: :greedy, max_new_tokens: 8] ++ host
    spec = [task: Vision.ImageTextToText, source: source, slots: 2, capacity: 512]
    server = start_supervised!({ContinuousBatching, spec ++ [compile_steps: true] ++ opts})
    client = EXLA.Client.fetch!(:dead_buffers)
    started = EXLA.Client.get_memory_statistics(client).allocated
    :erlang.garbage_collect(server)
    collected = EXLA.Client.get_memory_statistics(client).allocated
    assert started - collected < 65_536
  end

  # A request of about 380 tokens joins a server whose buffers have 256 rows. Its admission
  # makes room for the tokens of its prompt, so the buffers pass two or more capacities between
  # two steps (256 to 384 rows, over 320), in :in_place with growths and in :append with a
  # compaction and growths, each one between neighbour capacities. After compile_steps, the
  # server process compiles nothing (with EXLA, a direct growth from 256 to 384 rows would
  # compile), and each request gives the text that it gives alone.
  test "a join that grows the buffers across capacities compiles nothing after compile_steps" do
    long = String.duplicate(@fox <> " ", 12)

    for source <- [
          {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"},
          {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
        ] do
      opts = [strategy: :greedy, max_new_tokens: 40, min_new_tokens: 40] ++ @opts
      single = Text.generation(source, opts)
      alone = for input <- [@fox, long], do: Nx.Serving.run(single, input)
      spec = [source: source, slots: 2, capacity: 512, compile_steps: true] ++ opts
      server = start_supervised!({ContinuousBatching, spec})
      parent = self()
      id = make_ref()

      :telemetry.attach_many(
        id,
        [[:transmuter, :segment, :compile, :stop], [:exla, :compilation]],
        fn event, _measurements, _metadata, _config ->
          if self() == server, do: send(parent, {id, event})
        end,
        nil
      )

      {results, steps} =
        step_events(server, fn ->
          streamer =
            Task.async(fn ->
              server
              |> ContinuousBatching.stream(@fox)
              |> Enum.map_join(fn chunk ->
                send(parent, {id, :chunk})
                chunk
              end)
            end)

          assert_receive {^id, :chunk}, 60_000
          other = ContinuousBatching.run(server, long)
          {Task.await(streamer, :infinity), other}
        end)

      :telemetry.detach(id)
      refute_received {^id, [_ | _]}
      [%{results: [%{text: text}]}, other] = alone
      assert results == {text, other}, inspect(source)
      capacities = steps |> Enum.map(& &1.capacity) |> Enum.dedup()
      # The capacities up to 512 rows, each one step of the rule of Transmuter.Generation.
      ladder = [256, 320, 384, 448, 512]
      steps = Enum.map(capacities, &Enum.find_index(ladder, fn capacity -> capacity == &1 end))
      assert Enum.any?(Enum.chunk_every(steps, 2, 1, :discard), fn [a, b] -> b - a >= 2 end)
      stop_supervised!(ContinuousBatching)
    end
  end

  # In a cache of at most 512 rows, a request of about 170 tokens joins a row of about 400
  # rows that has a few tokens left. The rows of the cache that its steps write fit, so the
  # server admits it. The admit then makes room only for the tokens of its prompt, and the
  # steps of its parts make room for their width, so nothing raises, where room for the row
  # of 400 and the whole prompt (about 570 rows) would not fit. Each request gives the text
  # that it gives alone, in :in_place and in :append.
  test "a long prompt that joins a long row near its end gives the text that it gives alone" do
    long = String.duplicate(@fox <> " ", 12)
    joining = String.duplicate(@fox <> " ", 5)

    for source <- [
          {:hf, "HuggingFaceTB/SmolLM2-135M-Instruct"},
          {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
        ] do
      opts = [strategy: :greedy, max_new_tokens: 10, min_new_tokens: 10] ++ @opts
      single = Text.generation(source, opts)
      alone = for input <- [long, joining], do: Nx.Serving.run(single, input)
      spec = [source: source, slots: 2, capacity: 512] ++ opts
      server = start_supervised!({ContinuousBatching, spec})
      assert results_after_first_chunk(server, long, joining) == alone, inspect(source)
      stop_supervised!(ContinuousBatching)
    end
  end

  # In :append with no_repeat_ngram_size, whose selection reads the tokens of each row, a
  # request of about 1000 tokens joins a row of about 2100 rows that ends a few steps later.
  # Then the buffers shrink from more than 2048 rows while the joining prompt has most of its
  # parts left, and they keep at least the 1024 rows of all its tokens, so its selection still
  # sees its whole prompt. It gives the text that it gives alone.
  test "a shrink in the middle of a joining prompt keeps the tokens of the prompt" do
    source = {:hf, "onnx-community/SmolLM2-135M-Instruct-ONNX"}
    long = String.duplicate(@fox <> " ", 64)
    joining = String.duplicate(@fox <> " ", 30)
    opts = [strategy: :greedy, max_new_tokens: 8, min_new_tokens: 8, no_repeat_ngram_size: 2]
    opts = opts ++ @opts
    single = Text.generation(source, opts)
    alone = for input <- [long, joining], do: Nx.Serving.run(single, input)
    spec = [source: source, slots: 2, capacity_costs: @shrink_costs] ++ opts
    server = start_supervised!({ContinuousBatching, spec})

    {results, steps} =
      step_events(server, fn -> results_after_first_chunk(server, long, joining) end)

    assert results == alone
    capacities = Enum.map(steps, & &1.capacity)
    peak = Enum.max(capacities)
    after_peak = capacities |> Enum.drop_while(&(&1 != peak)) |> Enum.min()
    assert peak > 2048 and after_peak >= 1024 and after_peak < peak
  end

  # Streams `first`, and after its first chunk runs `second`. Returns the result of each, as
  # a run of a serving gives it.
  # One call takes the long audio and the short audio, 4 rows. With 2 rows, the long audio
  # takes its rows in two steps, and the short audio joins when a window ends. With 3 rows,
  # the three windows run together and end in another order than their order in the audio.
  # Each audio gives the result and the log-probabilities of the serving.
  test "audio of Whisper that joins a running batch gives the result that it gives alone" do
    for source <- [{:hf, "Xenova/whisper-tiny.en"}, {:hf, "onnx-community/whisper-base"}] do
      opts = [token_logprobs: true] ++ @opts
      single = Transmuter.Audio.speech_to_text(source, opts)
      alone = for audio <- [@long_speech, @speech], do: Nx.Serving.run(single, audio)

      for slots <- [2, 3] do
        spec = [source: source, task: Audio.SpeechToText, slots: slots] ++ opts
        server = start_supervised!({ContinuousBatching, spec})

        {results, steps} =
          step_events(server, fn ->
            ContinuousBatching.run(server, [@long_speech, @speech], timeout: 120_000)
          end)

        for {%{chunks: [got]}, %{chunks: [expected]}} <- Enum.zip(results, alone) do
          assert Map.delete(got, :token_logprobs) == Map.delete(expected, :token_logprobs)
          assert_all_close(got.token_logprobs, expected.token_logprobs)
        end

        assert Enum.any?(steps, &(&1.admitted > 0 and &1.running > 0)), inspect({source, slots})
        stop_supervised!(ContinuousBatching)
      end
    end
  end

  test "a server of speech-to-text with :timestamps raises at the start" do
    spec = [source: {:hf, "Xenova/whisper-tiny.en"}, task: Audio.SpeechToText] ++ @opts

    assert_raise ArgumentError, ~r/without :timestamps, because each pass/, fn ->
      ContinuousBatching.start_link([timestamps: :segments] ++ spec)
    end
  end

  # A server of 1 row. The caller of the long audio exits while its first window runs and the
  # two other windows wait in the queue. The server sees the exit at most 2 steps later and
  # ends all rows of the request, so the short audio then takes at most its own steps and 2.
  test "a caller that exits frees all rows of its audio" do
    spec = [source: {:hf, "Xenova/whisper-tiny.en"}, task: Audio.SpeechToText, slots: 1]
    server = start_supervised!({ContinuousBatching, spec ++ @opts})
    {alone, own_steps} = step_events(server, fn -> ContinuousBatching.run(server, @speech) end)

    caller = spawn(fn -> ContinuousBatching.run(server, @long_speech) end)
    wait_for(fn -> map_size(:sys.get_state(server).rows) == 1 end)

    {result, steps} =
      step_events(server, fn ->
        Process.exit(caller, :kill)
        ContinuousBatching.run(server, @speech)
      end)

    assert result == alone
    assert length(steps) <= length(own_steps) + 2
  end

  # A stream takes an input of one row. The long audio raises, and its rows do not run, so the
  # short audio then streams the text of run/3.
  test "a stream of short audio gives the text of run/3, and a stream of long audio raises" do
    spec = [source: {:hf, "Xenova/whisper-tiny.en"}, task: Audio.SpeechToText, slots: 2]
    server = start_supervised!({ContinuousBatching, spec ++ @opts})

    assert_raise ArgumentError, ~r/one row, and this input gives 3 rows/, fn ->
      ContinuousBatching.stream(server, @long_speech)
    end

    %{chunks: [%{text: text}]} = ContinuousBatching.run(server, @speech)
    assert server |> ContinuousBatching.stream(@speech) |> Enum.join() == text
  end

  defp results_after_first_chunk(server, first, second) do
    parent = self()
    ref = make_ref()

    streamer =
      Task.async(fn ->
        server
        |> ContinuousBatching.stream(first, stream_done: true)
        |> Enum.reduce({"", nil}, fn
          {:done, %{token_summary: summary}}, {text, _summary} ->
            {text, summary}

          chunk, {text, summary} ->
            send(parent, {ref, :chunk})
            {text <> chunk, summary}
        end)
      end)

    assert_receive {^ref, :chunk}, 60_000
    other = ContinuousBatching.run(server, second)
    {text, summary} = Task.await(streamer, :infinity)
    [%{results: [%{text: text, token_summary: summary}]}, other]
  end

  @doc false
  def chat(content), do: %{messages: [%{role: "user", content: content}]}

  @doc false
  # Runs `chats` in one call and returns their results. The worker prepares the chats in their
  # order. The first chat has no images and runs first. Telemetry handlers hold the server
  # until the second chat joins next to the first, and then until the worker has prepared the
  # third chat, which the worker holds until then. So the third chat joins at the next step,
  # while the prompt of the second chat runs in parts of 64 tokens next to the first chat.
  def join_while_reading(server, chats) do
    %{worker: worker} = :sys.get_state(server)
    pid = GenServer.whereis(server)
    parent = self()
    id = make_ref()

    events = [
      [:transmuter, :continuous_batching, :prepare, :start],
      [:transmuter, :continuous_batching, :prepare, :stop],
      [:transmuter, :continuous_batching, :step, :start]
    ]

    :telemetry.attach_many(id, events, &__MODULE__.hold/4, {id, parent, worker, pid})
    task = Task.async(fn -> ContinuousBatching.run(server, chats) end)

    # The server holds a step of the first chat when the second chat is not ready yet.
    receive do
      {^id, :running} ->
        assert_receive {^id, :second_prepared}, 60_000
        send(pid, {id, :go})
        assert_receive {^id, :joins}, 60_000

      {^id, :joins} ->
        :ok
    after
      60_000 -> flunk("the second chat did not join")
    end

    assert_receive {^id, :third}, 60_000
    send(worker, {id, :go})
    assert_receive {^id, :third_prepared}, 60_000
    send(pid, {id, :go})
    results = Task.await(task, :infinity)
    :telemetry.detach(id)
    results
  end

  @doc false
  def hold([_, _, :prepare, :start], _measurements, _metadata, {id, parent, worker, _pid})
      when self() == worker do
    Process.put(id, Process.get(id, 0) + 1)

    if Process.get(id) == 3 do
      send(parent, {id, :third})
      receive do: ({^id, :go} -> :ok)
    end
  end

  def hold([_, _, :prepare, :stop], _measurements, _metadata, {id, parent, worker, _pid})
      when self() == worker do
    case Process.get(id) do
      2 -> send(parent, {id, :second_prepared})
      3 -> send(parent, {id, :third_prepared})
      _first -> :ok
    end
  end

  def hold([_, _, :step, :start], _measurements, metadata, {id, parent, _worker, pid})
      when self() == pid and metadata.running == 1 do
    case {metadata.admitted, Process.get(id)} do
      {0, nil} -> wait(id, parent, :running)
      {1, held} when held != :joins -> wait(id, parent, :joins)
      _other -> :ok
    end
  end

  def hold(_event, _measurements, _metadata, _config), do: :ok

  defp wait(id, parent, event) do
    Process.put(id, event)
    send(parent, {id, event})
    receive do: ({^id, :go} -> :ok)
  end

  defp assert_all_close(got, expected) do
    assert length(got) == length(expected)

    for {g, e} <- Enum.zip(got, expected) do
      assert_in_delta g, e, 1.0e-4, "expected #{inspect(expected)}, got #{inspect(got)}"
    end
  end

  # The result of `fun` and the metadata of the steps that `server` started while it ran.
  # The events of `names` under [:transmuter, :continuous_batching] that `fun` makes, in order.
  defp events(names, fun) do
    parent = self()
    id = make_ref()
    events = for name <- names, do: [:transmuter, :continuous_batching | name]

    :telemetry.attach_many(
      id,
      events,
      fn [_, _ | name], measurements, metadata, _config ->
        send(parent, {id, {name, measurements, metadata}})
      end,
      nil
    )

    result = fun.()
    :telemetry.detach(id)
    {result, receive_events(id)}
  end

  defp receive_events(id) do
    receive do
      {^id, event} -> [event | receive_events(id)]
    after
      0 -> []
    end
  end

  defp step_events(server, fun) do
    pid = GenServer.whereis(server)
    parent = self()
    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :continuous_batching, :step, :start],
      fn _event, _measurements, metadata, _config ->
        if self() == pid, do: send(parent, {id, metadata})
      end,
      nil
    )

    result = fun.()
    :telemetry.detach(id)
    {result, receive_steps(id)}
  end

  defp receive_steps(id) do
    receive do
      {^id, metadata} -> [metadata | receive_steps(id)]
    after
      0 -> []
    end
  end

  # The result of `fun` and the compiled calls that `server` made while it ran. `fun` gets a
  # function that reads the calls so far.
  defp count_calls(server, fun) do
    pid = GenServer.whereis(server)
    counter = :counters.new(1, [])
    id = make_ref()

    :telemetry.attach(
      id,
      [:transmuter, :call, :stop],
      fn _event, _measurements, _metadata, _config ->
        if self() == pid, do: :counters.add(counter, 1, 1)
      end,
      nil
    )

    result = fun.(fn -> :counters.get(counter, 1) end)
    :telemetry.detach(id)
    {result, :counters.get(counter, 1)}
  end

  defp wait_for(done?) do
    unless done?.() do
      Process.sleep(10)
      wait_for(done?)
    end
  end
end

# --only ci_partition:N in CI would also include :large_model tests, because an included tag
# wins over an excluded one. So these tests are in a module without a :ci_partition tag, and
# CI leaves them out.
defmodule Transmuter.ContinuousBatchingLargeModelTest do
  use ExUnit.Case, async: true

  @moduletag :hub
  @moduletag timeout: 900_000

  @opts [
    backend: Transmuter.TestBackend.backend(),
    defn_options: Transmuter.TestBackend.compiler_opts()
  ]

  alias Transmuter.{ContinuousBatching, ContinuousBatchingTest, Text, Vision}

  # SmolVLM gives 64 image tokens for each tile of an image. A chat with an image joins a
  # running chat without images, and a chat with another image joins while the image tokens
  # of the first are left. Each chat gives the text of image_text_to_text/2 alone.
  @tag :large_model
  test "chats of SmolVLM that join a running batch give the text that they give alone" do
    {server, alone} = server_and_alone({:hf, "HuggingFaceTB/SmolVLM-256M-Instruct"})
    assert ContinuousBatchingTest.join_while_reading(server, chats()) == alone
  end

  # The same joins with Qwen2-VL, whose image tokens have the 3-D positions of M-RoPE.
  @tag :large_model
  test "chats of Qwen2-VL that join a running batch give the text that they give alone" do
    {server, alone} = server_and_alone({:hf, "onnx-community/Qwen2-VL-2B-Instruct"})
    assert ContinuousBatchingTest.join_while_reading(server, chats()) == alone
  end

  # The worker runs the vision encoder, the embeddings and the encoder of Florence-2 on the
  # image and the prompt of each input alone. The caption runs first, the detailed caption
  # joins next to it with its own encoder outputs, and the objects join at the next step (see
  # join_while_reading/2). Each input gives the result of image_to_text/2 alone.
  @tag :large_model
  test "inputs of Florence-2 that join a running batch give the result that they give alone" do
    source = {:hf, "onnx-community/Florence-2-base-ft"}
    opts = [strategy: :greedy, num_beams: 1] ++ @opts
    image = StbImage.read_file!(Path.expand("../fixtures/cats.png", __DIR__))

    inputs =
      for task <- ~w(<CAPTION> <MORE_DETAILED_CAPTION> <OD>), do: %{image: image, task: task}

    single = Vision.image_to_text(source, opts)
    alone = Enum.map(inputs, &Nx.Serving.run(single, &1))
    :erlang.garbage_collect()

    spec = [task: Vision.ImageToText, source: source, slots: 3] ++ opts
    server = start_supervised!({ContinuousBatching, spec})
    assert ContinuousBatchingTest.join_while_reading(server, inputs) == alone
  end

  # Apertus takes its rotary positions from the length of its past, as [1, 1, n] positions
  # that a float cast reads, so MergedDecoder gives it a position offset for each row. Chats
  # of different lengths run together in a batch of 3 of the serving, and join a running chat
  # in a server of 3 rows. Each chat gives the text of the serving alone, with
  # log-probabilities within 1e-4. The model file is 811 MB.
  @tag :large_model
  test "chats of Apertus that join a running batch give the result that they give alone" do
    source = {:hf, "onnx-community/Apertus-v1.1-0.5B-Instruct-ONNX"}
    opts = [strategy: :greedy, max_new_tokens: 24, token_logprobs: true] ++ @opts

    chats =
      Enum.map(
        [
          "What is the capital of France?",
          "Explain in two sentences how a rainbow forms after the rain on a summer day.",
          "Name three animals."
        ],
        &ContinuousBatchingTest.chat/1
      )

    alone = Enum.map(chats, &Nx.Serving.run(Text.generation(source, opts), &1))
    batched = Nx.Serving.run(Text.generation(source, [compile: [batch_size: 3]] ++ opts), chats)
    :erlang.garbage_collect()

    server = start_supervised!({ContinuousBatching, [source: source, slots: 3] ++ opts})
    joined = ContinuousBatchingTest.join_while_reading(server, chats)

    for results <- [batched, joined],
        {%{results: [result]}, %{results: [expected]}} <- Enum.zip(results, alone) do
      assert result.text == expected.text

      for {got, want} <- Enum.zip(result.token_logprobs, expected.token_logprobs),
          do: assert_in_delta(got, want, 1.0e-4)
    end
  end

  defp chats do
    image = StbImage.read_file!(Path.expand("../fixtures/cats.png", __DIR__))
    tall = Nx.transpose(StbImage.to_nx(image), axes: [1, 0, 2])

    Enum.map(
      [
        [%{type: "text", text: "What is the capital of France?"}],
        [%{type: "image", image: image}, %{type: "text", text: "Can you describe this image?"}],
        [%{type: "image", image: tall}, %{type: "text", text: "What animals are in the image?"}]
      ],
      &ContinuousBatchingTest.chat/1
    )
  end

  # The results of a serving alone, and then a server of 3 rows. The serving is out of scope
  # and collected before the server loads its models, so only one copy of the models stays.
  defp server_and_alone(source) do
    opts = [strategy: :greedy, max_new_tokens: 24] ++ @opts
    alone = alone(source, opts)
    :erlang.garbage_collect()
    spec = [task: Vision.ImageTextToText, source: source, slots: 3] ++ opts
    {start_supervised!({ContinuousBatching, spec}), alone}
  end

  defp alone(source, opts) do
    single = Vision.image_text_to_text(source, opts)
    Enum.map(chats(), &Nx.Serving.run(single, &1))
  end
end
