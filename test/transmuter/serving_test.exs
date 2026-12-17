defmodule Transmuter.ServingTest do
  use ExUnit.Case, async: true

  import Transmuter.TestBackend

  @tag :tmp_dir
  test "a byte fallback run can change its decoded prefix until it ends", %{tmp_dir: dir} do
    json = %{
      decoder: %{
        type: "Sequence",
        decoders: [
          %{type: "ByteFallback"},
          %{type: "Fuse"},
          %{type: "Strip", content: " ", start: 1, stop: 0}
        ]
      },
      added_tokens: [
        %{
          id: 7,
          content: "<skip>",
          special: true,
          single_word: false,
          lstrip: false,
          rstrip: false,
          normalized: false
        }
      ],
      model: %{
        type: "BPE",
        byte_fallback: true,
        vocab: %{
          "<0x61>" => 0,
          "<0x20>" => 1,
          "<0xC3>" => 2,
          "<0xA9>" => 3,
          "b" => 4,
          "<0x0a>" => 5,
          " " => 6
        },
        merges: []
      }
    }

    File.write!(Path.join(dir, "tokenizer.json"), JSON.encode!(json))
    tokenizer = Transmuter.Tokenizer.load!(dir)
    decode = Transmuter.Serving.decoder(%{}, tokenizer)

    stream = fn ids ->
      events =
        for id <- ids ++ [-1] do
          {:token, %{token: Nx.tensor([id]), finished?: Nx.tensor([if(id < 0, do: 1, else: 0)])}}
        end

      Transmuter.Serving.stream_text(events, decode, %{}, {false, false})
    end

    assert Enum.take(stream.([4, 6]), 1) == ["b"]

    for ids <- [[0, 1, 2], [0, 1, 2, 4], [0, 1, 2, 3], [0, 1, 7, 2], [0, 5, 2]] do
      chunks = Enum.to_list(stream.(ids))

      assert Enum.all?(chunks, &String.valid?/1)
      assert Enum.join(chunks) == Transmuter.Tokenizer.decode(tokenizer, ids)
    end
  end

  # EMLX runs the calls of all processes without a command queue on one worker thread, so a
  # short call of one serving waits for the long calls of another.
  needs(:emlx)

  test "each serving process runs its batches on a command queue of its own, and its callers read the results" do
    test = self()
    {EMLX.Backend, [device: device]} = backend()

    # The model adds 1 on the device, and its output stays a lazy MLX array of the queue of
    # the serving.
    task = %{
      validate: &{:ok, &1},
      preprocess: &%{"x" => Nx.tensor([&1 * 1.0])},
      init: fn _defn_options ->
        fn inputs ->
          send(test, {:queue, Process.get(:emlx_command_queue)})
          %{"y" => inputs["x"] |> Nx.backend_transfer(backend()) |> Nx.add(1)}
        end
      end,
      postprocess: & &1["y"]
    }

    serving = Transmuter.Serving.each(task, defn_options: compiler_opts())

    for name <- [ServingA, ServingB],
        do: start_supervised!({Nx.Serving, serving: serving, name: name}, id: name)

    queues =
      for {name, input} <- [{ServingA, 1}, {ServingA, 2}, {ServingB, 3}] do
        # The caller has no queue, so it reads the result on the default worker of EMLX.
        result = Nx.Serving.batched_run(name, input)
        assert Nx.to_number(Nx.dot(result, result)) == (input + 1.0) ** 2
        assert_receive {:queue, {queue, ^device}}
        queue
      end

    # The batches of a serving share its queue, and the two servings have two queues.
    assert [a, a, b] = queues
    assert a != b
  end
end
