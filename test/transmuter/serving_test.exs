defmodule Transmuter.ServingTest do
  use ExUnit.Case, async: true

  import Transmuter.TestBackend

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
