defmodule Transmuter.ServingTest do
  use ExUnit.Case, async: true

  import Transmuter.TestBackend

  # EMLX runs the calls of all processes without a command queue on one worker thread, so a
  # short call of one serving waits for the long calls of another.
  needs(:emlx)

  test "each serving process runs its batches on a command queue of its own" do
    test = self()
    {EMLX.Backend, [device: device]} = backend()

    serving =
      Nx.Serving.new(
        Transmuter.Serving,
        fn _defn_options ->
          fn batch ->
            sum = [1.0] |> Nx.tensor(backend: backend()) |> Nx.add(1) |> Nx.to_flat_list()
            send(test, {:batch, Process.get(:emlx_command_queue), sum})
            Nx.Defn.jit_apply(& &1, [batch], compiler: Nx.Defn.Evaluator)
          end
        end,
        compiler_opts()
      )

    for name <- [ServingA, ServingB],
        do: start_supervised!({Nx.Serving, serving: serving, name: name}, id: name)

    batch = Nx.Batch.stack([Nx.tensor([1])])

    queues =
      for name <- [ServingA, ServingA, ServingB] do
        Nx.Serving.batched_run(name, batch)
        assert_receive {:batch, {queue, ^device}, [2.0]}
        queue
      end

    # The batches of a serving share its queue, and the two servings have two queues.
    assert [a, a, b] = queues
    assert a != b
  end
end
