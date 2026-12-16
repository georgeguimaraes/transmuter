defmodule TransmuterTest do
  use ExUnit.Case, async: true

  # Reference values come from ONNX Runtime with graph optimizations disabled,
  # see test/support/model_references.py. The first run downloads the models.
  @moduletag timeout: 900_000

  @backend Transmuter.TestBackend.backend()
  @compiler Transmuter.TestBackend.compiler_opts()

  @tag :hub
  test "runs a BERT encoder" do
    model = load("Xenova/all-MiniLM-L6-v2", "onnx/model.onnx")
    ids = Nx.tensor([[101, 7592, 2088, 2003, 1037, 3231, 102]], type: :s64, backend: @backend)

    inputs = %{
      "input_ids" => ids,
      "attention_mask" => Nx.broadcast(Nx.tensor(1, type: :s64, backend: @backend), {1, 7}),
      "token_type_ids" => Nx.broadcast(Nx.tensor(0, type: :s64, backend: @backend), {1, 7})
    }

    %{"last_hidden_state" => hidden} = run(model, inputs)

    assert_all_close(hidden[[0, 0..2, 0..2]], [
      [0.2091, -0.0291, 0.0011],
      [-0.4452, 0.2465, 0.5265],
      [0.0783, 0.2770, -0.2609]
    ])
  end

  @tag :hub
  test "resizes with interpolation matrices" do
    model = load("Xenova/segformer-b0-finetuned-ade-512-512", "onnx/model.onnx")
    %{"logits" => logits} = run(model, %{"pixel_values" => pattern({1, 3, 512, 512})})

    assert_all_close(logits[[0, 0..2, 0, 0..2]], [
      [-5.9847, -6.1833, -6.5003],
      [-7.3063, -7.5704, -7.7874],
      [-9.4081, -9.2398, -9.7014]
    ])
  end

  @tag :hub
  test "selects an If branch from a static input" do
    model = load("Xenova/whisper-tiny.en", "onnx/decoder_model_merged.onnx")

    past =
      for name <- model.inputs, String.starts_with?(name, "past_key_values"), into: %{} do
        {name, pattern({1, 6, if(name =~ ".encoder.", do: 1500, else: 3), 64})}
      end

    inputs =
      Map.merge(past, %{
        "input_ids" => Nx.tensor([[1000]], type: :s64, backend: @backend),
        "encoder_hidden_states" => pattern({1, 1500, 384})
      })

    flag = Nx.tensor([1], type: :u8, backend: Nx.BinaryBackend)
    %{"logits" => logits} = run(model, inputs, %{"use_cache_branch" => flag})
    assert_all_close(logits[[0, 0, 0..4]], [11.7904, 7.4783, 7.9252, 8.0604, 6.4908])

    # As a traced input, the condition breaks the graph and the If runs on its value.
    %{"logits" => traced} =
      run(model, Map.put(inputs, "use_cache_branch", Nx.backend_copy(flag, @backend)))

    assert_all_close(traced[[0, 0, 0..4]], [11.7904, 7.4783, 7.9252, 8.0604, 6.4908])
  end

  @tag :hub
  test "generates with a static KV cache like transformers" do
    model = load("HuggingFaceTB/SmolLM2-135M-Instruct", "onnx/model.onnx")

    prompt = [
      1,
      9690,
      198,
      2683,
      359,
      253,
      5356,
      5646,
      11_173,
      3365,
      3511,
      308,
      34_519,
      28,
      7018,
      411,
      407,
      19_712,
      8182,
      2,
      198,
      1,
      4093,
      198,
      36_971,
      281,
      827,
      8545,
      1701,
      260,
      6376,
      314,
      4461,
      30,
      2,
      198,
      1,
      520,
      9531,
      198
    ]

    max_len = 64

    # The KV buffer is as long as the attention mask, so GroupQueryAttention writes
    # new keys in place and every decode step has the same shapes.
    cache =
      for name <- model.inputs, String.starts_with?(name, "past_key_values"), into: %{} do
        {name, Nx.broadcast(Nx.tensor(0.0, backend: @backend), {1, 3, max_len, 64})}
      end

    step_inputs = fn ids, pos, cache ->
      n = pos + length(ids)

      Map.merge(cache, %{
        "input_ids" => Nx.tensor([ids], type: :s64, backend: @backend),
        "attention_mask" =>
          Nx.tensor([Enum.map(0..(max_len - 1), &if(&1 < n, do: 1, else: 0))],
            type: :s64,
            backend: @backend
          ),
        "position_ids" => Nx.tensor([Enum.to_list(pos..(n - 1))], type: :s64, backend: @backend)
      })
    end

    # The total length of GroupQueryAttention is a static scalar. The trace takes it as a
    # constant, which the host still reads, so the graph has no break.
    handler = make_ref()
    :telemetry.attach(handler, [:transmuter, :break, :stop], &__MODULE__.graph_break/4, self())

    prefill = Transmuter.compile(model, step_inputs.(prompt, 0, cache), @compiler)
    decode = Transmuter.compile(model, step_inputs.([0], length(prompt), cache), @compiler)
    :telemetry.detach(handler)
    refute_received :graph_break

    next_cache = fn out ->
      for {"present." <> rest, t} <- out, into: %{}, do: {"past_key_values." <> rest, t}
    end

    next_token = fn out -> out["logits"][[0, -1]] |> Nx.argmax() |> Nx.to_number() end

    out = prefill.(step_inputs.(prompt, 0, cache))

    {tokens, _} =
      Enum.reduce(1..7, {[next_token.(out)], next_cache.(out)}, fn i, {tokens, cache} ->
        out = decode.(step_inputs.([hd(tokens)], length(prompt) + i - 1, cache))
        {[next_token.(out) | tokens], next_cache.(out)}
      end)

    assert Enum.reverse(tokens) == [504, 6376, 4541, 4461, 975, 260, 2591, 506]
  end

  # Other tests run at the same time, so the handler forwards only the breaks of the test.
  def graph_break(_event, _measurements, _metadata, pid),
    do: if(self() == pid, do: send(pid, :graph_break))

  # The BERT pooler gathers the first token on axis 1, a path whose gradient EMLX 0.6
  # scatters to the wrong place. Autodiff must match central finite differences.
  @tag :hub
  test "computes gradients that match finite differences" do
    model = load("Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx", trainable: true)
    params = model.params

    # Two sequences: with a batch of 1 the misplaced gradient happens to land correctly.
    ids =
      Nx.tensor(
        [
          [101, 2054, 2003, 1041, 102, 3793, 2003, 1037, 2653, 102],
          [101, 3007, 1997, 2605, 102, 3000, 2003, 1996, 3007, 102]
        ],
        type: :s64,
        backend: @backend
      )

    segments = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :s64, backend: @backend)

    inputs = %{
      "input_ids" => ids,
      "attention_mask" => Nx.broadcast(Nx.tensor(1, type: :s64, backend: @backend), {2, 10}),
      "token_type_ids" => Nx.broadcast(segments, {2, 10})
    }

    score = fn p, i -> Transmuter.run(model, p, i)["logits"] |> Nx.sum() end
    forward = Nx.Defn.jit(score, @compiler)

    {_, grads} =
      Nx.Defn.jit(&Nx.Defn.value_and_grad(&1, fn p -> score.(p, &2) end), @compiler).(
        params,
        inputs
      )

    name = "bert.embeddings.LayerNorm.weight"

    bump = fn delta ->
      Map.update!(
        params,
        name,
        &Nx.indexed_add(
          &1,
          Nx.tensor([[1]], backend: @backend),
          Nx.tensor([delta], backend: @backend)
        )
      )
    end

    numeric =
      (Nx.to_number(forward.(bump.(1.0e-2), inputs)) -
         Nx.to_number(forward.(bump.(-1.0e-2), inputs))) / 2.0e-2

    autodiff = grads[name] |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() |> Enum.at(1)

    assert_in_delta autodiff, numeric, 0.02 * abs(numeric) + 1.0e-3
  end

  test "returns a string output only without compiling" do
    model = Transmuter.load!(Path.expand("fixtures/ops/Identity_strings/model.onnx", __DIR__))
    strings = %{"x" => {:strings, {2}, ["a", "b"]}}

    assert Transmuter.run(model, model.params, %{}, strings) == %{
             "y" => {:strings, {2}, ["a", "b"]}
           }

    assert_raise ArgumentError, ~r/output y is a string tensor/, fn ->
      Transmuter.compile(model, %{}, [static_inputs: strings] ++ @compiler).(%{})
    end
  end

  # A struct is data that goes to another node as it is, so to_host/1 does not walk it.
  test "to_host copies the tensors in lists, tuples and maps to the binary backend" do
    tensor = Nx.tensor([1.0, 2.0], backend: @backend)
    uri = URI.parse("https://huggingface.co")
    input = %{messages: [%{content: [{:image, tensor}, "text"]}], seed: 1, uri: uri}

    assert %{messages: [%{content: [{:image, host}, "text"]}], seed: 1, uri: ^uri} =
             Transmuter.to_host(input)

    assert %Nx.BinaryBackend{} = host.data
    assert Nx.to_list(host) == [1.0, 2.0]
  end

  test "draws new random values on each call" do
    model = load_fixture("RandomNormal_mean_scale")
    compiled = Transmuter.compile(model, %{}, @compiler)
    assert different?(compiled.(%{})["y"], compiled.(%{})["y"])

    eager = fn -> Transmuter.run(model, model.params, %{})["y"] end
    assert different?(eager.(), eager.())
  end

  test "draws the same values from the same key" do
    model = load_fixture("RandomNormal_mean_scale")
    compiled = Transmuter.compile(model, %{}, @compiler)
    key = &%{Transmuter.random_input() => Nx.backend_transfer(Nx.Random.key(&1), @backend)}
    first = compiled.(key.(1))["y"]

    refute different?(first, compiled.(key.(1))["y"])
    assert different?(first, compiled.(key.(2))["y"])
    eager = Transmuter.run(model, model.params, key.(1))["y"]
    assert_all_close(first, Nx.backend_copy(eager, Nx.BinaryBackend))
  end

  test "draws the same values on each call from a seed" do
    model = load_fixture("RandomNormal_seed")
    compiled = Transmuter.compile(model, %{}, @compiler)
    first = compiled.(%{})["y"]
    refute different?(first, compiled.(%{})["y"])
    refute different?(first, Transmuter.compile(model, %{}, @compiler).(%{})["y"])
  end

  test "draws different values in two random nodes" do
    model = load_fixture("RandomUniform_two_nodes")
    %{"a" => a, "b" => b} = Transmuter.compile(model, %{}, @compiler).(%{})
    assert different?(a, b)
  end

  test "a model without noise gives fixed values" do
    f32 = &Nx.tensor(&1, type: :f32, backend: @backend)

    for {name, inputs, expected} <- [
          {"RandomNormal_mean_scale", %{}, &Nx.broadcast(2.0, &1)},
          {"RandomNormalLike", %{"x" => f32.([[0.5, 2.0]])}, fn _ -> [[-1.0, -1.0]] end},
          {"RandomUniform_low_high", %{}, &Nx.broadcast(4.0, &1)},
          {"RandomUniformLike_dtype", %{"x" => Nx.tensor([[3, 7]], type: :s32)},
           fn _ -> [[1.0, 1.0]] end},
          {"Bernoulli", %{"p" => f32.([0.0, 0.3, 1.0])}, fn _ -> [0.0, 1.0, 1.0] end},
          {"Multinomial", %{"x" => f32.([[0.1, 2.0, -1.0]])}, &Nx.broadcast(1, &1)}
        ] do
      path = Path.expand("fixtures/ops/#{name}/model.onnx", __DIR__)
      model = Transmuter.load!(path, backend: @backend, noise: false)
      inputs = Map.new(inputs, fn {k, t} -> {k, Nx.backend_transfer(t, @backend)} end)

      for y <- [
            Transmuter.run(model, model.params, inputs)["y"],
            Transmuter.compile(model, inputs, @compiler).(inputs)["y"]
          ] do
        y = Nx.backend_copy(y, Nx.BinaryBackend)
        expected = Nx.tensor(expected.(Nx.shape(y)), type: Nx.type(y))
        assert y == expected, "#{name} gave #{inspect(y)}"
      end
    end
  end

  defp load_fixture(name) do
    Transmuter.load!(Path.expand("fixtures/ops/#{name}/model.onnx", __DIR__), backend: @backend)
  end

  defp different?(a, b), do: Nx.to_number(Nx.all(Nx.equal(a, b))) == 0

  test "compiles past a value that is only known at run time" do
    path = Path.expand("fixtures/ops/Break_Range_long_tail/model.onnx", __DIR__)
    model = Transmuter.load!(path, backend: @backend)
    input = &%{"x" => Nx.tensor(&1, backend: @backend)}
    eager = &(Transmuter.run(model, model.params, input.(&1))["y"] |> Nx.backend_copy())

    # The function compiles in a process that exits, so its cache table is gone.
    compiled =
      Task.async(fn -> Transmuter.compile(model, input.([1.0, 1, 1, 1, 1, 1]), @compiler) end)
      |> Task.await()

    for x <- [[1.0, 1, 1, 1, 1, 1], [2.0, 2, 1, 1, 1, 1], [1.0, 1, 1, 1, 1, 1]] do
      result = compiled.(input.(x))["y"]
      assert Nx.shape(result) == {round(Enum.sum(x))}
      assert_all_close(result, eager.(x))
    end

    # Calls from the process that compiled it, and from another process, share the cache.
    compiled = Transmuter.compile(model, input.([1.0, 1, 1, 1, 1, 1]), @compiler)

    for x <- [[2.0, 2, 1, 1, 1, 1], [1.0, 1, 1, 1, 1, 1], [2.0, 2, 1, 1, 1, 1]] do
      assert_all_close(compiled.(input.(x))["y"], eager.(x))
      assert_all_close(Task.async(fn -> compiled.(input.(x))["y"] end) |> Task.await(), eager.(x))
    end
  end

  defmodule CountingCompiler do
    @moduledoc false
    @behaviour Nx.Defn.Compiler

    @compiler Transmuter.TestBackend.compiler()

    def __jit__(key, vars, fun, args, opts), do: @compiler.__jit__(key, vars, fun, args, opts)
    def __partitions_options__(opts), do: @compiler.__partitions_options__(opts)
    def __to_backend__(opts), do: @compiler.__to_backend__(opts)

    def __compile__(key, vars, fun, opts) do
      send(self(), :compiled)
      @compiler.__compile__(key, vars, fun, opts)
    end
  end

  @counting_compiler Keyword.put(@compiler, :compiler, CountingCompiler)

  test "a compiled function takes inputs of other shapes" do
    model = load_fixture("Cosh")
    input = &%{"x" => Nx.iota(&1, type: :f32, backend: @backend) |> Nx.divide(10)}

    compiled = Transmuter.compile(model, input.({3, 5}), @counting_compiler)

    assert flush_compiles(0) == 1

    for shape <- [{2, 7}, {2, 7}, {3, 5}] do
      expected = Transmuter.run(model, model.params, input.(shape))["y"]
      assert_all_close(compiled.(input.(shape))["y"], expected)
    end

    assert flush_compiles(0) == 1
  end

  test "keeps the most recently used segments after a break" do
    model = load_fixture("Break_Range_long_tail")
    input = &%{"x" => Nx.tensor([&1, 1, 1, 1, 1, 1], type: :f32, backend: @backend)}
    compiled = Transmuter.compile(model, input.(1), @counting_compiler)

    compiles = fn firsts ->
      Enum.each(firsts, &compiled.(input.(&1)))
      flush_compiles(0)
    end

    assert flush_compiles(0) == 1
    assert compiles.(1..10) == 10
    assert compiles.(3..10) == 0
    assert compiles.([1]) == 1
  end

  test "the cache size sets how many shapes stay compiled" do
    model = load_fixture("Break_Range_long_tail")
    input = &%{"x" => Nx.tensor([&1, 1, 1, 1, 1, 1], type: :f32, backend: @backend)}

    compiled = Transmuter.compile(model, input.(1), [cache_size: 2] ++ @counting_compiler)

    compiles = fn firsts ->
      Enum.each(firsts, &compiled.(input.(&1)))
      flush_compiles(0)
    end

    assert flush_compiles(0) == 1
    assert compiles.(1..3) == 3
    assert compiles.(2..3) == 0
    assert compiles.([1]) == 1
  end

  # The tail runs in the segment after the break, also when that segment is shorter than a
  # segment that compiles (Break_Range_computed_limit, two nodes) or has no nodes, because the
  # break node ends the graph (Break_inside_If and Break_NonZero_computed), and takes an extra
  # input.
  test "a tail runs on the outputs of the last segment, which always compiles" do
    for name <- [
          "Break_Range_long_tail",
          "Break_Range_computed_limit",
          "Break_inside_If",
          "Break_NonZero_computed"
        ] do
      model = load_fixture(name)
      x = Nx.tensor([2.0, 1, 1, 1, 1, 1], backend: @backend)
      inputs = %{"x" => x, "factor" => Nx.tensor(3.0, backend: @backend)}
      tail = fn outputs, extra -> %{"z" => Nx.multiply(outputs["y"], extra["factor"])} end

      compiled =
        Transmuter.compile(model, inputs, [tail: {:factor, tail}] ++ @counting_compiler)

      %{"z" => z} = compiled.(inputs)
      expected = Transmuter.run(model, model.params, %{"x" => x})["y"] |> Nx.multiply(3.0)

      assert_all_close(z, expected)
      assert flush_compiles(0) == 2
    end
  end

  # With :repeat, the params are a part of the carry of the loop, as in the decode loops of
  # generation. On the EMLX GPU, the MatMulNBits weight is an MLX quantized tensor, and the
  # loop must give the outputs of one call for each step.
  test "a repeated graph with a MatMulNBits weight gives the outputs of the steps" do
    model = load_fixture("MatMulNBits_b4_bs256_packed")
    a = Nx.iota({1, 512}, type: :f32, backend: @backend) |> Nx.divide(512)
    next_a = &Nx.pad(Nx.tanh(&1), 0.0, [{0, 0, 0}, {0, 472, 0}])
    next = fn %{"Y" => y}, inputs, _i -> %{inputs | "A" => next_a.(y)} end
    opts = [tail: {:y, fn outputs, _inputs -> outputs end}, repeat: {:y, 3, next, ["A"]}]

    %{"A" => repeated} = Transmuter.compile(model, %{"A" => a}, opts ++ @compiler).(%{"A" => a})

    step = Transmuter.compile(model, %{"A" => a}, @compiler)
    expected = Enum.reduce(1..3, a, fn _i, a -> next_a.(step.(%{"A" => a})["Y"]) end)
    assert_all_close(repeated, Nx.backend_copy(expected, Nx.BinaryBackend))
  end

  # A compiler with donation, such as EXLA, writes an output into a donated input, and the
  # input is gone after the call. A graph with breaks keeps its inputs, because a later
  # segment can read them again.
  test "only a graph without breaks takes donated inputs" do
    for {name, x, whole?} <- [
          {"Cosh", Nx.iota({3, 5}, type: :f32, backend: @backend) |> Nx.divide(10), true},
          {"Break_Range_long_tail", Nx.tensor([2.0, 1, 1, 1, 1, 1], backend: @backend), false}
        ] do
      model = load_fixture(name)
      expected = Transmuter.run(model, model.params, %{"x" => x})["y"]
      compiled = Transmuter.compile(model, %{"x" => x}, [donate: ["x"]] ++ @compiler)
      donated = Nx.backend_copy(x, @backend)

      assert_all_close(compiled.(%{"x" => donated})["y"], expected)

      gone? =
        try do
          Nx.to_binary(donated)
          false
        rescue
          RuntimeError -> true
        end

      assert gone? == (whole? and Transmuter.TestBackend.compiler() == EXLA)
    end
  end

  defp flush_compiles(count) do
    receive do
      :compiled -> flush_compiles(count + 1)
    after
      0 -> count
    end
  end

  alias Nx.Defn.{Expr, Tree}

  alias Transmuter.Onnx.{
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    OperatorSetIdProto,
    TensorProto,
    TensorShapeProto,
    TypeProto,
    ValueInfoProto
  }

  # ONNX Runtime rejects this graph too: "Subgraph output (y) is an outer scope value".
  # The merged fp16 decoders of some Xenova exports have such If branches.
  test "a subgraph output that no node of the subgraph computes fails at load" do
    branch = %GraphProto{name: "then", node: [node("Neg", ["x"], ["z"])], output: [value("y")]}

    graph = %GraphProto{
      input: [value("x", [4]), value("flag", [1], 9)],
      output: [value("y")],
      node: [
        node("If", ["flag"], ["y"],
          attribute: [
            %AttributeProto{name: "then_branch", type: :GRAPH, g: branch},
            %AttributeProto{name: "else_branch", type: :GRAPH, g: branch}
          ]
        )
      ]
    }

    assert_raise ArgumentError, ~r/then_branch of If if gives the outputs y, which no node/, fn ->
      graph |> write_model() |> Transmuter.load!()
    end
  end

  # w is also a graph input, as in exports before IR version 4.
  test "the outputs option removes the outputs and the nodes that no kept output reads" do
    w = %TensorProto{name: "w", dims: [4], data_type: 1, float_data: [1.0, 2.0, 3.0, 4.0]}

    path =
      write_model(%GraphProto{
        input: [value("x", [4]), value("w", [4])],
        initializer: [w],
        output: [value("y"), value("z")],
        node: [
          node("Neg", ["x"], ["y"]),
          node("Exp", ["x"], ["t"]),
          node("Mul", ["t", "w"], ["z"]),
          node("Abs", ["x"], ["unread"])
        ]
      })

    model = Transmuter.load!(path)
    assert {model.inputs, model.outputs, length(model.nodes)} == {["x"], ["y", "z"], 4}

    for outputs <- [["y"], &Enum.take(&1, 1)] do
      model = Transmuter.load!(path, outputs: outputs)
      assert {model.inputs, model.outputs} == {["x"], ["y"]}
      assert Enum.map(model.nodes, & &1.op_type) == ["Neg"]
      refute Map.has_key?(model.params, "w") or Map.has_key?(model.static, "w")

      x = Nx.tensor([1.0, -2.0, 3.0, -4.0])
      assert Transmuter.run(model, model.params, %{"x" => x}) == %{"y" => Nx.negate(x)}
    end

    assert_raise ArgumentError, ~r/the graph has no outputs v, outputs: \["y", "z"\]/, fn ->
      Transmuter.load!(path, outputs: ["y", "v"])
    end
  end

  test "the outputs option removes the If outputs that no node reads from both branches" do
    branch = fn first, second ->
      %GraphProto{
        name: first,
        node: [node(first, ["x"], ["#{first}_out"]), node(second, ["x"], ["#{second}_out"])],
        output: [value("#{first}_out"), value("#{second}_out")]
      }
    end

    graph = %GraphProto{
      input: [value("x", [4]), value("flag", [1], 9)],
      output: [value("p"), value("q")],
      node: [
        node("If", ["flag"], ["p", "q"],
          attribute: [
            %AttributeProto{name: "then_branch", type: :GRAPH, g: branch.("Neg", "Exp")},
            %AttributeProto{name: "else_branch", type: :GRAPH, g: branch.("Abs", "Sqrt")}
          ]
        )
      ]
    }

    model = graph |> write_model() |> Transmuter.load!(outputs: ["p"])
    assert [%{op_type: "If", output: ["p"], attribute: branches}] = model.nodes

    for %{g: g} <- branches do
      assert {length(g.node), length(g.output)} == {1, 1}
      assert hd(g.output).name == hd(hd(g.node).output)
    end

    x = Nx.tensor([1.0, -2.0, 3.0, -4.0])

    for {flag, expected} <- [{1, Nx.negate(x)}, {0, Nx.abs(x)}] do
      flag = Nx.tensor([flag], type: :u8)

      assert Transmuter.run(model, model.params, %{"x" => x}, %{"flag" => flag}) == %{
               "p" => expected
             }
    end
  end

  # A merged decoder can keep a large table as a Constant node or an initializer in each
  # branch, such as the positional table of the SpeechT5 decoder. As params, they are no
  # literals in the compiled functions.
  test "large Constant nodes and subgraph initializers are params" do
    table =
      &%TensorProto{
        name: &1,
        dims: [32],
        data_type: 1,
        float_data: Enum.map(&2, fn v -> v * 1.0 end)
      }

    constant =
      &node("Constant", [], [&1],
        attribute: [%AttributeProto{name: "value", type: :TENSOR, t: table.("", &2)}]
      )

    branch = fn name, nodes, initializers ->
      %GraphProto{
        name: name,
        node: nodes ++ [node("Add", ["x", "#{name}_w"], ["#{name}_y"])],
        initializer: initializers,
        output: [value("#{name}_y")]
      }
    end

    graph = %GraphProto{
      input: [value("x", [32]), value("flag", [1], 9)],
      output: [value("y")],
      node: [
        constant.("scale", 1..32),
        node("If", ["flag"], ["b"],
          attribute: [
            %AttributeProto{
              name: "then_branch",
              type: :GRAPH,
              g: branch.("then", [constant.("then_w", 0..31)], [])
            },
            %AttributeProto{
              name: "else_branch",
              type: :GRAPH,
              g: branch.("else", [], [table.("else_w", 31..0//-1)])
            }
          ]
        ),
        node("Mul", ["b", "scale"], ["y"])
      ]
    }

    model = graph |> write_model() |> Transmuter.load!(backend: @backend)
    assert Enum.sort(Map.keys(model.params)) == ["else_w", "scale", "then_w"]
    assert [%{op_type: "If", attribute: branches}, %{op_type: "Mul"}] = model.nodes

    for %{g: g} <- branches do
      assert {Enum.map(g.node, & &1.op_type), g.initializer} == {["Add"], []}
    end

    x = Nx.iota({32}, type: :f32, backend: @backend)
    scale = Nx.add(x, 1)

    for {flag, w} <- [{1, x}, {0, Nx.subtract(31, x)}] do
      flag = Nx.tensor([flag], type: :u8, backend: Nx.BinaryBackend)

      assert_all_close(
        run(model, %{"x" => x}, %{"flag" => flag})["y"],
        Nx.multiply(Nx.add(x, w), scale)
      )
    end
  end

  # A branch can give one of its initializers as its output with no node, as the rotary
  # caches of Phi-4-mini do. The initializer becomes a param, and a compiled call reads it as a
  # value that the If reads from the graph around it.
  test "a branch that gives a param as its output reads it from the graph" do
    table =
      &%TensorProto{
        name: &1,
        dims: [32],
        data_type: 1,
        float_data: Enum.map(&2, fn v -> v * 1.0 end)
      }

    branch = &%GraphProto{name: &1, initializer: [table.(&2, &3)], output: [value(&2)]}

    graph = %GraphProto{
      input: [value("x", [32]), value("flag", [1], 9)],
      output: [value("y")],
      node: [
        node("If", ["flag"], ["b"],
          attribute: [
            %AttributeProto{
              name: "then_branch",
              type: :GRAPH,
              g: branch.("then", "then_w", 0..31)
            },
            %AttributeProto{
              name: "else_branch",
              type: :GRAPH,
              g: branch.("else", "else_w", 31..0//-1)
            }
          ]
        ),
        node("Mul", ["b", "x"], ["y"])
      ]
    }

    model = graph |> write_model() |> Transmuter.load!(backend: @backend)
    assert Enum.sort(Map.keys(model.params)) == ["else_w", "then_w"]
    x = Nx.iota({32}, type: :f32, backend: @backend)

    for {flag, w} <- [{1, x}, {0, Nx.subtract(31, x)}] do
      flag = Nx.tensor([flag], type: :u8, backend: Nx.BinaryBackend)
      assert_all_close(run(model, %{"x" => x}, %{"flag" => flag})["y"], Nx.multiply(w, x))
    end
  end

  # Where broadcasts its inputs. In a traced function, the static scalar is a literal, so
  # the trace broadcasts it, and the program holds no literal of the 8192 elements of x.
  test "a traced node expands its static inputs in the trace" do
    scalar = &%TensorProto{name: "", dims: [], data_type: 1, float_data: [&1]}

    constant =
      &node("Constant", [], [&1],
        attribute: [%AttributeProto{name: "value", type: :TENSOR, t: scalar.(&2)}]
      )

    graph = %GraphProto{
      input: [value("x", [8, 32, 32])],
      output: [value("y")],
      node: [
        constant.("zero", 0.0),
        constant.("low", -100.0),
        node("Greater", ["x", "zero"], ["positive"]),
        node("Where", ["positive", "low", "x"], ["y"])
      ]
    }

    model = graph |> write_model() |> Transmuter.load!(backend: @backend)
    x = Nx.subtract(pattern({8, 32, 32}), 0.25)
    expr = Nx.Defn.debug_expr(&Transmuter.run(model, &1, &2)).(model.params, %{"x" => x})
    {_expr, {sizes, _seen}} = literal_sizes(expr["y"], {[], MapSet.new()})
    assert Enum.max(sizes, fn -> 0 end) <= 1

    assert_all_close(
      run(model, %{"x" => x})["y"],
      Nx.select(Nx.greater(x, 0), -100.0, x)
    )
  end

  # Grounding DINO masks with a static -inf in Where, which the trace makes a :constant of an
  # infinity. The axis of CumSum is a static scalar that the host reads, so the graph has no
  # break.
  test "a traced node takes a static infinity and reads a static scalar on the host" do
    float = &%TensorProto{name: "", dims: [], data_type: 1, float_data: [&1]}
    int = &%TensorProto{name: "", dims: [], data_type: 7, int64_data: [&1]}

    constant =
      &node("Constant", [], [&1],
        attribute: [%AttributeProto{name: "value", type: :TENSOR, t: &2}]
      )

    graph = %GraphProto{
      input: [value("x", [8, 32, 32])],
      output: [value("masked"), value("sum")],
      node: [
        constant.("zero", float.(0.0)),
        constant.("low", %{float.(0.0) | float_data: [], raw_data: <<0, 0, 0x80, 0xFF>>}),
        constant.("axis", int.(2)),
        node("Greater", ["x", "zero"], ["positive"]),
        node("Where", ["positive", "low", "x"], ["masked"]),
        node("CumSum", ["x", "axis"], ["sum"])
      ]
    }

    model = graph |> write_model() |> Transmuter.load!(backend: @backend)
    x = Nx.subtract(pattern({8, 32, 32}), 0.25)
    handler = make_ref()
    :telemetry.attach(handler, [:transmuter, :break, :stop], &__MODULE__.graph_break/4, self())
    outputs = run(model, %{"x" => x})
    :telemetry.detach(handler)
    refute_received :graph_break

    masked = Nx.backend_copy(outputs["masked"], Nx.BinaryBackend)
    expected = Nx.select(Nx.greater(x, 0), Nx.Constants.neg_infinity(:f32), x)

    assert Nx.to_number(Nx.all(Nx.equal(masked, Nx.backend_copy(expected, Nx.BinaryBackend)))) ==
             1

    assert_all_close(outputs["sum"], Nx.cumulative_sum(x, axis: 2))
  end

  defp literal_sizes(t = %Nx.Tensor{data: %Expr{id: id, op: op}}, {sizes, seen}) do
    if MapSet.member?(seen, id) do
      {t, {sizes, seen}}
    else
      sizes = if op == :tensor, do: [Nx.size(t) | sizes], else: sizes
      acc = {sizes, MapSet.put(seen, id)}
      {_args, acc} = Tree.apply_args(t, :all, acc, &literal_sizes/2)
      {t, acc}
    end
  end

  defp literal_sizes(t, acc), do: {t, acc}

  # Each Add reads its input twice, so the expression of x16 is a graph with 16 levels and
  # 2^16 paths. An error that kept it would copy all paths when it leaves the process.
  test "an error in a traced node keeps no traced values" do
    adds = for i <- 0..15, do: node("Add", ["x#{i}", "x#{i}"], ["x#{i + 1}"])

    graph = %GraphProto{
      input: [value("x0", [4])],
      output: [value("y")],
      node: adds ++ [node("Cast", ["x16", "x16"], ["y"], attribute: [int_attribute("to", 1)])]
    }

    model = Transmuter.load!(write_model(graph), backend: @backend)
    inputs = %{"x0" => Nx.iota({4}, type: :f32, backend: @backend)}

    {error, stacktrace} =
      try do
        Transmuter.compile(model, inputs, @compiler)
      rescue
        e -> {e, __STACKTRACE__}
      end

    assert %RuntimeError{message: "Cast " <> _} = error
    assert :erts_debug.flat_size({error, stacktrace}) < 10_000
  end

  test "compute_type converts the half-precision params on the backend" do
    weight = Nx.iota({4, 8}, type: :f16, backend: Nx.BinaryBackend) |> Nx.divide(8)

    initializer = %TensorProto{
      name: "w",
      data_type: 10,
      dims: [4, 8],
      raw_data: Nx.to_binary(weight)
    }

    graph = %GraphProto{
      input: [value("x", [1, 4], 10)],
      output: [value("y")],
      initializer: [initializer],
      node: [node("MatMul", ["x", "w"], ["y"])]
    }

    model = Transmuter.load!(write_model(graph), backend: @backend, compute_type: :f32)
    assert %Nx.Tensor{type: {:f, 32}, data: %backend{}} = model.params["w"]
    assert backend == elem(@backend, 0)

    x = Nx.tensor([[1.0, 2.0, 3.0, 4.0]], type: :f16, backend: @backend)
    %{"y" => y} = Transmuter.run(model, model.params, %{"x" => x})
    assert Nx.type(y) == {:f, 32}
    assert_all_close(y, Nx.dot(Nx.tensor([[1.0, 2.0, 3.0, 4.0]]), Nx.as_type(weight, :f32)))
  end

  # With compute_type :f16, an f32 param takes it too, so the weights of an f32 or q4 export
  # take half of the bytes. The f32 graph input keeps its type (see Transmuter.upcast/2), so the
  # MatMul gives f32.
  test "compute_type :f16 converts the f32 params on the backend" do
    weight = Nx.iota({4, 8}, type: :f32, backend: Nx.BinaryBackend) |> Nx.divide(8)

    initializer = %TensorProto{
      name: "w",
      data_type: 1,
      dims: [4, 8],
      raw_data: Nx.to_binary(weight)
    }

    graph = %GraphProto{
      input: [value("x", [1, 4], 1)],
      output: [value("y")],
      initializer: [initializer],
      node: [node("MatMul", ["x", "w"], ["y"])]
    }

    model = Transmuter.load!(write_model(graph), backend: @backend, compute_type: :f16)
    assert %Nx.Tensor{type: {:f, 16}} = model.params["w"]

    x = Nx.tensor([[1.0, 2.0, 3.0, 4.0]], backend: @backend)
    %{"y" => y} = Transmuter.run(model, model.params, %{"x" => x})
    assert Nx.type(y) == {:f, 32}
    assert_all_close(y, Nx.dot(Nx.tensor([[1.0, 2.0, 3.0, 4.0]]), weight))
  end

  # A large value that a traced function folds from static values is known, but the device
  # builds it. A long Loop that carries it runs as a while loop and does not unroll.
  test "a long Loop over a large folded value runs as a while loop" do
    int64 = &%TensorProto{name: &1, data_type: 7, dims: &2, raw_data: <<&3::64-signed-native>>}

    body = %GraphProto{
      name: "body",
      input: [value("i", [], 7), value("cond_in", [], 9), value("acc", [8192])],
      output: [value("cond_out", [], 9), value("acc_out", [8192])],
      node: [
        node("Identity", ["cond_in"], ["cond_out"]),
        node("Mul", ["acc", "acc"], ["square"]),
        node("Add", ["square", "acc"], ["acc_out"])
      ]
    }

    graph = %GraphProto{
      input: [value("x", [4])],
      output: [value("y")],
      initializer: [int64.("size", [1], 8192), int64.("trips", [], 64)],
      node: [
        node("ConstantOfShape", ["size"], ["zeros"]),
        node("Loop", ["trips", "", "zeros"], ["acc"],
          attribute: [%AttributeProto{name: "body", type: :GRAPH, g: body}]
        ),
        node("ReduceSum", ["acc"], ["total"], attribute: [int_attribute("keepdims", 0)]),
        node("Add", ["x", "total"], ["y"])
      ]
    }

    model = Transmuter.load!(write_model(graph), backend: @backend)
    x = Nx.iota({4}, type: :f32, backend: @backend)
    expr = Nx.Defn.debug_expr(&Transmuter.run(model, &1, &2)).(model.params, %{"x" => x})
    assert inspect(expr, limit: :infinity) =~ "while"
    assert_all_close(Transmuter.compile(model, %{"x" => x}, @compiler).(%{"x" => x})["y"], x)
  end

  # EyeLike builds its output from Nx.iota and reads only the shape of its input.
  test "an eager run builds the constants of an operator on the backend of the model" do
    graph = %GraphProto{
      input: [value("x", [3, 3])],
      output: [value("y")],
      node: [node("EyeLike", ["x"], ["y"])]
    }

    model = Transmuter.load!(write_model(graph), backend: @backend)
    x = Nx.iota({3, 3}, type: :f32, backend: @backend)
    %{"y" => y} = Transmuter.run(model, model.params, %{"x" => x})
    assert %Nx.Tensor{data: %backend{}} = y
    assert backend == elem(@backend, 0)
    assert_all_close(y, Nx.eye(3))
  end

  defp node(op_type, input, output, opts \\ []) do
    struct!(
      %NodeProto{op_type: op_type, name: String.downcase(op_type), input: input, output: output},
      opts
    )
  end

  defp int_attribute(name, value), do: %AttributeProto{name: name, type: :INT, i: value}

  defp value(name, dims \\ nil, elem_type \\ 1) do
    shape =
      dims &&
        %TensorShapeProto{
          dim: Enum.map(dims, &%TensorShapeProto.Dimension{value: {:dim_value, &1}})
        }

    type = %TypeProto{
      value: {:tensor_type, %TypeProto.Tensor{elem_type: elem_type, shape: shape}}
    }

    %ValueInfoProto{name: name, type: type}
  end

  defp write_model(graph) do
    model = %ModelProto{
      ir_version: 10,
      opset_import: [%OperatorSetIdProto{domain: "", version: 17}],
      graph: %{graph | name: "g"}
    }

    path = Path.join(System.tmp_dir!(), "transmuter_#{System.unique_integer([:positive])}.onnx")
    {iodata, _size} = Protox.encode!(model)
    File.write!(path, iodata)
    path
  end

  defp load(repo, file, opts \\ []) do
    Transmuter.load!({:hf, repo, file}, [backend: @backend] ++ opts)
  end

  defp run(model, inputs, static_inputs \\ %{}) do
    Transmuter.compile(model, inputs, [static_inputs: static_inputs] ++ @compiler).(inputs)
  end

  # sin(i * 0.01) * 0.5, the same pattern that test/support/model_references.py feeds to ORT.
  defp pattern(shape) do
    {Tuple.product(shape)}
    |> Nx.iota(type: :f32, backend: @backend)
    |> Nx.multiply(0.01)
    |> Nx.sin()
    |> Nx.multiply(0.5)
    |> Nx.reshape(shape)
  end

  defp assert_all_close(tensor, expected) do
    expected = Nx.tensor(expected)
    tensor = Nx.backend_copy(tensor, Nx.BinaryBackend)

    assert Nx.to_number(Nx.all_close(tensor, expected, atol: 1.0e-4, rtol: 1.0e-4)) == 1,
           "expected #{inspect(Nx.to_list(expected))}, got #{inspect(Nx.to_list(tensor))}"
  end
end

defmodule TransmuterTest.EXLACacheTest do
  # The cache of EXLA is global, so other tests must not compile at the same time.
  use ExUnit.Case, async: false

  import Transmuter.TestBackend, only: [module_needs: 1]

  module_needs(:exla)

  # The host client runs each call to its end, also with async: true, so generation does not
  # pipeline its steps there.
  test "a call on the EXLA host client does not return before its computation ends" do
    refute Transmuter.async_runs?({EXLA.Backend, client: :host})
  end

  test "EXLA keeps no compiled segment after the process that compiled it exits" do
    backend = Transmuter.TestBackend.backend()

    model =
      Transmuter.load!(Path.expand("fixtures/ops/Cosh/model.onnx", __DIR__), backend: backend)

    input = %{"x" => Nx.iota({3, 5}, type: :f32, backend: backend)}
    before = :ets.info(EXLA.Defn.LockedCache, :size)

    Task.async(fn -> Transmuter.compile(model, input, Transmuter.TestBackend.compiler_opts()) end)
    |> Task.await()

    assert :ets.info(EXLA.Defn.LockedCache, :size) == before
  end

  @tag :tmp_dir
  test "each segment gets its own EXLA disk cache file, which a later compile loads", %{
    tmp_dir: dir
  } do
    backend = Transmuter.TestBackend.backend()
    opts = [cache: Path.join(dir, "model")] ++ Transmuter.TestBackend.compiler_opts()
    id = make_ref()
    :telemetry.attach(id, [:transmuter, :segment, :compile, :stop], &__MODULE__.forward/4, self())
    on_exit(fn -> :telemetry.detach(id) end)

    # Cosh compiles one segment, and the Range break of the other model two segments.
    runs =
      for {name, x} <- [
            Cosh: Nx.iota({3, 5}),
            Break_Range_long_tail: Nx.tensor([3, 1, 1, 1, 1, 1])
          ] do
        model =
          Transmuter.load!(Path.expand("fixtures/ops/#{name}/model.onnx", __DIR__),
            backend: backend
          )

        inputs = %{"x" => Nx.as_type(x, :f32) |> Nx.backend_transfer(backend)}
        fn -> Nx.to_list(Transmuter.compile(model, inputs, opts).(inputs)["y"]) end
      end

    expected = Enum.map(runs, & &1.())
    files = Path.wildcard(Path.join(dir, "model-*"))
    assert length(files) == 3
    assert disk_cache() == [:miss, :miss, :miss]

    old = {{2000, 1, 1}, {0, 0, 0}}
    Enum.each(files, &File.touch!(&1, old))

    log =
      ExUnit.CaptureLog.capture_log(fn ->
        assert Enum.map(runs, & &1.()) == expected
      end)

    refute log =~ "does not match"
    assert Enum.map(files, &File.stat!(&1).mtime) == List.duplicate(old, 3)
    assert disk_cache() == [:hit, :hit, :hit]
  end

  def forward(_event, _measurements, metadata, pid) do
    if self() == pid, do: send(pid, {:disk_cache, metadata.disk_cache})
  end

  defp disk_cache do
    receive do
      {:disk_cache, value} -> [value | disk_cache()]
    after
      0 -> []
    end
  end
end
