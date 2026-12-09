defmodule Transmuter.OpsTest do
  use ExUnit.Case, async: true

  alias Transmuter.Ops.Transformer

  # Each fixture is one small ONNX graph around one operator variant, with reference
  # outputs from ONNX Runtime (graph optimizations off) or from the ONNX reference
  # evaluator. test/support/make_op_fixtures.py writes them, so these tests need no Python.
  @fixtures Path.expand("../fixtures/ops", __DIR__)

  @backend Transmuter.TestBackend.backend()
  @compiler Transmuter.TestBackend.compiler_opts()

  for dir <- @fixtures |> Path.join("*") |> Path.wildcard() |> Enum.sort() do
    @dir dir
    test Path.basename(dir) do
      assert_matches_reference(@dir)
    end
  end

  # GroupQueryAttention writes only the new rows of each sequence, and the rows of the past
  # after the valid rows keep their values (see write_cache/4 in Transmuter.Ops.Transformer).
  # No query reads them, so values of 1.0e4 there give the output and the valid rows of the
  # present that zeros give. A change that starts to read these rows fails here.
  test "GroupQueryAttention does not read the past rows after the valid rows" do
    for name <- [
          "GroupQueryAttention_static_cache_decode",
          "GroupQueryAttention_static_cache_prefill"
        ] do
      dir = Path.join(@fixtures, name)
      meta = dir |> Path.join("meta.json") |> File.read!() |> JSON.decode!()

      model =
        Transmuter.load!(Path.join(dir, meta["onnx_path"]), backend: @backend, compute_type: :f32)

      specs = Map.new(meta["inputs"], &{&1["name"], &1})
      static = %{"total" => read(dir, specs["total"], Nx.BinaryBackend)}

      inputs =
        Map.new(Map.delete(specs, "total"), fn {name, spec} ->
          {name, read(dir, spec, Nx.BinaryBackend)}
        end)

      s = Nx.axis_size(inputs["q"], 1)
      valid = for length <- Nx.to_flat_list(inputs["seqlens"]), do: length + 1 - s

      garbage = fn past ->
        {b, heads, rows, head} = Nx.shape(past)
        row = Nx.iota({1, 1, rows, 1}, axis: 2)
        after_valid = Nx.greater_equal(row, Nx.reshape(Nx.tensor(valid), {b, 1, 1, 1}))
        Nx.select(Nx.broadcast(after_valid, {b, heads, rows, head}), 1.0e4, past)
      end

      run = fn inputs ->
        inputs = Map.new(inputs, fn {name, t} -> {name, Nx.backend_transfer(t, @backend)} end)
        compiled = Transmuter.compile(model, inputs, [static_inputs: static] ++ @compiler)

        Map.new(compiled.(inputs), fn {name, t} ->
          {name, Nx.backend_transfer(t, Nx.BinaryBackend)}
        end)
      end

      clean = run.(inputs)
      dirty = run.(%{inputs | "pk" => garbage.(inputs["pk"]), "pv" => garbage.(inputs["pv"])})
      assert_same("#{name} y", dirty["y"], clean["y"], 1.0e-6)

      for name <- ["present_k", "present_v"], {length, row} <- Enum.with_index(valid) do
        rows = &Nx.slice_along_axis(&1[name][row], 0, length + s, axis: 1)
        assert_same("#{name} of row #{row}", rows.(dirty), rows.(clean), 0.0)
      end
    end
  end

  # A packed MatMulNBits weight holds its scales and zero points. Transmuter.EMLX.move gives
  # the node the packed weight as "B:packed", blanks its scales and zero points, and drops B,
  # the scales (a param) and the zero points (a static value) when no other node reads them.
  # A second move leaves the model as it is. The CPU device dequantizes the weight, so the
  # test runs where EMLX runs.
  if Code.ensure_loaded?(Transmuter.EMLX) do
    test "Transmuter.EMLX.move drops the scales and zero points that only packed weights read" do
      model = Transmuter.load!(Path.join(@fixtures, "MatMulNBits_b4_bs256_packed/model.onnx"))
      [node] = model.nodes
      assert {node.input, Map.has_key?(model.static, "zp")} == {["A", "B", "scales", "zp"], true}

      moved = Transmuter.EMLX.move(model, device: :cpu)
      assert hd(moved.nodes).input == ["A", "B:packed", "", ""]
      assert Map.keys(moved.params) == ["B:packed"]
      refute Map.has_key?(moved.static, "zp")
      assert moved.backend == {EMLX.Backend, device: :cpu}
      assert Nx.shape(moved.params["B:packed"]) == {40, 512}

      again = Transmuter.EMLX.move(moved, device: :cpu)
      assert {again.nodes, Map.keys(again.params)} == {moved.nodes, Map.keys(moved.params)}

      # The same B in an external file, as read!/2 defers it with a backend, packs the same.
      dir =
        Path.join(System.tmp_dir!(), "transmuter-deferred-#{System.unique_integer([:positive])}")

      File.mkdir_p!(dir)
      File.write!(Path.join(dir, "data"), Nx.to_binary(model.params["B"]))

      proto = %Transmuter.Onnx.TensorProto{
        name: "B",
        dims: [40, 2, 128],
        data_type: 2,
        data_location: :EXTERNAL,
        external_data: [%Transmuter.Onnx.StringStringEntryProto{key: "location", value: "data"}]
      }

      deferred = %{
        model
        | params: %{
            model.params
            | "B" => Transmuter.DeferredTensor.new(proto, Path.join(dir, "model.onnx"))
          }
      }

      from_file = Transmuter.EMLX.move(deferred, device: :cpu)
      assert hd(from_file.nodes).input == ["A", "B:packed", "", ""]
      assert Nx.to_list(from_file.params["B:packed"]) == Nx.to_list(moved.params["B:packed"])

      # Identity nodes read B and the scales, as GatherBlockQuantized reads those of tied
      # embeddings. They keep the raw values. The device of the tests packs the weight, and
      # the compiled graph gives Y and the raw values.
      readers =
        for name <- ["B", "scales"],
            do: %{
              node
              | op_type: "Identity",
                domain: "",
                input: [name],
                output: [name <> "_copy"]
            }

      shared = %{model | nodes: [node | readers], outputs: ["Y", "B_copy", "scales_copy"]}
      kept = Transmuter.EMLX.move(shared, device: :cpu)
      assert hd(kept.nodes).input == ["A", "B:packed", "", ""]
      assert Enum.sort(Map.keys(kept.params)) == ["B", "B:packed", "scales"]
      assert Nx.shape(kept.params["B"]) == {40, 2, 128}

      if Transmuter.TestBackend.compiler() == EMLX do
        {EMLX.Backend, device_opts} = @backend
        packed = Transmuter.EMLX.move(shared, device_opts)
        a = Nx.iota({1, 512}, type: :f32, backend: @backend) |> Nx.divide(512)
        run = Transmuter.compile(packed, %{"A" => a}, @compiler)
        out = run.(%{"A" => a})
        assert Nx.shape(out["Y"]) == {1, 40}
        assert Nx.to_list(out["B_copy"]) == Nx.to_list(model.params["B"])
        assert Nx.to_list(out["scales_copy"]) == Nx.to_list(model.params["scales"])
      end
    end
  end

  # EMLX.Backend alone puts tensors on the CPU, but the EMLX compiler runs on
  # EMLX.default_device/0. So a backend without a :device moves the params to the device of
  # the compiler, and the packed weight there runs in the compiled graph. A :device that the
  # caller gives stays.
  if Transmuter.TestBackend.compiler() == EMLX do
    test "an EMLX backend without a device moves the params to the device of the compiler" do
      path = Path.join(@fixtures, "MatMulNBits_b4_bs256_packed/model.onnx")
      device = fn model -> model.params["B:packed"] |> EMLX.Backend.from_nx() |> elem(0) end

      model = Transmuter.load!(path, backend: EMLX.Backend)
      assert model.backend == {EMLX.Backend, device: EMLX.default_device()}
      assert device.(model) == EMLX.default_device()

      a = Nx.iota({1, 512}, type: :f32, backend: model.backend) |> Nx.divide(512)
      out = Transmuter.compile(model, %{"A" => a}, compiler: EMLX).(%{"A" => a})
      assert Nx.shape(out["Y"]) == {1, 40}

      cpu = Transmuter.load!(path, backend: {EMLX.Backend, device: :cpu})
      assert cpu.backend == {EMLX.Backend, device: :cpu}
      assert device.(cpu) == :cpu
    end
  end

  # A move gives a MatMulNBits node its {N, K} weight once, on the device, in place of the
  # unpacking in the graph. The cases: 4-bit with packed zero points (the fixture), 4-bit
  # without zero points (the default zero point), 8-bit with zero points, and f16 scales with
  # compute_type :f32, each from the same fixture in memory. The last case dequantizes in f32,
  # as the graph does after read!/2 upcasts the scales, and not in f16. On EXLA the weight is
  # the dequantize of the graph, so the outputs are equal to the bit. On EMLX the weight is an
  # MLX quantized tensor, or MLX's dequantize `q * scale + bias` with the bias `-zero * scale`
  # on the CPU, so the last bits differ.
  test "a moved MatMulNBits gives the outputs of the dequantize in the graph" do
    model = Transmuter.load!(Path.join(@fixtures, "MatMulNBits_b4_bs256_packed/model.onnx"))
    [node] = model.nodes
    key = Nx.Random.key(3)
    {a, key} = Nx.Random.normal(key, shape: {2, 3, 512})
    {b8, key} = Nx.Random.randint(key, 0, 256, shape: {40, 2, 256})
    {zp8, _key} = Nx.Random.randint(key, 0, 256, shape: {80})
    {b8, zp8} = {Nx.as_type(b8, :u8), Nx.as_type(zp8, :u8)}
    bits8 = Enum.map(node.attribute, fn a -> if a.name == "bits", do: %{a | i: 8}, else: a end)

    cases = [
      {"4-bit with zero points", model},
      {"4-bit without zero points",
       %{
         model
         | nodes: [%{node | input: ["A", "B", "scales", ""]}],
           static: Map.delete(model.static, "zp")
       }},
      {"8-bit with zero points",
       %{
         model
         | nodes: [%{node | attribute: bits8}],
           params: %{model.params | "B" => b8},
           static: %{model.static | "zp" => zp8}
       }},
      {"f16 scales in f32",
       %{
         model
         | params: %{model.params | "scales" => Nx.as_type(model.params["scales"], :f16)},
           compute_type: :f32
       }}
    ]

    inputs = %{"A" => Nx.backend_transfer(a, @backend)}
    {backend, _opts} = @backend

    for {name, model} <- cases do
      params =
        Map.new(model.params, fn {k, t} ->
          {k, t |> Nx.backend_transfer(@backend) |> Transmuter.upcast(model.compute_type)}
        end)

      in_graph = %{model | params: params, backend: @backend}
      moved = Transmuter.move(model, @backend)
      assert hd(moved.nodes).input == ["A", "B:packed", "", ""], name
      assert Map.keys(moved.params) == ["B:packed"], name
      weight = moved.params["B:packed"]
      assert Nx.shape(weight) == {40, 512}, name
      assert %Nx.Tensor{data: %{__struct__: ^backend}} = weight, name

      [expected, got] =
        for m <- [in_graph, moved] do
          Transmuter.compile(m, inputs, @compiler).(inputs)["Y"] |> Nx.backend_transfer()
        end

      if Transmuter.TestBackend.compiler() == EXLA do
        assert Nx.type(weight) == {:f, 32}, name
        assert Nx.to_binary(got) == Nx.to_binary(expected), name
      else
        assert Nx.to_number(Nx.all_close(got, expected, atol: 1.0e-4)) == 1, name
      end
    end
  end

  # With compute_type :f16, a move gives a MatMulNBits node with f32 scales an f16 weight, with
  # half of the bytes. It dequantizes in f16, as for the f16 scales of a q4f16 export. On the
  # EMLX GPU, the weight stays an MLX quantized tensor.
  test "a moved MatMulNBits weight takes the compute_type, also with f32 scales" do
    model = Transmuter.load!(Path.join(@fixtures, "MatMulNBits_b4_bs256_packed/model.onnx"))

    q4f16 = %{
      model
      | params: %{model.params | "scales" => Nx.as_type(model.params["scales"], :f16)}
    }

    if @backend != {EMLX.Backend, device: :gpu} do
      [f32, f16, expected] =
        for m <- [model, %{model | compute_type: :f16}, q4f16],
            do: Transmuter.move(m, @backend).params["B:packed"]

      assert {Nx.type(f32), Nx.type(f16)} == {{:f, 32}, {:f, 16}}
      assert Nx.to_binary(f16) == Nx.to_binary(expected)
    end
  end

  # A move takes the device bytes of the params from their shapes, before it reads the file.
  # On a device whose allocator reports a limit, such as EXLA CUDA, params that do not fit
  # raise at once. An allocator that is full waits 10 s for memory on each allocation, so the
  # f32 load of SmolLM3-3B on 12 GB made one allocation every 10 s for minutes. Other devices
  # report no limit, and this test has nothing to check there.
  test "a move raises at once when the params do not fit the limit of the device" do
    with {live, limit} when is_integer(limit) <-
           Transmuter.device_memory(Transmuter.TestBackend.backend()) do
      size = div(limit - live, 4) + 1
      param = %Transmuter.DeferredTensor{shape: {size}, type: {:f, 32}}
      model = %{nodes: [], params: %{"w" => param}, static: %{}, outputs: [], backend: nil}

      assert_raise ArgumentError, ~r/the model does not fit the device/, fn ->
        Transmuter.move(model, @backend)
      end
    end
  end

  # ONNX allows external data without a length, which goes to the end of the file. With a
  # backend, the loader defers the tensor and knows its shape and type before it reads it.
  test "an external tensor without a length reads to the end of the file" do
    dir =
      Path.join(System.tmp_dir!(), "transmuter-external-#{System.unique_integer([:positive])}")

    File.mkdir_p!(dir)
    File.write!(Path.join(dir, "data"), <<0::32, 1.5::float-32-little, 2.5::float-32-little>>)

    proto = %Transmuter.Onnx.TensorProto{
      name: "w",
      dims: [2],
      data_type: 1,
      data_location: :EXTERNAL,
      external_data: [
        %Transmuter.Onnx.StringStringEntryProto{key: "location", value: "data"},
        %Transmuter.Onnx.StringStringEntryProto{key: "offset", value: "4"}
      ]
    }

    assert Nx.to_list(Transmuter.Ops.tensor(proto, Path.join(dir, "model.onnx"))) == [1.5, 2.5]
    assert Transmuter.Ops.tensor_shape_type(proto) == {{2}, {:f, 32}}
  end

  # Expand follows the numpy broadcast of ONNX: a dimension takes the target when it is 1 or
  # equal to it, and the target can add axes in front. Other dimensions raise, also in the
  # shape-only trace of debug_expr that Generation runs at load, and also for an empty tensor.
  # The causal mask of the onnxruntime-genai export of DeepSeek-R1-Distill-Qwen expands a
  # [seq, seq] triangle to [seq, past + seq], which got [seq, seq] back without a raise.
  test "Expand broadcasts dimensions of 1 and equal ones, and raises on others" do
    expand = fn x, target ->
      node = %Transmuter.Onnx.NodeProto{op_type: "Expand", input: ["x", "shape"], output: ["y"]}
      shape = Nx.tensor(target, type: :s64, backend: Nx.BinaryBackend)
      ctx = %{opset: 17, compute_type: nil, key: nil, backend: Nx.BinaryBackend}
      Transmuter.run_nodes([node], %{"x" => x, "shape" => shape}, ctx)["y"]
    end

    x = Nx.iota({2, 1}, backend: Nx.BinaryBackend)
    assert Nx.shape(expand.(x, [3, 2, 4])) == {3, 2, 4}
    assert Nx.shape(expand.(x, [2, 1])) == {2, 1}
    assert Nx.shape(expand.(x, [1, 1])) == {2, 1}
    assert Nx.to_list(expand.(x, [2, 3])) == [[0, 0, 0], [1, 1, 1]]

    # The graph run gives the error of a node with its op type and its input shapes.
    assert_raise RuntimeError, ~r/cannot broadcast the shape \{2, 1\} to \{3, 4\}/, fn ->
      expand.(x, [3, 4])
    end

    assert_raise RuntimeError, ~r/cannot broadcast the shape \{2, 2\} to \{2, 3\}/, fn ->
      Nx.Defn.debug_expr(&expand.(&1, [2, 3])).(Nx.template({2, 2}, :f32))
    end

    empty = Transmuter.Ops.empty({0, 1}, :f32)
    assert expand.(empty, [0, 3]) == Transmuter.Ops.empty({0, 3}, :f32)

    assert_raise RuntimeError, ~r/cannot broadcast the shape \{0, 1\} to \{2, 3\}/, fn ->
      expand.(empty, [2, 3])
    end
  end

  # An export that a tool renamed, such as decoder_model_merged.onnx of Xenova/falcon-rw-1b,
  # keeps the location of its old name, model.onnx_data, while the Hub has its data in
  # decoder_model_merged.onnx_data. The tensor reads the file of the Hub convention, the model
  # file name with "_data" after it. A location that exists wins over that file.
  test "an external tensor whose location does not exist reads the data file of its model file" do
    dir =
      Path.join(System.tmp_dir!(), "transmuter-renamed-#{System.unique_integer([:positive])}")

    File.mkdir_p!(dir)

    File.write!(
      Path.join(dir, "decoder.onnx_data"),
      <<1.5::float-32-little, 2.5::float-32-little>>
    )

    proto = %Transmuter.Onnx.TensorProto{
      name: "w",
      dims: [2],
      data_type: 1,
      data_location: :EXTERNAL,
      external_data: [
        %Transmuter.Onnx.StringStringEntryProto{key: "location", value: "model.onnx_data"}
      ]
    }

    file = Path.join(dir, "decoder.onnx")
    assert Nx.to_list(Transmuter.Ops.tensor(proto, file)) == [1.5, 2.5]

    File.write!(Path.join(dir, "model.onnx_data"), <<3.5::float-32-little, 4.5::float-32-little>>)
    assert Nx.to_list(Transmuter.Ops.tensor(proto, file)) == [3.5, 4.5]
  end

  # A budget of 5 rows of scores gives 3 chunks of 5 rows. The 13 query rows then run as
  # the chunks at rows 0, 5 and 8. The float mask has a row for each query, the hidden keys
  # are the same for all queries, and the causal mask hides the keys after each query. Two
  # query heads share each key head. v is f16, so the chunks and the output buffer must
  # take the type of the probabilities, f32, as the values of all rows at once do.
  test "the attention core in chunks of query rows gives the values of all rows at once" do
    {b, heads, kv_heads, s, t, head_size} = {2, 4, 2, 13, 17, 8}
    key = Nx.Random.key(1)
    {q, key} = Nx.Random.normal(key, shape: {b, heads, s, head_size})
    {k, key} = Nx.Random.normal(key, shape: {b, kv_heads, t, head_size})
    {v, key} = Nx.Random.normal(key, shape: {b, kv_heads, t, head_size}, type: :f16)
    {bias, _key} = Nx.Random.normal(key, shape: {1, 1, s, t})
    lengths = Nx.reshape(Nx.tensor([17, 11]), {b, 1, 1, 1})
    hidden = Nx.greater_equal(Nx.iota({b, 1, 1, t}, axis: 3), lengths)
    opts = %{scale: 0.3, softcap: 0.0, bias: bias, hidden: hidden, causal: true}
    budget = b * heads * t * 4 * 5
    attend = &Transformer.attend_rows(q, k, v, opts, &1)
    assert attend.(budget) == attend.(2 ** 40)

    jit = fn budget ->
      Nx.Defn.jit_apply(
        &Transformer.attend_rows(&1, &2, &3, %{opts | bias: &4, hidden: &5}, budget),
        Enum.map([q, k, v, bias, hidden], &Nx.backend_transfer(&1, @backend)),
        @compiler
      )
    end

    assert Nx.to_number(Nx.all_close(jit.(budget), jit.(2 ** 40), atol: 1.0e-5)) == 1
  end

  # An f16 cache stays f16 in the Nx core: the dots run in f16, and the scores, the masks and
  # the softmax in f32. On the shapes of GroupQueryAttention, two query heads for each key head
  # and a hidden mask of the valid rows of each sequence, with one and five query rows and a
  # float bias, the f16 core gives the f32 core within 3e-3. On the shapes of Qwen3-0.6B, the
  # f16 core gave at most 2.3e-3, and the f32 core of f16 inputs at most 1.9e-3. With q and k 60
  # times larger and a head size of 64, the unscaled q · k passes 65504, the largest f16 value,
  # and the scaled scores do not, so the scale must come before the dot.
  test "the attention core of an f16 cache gives the values of the f32 core within 3e-3" do
    key = Nx.Random.key(3)
    {b, heads, kv_heads, t} = {2, 4, 2, 40}

    for {s, head_size, size, scale} <- [{1, 16, 1, 0.25}, {5, 16, 1, 0.25}, {1, 64, 60, 6.0e-5}] do
      {q, key} = Nx.Random.normal(key, shape: {b, heads, s, head_size})
      {k, key} = Nx.Random.normal(key, shape: {b, kv_heads, t, head_size})
      {v, key} = Nx.Random.normal(key, shape: {b, kv_heads, t, head_size})
      {q, k} = {Nx.multiply(q, size), Nx.multiply(k, size)}
      grouped = Nx.reshape(q, {b, kv_heads, div(heads, kv_heads) * s, head_size})
      largest = Nx.dot(grouped, [3], [0, 1], k, [3], [0, 1]) |> Nx.abs() |> Nx.reduce_max()
      assert Nx.to_number(largest) > 65_504 == size > 1
      {bias, _key} = Nx.Random.normal(key, shape: {1, 1, s, t})
      lengths = Nx.reshape(Nx.tensor([40, 23]), {b, 1, 1, 1})
      hidden = Nx.greater_equal(Nx.iota({b, 1, 1, t}, axis: 3), lengths)
      opts = %{scale: scale, softcap: 0.0, bias: bias, hidden: hidden, causal: false}
      expected = Transformer.attend_rows(q, k, v, opts, 2 ** 40)

      got =
        Nx.Defn.jit_apply(
          &Transformer.attend_rows(&1, &2, &3, %{opts | bias: &4, hidden: &5}, 2 ** 40),
          Enum.map([q, k, v], &(&1 |> Nx.as_type(:f16) |> Nx.backend_transfer(@backend))) ++
            Enum.map([Nx.as_type(bias, :f16), hidden], &Nx.backend_transfer(&1, @backend)),
          @compiler
        )

      assert Nx.type(got) == {:f, 16}
      got = got |> Nx.backend_transfer(Nx.BinaryBackend) |> Nx.as_type(:f32)
      diff = Nx.subtract(got, expected) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
      assert diff < 3.0e-3, "#{s} query rows, q and k times #{size}: #{diff}"
    end
  end

  # GroupQueryAttention gives its causal mask inside the live keys of each row as a float bias,
  # so a prompt of any width runs on one bias and the key lengths (on CUDA, the fused attention
  # of cuDNN). One new token has no bias, because the lengths hide the keys after it. One token
  # and prompts of 16, 64 and 512 tokens after pasts of mixed lengths give the attention of an
  # explicit mask in f32 within the tolerance of an f16 core. The backend under test makes the
  # random inputs, because Nx.Random on Nx.BinaryBackend took most of the time of the test.
  test "GroupQueryAttention prompts after pasts of mixed lengths give the attention of an explicit mask" do
    {heads, kv_heads, head_size, capacity} = {4, 2, 64, 640}
    int = &%Transmuter.Onnx.AttributeProto{name: &1, type: :INT, i: &2}

    node = %Transmuter.Onnx.NodeProto{
      op_type: "GroupQueryAttention",
      domain: "com.microsoft",
      input: ~w(q k v past_k past_v seqlens_k total),
      output: ~w(y present_k present_v),
      attribute: [int.("num_heads", heads), int.("kv_num_heads", kv_heads)]
    }

    for s <- [1, 16, 64, 512] do
      lengths = Enum.map([0, 61, 128], &(&1 + s))
      b = length(lengths)

      random = fn key ->
        {q, key} = Nx.Random.normal(key, shape: {b, s, heads * head_size}, type: :f16)
        {k, key} = Nx.Random.normal(key, shape: {b, s, kv_heads * head_size}, type: :f16)
        {v, key} = Nx.Random.normal(key, shape: {b, s, kv_heads * head_size}, type: :f16)

        {past_k, key} =
          Nx.Random.normal(key, shape: {b, kv_heads, capacity, head_size}, type: :f16)

        {past_v, _key} =
          Nx.Random.normal(key, shape: {b, kv_heads, capacity, head_size}, type: :f16)

        {q, k, v, past_k, past_v}
      end

      key = Nx.backend_transfer(Nx.Random.key(s), @backend)
      {q, k, v, past_k, past_v} = Nx.Defn.jit_apply(random, [key], @compiler)
      seqlens_k = Nx.tensor(Enum.map(lengths, &(&1 - 1)), type: :s32, backend: @backend)
      total = Nx.tensor(capacity, type: :s32, backend: Nx.BinaryBackend)

      {y, present_k, present_v} =
        Nx.Defn.jit_apply(
          &List.to_tuple(Transformer.apply(node, [&1, &2, &3, &4, &5, &6, total], 21)),
          [q, k, v, past_k, past_v, seqlens_k],
          @compiler
        )

      # Query i of a row sees the keys up to length - s + i, its position.
      expected =
        Nx.Defn.jit_apply(
          fn q, present_k, present_v ->
            q =
              q
              |> Nx.reshape({b, s, kv_heads, 2, head_size})
              |> Nx.transpose(axes: [0, 2, 3, 1, 4])

            q = q |> Nx.reshape({b, kv_heads, 2 * s, head_size}) |> Nx.as_type(:f32)
            scores = Nx.dot(q, [3], [0, 1], Nx.as_type(present_k, :f32), [3], [0, 1])

            scores =
              scores
              |> Nx.divide(:math.sqrt(head_size))
              |> Nx.reshape({b, kv_heads, 2, s, capacity})

            position =
              Nx.add(
                Nx.reshape(Nx.tensor(lengths), {b, 1, 1, 1, 1}),
                Nx.iota({1, 1, 1, s, 1}, axis: 3) |> Nx.subtract(s)
              )

            visible = Nx.less_equal(Nx.iota({1, 1, 1, 1, capacity}, axis: 4), position)

            scores =
              Nx.select(
                Nx.broadcast(visible, Nx.shape(scores)),
                scores,
                Nx.Constants.min_finite(:f32)
              )

            probs = Nx.exp(Nx.subtract(scores, Nx.reduce_max(scores, axes: [4], keep_axes: true)))
            probs = Nx.divide(probs, Nx.sum(probs, axes: [4], keep_axes: true))
            probs = Nx.reshape(probs, {b, kv_heads, 2 * s, capacity})
            out = Nx.dot(probs, [3], [0, 1], Nx.as_type(present_v, :f32), [2], [0, 1])

            out
            |> Nx.reshape({b, kv_heads, 2, s, head_size})
            |> Nx.transpose(axes: [0, 3, 1, 2, 4])
          end,
          [q, present_k, present_v],
          @compiler
        )

      diff =
        y
        |> Nx.as_type(:f32)
        |> Nx.reshape({b, s, kv_heads, 2, head_size})
        |> Nx.subtract(expected)
        |> Nx.abs()
        |> Nx.reduce_max()
        |> Nx.to_number()

      assert diff < 3.0e-3, "#{s} query rows: #{diff}"
    end
  end

  # A ragged step of GroupQueryAttention (domain transmuter, see Transmuter.Generation) has one
  # sequence of a token for each of 3 rows and a chunk of 8 tokens of row 1, with a random
  # bias for each row and each token of the sequence. The token of each other row gives the
  # output and the present of a step of one token of the rows, with the bias of its own row and
  # token, and the chunk gives those of a step of its row alone, with the bias of row 1 and
  # the chunk tokens.
  test "a ragged GroupQueryAttention step gives the outputs of its rows and its chunk apart" do
    {heads, kv_heads, head_size, capacity} = {4, 2, 16, 64}
    {pasts, row, chunk} = {[5, 10, 20], 1, 8}
    {rows, s} = {length(pasts), length(pasts) + chunk}
    int = &%Transmuter.Onnx.AttributeProto{name: &1, type: :INT, i: &2}
    total = Nx.tensor(capacity, type: :s32, backend: Nx.BinaryBackend)

    node = %Transmuter.Onnx.NodeProto{
      op_type: "GroupQueryAttention",
      domain: "com.microsoft",
      input: ~w(q k v past_k past_v seqlens_k total cos sin positions bias),
      output: ~w(y present_k present_v),
      attribute: [int.("num_heads", heads), int.("kv_num_heads", kv_heads)]
    }

    key = Nx.Random.key(3)
    {q, key} = Nx.Random.normal(key, shape: {1, s, heads * head_size})
    {k, key} = Nx.Random.normal(key, shape: {1, s, kv_heads * head_size})
    {v, key} = Nx.Random.normal(key, shape: {1, s, kv_heads * head_size})
    {past_k, key} = Nx.Random.normal(key, shape: {rows, kv_heads, capacity, head_size})
    {past_v, key} = Nx.Random.normal(key, shape: {rows, kv_heads, capacity, head_size})
    {bias, _key} = Nx.Random.normal(key, shape: {rows, 1, s, capacity})

    chunk_row = Nx.tensor([row], type: :s64)

    run = fn node, q, k, v, past_k, past_v, seqlens, bias ->
      Nx.Defn.jit_apply(
        fn q, k, v, past_k, past_v, seqlens, bias, chunk_row ->
          inputs = [q, k, v, past_k, past_v, seqlens, total, nil, nil, nil, bias]
          inputs = if node.domain == "transmuter", do: inputs ++ [chunk_row], else: inputs
          List.to_tuple(Transformer.apply(node, inputs, 21))
        end,
        Enum.map(
          [q, k, v, past_k, past_v, seqlens, bias, chunk_row],
          &Nx.backend_transfer(&1, @backend)
        ),
        @compiler
      )
    end

    seqlens =
      Nx.tensor(Enum.with_index(pasts, &if(&2 == row, do: &1 + chunk, else: &1)), type: :s32)

    ragged = %{node | domain: "transmuter", input: node.input ++ ["row"]}
    {y, present_k, present_v} = run.(ragged, q, k, v, past_k, past_v, seqlens, bias)

    # The token of each row, as a step of one token of the rows.
    tokens = &(&1 |> Nx.slice_along_axis(0, rows, axis: 1) |> Nx.reshape({rows, 1, :auto}))
    index = Nx.iota({rows, 1, 1, 1}) |> Nx.broadcast({rows, 1, 1, capacity})
    token_bias = Nx.take_along_axis(bias, index, axis: 2)
    lengths = Nx.tensor(pasts, type: :s32)

    {token_y, token_k, _token_v} =
      run.(node, tokens.(q), tokens.(k), tokens.(v), past_k, past_v, lengths, token_bias)

    # The chunk, as a step of its row alone.
    part = &Nx.slice_along_axis(&1, rows, chunk, axis: 1)
    past = &Nx.slice_along_axis(&1, row, 1, axis: 0)
    chunk_bias = bias |> past.() |> Nx.slice_along_axis(rows, chunk, axis: 2)
    chunk_lengths = Nx.tensor([Enum.at(pasts, row) + chunk - 1], type: :s32)

    {chunk_y, chunk_k, chunk_v} =
      run.(
        node,
        part.(q),
        part.(k),
        part.(v),
        past.(past_k),
        past.(past_v),
        chunk_lengths,
        chunk_bias
      )

    diff = &(Nx.subtract(&1, &2) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())

    for r <- 0..(rows - 1), r != row do
      assert diff.(y[[0, r]], token_y[[r, 0]]) < 1.0e-5, "token of row #{r}"
      at = Enum.at(pasts, r)
      assert diff.(present_k[[r, .., at]], token_k[[r, .., at]]) == 0.0
    end

    assert diff.(y[[0, rows..(s - 1)]], chunk_y[0]) < 1.0e-5
    span = Enum.at(pasts, row)..(Enum.at(pasts, row) + chunk - 1)
    assert diff.(present_k[[row, .., span]], chunk_k[[0, .., span]]) == 0.0
    assert diff.(present_v[[row, .., span]], chunk_v[[0, .., span]]) == 0.0
  end

  # The paged cache of GroupQueryAttention gives the outputs and the presents of the buffer of
  # each row. The rows of 3 buffers of 64 rows go to blocks of 16 in a shuffled pool with a
  # scratch block 0, and the table gives the blocks of each row. A step of one token for each
  # row, a step of 8 tokens with the causal mask and a local window, and a ragged step with a
  # bias for each row and token give the values of the buffers, within 1e-5. The step of one
  # token in f16 also gives them, within the tolerance of f16: on CUDA, the paged attention of
  # cuDNN reads the shuffled blocks of a pool with more blocks than rows.
  test "a paged GroupQueryAttention gives the values of the buffers of its rows" do
    {heads, kv_heads, head_size, block, width} = {4, 2, 16, 16, 4}
    {pasts, rows, capacity} = {[5, 20, 40], 3, block * width}
    int = &%Transmuter.Onnx.AttributeProto{name: &1, type: :INT, i: &2}
    total = Nx.tensor(capacity, type: :s32, backend: Nx.BinaryBackend)
    count = 1 + rows * width + 3
    ids = Enum.shuffle(1..(count - 1)) |> Enum.take(rows * width)
    table = ids |> Nx.tensor(type: :s32) |> Nx.reshape({rows, width})
    key = Nx.Random.key(5)
    {past_k, key} = Nx.Random.normal(key, shape: {rows, kv_heads, capacity, head_size})
    {past_v, key} = Nx.Random.normal(key, shape: {rows, kv_heads, capacity, head_size})

    # The pool holds block j of row r at table[r][j], and zeros elsewhere.
    pool = fn past ->
      blocks =
        past
        |> Nx.reshape({rows, kv_heads, width, block, head_size})
        |> Nx.transpose(axes: [0, 2, 1, 3, 4])
        |> Nx.reshape({rows * width, kv_heads, block, head_size})

      zeros = Nx.broadcast(Nx.tensor(0, type: Nx.type(past)), {count, kv_heads, block, head_size})
      Nx.indexed_put(zeros, Nx.reshape(Nx.tensor(ids), {:auto, 1}), blocks)
    end

    gather = fn pool ->
      pool
      |> Nx.take(Nx.flatten(table))
      |> Nx.reshape({rows, width, kv_heads, block, head_size})
      |> Nx.transpose(axes: [0, 2, 1, 3, 4])
      |> Nx.reshape({rows, kv_heads, capacity, head_size})
    end

    node = fn domain, attributes ->
      %Transmuter.Onnx.NodeProto{
        op_type: "GroupQueryAttention",
        domain: domain,
        input: [],
        output: ~w(y present_k present_v),
        attribute: [int.("num_heads", heads), int.("kv_num_heads", kv_heads) | attributes]
      }
    end

    # The inputs that are nil stay nil, and the total sequence length is a static scalar.
    run = fn node, inputs ->
      at = for {t, i} <- Enum.with_index(inputs), t != nil and i != 6, do: i
      tensors = for i <- at, do: Nx.backend_transfer(Enum.at(inputs, i), @backend)

      Nx.Defn.jit_apply(
        fn tuple ->
          values = Map.new(Enum.zip(at, Tuple.to_list(tuple)))
          all = for i <- 0..(length(inputs) - 1), do: if(i == 6, do: total, else: values[i])
          List.to_tuple(Transformer.apply(node, all, 21))
        end,
        [List.to_tuple(tensors)],
        @compiler
      )
    end

    diff = &(Nx.subtract(&1, &2) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())

    for {label, s, attributes, chunk_row, type, tolerance} <- [
          {"one token", 1, [], nil, :f32, 1.0e-5},
          {"one token in f16", 1, [], nil, :f16, 5.0e-3},
          {"8 tokens with a window", 8, [int.("local_window_size", 6)], nil, :f32, 1.0e-5},
          {"ragged", 3 + 8, [], 1, :f32, 1.0e-5}
        ] do
      b = if chunk_row, do: 1, else: rows
      {q, key2} = Nx.Random.normal(key, shape: {b, s, heads * head_size}, type: type)
      {k, key2} = Nx.Random.normal(key2, shape: {b, s, kv_heads * head_size}, type: type)
      {v, key2} = Nx.Random.normal(key2, shape: {b, s, kv_heads * head_size}, type: type)
      {past_k, past_v} = {Nx.as_type(past_k, type), Nx.as_type(past_v, type)}

      {seqlens, bias} =
        if chunk_row do
          {bias, _key} = Nx.Random.normal(key2, shape: {rows, 1, s, capacity})
          {Enum.with_index(pasts, &if(&2 == chunk_row, do: &1 + 8, else: &1)), bias}
        else
          {Enum.map(pasts, &(&1 + s - 1)), nil}
        end

      seqlens = Nx.tensor(seqlens, type: :s32)
      row = chunk_row && Nx.tensor([chunk_row], type: :s64)
      contiguous = node.(if(chunk_row, do: "transmuter", else: "com.microsoft"), attributes)
      inputs = [q, k, v, past_k, past_v, seqlens, total, nil, nil, nil, bias]
      {y, present_k, present_v} = run.(contiguous, inputs ++ if(row, do: [row], else: []))

      inputs = [q, k, v, pool.(past_k), pool.(past_v), seqlens, total, nil, nil, nil, bias]
      {paged_y, pool_k, pool_v} = run.(node.("transmuter", attributes), inputs ++ [row, table])
      assert diff.(paged_y, y) < tolerance, label
      assert diff.(gather.(pool_k), present_k) == 0.0, label
      assert diff.(gather.(pool_v), present_v) == 0.0, label
    end
  end

  # MLX 0.32.4 has fused kernels for some head sizes. With 16 queries, a head size of 60 pads
  # to 64 for the "full" kernel, 64 and 72 take it as they are, and 256 has no fused size
  # within 1.25 times, so the Nx core runs in chunks. Each case gives the values of the Nx core.
  test "attention takes the fused MLX kernel, a padded head size, or the Nx core" do
    key = Nx.Random.key(2)
    opts = %{scale: 0.1, softcap: 0.0, bias: nil, hidden: nil, causal: false}

    for {head_size, kind} <- [{60, {:pad, 64}}, {64, :fused}, {72, :fused}, {256, :plain}] do
      q_shape = {1, 4, 16, head_size}
      k_shape = {1, 2, 24, head_size}
      assert Transmuter.Ops.mlx_attention(q_shape, k_shape, head_size, :none) == kind

      {q, key} = Nx.Random.normal(key, shape: q_shape)
      {k, key} = Nx.Random.normal(key, shape: k_shape)
      {v, _key} = Nx.Random.normal(key, shape: k_shape)
      expected = Transformer.attend_rows(q, k, v, opts, 2 ** 40)
      [q, k, v] = Enum.map([q, k, v], &Nx.backend_transfer(&1, @backend))
      got = q |> Transformer.attend(k, v, opts) |> Nx.backend_transfer(Nx.BinaryBackend)
      assert Nx.shape(got) == Nx.shape(expected)
      assert Nx.to_number(Nx.all_close(got, expected, atol: 1.0e-4)) == 1, inspect(kind)
    end
  end

  # The scores of all rows fit in the budget, also with a zero size, so there are no chunks
  # and no division. Otherwise the rows split into the fewest chunks whose scores fit, with
  # the same number of rows in each chunk, and at least one row.
  test "the chunks of query rows are balanced and fit in the budget" do
    mib = 256 * 1024 * 1024
    assert Transformer.chunk_rows({2, 4, 13, 17}, {:f, 32}, 2 * 4 * 13 * 17 * 4) == nil

    for shape <- [{0, 4, 13, 17}, {2, 0, 13, 17}, {2, 4, 0, 17}, {2, 4, 13, 0}] do
      assert Transformer.chunk_rows(shape, {:f, 32}, 0) == nil
    end

    assert Transformer.chunk_rows({2, 4, 13, 17}, {:f, 32}, 2 * 4 * 17 * 4 * 5) == {3, 5}
    # Ministral 3 at 1540x1540: 346 rows of 16 heads and 12100 keys fit in 256 MiB.
    assert Transformer.chunk_rows({1, 16, 12_100, 12_100}, {:f, 32}, mib) == {35, 346}
    assert Transformer.chunk_rows({1, 16, 12_100, 12_100}, {:f, 64}, mib) == {70, 173}
    assert Transformer.chunk_rows({1, 1, 3, 100}, {:f, 32}, 10) == {3, 1}
  end

  defp assert_matches_reference(dir) do
    meta = dir |> Path.join("meta.json") |> File.read!() |> JSON.decode!()

    # A "half" fixture runs f16 and bf16 in their own type, as a model loaded without
    # :compute_type. The others run them in f32.
    compute_type = if meta["half"], do: nil, else: :f32

    model =
      Transmuter.load!(Path.join(dir, meta["onnx_path"]),
        backend: @backend,
        compute_type: compute_type
      )

    # Strings, sequences and empty optionals cannot be compiled inputs, so they are static.
    {static, inputs} =
      Enum.split_with(
        meta["inputs"],
        &(&1["name"] in meta["static_inputs"] or not Map.has_key?(&1, "file"))
      )

    inputs = Map.new(inputs, &{&1["name"], read(dir, &1, @backend)})
    static_inputs = Map.new(static, &{&1["name"], read(dir, &1, Nx.BinaryBackend)})

    outputs =
      if meta["eager"] do
        Transmuter.run(model, model.params, inputs, static_inputs)
      else
        Transmuter.compile(model, inputs, [static_inputs: static_inputs] ++ @compiler).(inputs)
      end

    for spec <- meta["outputs"], not zero_size?(spec) or Map.has_key?(outputs, spec["name"]) do
      expected = read(dir, spec, Nx.BinaryBackend)
      actual = Map.fetch!(outputs, spec["name"])

      if distribution = meta["distribution"],
        do: assert_distribution(spec["name"], actual, expected, distribution),
        else: assert_same(spec["name"], actual, expected, meta["atol"])
    end
  end

  # Random outputs match the reference only in shape and dtype. Their statistics must be
  # within 0.05 standard deviations (0.025 for rates), about 5 standard errors for
  # 10,000 samples.
  defp assert_distribution(name, actual, expected, distribution) do
    actual = Nx.backend_copy(actual, Nx.BinaryBackend)
    assert {Nx.shape(actual), Nx.type(actual)} == {Nx.shape(expected), Nx.type(expected)}, name
    values = Nx.as_type(actual, :f64)
    stat = &Nx.to_number(&1.(values))

    case distribution do
      %{"frequencies" => rows} ->
        for {row, b} <- Enum.with_index(rows), {frequency, class} <- Enum.with_index(row) do
          actual_frequency = values[b] |> Nx.equal(class) |> Nx.mean() |> Nx.to_number()
          assert_in_delta actual_frequency, frequency, 0.025, "#{name}[#{b}] class #{class}"
        end

      %{"rate" => rate} ->
        assert_in_delta stat.(&Nx.mean/1), rate, 0.025, name

      %{"mean" => mean, "std" => std} ->
        assert_in_delta stat.(&Nx.mean/1), mean, 0.05 * std, "#{name} mean"
        assert_in_delta stat.(&Nx.standard_deviation/1), std, 0.05 * std, "#{name} std"

        if low = distribution["low"] do
          {min, max} = {stat.(&Nx.reduce_min/1), stat.(&Nx.reduce_max/1)}
          assert min >= low and max < distribution["high"], "#{name} range"
        end
    end
  end

  defp zero_size?(spec), do: 0 in Map.get(spec, "shape", [1])

  defp assert_same(name, actual, {:sequence, expected}, atol) do
    assert is_list(actual), "#{name}: expected a sequence, got #{inspect(actual)}"
    assert length(actual) == length(expected), "#{name}: sequence length"

    for {a, e, i} <- Enum.zip([actual, expected, 0..(length(expected) - 1)//1]),
        do: assert_same("#{name}[#{i}]", a, e, atol)
  end

  defp assert_same(name, actual, expected, _atol) when not is_struct(expected, Nx.Tensor),
    do: assert(actual == expected, "#{name}: #{inspect(actual)}, expected #{inspect(expected)}")

  defp assert_same(name, actual, expected, atol) do
    actual = Nx.backend_copy(actual, Nx.BinaryBackend)

    assert Nx.shape(actual) == Nx.shape(expected),
           "#{name}: shape #{inspect(Nx.shape(actual))}, expected #{inspect(Nx.shape(expected))}"

    {max_diff, tolerance} = difference(actual, expected)

    tolerance =
      cond do
        atol -> atol
        Nx.Type.integer?(Nx.type(expected)) -> 0
        true -> tolerance
      end

    assert max_diff <= tolerance, "#{name}: max difference #{max_diff}, tolerance #{tolerance}"
  end

  # Largest difference, with equal infinities and matching NaNs counted as equal, and
  # the tolerance 1e-4 + 1e-3 * max |expected| over the finite expected values. Integer
  # outputs must be equal, unless the fixture sets atol.
  defp difference(actual, expected) do
    actual = Nx.as_type(actual, :f64)
    expected = Nx.as_type(expected, :f64)
    expected_nan = Nx.is_nan(expected)

    same =
      Nx.logical_or(Nx.logical_and(expected_nan, Nx.is_nan(actual)), Nx.equal(actual, expected))

    diff =
      Nx.select(same, 0, Nx.abs(Nx.subtract(actual, expected)))
      |> Nx.reduce_max()
      |> Nx.to_number()

    finite = Nx.logical_not(Nx.logical_or(expected_nan, Nx.is_infinity(expected)))
    scale = Nx.select(finite, Nx.abs(expected), 0) |> Nx.reduce_max() |> Nx.to_number()
    {if(diff == :nan, do: :infinity, else: diff), 1.0e-4 + 1.0e-3 * scale}
  end

  defp read(_dir, %{"none" => true}, _backend), do: :none

  defp read(dir, %{"sequence" => elements}, backend),
    do: {:sequence, Enum.map(elements, &read(dir, &1, backend))}

  defp read(_dir, %{"dtype" => "string", "shape" => shape, "values" => values}, _backend),
    do: {:strings, List.to_tuple(shape), values}

  defp read(dir, %{"file" => file, "dtype" => type, "shape" => shape}, backend) do
    if 0 in shape do
      Transmuter.Ops.empty(List.to_tuple(shape), String.to_atom(type))
    else
      dir
      |> Path.join(file)
      |> File.read!()
      |> Nx.from_binary(String.to_atom(type), backend: backend)
      |> Nx.reshape(List.to_tuple(shape))
    end
  end
end
