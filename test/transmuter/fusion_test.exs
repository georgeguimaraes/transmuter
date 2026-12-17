defmodule Transmuter.FusionTest do
  use ExUnit.Case, async: true

  alias Transmuter.Ops.Transformer

  alias Transmuter.Onnx.{
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    OperatorSetIdProto,
    TensorProto,
    ValueInfoProto
  }

  @moduletag :tmp_dir

  @x Nx.iota({2, 3, 8}, type: :f32) |> Nx.multiply(37.0) |> Nx.remainder(19.0) |> Nx.subtract(9.0)

  defp rms_norm(divide, opts \\ []) do
    [
      node("Pow", ["x", Keyword.get(opts, :exponent, "two")], ["square"]),
      node("ReduceMean", ["square"], ["mean"], axes: Keyword.get(opts, :axes, [-1]), keepdims: 1),
      node("Add", ["mean", "eps"], ["var"]),
      node("Sqrt", ["var"], ["sqrt"])
    ] ++ divide ++ [node("Mul", [Keyword.get(opts, :weight, "w"), "normed"], ["y"])]
  end

  @rms_constants %{
    "two" => Nx.tensor(2.0),
    "three" => Nx.tensor(3.0),
    "one" => Nx.tensor(1.0),
    "eps" => Nx.tensor(1.0e-5),
    "w" => Nx.linspace(0.5, 2.0, n: 8),
    "w2" => Nx.linspace(0.5, 2.0, n: 8) |> Nx.reshape({1, 8})
  }

  defp one_over_sqrt,
    do: [node("Div", ["one", "sqrt"], ["inv"]), node("Mul", ["inv", "x"], ["normed"])]

  test "RMSNorm becomes SimplifiedLayerNormalization", %{tmp_dir: dir} do
    for divide <- [
          one_over_sqrt(),
          [node("Reciprocal", ["sqrt"], ["inv"]), node("Mul", ["x", "inv"], ["normed"])],
          [node("Div", ["x", "sqrt"], ["normed"])]
        ] do
      model = write(dir, rms_norm(divide), @rms_constants, ["x"], ["y"])
      assert ops(model) == ["SimplifiedLayerNormalization"]
      assert_same_outputs(model, %{"x" => @x})
    end
  end

  test "RMSNorm keeps the input cast and skips only a redundant float32 cast", %{tmp_dir: dir} do
    for {before_type, after_type} <- [{1, 1}, {10, 1}, {1, 10}] do
      nodes = [
        node("Cast", ["input"], ["x"], to: before_type),
        node("Pow", ["x", "two"], ["square"]),
        node("ReduceMean", ["square"], ["mean"], axes: [-1]),
        node("Add", ["mean", "eps"], ["var"]),
        node("Sqrt", ["var"], ["sqrt"]),
        node("Div", ["x", "sqrt"], ["normed"]),
        node("Cast", ["normed"], ["cast"], to: after_type),
        node("Mul", ["cast", "w"], ["y"])
      ]

      path = write(dir, nodes, @rms_constants, ["input"], ["y"])

      if before_type == 1 and after_type == 1 do
        assert ops(path) == ["Cast", "SimplifiedLayerNormalization"]
        assert_same_outputs(path, %{"input" => Nx.as_type(@x, :f16)})
      else
        refute "SimplifiedLayerNormalization" in ops(path)
      end
    end
  end

  test "a replacement lists the nodes that it replaces", %{tmp_dir: dir} do
    nodes =
      Enum.map(rms_norm(one_over_sqrt()), fn node ->
        %{node | name: "/norm/#{node.op_type}_#{hd(node.output)}"}
      end)

    model = write(dir, nodes, @rms_constants, ["x"], ["y"])
    [%{metadata_props: [entry]}] = Transmuter.load!(model).nodes

    assert entry.key == "transmuter.fused"

    assert entry.value |> String.split(", ") |> Enum.sort() ==
             Enum.sort(Enum.map(nodes, &"#{&1.op_type} #{&1.name}"))
  end

  test "LayerNorm becomes LayerNormalization", %{tmp_dir: dir} do
    # Opset 18 gives the axes of ReduceMean as an input.
    nodes = [
      node("ReduceMean", ["x", "axes"], ["mu"], keepdims: 1),
      node("Sub", ["x", "mu"], ["d"]),
      node("Pow", ["d", "two"], ["square"]),
      node("ReduceMean", ["square", "axes"], ["var"]),
      node("Add", ["var", "eps"], ["var_eps"]),
      node("Sqrt", ["var_eps"], ["sqrt"]),
      node("Div", ["d", "sqrt"], ["normed"]),
      node("Mul", ["normed", "gamma"], ["scaled"]),
      node("Add", ["beta", "scaled"], ["y"])
    ]

    constants = %{
      "axes" => Nx.tensor([-1], type: :s64),
      "two" => Nx.tensor(2.0),
      "eps" => Nx.tensor(1.0e-12),
      "gamma" => Nx.linspace(0.5, 2.0, n: 8),
      "beta" => Nx.linspace(-1.0, 1.0, n: 8)
    }

    model = write(dir, nodes, constants, ["x"], ["y"], 18)
    assert ops(model) == ["LayerNormalization"]
    assert_same_outputs(model, %{"x" => @x})
  end

  test "the attention core becomes AttentionCore", %{tmp_dir: dir} do
    # With a softmax over a middle axis, AttentionCore keeps the Nx operations.
    for axis <- [3, -1, 2] do
      nodes = [
        node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
        node("MatMul", ["q", "kt"], ["qk"]),
        node("Div", ["qk", "sqrt_d"], ["scores"]),
        node("Add", ["mask", "scores"], ["masked"]),
        node("Softmax", ["masked"], ["probs"], axis: axis),
        node("MatMul", ["probs", "v"], ["y"])
      ]

      model = write(dir, nodes, %{"sqrt_d" => Nx.tensor(8.0)}, ["q", "k", "v", "mask"], ["y"], 11)
      assert ops(model) == ["Transpose", "AttentionCore"]

      key = Nx.Random.key(0)
      {q, key} = Nx.Random.normal(key, shape: {2, 4, 3, 64})
      {k, key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})
      {v, _key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})
      mask = Nx.tensor([[0, 0, 0, -1.0e9, -1.0e9], [0, 0, 0, 0, 0]]) |> Nx.reshape({2, 1, 1, 5})

      assert_same_outputs(model, %{"q" => q, "k" => k, "v" => v, "mask" => mask})
    end
  end

  # Whisper and TrOCR exports put the heads in the batch, {B * N, S, d}. EMLX runs these
  # as the heads of a batch of one, with the mask of each head.
  test "an attention core with the heads in the batch becomes AttentionCore", %{tmp_dir: dir} do
    nodes = [
      node("Transpose", ["k"], ["kt"], perm: [0, 2, 1]),
      node("MatMul", ["q", "kt"], ["scores"]),
      node("Add", ["scores", "mask"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: 2),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    model = write(dir, nodes, %{}, ["q", "k", "v", "mask"], ["y"], 13)
    assert ops(model) == ["Transpose", "AttentionCore"]

    key = Nx.Random.key(0)
    {q, key} = Nx.Random.normal(key, shape: {6, 3, 64})
    {k, key} = Nx.Random.normal(key, shape: {6, 5, 64})
    {v, _key} = Nx.Random.normal(key, shape: {6, 5, 64})
    mask = Nx.iota({6, 1, 5}) |> Nx.remainder(4) |> Nx.equal(3) |> Nx.multiply(-1.0e9)

    assert_same_outputs(model, %{"q" => q, "k" => k, "v" => v, "mask" => mask})
  end

  test "attention removes adjacent head repeats only when keys and values have the same grouping" do
    core = node("AttentionCore", ["q", "kt", "v"], ["y"], axis: -1)

    core = %{
      core
      | attribute: [%AttributeProto{name: "scale", type: :FLOAT, f: 0.125} | core.attribute]
    }

    {q, key} = Nx.Random.normal(Nx.Random.key(15), shape: {2, 6, 3, 64})
    {k, key} = Nx.Random.normal(key, shape: {2, 2, 5, 64})
    {v, _} = Nx.Random.normal(key, shape: {2, 2, 5, 64})

    for axis <- [2, 1] do
      fun = fn q, k, v ->
        repeat = fn x, axis ->
          x
          |> Nx.new_axis(axis)
          |> Nx.broadcast(Tuple.insert_at(Nx.shape(x), axis, 3))
          |> Nx.reshape({2, 6, 5, 64})
        end

        kt = Nx.transpose(repeat.(k, 2), axes: [0, 1, 3, 2])
        [out] = Transformer.apply(core, [q, kt, repeat.(v, axis)], 17)
        out
      end

      # The eager reference always uses all six heads.
      args = [q, k, v]
      expected = apply(fun, args)
      expr = Nx.Defn.debug_expr_apply(fun, args)
      [block, 0] = expr.data.args
      [_, [_, keys, values], _, _] = block.data.args
      heads = if axis == 2, do: 2, else: 6
      assert Nx.axis_size(keys, 1) == heads
      assert Nx.axis_size(values, 1) == heads
      device = Enum.map(args, &Nx.backend_transfer(&1, Transmuter.TestBackend.backend()))
      actual = Nx.Defn.jit_apply(fun, device, Transmuter.TestBackend.compiler_opts())
      assert_close(%{"y" => actual}, %{"y" => expected})
    end
  end

  # The Whisper exports of Xenova reshape the probabilities to 4-D heads and back. A pair
  # that gives back the shape of the probabilities runs in the kernel. A pair that gives
  # another shape runs as the operators of the graph.
  test "a Reshape pair after the softmax runs in AttentionCore", %{tmp_dir: dir} do
    nodes = [
      node("Transpose", ["k"], ["kt"], perm: [0, 2, 1]),
      node("MatMul", ["q", "kt"], ["scores"]),
      node("Softmax", ["scores"], ["probs"], axis: 2),
      node("Reshape", ["probs", "split"], ["heads"]),
      node("Reshape", ["heads", "merge"], ["merged"]),
      node("MatMul", ["merged", "v"], ["y"])
    ]

    key = Nx.Random.key(2)
    {q, key} = Nx.Random.normal(key, shape: {6, 3, 64})
    {k, key} = Nx.Random.normal(key, shape: {6, 4, 64})
    {v, _key} = Nx.Random.normal(key, shape: {6, 4, 64})
    s64 = &Nx.tensor(&1, type: :s64)

    for {split, merge, v} <- [
          {[2, 3, 3, 4], [6, -1, 4], v},
          {[6, 12], [6, 4, 3], v[[.., 0..2]]}
        ] do
      constants = %{"split" => s64.(split), "merge" => s64.(merge)}
      model = write(dir, nodes, constants, ["q", "k", "v"], ["y"], 13)
      assert ops(model) == ["Transpose", "AttentionCore"]
      assert_same_outputs(model, %{"q" => q, "k" => k, "v" => v})
    end
  end

  test "a subgraph that computes another function stays", %{tmp_dir: dir} do
    variants = [
      rms_norm(one_over_sqrt(), exponent: "three"),
      rms_norm(one_over_sqrt(), axes: [1]),
      rms_norm(one_over_sqrt(), weight: "w2")
    ]

    for nodes <- variants do
      model = write(dir, nodes, @rms_constants, ["x"], ["y"])
      assert ops(model) == Enum.map(nodes, & &1.op_type)
    end

    # The square root is also a graph output.
    nodes = rms_norm(one_over_sqrt())
    model = write(dir, nodes, @rms_constants, ["x"], ["y", "sqrt"])
    assert ops(model) == Enum.map(nodes, & &1.op_type)

    # A Where whose fill gives the hidden keys some weight stays.
    nodes = [
      node("MatMul", ["q", "k"], ["qk"]),
      node("Where", ["keep", "qk", "fill"], ["scores"]),
      node("Softmax", ["scores"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    model = write(dir, nodes, %{"fill" => Nx.tensor(-1.0)}, ["q", "k", "v", "keep"], ["y"])
    assert ops(model) == Enum.map(nodes, & &1.op_type)
  end

  # GPT-2 exports compute the divisor of the scores from the head size, cast the scores to
  # f32, hide the later keys with a Where and add the padding mask. A divisor that is a graph
  # input is not known in the compiled function, so AttentionCore divides with Nx there.
  test "the attention core of GPT-2 becomes AttentionCore", %{tmp_dir: dir} do
    divisor = [
      node("Shape", ["q"], ["q_shape"]),
      node("Gather", ["q_shape", "three"], ["head_size"]),
      node("Cast", ["head_size"], ["head_size_f"], to: 1),
      node("Pow", ["head_size_f", "half"], ["sqrt_d"])
    ]

    core = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Div", ["qk", "sqrt_d"], ["scaled"]),
      node("Cast", ["scaled"], ["scores"], to: 1),
      node("Where", ["keep", "scores", "fill"], ["kept"]),
      node("Add", ["kept", "mask"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: -1),
      node("Cast", ["probs"], ["probs_f"], to: 1),
      node("MatMul", ["probs_f", "v"], ["y"])
    ]

    constants = %{
      "three" => Nx.tensor(3, type: :s64),
      "half" => Nx.tensor(0.5),
      "fill" => Nx.Constants.min_finite(:f32)
    }

    key = Nx.Random.key(1)
    {q, key} = Nx.Random.normal(key, shape: {2, 4, 3, 64})
    {k, key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})
    {v, _key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})

    keep =
      Nx.less_equal(Nx.iota({1, 1, 3, 5}, axis: 3), Nx.add(Nx.iota({1, 1, 3, 5}, axis: 2), 2))

    mask = Nx.tensor([[0, 0, 0, -1.0e9, -1.0e9], [0, 0, 0, 0, 0]]) |> Nx.reshape({2, 1, 1, 5})
    inputs = %{"q" => q, "k" => k, "v" => v, "keep" => keep, "mask" => mask}

    model = write(dir, divisor ++ core, constants, ["q", "k", "v", "keep", "mask"], ["y"])
    assert Enum.sort(ops(model)) == ~w(AttentionCore Cast Gather Pow Shape Transpose)
    assert_same_outputs(model, inputs)

    model = write(dir, core, constants, ["q", "k", "v", "keep", "mask", "sqrt_d"], ["y"])
    assert ops(model) == ["Transpose", "AttentionCore"]
    assert_same_outputs(model, Map.put(inputs, "sqrt_d", Nx.tensor(8.0)))
  end

  test "a finite fill still receives the bias that follows Where", %{tmp_dir: dir} do
    nodes = [
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Where", ["hide", "fill", "qk"], ["masked"]),
      node("Add", ["masked", "bias"], ["scores"]),
      node("Softmax", ["scores"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    inputs = %{
      "q" => Nx.tensor([[[0.0]]]),
      "kt" => Nx.tensor([[[0.0, 0.0]]]),
      "v" => Nx.tensor([[[1.0], [0.0]]]),
      "bias" => Nx.tensor([10_000.0, 0.0]),
      "hide" => Nx.tensor([1, 0], type: :u8)
    }

    model = write(dir, nodes, %{"fill" => Nx.tensor(-10_000.0)}, Map.keys(inputs), ["y"])
    assert_same_outputs(model, inputs)
  end

  test "a hidden score that overflows f16 does not enter the softmax", %{tmp_dir: dir} do
    nodes = [
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Where", ["hide", "fill", "qk"], ["scores"]),
      node("Softmax", ["scores"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    inputs = %{
      "q" => Nx.tensor([[[512.0]]], type: :f16),
      "kt" => Nx.tensor([[[512.0, 0.0]]], type: :f16),
      "v" => Nx.tensor([[[1.0], [0.0]]], type: :f16),
      "hide" => Nx.tensor([1, 0], type: :u8)
    }

    model = write(dir, nodes, %{"fill" => Nx.tensor(-65_504.0)}, Map.keys(inputs), ["y"])
    assert_same_outputs(model, inputs)
  end

  test "a runtime divisor still applies after the query scale", %{tmp_dir: dir} do
    nodes = [
      node("Div", ["q", "root"], ["scaled"]),
      node("MatMul", ["scaled", "kt"], ["qk"]),
      node("Div", ["qk", "d"], ["scores"]),
      node("Softmax", ["scores"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    factors =
      [
        node("Mul", ["q", "factor"], ["qs"]),
        node("Mul", ["kt", "factor"], ["ks"]),
        node("MatMul", ["qs", "ks"], ["qk"])
      ] ++ Enum.drop(nodes, 2)

    inputs = %{
      "q" => @x,
      "kt" => Nx.transpose(@x, axes: [0, 2, 1]),
      "v" => @x,
      "d" => Nx.tensor(64.0)
    }

    for {graph, constants} <- [
          {nodes, %{"root" => Nx.tensor(2.0)}},
          {factors, %{"factor" => Nx.tensor(0.5)}}
        ] do
      model = write(dir, graph, constants, Map.keys(inputs), ["y"])
      assert_same_outputs(model, inputs)
    end
  end

  # GPT-J exports hide the later keys with a Where before the scale, then divide the scores by
  # a constant and add the padding mask. A Div by a constant and a Where with a large negative
  # fill commute, so the core becomes AttentionCore when the scaled fill stays at most -1.0e4.
  # A fill that the scale lifts above -1.0e4 would give the hidden keys weight, so that core
  # stays as it is.
  test "the attention core of GPT-J, with the Where before the scale, becomes AttentionCore",
       %{tmp_dir: dir} do
    core = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Where", ["keep", "qk", "fill"], ["kept"]),
      node("Div", ["kept", "sqrt_d"], ["scaled"]),
      node("Add", ["scaled", "mask"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    key = Nx.Random.key(2)
    {q, key} = Nx.Random.normal(key, shape: {2, 4, 3, 64})
    {k, key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})
    {v, _key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})

    keep =
      Nx.less_equal(Nx.iota({1, 1, 3, 5}, axis: 3), Nx.add(Nx.iota({1, 1, 3, 5}, axis: 2), 2))

    mask = Nx.tensor([[0, 0, 0, -1.0e9, -1.0e9], [0, 0, 0, 0, 0]]) |> Nx.reshape({2, 1, 1, 5})
    inputs = %{"q" => q, "k" => k, "v" => v, "keep" => keep, "mask" => mask}
    constants = %{"sqrt_d" => Nx.tensor(8.0), "fill" => Nx.Constants.min_finite(:f32)}

    model = write(dir, core, constants, ["q", "k", "v", "keep", "mask"], ["y"])
    assert ops(model) == ["Transpose", "AttentionCore"]
    assert_same_outputs(model, inputs)

    model =
      write(
        dir,
        core,
        %{constants | "fill" => Nx.tensor(-2.0e4)},
        ["q", "k", "v", "keep", "mask"],
        ["y"]
      )

    assert ops(model) == Enum.map(core, & &1.op_type)
  end

  # The forms of other exports: the scaled q and k of scaled_dot_product_attention, with a
  # factor from the head size as in Florence-2 and moonshine or a factor that the compiled
  # function does not know, T5 with a Cast of the masked scores, and llama2.c with two Casts
  # of the probabilities.
  test "the attention cores of Florence-2, T5 and llama2.c become AttentionCore",
       %{tmp_dir: dir} do
    head_size = [
      node("Shape", ["q"], ["q_shape"]),
      node("Gather", ["q_shape", "three"], ["head_size"]),
      node("Cast", ["head_size"], ["head_size_f"], to: 1),
      node("Pow", ["head_size_f", "quarter"], ["root"]),
      node("Reciprocal", ["root"], ["factor"])
    ]

    scaled = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("Mul", ["q", "factor"], ["qs"]),
      node("Mul", ["kt", "factor"], ["ks"]),
      node("MatMul", ["qs", "ks"], ["qk"]),
      node("Add", ["qk", "mask"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    t5 = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Add", ["qk", "mask"], ["masked"]),
      node("Cast", ["masked"], ["masked_f"], to: 1),
      node("Softmax", ["masked_f"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    llama = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Div", ["qk", "sqrt_d"], ["scores"]),
      node("Add", ["scores", "mask"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: -1),
      node("Cast", ["probs"], ["probs_f"], to: 1),
      node("Cast", ["probs_f"], ["probs_ff"], to: 1),
      node("MatMul", ["probs_ff", "v"], ["y"])
    ]

    constants = %{
      "three" => Nx.tensor(3, type: :s64),
      "quarter" => Nx.tensor(0.25),
      "sqrt_d" => Nx.tensor(8.0)
    }

    key = Nx.Random.key(3)
    {q, key} = Nx.Random.normal(key, shape: {2, 4, 3, 64})
    {k, key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})
    {v, _key} = Nx.Random.normal(key, shape: {2, 4, 5, 64})
    mask = Nx.tensor([[0, 0, 0, -1.0e9, -1.0e9], [0, 0, 0, 0, 0]]) |> Nx.reshape({2, 1, 1, 5})
    inputs = %{"q" => q, "k" => k, "v" => v, "mask" => mask}

    for {nodes, given, ops} <- [
          {head_size ++ scaled, %{},
           ~w(AttentionCore Cast Gather Pow Reciprocal Shape Transpose)},
          {scaled, %{"factor" => Nx.tensor(0.3536)}, ~w(AttentionCore Transpose)},
          {t5, %{}, ~w(AttentionCore Transpose)},
          {llama, %{}, ~w(AttentionCore Transpose)}
        ] do
      names = ["q", "k", "v", "mask" | Map.keys(given)]
      model = write(dir, nodes, constants, names, ["y"])
      assert Enum.sort(ops(model)) == ops
      assert_same_outputs(model, Map.merge(inputs, given))
    end
  end

  test "an inverted mask can broadcast from the shape of the scores", %{tmp_dir: dir} do
    nodes = [
      node("Div", ["q", "root"], ["scaled"]),
      node("MatMul", ["scaled", "kt"], ["qk"]),
      node("Shape", ["qk"], ["shape"]),
      node("Expand", ["hide", "shape"], ["expanded"]),
      node("Cast", ["expanded"], ["hidden"], to: 9),
      node("Where", ["hidden", "fill", "qk"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    constants = %{"root" => Nx.tensor(8.0), "fill" => Nx.Constants.min_finite(:f32)}
    names = ["q", "kt", "v", "hide"]
    model = write(dir, nodes, constants, names, ["y"])
    assert ops(model) == ["AttentionCore"]

    {q, key} = Nx.Random.normal(Nx.Random.key(13), shape: {2, 2, 16, 64})
    {kt, key} = Nx.Random.normal(key, shape: {2, 2, 64, 16})
    {v, _} = Nx.Random.normal(key, shape: {2, 2, 16, 64})

    hide =
      Nx.greater_equal(
        Nx.iota({2, 1, 1, 16}, axis: 3),
        Nx.reshape(Nx.tensor([10, 0]), {2, 1, 1, 1})
      )

    inputs = %{"q" => q, "kt" => kt, "v" => v, "hide" => hide}
    assert_same_outputs(model, inputs)

    for {type, tolerance} <- [f16: 2.0e-3, bf16: 1.6e-2] do
      half = %{
        "q" => Nx.as_type(q, type),
        "kt" => Nx.as_type(kt, type),
        "v" => Nx.as_type(v, type),
        "hide" => hide
      }

      assert_same_outputs(model, half, tolerance)
    end

    shared = write(dir, nodes, constants, names, ["y", "qk"])
    refute "AttentionCore" in ops(shared)
  end

  # The padding row of a batch hides all its keys with the smallest f32 value, through an
  # additive mask as in the HF BERT exports or through a Where. The graph gives that row a
  # uniform softmax, and so must the kernel, which scales the mask on the GPU.
  test "a row whose keys are all hidden gets the softmax of the graph", %{tmp_dir: dir} do
    lowest = Nx.Constants.min_finite(:f32)

    additive = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Mul", ["qk", "scale"], ["scores"]),
      node("Add", ["scores", "mask"], ["masked"]),
      node("Softmax", ["masked"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    kept = [
      node("Transpose", ["k"], ["kt"], perm: [0, 1, 3, 2]),
      node("MatMul", ["q", "kt"], ["qk"]),
      node("Where", ["keep", "qk", "fill"], ["kept"]),
      node("Softmax", ["kept"], ["probs"], axis: -1),
      node("MatMul", ["probs", "v"], ["y"])
    ]

    # 16 queries take the full kernel of MLX, which has the scale of the mask.
    key = Nx.Random.key(4)
    {q, key} = Nx.Random.normal(key, shape: {2, 4, 16, 64})
    {k, key} = Nx.Random.normal(key, shape: {2, 4, 16, 64})
    {v, _key} = Nx.Random.normal(key, shape: {2, 4, 16, 64})

    keep =
      Nx.less(Nx.iota({2, 1, 1, 16}, axis: 3), Nx.tensor([12, 0]) |> Nx.reshape({2, 1, 1, 1}))

    mask = Nx.select(keep, 0.0, lowest)
    constants = %{"scale" => Nx.tensor(0.125), "fill" => lowest}

    for {nodes, given} <- [{additive, %{"mask" => mask}}, {kept, %{"keep" => keep}}] do
      names = ["q", "k", "v" | Map.keys(given)]
      model = write(dir, nodes, constants, names, ["y"])
      assert ops(model) == ["Transpose", "AttentionCore"]
      assert_same_outputs(model, Map.merge(%{"q" => q, "k" => k, "v" => v}, given))
    end
  end

  # The GPT-J exports read rows of their rotary table with GatherElements: Expand and Tile repeat
  # the table to the batch of the positions, and Unsqueeze(positions, -1) to the width of the
  # table, which comes from a Shape. That is a Gather of the table at the positions. With a
  # repeat of 2 on the last axis of the index, GatherElements reads 2 of the 4 columns of each
  # row, so the graph keeps it.
  test "a GatherElements that reads rows of a table becomes a Gather", %{tmp_dir: dir} do
    one = %TensorProto{dims: [1], data_type: 7, int64_data: [1]}
    ones = %AttributeProto{name: "value", type: :TENSOR, t: one}

    read = fn repeats ->
      [
        node("Reshape", ["p", "rows"], ["positions"]),
        node("Shape", ["positions"], ["positions_shape"]),
        node("Gather", ["positions_shape", "zero"], ["batch"]),
        node("Unsqueeze", ["batch", "axis_0"], ["batch_row"]),
        node("Concat", ["batch_row", "one", "one"], ["table_repeats"], axis: 0),
        node("Shape", ["table_repeats"], ["repeats_size"]),
        %{node("ConstantOfShape", ["repeats_size"], ["ones"]) | attribute: [ones]},
        node("Expand", ["table", "ones"], ["table_3d"]),
        node("Tile", ["table_3d", "table_repeats"], ["table_rows"]),
        node("Shape", ["table_rows"], ["table_shape"]),
        node("Gather", ["table_shape", "two"], ["width"]),
        node("Unsqueeze", ["width", "axis_0"], ["width_row"]),
        node("Concat", ["one", "one", "width_row"], ["width_repeats"], axis: 0),
        node("Unsqueeze", ["positions", "last_axis"], ["column"]),
        node("Expand", ["column", "ones"], ["index_3d"]),
        node("Tile", ["index_3d", repeats], ["index"]),
        node("GatherElements", ["table_rows", "index"], ["y"], axis: 1)
      ]
    end

    constants = %{
      "table" => Nx.iota({6, 4}, type: :f32) |> Nx.multiply(0.5),
      "rows" => Nx.tensor([2, -1], type: :s64),
      "zero" => Nx.tensor(0, type: :s64),
      "two" => Nx.tensor(2, type: :s64),
      "one" => Nx.tensor([1], type: :s64),
      "axis_0" => Nx.tensor([0], type: :s64),
      "last_axis" => Nx.tensor([-1], type: :s64),
      "half" => Nx.tensor([1, 1, 2], type: :s64)
    }

    model = write(dir, read.("width_repeats"), constants, ["p"], ["y"])
    gather = Enum.find(Transmuter.load!(model).nodes, &(&1.output == ["y"]))
    assert {gather.op_type, gather.input} == {"Gather", ["table", "positions"]}
    assert_same_outputs(model, %{"p" => Nx.tensor([5, 0, 3, 1, 4, 2], type: :s64)})

    model = write(dir, read.("half"), constants, ["p"], ["y"])
    assert "GatherElements" in ops(model)
  end

  test "logit selection preserves token order and leaves shared weights alone" do
    weight = Nx.iota({8, 5}, type: :f32)
    head = node("MatMul", ["x", "w"], ["logits"])

    model = %{
      nodes: [head],
      params: %{"w" => weight},
      outputs: ["logits"],
      output_types: %{"logits" => {:f32, [2, 3, 5]}}
    }

    assert {:ok, selected} = Transmuter.Fusion.select_logits(model, [4, 1])
    assert selected.output_types["logits"] == {:f32, [2, 3, 2]}
    expected = Nx.dot(@x, weight)

    assert Nx.dot(@x, selected.params["w"]) ==
             Nx.stack([expected[[.., .., 4]], expected[[.., .., 1]]], axis: -1)

    shared = %{model | nodes: [node("Identity", ["w"], ["copy"]), head]}
    assert :error = Transmuter.Fusion.select_logits(shared, [4, 1])
  end

  # q, k and v read x, but another node also reads the weight of v, so its matmul stays. The
  # merge happens when the model moves to a backend.
  test "matmuls that read one input become one MatMul and a Split", %{tmp_dir: dir} do
    weight = fn n, factor ->
      Nx.iota({8, n}, type: :f32) |> Nx.multiply(factor) |> Nx.remainder(7.0) |> Nx.subtract(3.0)
    end

    constants = %{"wq" => weight.(4, 3.0), "wk" => weight.(3, 5.0), "wv" => weight.(4, 11.0)}

    nodes = [
      node("MatMul", ["x", "wq"], ["q"]),
      node("MatMul", ["x", "wk"], ["k"]),
      node("MatMul", ["x", "wv"], ["v"]),
      node("Add", ["wv", "wv"], ["wv2"])
    ]

    path = write(dir, nodes, constants, ["x"], ["q", "k", "v", "wv2"])
    model = Transmuter.load!(path, backend: Nx.BinaryBackend)

    assert Enum.map(model.nodes, &{&1.op_type, &1.input, &1.output}) == [
             {"MatMul", ["x", "wq:merged"], ["q:merged"]},
             {"Split", ["q:merged"], ["q", "k"]},
             {"MatMul", ["x", "wv"], ["v"]},
             {"Add", ["wv", "wv"], ["wv2"]}
           ]

    assert model.params["wq:merged"] ==
             Nx.concatenate([constants["wq"], constants["wk"]], axis: 1)

    refute Map.has_key?(model.params, "wq") or Map.has_key?(model.params, "wk")
    assert_same_outputs(path, %{"x" => @x})
  end

  test "a merged projection cannot replace another graph output", %{tmp_dir: dir} do
    nodes = [
      node("Identity", ["x"], ["q:merged"]),
      node("MatMul", ["x", "wq"], ["q"]),
      node("MatMul", ["x", "wk"], ["k"])
    ]

    weights = %{"wq" => Nx.iota({8, 4}, type: :f32), "wk" => Nx.iota({8, 3}, type: :f32)}
    path = write(dir, nodes, weights, ["x"], ["q:merged", "q", "k"])
    model = Transmuter.load!(path, backend: Nx.BinaryBackend)
    assert Transmuter.run(model, model.params, %{"x" => @x})["q:merged"] == @x
  end

  # B is large enough for the move to pack it. The projections merge with float weights
  # and with packed Q4 and Q8 weights on the EMLX GPU.
  test "MatMulNBits nodes that read one input become one MatMulNBits and a Split", %{
    tmp_dir: dir
  } do
    for bits <- [4, 8], do: check_packed_merge(dir, bits)
  end

  defp check_packed_merge(dir, bits) do
    packed = fn n, factor ->
      Nx.iota({n, 32, 4 * bits}) |> Nx.multiply(factor) |> Nx.remainder(256) |> Nx.as_type(:u8)
    end

    constants = %{
      "bq" => packed.(32, 7),
      "sq" => Nx.broadcast(0.01, {32 * 32}),
      "bk" => packed.(16, 13),
      "sk" => Nx.broadcast(0.02, {16 * 32})
    }

    nbits = fn b, scales, out, n, width, block ->
      %{
        node("MatMulNBits", ["x", b, scales], [out],
          K: 1024,
          N: n,
          bits: width,
          block_size: block
        )
        | domain: "com.microsoft"
      }
    end

    q = nbits.("bq", "sq", "q", 32, bits, 32)
    k = nbits.("bk", "sk", "k", 16, bits, 32)
    path = write(dir, [q, k], constants, ["x"], ["q", "k"])

    model = Transmuter.load!(path, backend: Nx.BinaryBackend)
    assert Enum.map(model.nodes, & &1.op_type) == ["MatMulNBits", "Split"]

    backend = Transmuter.TestBackend.backend()
    moved = Transmuter.load!(path, backend: backend)
    assert Enum.map(moved.nodes, & &1.op_type) == ["MatMulNBits", "Split"]

    if backend == {EMLX.Backend, device: :gpu} do
      [merged] = Map.values(moved.params)
      assert Nx.type(merged) == {:s, bits}

      # A packed tensor has one bit width and one group size for all rows.
      for width <- [4, 8], block <- [32, 64], {width, block} != {bits, 32} do
        nodes = [q, nbits.("bk", "sk", "k", 16, width, block)]
        groups = div(1024, block)

        mixed = %{
          constants
          | "bk" => Nx.broadcast(Nx.tensor(7, type: :u8), {16, groups, div(block * width, 8)}),
            "sk" => Nx.broadcast(0.02, {16 * groups})
        }

        path = write(dir, nodes, mixed, ["x"], ["q", "k"])
        moved = Transmuter.load!(path, backend: backend)
        assert Enum.map(moved.nodes, & &1.op_type) == ["MatMulNBits", "MatMulNBits"]
      end
    end

    inputs = %{"x" => Nx.iota({1, 2, 1024}, type: :f32) |> Nx.remainder(17.0) |> Nx.subtract(8.0)}
    raw = Transmuter.load!(path)
    expected = Transmuter.run(raw, raw.params, inputs)
    assert_close(Transmuter.run(model, model.params, inputs), expected)
    assert_same_outputs(path, inputs)
  end

  defp ops(path), do: Enum.map(Transmuter.load!(path).nodes, & &1.op_type)

  # The fused model gives the outputs of the graph without the rewrite, on Nx.BinaryBackend
  # and compiled with the test backend. On EMLX, the compiled model runs the fused kernels.
  defp assert_same_outputs(path, inputs, tolerance \\ 1.0e-4) do
    model = Transmuter.load!(path, fuse: false)
    expected = Transmuter.run(model, model.params, inputs)
    fused = Transmuter.load!(path)
    assert_close(Transmuter.run(fused, fused.params, inputs), expected, tolerance)

    backend = Transmuter.TestBackend.backend()
    fused = Transmuter.load!(path, backend: backend)
    inputs = Map.new(inputs, fn {k, t} -> {k, Nx.backend_transfer(t, backend)} end)
    run = Transmuter.compile(fused, inputs, Transmuter.TestBackend.compiler_opts())
    assert_close(run.(inputs), expected, tolerance)
  end

  defp assert_close(actual, expected, tolerance \\ 1.0e-4) do
    for {name, t} <- expected do
      assert Nx.shape(actual[name]) == Nx.shape(t), name

      assert Nx.all_close(Nx.backend_copy(actual[name], Nx.BinaryBackend), t,
               atol: tolerance,
               rtol: tolerance
             )
             |> Nx.to_number() == 1,
             name
    end
  end

  defp write(dir, nodes, constants, inputs, outputs, opset \\ 17) do
    initializers =
      for {name, t} <- constants, Enum.any?(nodes, &(name in &1.input)) do
        %TensorProto{
          name: name,
          dims: Tuple.to_list(Nx.shape(t)),
          data_type: Map.fetch!(%{{:s, 64} => 7, {:u, 8} => 2, {:f, 32} => 1}, Nx.type(t)),
          raw_data: Nx.to_binary(t)
        }
      end

    graph = %GraphProto{
      name: "g",
      node: nodes,
      initializer: initializers,
      input: Enum.map(inputs, &%ValueInfoProto{name: &1}),
      output: Enum.map(outputs, &%ValueInfoProto{name: &1})
    }

    model = %ModelProto{
      ir_version: 8,
      graph: graph,
      opset_import: [%OperatorSetIdProto{domain: "", version: opset}]
    }

    path = Path.join(dir, "model_#{System.unique_integer([:positive])}.onnx")
    {iodata, _size} = Protox.encode!(model)
    File.write!(path, iodata)
    path
  end

  defp node(op_type, inputs, outputs, attrs \\ []) do
    attribute =
      for {name, value} <- attrs do
        case value do
          v when is_integer(v) -> %AttributeProto{name: "#{name}", type: :INT, i: v}
          v when is_list(v) -> %AttributeProto{name: "#{name}", type: :INTS, ints: v}
        end
      end

    %NodeProto{op_type: op_type, input: inputs, output: outputs, attribute: attribute}
  end
end
