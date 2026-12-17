defmodule Transmuter.Fusion do
  @moduledoc """
  Replaces normalizations and attention cores that an export writes as separate operators with one operator, and a `GatherElements` that reads rows of a table with a `Gather`.

  Many exports, for example from Optimum, write RMSNorm, LayerNorm and the attention core with primitive operators. `Transmuter.load!/2` replaces these subgraphs:

    * `Pow(x, 2)`, `ReduceMean`, `Add(eps)`, `Sqrt`, then `x / sqrt`, `x * (1 / sqrt)` or `x * Reciprocal(sqrt)`, then `Mul(weight)` becomes `SimplifiedLayerNormalization`.
    * `ReduceMean`, `Sub`, the RMSNorm of the difference, then `Mul(gamma)` and `Add(beta)` becomes `LayerNormalization`.
    * `MatMul(q, k)`, an optional `Mul` or `Div` by a scale, optional `Cast`s to float types, an optional `Where(keep, scores, fill)` or `Where(hide, fill, scores)` (also before a constant scale, as in GPT-J exports), an optional `Add(mask)`, optional `Cast`s to float types, `Softmax`, optional `Cast`s to float types, an optional pair of `Reshape` and `MatMul(probabilities, v)` becomes `AttentionCore` (see `Transmuter.Ops.Transformer`). GPT-2 exports write the attention core in this way, T5 exports cast the masked scores, and llama2.c exports cast the probabilities two times. When q and k are both a `Mul` by a factor, as the scaled q and k of `scaled_dot_product_attention` in the Florence-2 and moonshine exports, the factors become inputs of `AttentionCore`.

  `Transmuter.load!/2` also replaces a `GatherElements` that reads rows of a table with a `Gather`. `GatherElements(data, index, axis)` gives `out[..., j, k] = data[..., index[..., j, k], k]`, and `Gather(t, q)` gives `out[..., j, k] = t[q[..., j], k]`. The two are equal when the data repeats a value t only on the axes before `axis`, and the index repeats a value q only on the axes after `axis`. The GPT-J exports read their rotary table in this way: Expand and Tile repeat the static table to the batch, and they repeat `Unsqueeze(positions, -1)` to the width of the table. A `Gather` of a static table at the positions is a position read that `Transmuter.Generation.MergedDecoder` knows, so such a decoder can run with a KV buffer. The rewrite uses the static extents that the constants and the shape operators give (`Shape`, `Gather`, `Concat`, `Unsqueeze`, `ConstantOfShape`, `Range`, `Expand`, `Tile` and `Reshape`), with an unknown extent for a dynamic size. It holds when:

    * Expand and Tile give the data from t, t has the axes of the data from `axis` on, and the data has the extents of t on these axes.
    * Expand and Tile give the index from `Unsqueeze(q, the axes after axis)`, of the rank of the data, with a shape or repeats of 1 on `axis` and on the axes before it. When `axis` is the last axis, the index itself is q.
    * The index has the extents of t on the axes after `axis`. `Gather` gives the full rows of t, and `GatherElements` gives as many values as the index has. An extent that differs or that is not known keeps the `GatherElements`.

  The operators then use the fused kernels of `EMLX.Fast` on EMLX (see `Transmuter.Ops.emlx?/1`), and every other backend runs the same function as before.

  When a model moves to a backend, `matmuls/2` also merges the matmuls that read one input, such as q, k and v, into one matmul and a `Split`.

  Each replacement node has a `metadata_props` entry with the key `transmuter.fused`. Its value lists the op type and the name of each node that the replacement replaces, the anchor first, separated by ", ". `Transmuter.Graph` shows these lists.

  A subgraph matches only when the replacement computes the same function:

    * RMSNorm can omit a cast to float32 before the weight if the input to the normalization already has a cast to float32.
    * The exponent is 2, the numerator of `1 / sqrt` is 1, and eps and a `Mul` scale are constants with one value. A `Div` by a value that is not a constant becomes the divisor input of `AttentionCore`, which reads it when the graph runs.
    * A division of q by a positive scalar can supply the attention scale. A mask can broadcast directly or through `Expand(mask, Shape(scores))`.
    * The fill of the `Where` is a constant of at most -1.0e4, so the hidden keys get no weight. A `Where` before a constant scale has a fill that is at most -1.0e4 after the scale.
    * Eps is an f32, f16 or bf16 value. It has the type of x, so x is not f64.
    * `ReduceMean` reduces the axis -1 and keeps it.
    * The weight, gamma and beta are constants of at most one axis, so they broadcast only along the last axis.
    * No value inside the subgraph has a consumer outside it, also not a graph output or a subgraph.

  Without shapes at load time, `AttentionCore` checks the shapes when it runs and uses the fused kernel only for 4-D heads, or 3-D heads in the batch as in Whisper and TrOCR exports, with a softmax over the last axis. A `Reshape` pair of the probabilities, as in the Whisper exports of Xenova, must give back the shape of the probabilities. Else the core runs as the operators of the graph.
  """

  @compile {:no_warn_undefined, Transmuter.EMLX}

  alias Transmuter.Onnx.{AttributeProto, NodeProto, StringStringEntryProto}
  alias Transmuter.Ops

  @metadata_key "transmuter.fused"

  # The ONNX types FLOAT, FLOAT16 and BFLOAT16.
  @float_types [1, 10, 16]

  @doc """
  Rewrites the matching subgraphs of `graph` and of its subgraphs.

  `opset` is the ONNX opset of the model. `outer` holds the constant tensors of the enclosing graphs, by name.
  """
  def graph(graph, opset, outer \\ %{}) do
    constants = Map.merge(outer, constants(graph))
    nodes = Enum.map(graph.node, &subgraphs(&1, opset, constants))

    ctx = %{
      producers: Map.new(for node <- nodes, name <- node.output, do: {name, node}),
      uses:
        Enum.frequencies(
          Enum.flat_map(nodes, &Transmuter.dependencies/1) ++ Enum.map(graph.output, & &1.name)
        ),
      constants: constants,
      opset: opset
    }

    # Later anchors first, so a LayerNorm claims its Mul before an RMSNorm of the centered values.
    {fused, removed} =
      nodes
      |> Enum.reverse()
      |> Enum.reduce({%{}, MapSet.new()}, fn node, {fused, removed} ->
        with false <- MapSet.member?(removed, node.output),
             {replacement, matched} <- match(ctx, node),
             true <- closed?(ctx, matched),
             true <- Enum.all?(matched, &(not MapSet.member?(removed, &1.output))) do
          {Map.put(fused, node.output, record(replacement, matched)),
           Enum.reduce(matched, removed, &MapSet.put(&2, &1.output))}
        else
          _ -> {fused, removed}
        end
      end)

    nodes =
      Enum.flat_map(nodes, fn node ->
        cond do
          replacement = fused[node.output] -> [replacement]
          MapSet.member?(removed, node.output) -> []
          true -> [node]
        end
      end)

    %{graph | node: nodes}
  end

  # The replacement lists the op type and the name of each node that it replaces, the
  # anchor first, so a view of the graph can show what the fusion did.
  defp record(replacement, matched) do
    fused = Enum.map_join(matched, ", ", &String.trim_trailing("#{&1.op_type} #{&1.name}"))
    %{replacement | metadata_props: [%StringStringEntryProto{key: @metadata_key, value: fused}]}
  end

  defp subgraphs(node, opset, constants) do
    attribute =
      Enum.map(node.attribute, fn a ->
        %{
          a
          | g: a.g && graph(a.g, opset, constants),
            graphs: Enum.map(a.graphs, &graph(&1, opset, constants))
        }
      end)

    %{node | attribute: attribute}
  end

  defp constants(graph) do
    values =
      for node = %{op_type: "Constant", domain: domain} <- graph.node,
          domain in [nil, ""],
          t = Ops.attr(node, "value"),
          do: {hd(node.output), t}

    Map.merge(Map.new(graph.initializer, &{&1.name, &1}), Map.new(values))
  end

  defp match(ctx, node) do
    case node do
      %{op_type: "Mul"} -> rms_norm(ctx, node)
      %{op_type: "Add"} -> layer_norm(ctx, node)
      %{op_type: "MatMul"} -> attention(ctx, node)
      %{op_type: "GatherElements"} -> gather_elements(ctx, node)
      _ -> nil
    end
  end

  # Every value that a matched node computes, except the output of the anchor, is read
  # only by matched nodes.
  defp closed?(ctx, [anchor | inner]) do
    reads = Enum.frequencies(Enum.flat_map([anchor | inner], & &1.input))

    for node <- inner, name <- node.output do
      Map.get(ctx.uses, name, 0) == Map.get(reads, name, 0)
    end
    |> Enum.all?()
  end

  defp rms_norm(ctx, mul) do
    Enum.find_value(orders(mul.input), fn [y, weight] ->
      with true <- vector?(ctx, weight),
           {x, sqrt, scaled} <- rms_quotient(ctx, y),
           {^x, eps, square} <- mean_square(ctx, sqrt) do
        {fused(mul, "SimplifiedLayerNormalization", [x, weight], eps), [mul | scaled ++ square]}
      else
        _ -> nil
      end
    end)
  end

  defp rms_quotient(ctx, y) do
    case op(ctx, y, "Cast") do
      nil ->
        quotient(ctx, y)

      cast ->
        with 1 <- Ops.attr(cast, "to"),
             {x, sqrt, nodes} <- quotient(ctx, hd(cast.input)),
             input = %{} <- op(ctx, x, "Cast"),
             1 <- Ops.attr(input, "to") do
          {x, sqrt, [cast | nodes]}
        else
          _ -> nil
        end
    end
  end

  defp layer_norm(ctx, add) do
    Enum.find_value(orders(add.input), fn [scaled, beta] ->
      with true <- vector?(ctx, beta),
           mul = %{} <- op(ctx, scaled, "Mul"),
           [centered, gamma] <- Enum.find(orders(mul.input), &vector?(ctx, Enum.at(&1, 1))),
           {diff, sqrt, quotient} <- quotient(ctx, centered),
           {^diff, eps, square} <- mean_square(ctx, sqrt),
           sub = %{input: [x, mean]} <- op(ctx, diff, "Sub"),
           reduce = %{input: [^x | _]} <- op(ctx, mean, "ReduceMean"),
           true <- last_axis?(ctx, reduce) do
        {fused(add, "LayerNormalization", [x, gamma, beta], eps),
         [add, mul | quotient ++ square ++ [sub, reduce]]}
      else
        _ -> nil
      end
    end)
  end

  # y = x / s, x * (1 / s) or x * Reciprocal(s). Returns {x, s, nodes}.
  defp quotient(ctx, y) do
    cond do
      div = op(ctx, y, "Div") ->
        [x, s] = div.input
        {x, s, [div]}

      mul = op(ctx, y, "Mul") ->
        Enum.find_value(orders(mul.input), fn [x, r] ->
          cond do
            inv = op(ctx, r, "Reciprocal") ->
              {x, hd(inv.input), [mul, inv]}

            (inv = op(ctx, r, "Div")) && scalar(ctx, hd(inv.input)) == 1 ->
              {x, Enum.at(inv.input, 1), [mul, inv]}

            true ->
              nil
          end
        end)

      true ->
        nil
    end
  end

  # s = Sqrt(ReduceMean(Pow(x, 2)) + eps) over the last axis. Returns {x, eps, nodes}.
  defp mean_square(ctx, s) do
    with sqrt = %{} <- op(ctx, s, "Sqrt"),
         add = %{} <- op(ctx, hd(sqrt.input), "Add"),
         [mean, eps] <- Enum.find(orders(add.input), &epsilon(ctx, Enum.at(&1, 1))),
         reduce = %{} <- op(ctx, mean, "ReduceMean"),
         true <- last_axis?(ctx, reduce),
         pow = %{input: [x, exponent]} <- op(ctx, hd(reduce.input), "Pow"),
         true <- scalar(ctx, exponent) == 2 do
      {x, epsilon(ctx, eps), [sqrt, add, reduce, pow]}
    else
      _ -> nil
    end
  end

  # The probabilities are Softmax(scores + mask), optionally through Casts to float types,
  # and the mask is optional. The inputs of AttentionCore are q, k, v, the mask, the keys to
  # keep, the divisor of the scores and the shapes of a Reshape pair of the probabilities,
  # with "" for a missing one. Factors of q and k follow at 9 and 10, after the key mask of a
  # KV buffer (see Transmuter.Generation.MergedDecoder).
  defp attention(ctx, matmul = %{input: [probs, v]}) do
    {probs, split, merge, reshaped} = reshape_pair(ctx, probs)

    with {softmax, cast} <- through_cast(ctx, probs, "Softmax"),
         {logits, mask, masked} <- masked(ctx, hd(softmax.input)),
         {qk, scores} <- scores(ctx, logits) do
      default_axis = if ctx.opset >= 13, do: -1, else: 1
      [q, k, factors] = scores.operands

      node = %NodeProto{
        op_type: "AttentionCore",
        domain: "transmuter",
        name: matmul.name,
        input: [q, k, v, mask, scores.keep, scores.divisor, split, merge] ++ factors,
        output: matmul.output,
        attribute: [
          %AttributeProto{name: "scale", type: :FLOAT, f: scores.scale},
          %AttributeProto{name: "axis", type: :INT, i: Ops.attr(softmax, "axis", default_axis)},
          %AttributeProto{name: "fill", type: :FLOAT, f: scores.fill},
          %AttributeProto{name: "inverted", type: :INT, i: scores.inverted}
        ]
      }

      {node, [matmul, softmax | reshaped ++ cast ++ masked ++ scores.nodes ++ [qk]]}
    else
      _ -> nil
    end
  end

  # Some exports, such as the Whisper exports of Xenova, reshape the probabilities to 4-D
  # heads and back to the 3-D layout before the second MatMul. Without shapes, the pair is
  # not known to give back the same shape, so AttentionCore checks it when the graph runs.
  # Returns the input of the pair, its two shapes and its nodes.
  defp reshape_pair(ctx, name) do
    with merge = %{input: [split_out, merge_shape]} <- op(ctx, name, "Reshape"),
         split = %{input: [x, split_shape]} <- op(ctx, split_out, "Reshape"),
         true <- Enum.all?([merge, split], &(Ops.attr(&1, "allowzero", 0) == 0)) do
      {x, split_shape, merge_shape, [merge, split]}
    else
      _ -> {name, "", "", []}
    end
  end

  defp masked(ctx, z) do
    {sum, cast} = through_cast(ctx, z)

    with add = %{} <- op(ctx, sum, "Add"),
         [logits, mask] <- Enum.find(orders(add.input), &scores(ctx, hd(&1))) do
      {logits, mask, [add | cast]}
    else
      _ -> {z, "", []}
    end
  end

  # The scores are MatMul(q, k), an optional scale, optional Casts to float types, and an
  # optional Where that keeps the scores of some keys and gives the others a fill of at most
  # -1.0e4, which gives them no weight. Returns the MatMul and the parts of the scores.
  defp scores(ctx, name) do
    {name, keep, fill, inverted, kept} = kept(ctx, name)
    {name, cast} = through_cast(ctx, name)
    {product, scale, divisor, scaled} = scaled(ctx, name)

    # The Where can also come before a constant scale, as in the GPT-J exports: Where(keep, s,
    # fill) * scale is Where(keep, s * scale, fill * scale), which hides the keys when the
    # scaled fill is at most -1.0e4.
    {product, keep, fill, inverted, kept} =
      if kept == [] and divisor == "",
        do: kept(ctx, product, scale),
        else: {product, keep, fill, inverted, kept}

    if qk = op(ctx, product, "MatMul") do
      {[q, k, factors], factored} = factors(ctx, qk.input)
      {q, scale, divided} = if divisor == "", do: query_scale(ctx, q, scale), else: {q, scale, []}

      {qk,
       %{
         operands: [q, k, factors],
         inverted: inverted,
         scale: scale,
         divisor: divisor,
         keep: keep,
         fill: fill,
         nodes: kept ++ cast ++ scaled ++ factored ++ divided
       }}
    end
  end

  defp query_scale(ctx, name, scale) do
    with %{input: [q, divisor]} = node <- op(ctx, name, "Div"),
         1 <- ctx.uses[name],
         d when is_float(d) and d > 0 <- float_scalar(ctx, divisor) do
      {q, scale / d, [node]}
    else
      _ -> {name, scale, []}
    end
  end

  # q and k that are both a Mul that only the MatMul reads give their other operands and
  # their factors, as the scaled q and k of scaled_dot_product_attention. The factor is a
  # constant operand, or else the second one. Returns [q, k, the factor inputs] and the Muls.
  defp factors(ctx, [q, k]) do
    muls = Enum.map([q, k], &op(ctx, &1, "Mul"))

    if Enum.all?(muls, &(&1 && ctx.uses[hd(&1.output)] == 1)) do
      [[q, q_factor], [k, k_factor]] = Enum.map(muls, &factored(ctx, &1.input))
      {[q, k, ["", q_factor, k_factor]], muls}
    else
      {[q, k, []], []}
    end
  end

  defp factored(ctx, [a, b]), do: if(scalar(ctx, a), do: [b, a], else: [a, b])

  defp kept(ctx, name, scale \\ 1.0) do
    with %{input: [mask, yes, no]} = where <- op(ctx, name, "Where"),
         {scores, fill, inverted} <-
           Enum.find_value([{yes, no, 0}, {no, yes, 1}], fn {scores, fill, inverted} ->
             value = float_scalar(ctx, fill)
             if is_float(value) and value * scale <= -1.0e4, do: {scores, value * scale, inverted}
           end) do
      {mask, nodes} = broadcast_mask(ctx, mask, scores)
      {scores, mask, fill, inverted, [where | nodes]}
    else
      _ -> {name, "", 0.0, 0, []}
    end
  end

  # Where already broadcasts the mask to the scores. Remove the shape dependency
  # so the attention kernel can read the compact mask without computing the scores.
  defp broadcast_mask(ctx, mask, scores) do
    {input, casts} =
      case op(ctx, mask, "Cast") do
        %{input: [x]} = cast -> if Ops.attr(cast, "to") == 9, do: {x, [cast]}, else: {mask, []}
        nil -> {mask, []}
      end

    with %{input: [base, shape]} = expand <- op(ctx, input, "Expand"),
         %{input: [^scores], attribute: []} = shape_node <- op(ctx, shape, "Shape") do
      {base, [expand, shape_node | casts]}
    else
      _ -> {mask, []}
    end
  end

  # The node of op_type that computes name, directly or through Casts to float types.
  defp through_cast(ctx, name, op_type) do
    {inner, cast} = through_cast(ctx, name)
    if node = op(ctx, inner, op_type), do: {node, cast}
  end

  defp through_cast(ctx, name) do
    with cast = %{input: [inner]} <- op(ctx, name, "Cast"),
         true <- Ops.attr(cast, "to") in @float_types do
      {inner, casts} = through_cast(ctx, inner)
      {inner, [cast | casts]}
    else
      _ -> {name, []}
    end
  end

  # A Div by a value that is not a constant keeps the value as the divisor.
  defp scaled(ctx, scores) do
    with nil <- op(ctx, scores, "Div"),
         nil <- op(ctx, scores, "Mul") do
      {scores, 1.0, "", []}
    else
      node = %{op_type: "Div", input: [product, divisor]} ->
        case float_scalar(ctx, divisor) do
          nil -> {product, 1.0, divisor, [node]}
          c when c != 0 -> {product, 1 / c, "", [node]}
          _zero -> {scores, 1.0, "", []}
        end

      node = %{op_type: "Mul"} ->
        Enum.find_value(orders(node.input), {scores, 1.0, "", []}, fn [product, factor] ->
          if c = float_scalar(ctx, factor), do: {product, c, "", [node]}
        end)
    end
  end

  # GatherElements on axis a is Gather(t, q) when the data repeats t only on the axes before a
  # and the index repeats q only on the axes after a (see the module doc).
  defp gather_elements(ctx, node = %{input: [data, index]}) do
    {table, _sizes} = repeated(ctx, data)
    {unit, sizes} = repeated(ctx, index)

    with [_ | _] = data_extents <- extents(ctx, data),
         rank = length(data_extents),
         axis = Ops.attr(node, "axis", 0),
         axis = if(axis < 0, do: axis + rank, else: axis),
         table_extents when length(table_extents) == rank - axis <- extents(ctx, table),
         true <- Enum.all?(table_extents, &is_integer/1),
         true <- Enum.drop(data_extents, axis) == table_extents,
         true <- length(extents(ctx, unit) || []) == rank,
         index_extents when length(index_extents) == rank <- extents(ctx, index),
         true <- Enum.drop(index_extents, axis + 1) == tl(table_extents),
         true <- Enum.all?(sizes, &kept?(&1, rank, axis)),
         positions when positions != nil <- squeezed(ctx, unit, rank, axis) do
      gather = %NodeProto{
        op_type: "Gather",
        name: node.name,
        input: [table, positions],
        output: node.output
      }

      {gather, [node]}
    else
      _ -> nil
    end
  end

  # The value that Expand and Tile repeat to name, and the shape of each Expand and the repeats
  # of each Tile.
  defp repeated(ctx, name) do
    case ctx.producers[name] do
      %{op_type: op, domain: domain, input: [x, sizes]}
      when op in ["Expand", "Tile"] and domain in [nil, ""] ->
        {core, all} = repeated(ctx, x)
        {core, [values(ctx, sizes) | all]}

      _ ->
        {name, []}
    end
  end

  # A shape of Expand or the repeats of Tile, aligned from the last axis, are 1 on the axes up
  # to axis, so the index keeps the extents of its unit value there.
  defp kept?(sizes, rank, axis) when is_list(sizes) and length(sizes) <= rank do
    padded = List.duplicate(1, rank - length(sizes)) ++ sizes
    Enum.all?(Enum.take(padded, axis + 1), &(&1 == 1))
  end

  defp kept?(_sizes, _rank, _axis), do: false

  # The positions q of an index Unsqueeze(q, the axes after axis), or the index itself when
  # axis is the last.
  defp squeezed(_ctx, unit, rank, axis) when axis == rank - 1, do: unit

  defp squeezed(ctx, unit, rank, axis) do
    with node = %{input: [q | _]} <- op(ctx, unit, "Unsqueeze"),
         [_ | _] = axes <- unsqueeze_axes(ctx, node),
         true <-
           Enum.sort(Enum.map(axes, &if(&1 < 0, do: &1 + rank, else: &1))) ==
             Enum.to_list((axis + 1)..(rank - 1)) do
      q
    else
      _ -> nil
    end
  end

  defp unsqueeze_axes(ctx, node) do
    case node.input do
      [_x, axes] -> ints(ctx, axes)
      [_x] -> Ops.attr(node, "axes")
    end
  end

  # The extents of a value, an integer or :x for each axis, from the static shapes and the
  # shapes that Shape, Gather, Concat, Unsqueeze and ConstantOfShape build, or nil when its
  # rank is not known.
  defp extents(ctx, name) do
    case {ctx.constants[name], producer(ctx, name)} do
      {%{dims: dims}, _node} -> dims
      {nil, node = %{}} -> node_extents(ctx, node)
      _other -> nil
    end
  end

  defp node_extents(_ctx, %{op_type: "Range"}), do: [:x]

  defp node_extents(ctx, %{op_type: op, output: [out]}) when op in ["Shape", "Concat"] do
    with [_ | _] = values <- values(ctx, out), do: [length(values)]
  end

  defp node_extents(ctx, %{op_type: "ConstantOfShape", input: [shape]}), do: values(ctx, shape)

  defp node_extents(ctx, node = %{op_type: "Unsqueeze", input: [x | _]}) do
    with d when is_list(d) <- extents(ctx, x),
         [_ | _] = axes <- unsqueeze_axes(ctx, node) do
      rank = length(d) + length(axes)

      axes
      |> Enum.map(&if(&1 < 0, do: &1 + rank, else: &1))
      |> Enum.sort()
      |> Enum.reduce(d, &List.insert_at(&2, &1, 1))
    end
  end

  defp node_extents(ctx, %{op_type: "Expand", input: [x, shape]}) do
    with d when is_list(d) <- extents(ctx, x),
         sizes when is_list(sizes) <- values(ctx, shape) do
      rank = max(length(d), length(sizes))
      pad = &(List.duplicate(1, rank - length(&1)) ++ &1)
      Enum.zip_with(pad.(d), pad.(sizes), &broadcast_extent/2)
    end
  end

  defp node_extents(ctx, %{op_type: "Tile", input: [x, repeats]}) do
    with d when is_list(d) <- extents(ctx, x),
         sizes when length(sizes) == length(d) <- values(ctx, repeats) do
      Enum.zip_with(d, sizes, &if(is_integer(&1) and is_integer(&2), do: &1 * &2, else: :x))
    end
  end

  # A size of 0 copies the extent of the input, unless allowzero is 1, and -1 is not known.
  defp node_extents(ctx, node = %{op_type: "Reshape", input: [x, shape]}) do
    d = extents(ctx, x) || []
    copy? = Ops.attr(node, "allowzero", 0) == 0

    if sizes = values(ctx, shape) do
      sizes
      |> Enum.with_index()
      |> Enum.map(fn
        {0, i} when copy? -> Enum.at(d, i, :x)
        {size, _i} when is_integer(size) and size >= 0 -> size
        _other -> :x
      end)
    end
  end

  defp node_extents(_ctx, _node), do: nil

  defp broadcast_extent(1, b), do: b
  defp broadcast_extent(a, 1), do: a
  defp broadcast_extent(a, a), do: a
  defp broadcast_extent(_a, _b), do: :x

  # The values of a 1-D integer value, such as a shape, an integer or :x each.
  defp values(ctx, name) do
    node = producer(ctx, name)

    case {ctx.constants[name], node && node.op_type} do
      {%{dims: [_]}, _op} ->
        ints(ctx, name)

      {nil, "Shape"} when node.attribute == [] ->
        extents(ctx, hd(node.input))

      {nil, "Concat"} ->
        parts = Enum.map(node.input, &values(ctx, &1))
        if Enum.all?(parts), do: Enum.concat(parts)

      {nil, "Unsqueeze"} ->
        with [axis] when axis in [0, -1] <- unsqueeze_axes(ctx, node),
             size when size != nil <- element(ctx, hd(node.input)),
             do: [size]

      {nil, op} when op in ["Cast", "Identity"] ->
        values(ctx, hd(node.input))

      {nil, "ConstantOfShape"} ->
        with %{} = value <- Ops.attr(node, "value"),
             [fill] <- Nx.to_flat_list(Ops.tensor(value)),
             [size] when is_integer(size) <- values(ctx, hd(node.input)) do
          List.duplicate(fill, size)
        end

      _other ->
        nil
    end
  end

  # The value of an integer scalar, or :x. One value of a shape whose extents are not known is
  # :x.
  defp element(ctx, name) do
    node = producer(ctx, name)

    case {ctx.constants[name], node && node.op_type} do
      {%{dims: []}, _op} ->
        with [value] <- ints(ctx, name), do: value

      {nil, "Gather"} ->
        [data, index] = node.input

        with %{dims: []} <- ctx.constants[index],
             [i] <- ints(ctx, index) do
          case {values(ctx, data), op(ctx, data, "Shape")} do
            {[_ | _] = all, _shape} -> Enum.at(all, i, :x)
            {nil, %{}} -> :x
            _other -> nil
          end
        end

      {nil, op} when op in ["Cast", "Identity"] ->
        element(ctx, hd(node.input))

      _other ->
        nil
    end
  end

  defp producer(ctx, name) do
    case ctx.producers[name] do
      node = %{domain: domain} when domain in [nil, ""] -> node
      _other -> nil
    end
  end

  defp fused(anchor, op_type, inputs, eps) do
    %NodeProto{
      op_type: op_type,
      name: anchor.name,
      input: inputs,
      output: anchor.output,
      attribute: [
        %AttributeProto{name: "epsilon", type: :FLOAT, f: eps},
        %AttributeProto{name: "axis", type: :INT, i: -1}
      ]
    }
  end

  defp op(ctx, name, op_type) do
    case ctx.producers[name] do
      node = %{op_type: ^op_type, domain: domain} when domain in [nil, ""] -> node
      _ -> nil
    end
  end

  defp orders([a, b]), do: [[a, b], [b, a]]
  defp orders(_inputs), do: []

  defp last_axis?(ctx, reduce) do
    axes =
      case reduce.input do
        [_x, axes] -> ints(ctx, axes)
        [_x] -> Ops.attr(reduce, "axes")
      end

    axes == [-1] and Ops.attr(reduce, "keepdims", 1) == 1
  end

  defp vector?(ctx, name) do
    case ctx.constants[name] do
      %{dims: dims} -> length(dims) <= 1
      nil -> false
    end
  end

  # The value of an f32, f16 or bf16 constant with one element.
  defp epsilon(ctx, name) do
    case ctx.constants[name] do
      %{data_type: type} when type in @float_types -> scalar(ctx, name)
      _ -> nil
    end
  end

  defp float_scalar(ctx, name) do
    case scalar(ctx, name) do
      value when is_float(value) -> value
      _ -> nil
    end
  end

  defp scalar(ctx, name) do
    case value(ctx, name) do
      t = %Nx.Tensor{shape: shape} when tuple_size(shape) <= 1 ->
        if Nx.size(t) == 1, do: t |> Nx.reshape({}) |> Nx.to_number()

      _ ->
        nil
    end
  end

  defp ints(ctx, name) do
    case value(ctx, name) do
      t = %Nx.Tensor{} -> if Nx.Type.integer?(Nx.type(t)), do: Nx.to_flat_list(t)
      _ -> nil
    end
  end

  # External data of the main graph is not read yet, and these constants are small.
  defp value(ctx, name) do
    case ctx.constants[name] do
      t = %{data_location: location, dims: dims} when location != :EXTERNAL ->
        if Enum.product(dims) <= 16, do: Ops.tensor(t)

      _ ->
        nil
    end
  end

  @doc """
  Merges the matmuls of a moved model that read one input, such as q, k and v, or gate and up, into one matmul over the concatenated weights and a `Split` of its output. The weights concatenate once, here, so a compiled step does not concatenate them on each call, as the dot merger of XLA does with weights that are arguments.

  A matmul merges when it reads a non-empty input that another merged matmul also reads, and its weight is a two-axis float, packed Q4 or packed Q8 parameter that no other node, subgraph or graph output reads. A `MatMul` reads a `{K, N}` weight. A `MatMulNBits` reads the `{N, K}` weight of `Transmuter.move/2`, with no bias. The matmuls of a group have one op type, one weight type and one K. Packed weights must also have the same group size and the same types for the scales and biases. `evaluate` finishes each merged weight on the device. The merged node keeps the name of the first matmul and lists the matmuls that it replaces under the key `transmuter.fused`.
  """
  def matmuls(model, evaluate) do
    uses = use_counts(model)

    groups =
      model.nodes
      |> Enum.filter(&mergeable?(&1, model, uses))
      |> Enum.group_by(&merge_key(&1, model))
      |> Map.values()
      |> Enum.filter(&match?([_, _ | _], &1))
      |> Enum.reject(fn [first | _] ->
        {weight, output} = merged_names(first)

        Map.has_key?(uses, output) or Map.has_key?(uses, weight) or
          Map.has_key?(model.params, weight)
      end)

    # The model leaves the params, so the weights of a group have no reference after their
    # merge, and a garbage collection frees them before the next group concatenates. The device
    # memory then grows by one group at most, also on EMLX, where only a collection frees arrays.
    {params, model} = Map.pop!(model, :params)

    {replacements, params} =
      Enum.map_reduce(groups, params, fn group, params ->
        merged = merge(group, params, evaluate)
        :erlang.garbage_collect()
        merged
      end)

    replacements = Map.new(Enum.concat(replacements))

    nodes =
      Enum.flat_map(model.nodes, fn node -> Map.get(replacements, node.output, [node]) end)

    model |> Map.put(:params, params) |> Map.put(:nodes, nodes)
  end

  defp use_counts(model) do
    Enum.frequencies(Enum.flat_map(model.nodes, &Transmuter.dependencies/1) ++ model.outputs)
  end

  @doc false
  # Only a direct output projection with a private weight can change its vocabulary.
  def select_logits(model, ids) do
    with %{output: ["logits"], input: [_, w | _]} = node <- List.last(model.nodes),
         {type, [batch, seq, _]} <- model.output_types["logits"],
         true <- projection?(node, model, use_counts(model)),
         axis = 1 - contraction(node),
         weight = model.params[w],
         true <- Enum.all?(ids, &(&1 in 0..(Nx.axis_size(weight, axis) - 1))) do
      indices = Nx.tensor(ids, backend: Nx.BinaryBackend)

      selected =
        case weight.data do
          %{__struct__: EMLX.Backend} -> Transmuter.EMLX.take_weight(weight, indices, axis)
          _ -> Nx.take(weight, indices, axis: axis)
        end

      node = %{node | attribute: projection_attributes(node, length(ids))}

      {:ok,
       %{
         model
         | nodes: List.replace_at(model.nodes, -1, node),
           params: Map.put(model.params, w, selected),
           output_types: Map.put(model.output_types, "logits", {type, [batch, seq, length(ids)]})
       }}
    else
      _ -> :error
    end
  end

  defp mergeable?(node, model, uses) do
    projection?(node, model, uses) and
      weight_format(node.op_type, model.params[Enum.at(node.input, 1)]) != nil
  end

  defp weight_format("MatMulNBits", %{
         type: {:s, bits},
         data: %{quantization_config: %{mode: "affine", transpose: nil} = config}
       })
       when bits in [4, 8] do
    {bits, config.group_size, Nx.type(config.scales), Nx.type(config.biases)}
  end

  defp weight_format(_, weight) do
    if Nx.Type.float?(Nx.type(weight)), do: Nx.type(weight)
  end

  defp projection?(node = %{input: [a, w | rest]}, model, uses) do
    weight = model.params[w]

    node.op_type in ["MatMul", "MatMulNBits"] and node.domain in [nil, "", "com.microsoft"] and
      a != "" and Enum.all?(rest, &(&1 == "")) and uses[w] == 1 and
      match?(%Nx.Tensor{shape: {_, _}}, weight) and
      (node.op_type == "MatMul" or Nx.shape(weight) == nbits_shape(node))
  end

  defp projection?(_node, _model, _uses), do: false

  defp nbits_shape(node) do
    {k, n, _bits, _block_size} = Ops.Quantized.nbits_sizes(node)
    {n, k}
  end

  # A MatMul contracts the first axis of its weight, and a MatMulNBits the last.
  defp merge_key(node = %{input: [a, w | _]}, model) do
    weight = model.params[w]

    {node.op_type, a, weight_format(node.op_type, weight),
     Nx.axis_size(weight, contraction(node))}
  end

  defp contraction(%{op_type: "MatMul"}), do: 0
  defp contraction(%{op_type: "MatMulNBits"}), do: 1

  defp merged_names(node) do
    {Enum.at(node.input, 1) <> ":merged", hd(node.output) <> ":merged"}
  end

  defp merge(group = [first | _], params, evaluate) do
    weights = Enum.map(group, &params[Enum.at(&1.input, 1)])
    axis = 1 - contraction(first)
    sizes = Enum.map(weights, &Nx.axis_size(&1, axis))
    {name, output} = merged_names(first)

    merged = %{
      first
      | input: [hd(first.input), name | Enum.drop(first.input, 2)],
        output: [output],
        attribute: projection_attributes(first, Enum.sum(sizes))
    }

    split = %NodeProto{
      op_type: "Split",
      name: "#{first.name}:split",
      input: [output],
      output: Enum.map(group, &hd(&1.output)),
      attribute: [
        %AttributeProto{name: "axis", type: :INT, i: -1},
        %AttributeProto{name: "split", type: :INTS, ints: sizes}
      ]
    }

    weight =
      if Nx.Type.float?(Nx.type(hd(weights))),
        do: Nx.concatenate(weights, axis: axis),
        else: Transmuter.EMLX.concatenate_weights(weights)

    params =
      params
      |> Map.drop(Enum.map(group, &Enum.at(&1.input, 1)))
      |> Map.put(name, evaluate.(weight))

    # The merged node and the Split take the place of the first matmul, and the others go.
    replacements = [
      {first.output, [record(merged, group), split]} | Enum.map(tl(group), &{&1.output, []})
    ]

    {replacements, params}
  end

  defp projection_attributes(node = %{op_type: "MatMulNBits"}, n) do
    Enum.map(node.attribute, fn
      a = %{name: "N"} -> %{a | i: n}
      a -> a
    end)
  end

  defp projection_attributes(node, _n), do: node.attribute
end
