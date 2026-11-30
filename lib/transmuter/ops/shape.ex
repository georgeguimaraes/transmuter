defmodule Transmuter.Ops.Shape do
  @moduledoc """
  Operators that build, cast, reshape, index, scatter or reorder tensors. Values that decide output shapes must be known: static, or read while the model runs eagerly, as at a graph break of `Transmuter.compile/3`.
  """

  import Transmuter.Ops,
    only: [
      attr: 2,
      attr: 3,
      dtype: 1,
      empty: 2,
      empty?: 1,
      known!: 2,
      known?: 1,
      normalize_axis: 2,
      on_axis: 3,
      scalar!: 1,
      split_along: 3,
      static?: 1,
      static_tensor: 2,
      tensor: 1,
      values!: 1,
      values_or_attr: 3
    ]

  @op_types ~w(Cast Constant ConstantOfShape Expand Tile Squeeze Size Shape Gather Concat
               Unsqueeze Reshape Slice Transpose Identity CastLike Range Split Pad DepthToSpace
               SpaceToDepth ScatterElements GatherND ScatterND Flatten Trilu OneHot
               GatherElements EyeLike NonZero ReverseSequence Scatter BitCast Unique Compress)

  @doc false
  def op_types, do: @op_types

  @doc false
  def apply(node, inputs), do: node |> op(inputs) |> List.wrap()

  # A cast to BOOL (9) is true for every value that is not zero.
  defp op(node = %{op_type: "Cast"}, [a]) do
    case attr(node, "to") do
      9 -> Nx.not_equal(a, 0)
      to -> Nx.as_type(a, dtype(to))
    end
  end

  defp op(node = %{op_type: "BitCast"}, [a]), do: Nx.bitcast(a, dtype(attr(node, "to")))

  defp op(node = %{op_type: "Constant"}, []) do
    case node.attribute do
      [%{name: "value", t: t}] -> tensor(t)
      [%{name: "value_int", i: i}] -> static_tensor(i, :s64)
      [%{name: "value_ints", ints: ints}] -> static_tensor(ints, :s64)
      [%{name: "value_float", f: f}] -> static_tensor(f, :f32)
      [%{name: "value_floats", floats: fs}] -> static_tensor(fs, :f32)
      [%{name: "value_string", s: s}] -> {:strings, {}, [s]}
      [%{name: "value_strings", strings: values}] -> {:strings, {length(values)}, values}
      [%{name: name}] -> raise ArgumentError, "Constant #{name} is not supported"
    end
  end

  defp op(node = %{op_type: "ConstantOfShape"}, [shape]) do
    value =
      node |> attr("value") |> then(&if(&1, do: tensor(&1), else: static_tensor([0.0], :f32)))

    dims = values!(shape)

    # The fill value is a constant of the default backend, so a traced function builds the
    # output on the device.
    if 0 in dims,
      do: empty(List.to_tuple(dims), Nx.type(value)),
      else:
        value
        |> Nx.reshape({})
        |> Nx.to_number()
        |> Nx.tensor(type: Nx.type(value))
        |> Nx.broadcast(List.to_tuple(dims))
  end

  defp op(%{op_type: "Expand"}, [a, shape]) do
    out = expand_shape(Tuple.to_list(Nx.shape(a)), values!(shape))
    pad = List.duplicate(1, tuple_size(out) - Nx.rank(a)) ++ Tuple.to_list(Nx.shape(a))

    if 0 in Tuple.to_list(out),
      do: empty(out, Nx.type(a)),
      else: a |> Nx.reshape(List.to_tuple(pad)) |> Nx.broadcast(out)
  end

  defp op(%{op_type: "Tile"}, [a, repeats]) do
    repeats = values!(repeats)

    if 0 in repeats do
      shape = a |> Nx.shape() |> Tuple.to_list() |> Enum.zip_with(repeats, &*/2)
      empty(List.to_tuple(shape), Nx.type(a))
    else
      Nx.tile(a, repeats)
    end
  end

  # A reshape, as for Unsqueeze: a compiled Nx.squeeze of a squeeze raises when an axis of the
  # inner squeeze comes after an axis of the outer one (merge_squeeze/3 of Nx.Defn.Expr, nx
  # 1.1.0), as in the two squeezes of the rotary table of the merged llama2.c export.
  defp op(node = %{op_type: "Squeeze"}, [a | rest]) do
    dims = a |> Nx.shape() |> Tuple.to_list()

    axes =
      case values_or_attr(node, List.first(rest), "axes") do
        nil -> for {1, axis} <- Enum.with_index(dims), do: axis
        axes -> Enum.map(axes, &normalize_axis(&1, length(dims)))
      end

    unless Enum.all?(axes, &(Enum.at(dims, &1) == 1)) do
      raise ArgumentError,
            "Squeeze takes axes of size 1, got #{inspect(axes)} of #{inspect(dims)}"
    end

    shape = for {dim, axis} <- Enum.with_index(dims), axis not in axes, do: dim
    Nx.reshape(a, List.to_tuple(shape))
  end

  defp op(%{op_type: "Size"}, [a]), do: a |> Nx.shape() |> Tuple.product() |> static_tensor(:s64)

  # start and end (opset 15) slice the dims, and are clamped to the rank like Slice.
  defp op(node = %{op_type: "Shape"}, [a]) do
    dims = a |> Nx.shape() |> Tuple.to_list()
    rank = length(dims)
    clamp = &(&1 |> normalize_axis(rank) |> max(0) |> min(rank))
    first = clamp.(attr(node, "start", 0))
    count = max(clamp.(attr(node, "end", rank)) - first, 0)
    dims |> Enum.slice(first, count) |> static_tensor(:s64)
  end

  defp op(node = %{op_type: "Gather"}, [data, indices]) do
    axis = normalize_axis(attr(node, "axis", 0), Nx.rank(data))
    indices = wrap_negative(indices, Nx.axis_size(data, axis))

    # EMLX 0.6 gives a wrong gradient for a take on an axis other than 0,
    # so other axes move to the front, gather there and move back.
    if axis == 0 do
      Nx.take(data, indices, axis: 0)
    else
      rank = Nx.rank(data)
      front = [axis | Enum.to_list(0..(rank - 1)) -- [axis]]
      gathered = data |> Nx.transpose(axes: front) |> Nx.take(indices, axis: 0)
      index_rank = Nx.rank(indices)

      back =
        Enum.to_list(index_rank..(index_rank + axis - 1)//1) ++
          Enum.to_list(0..(index_rank - 1)//1) ++
          Enum.to_list((index_rank + axis)..(Nx.rank(gathered) - 1)//1)

      Nx.transpose(gathered, axes: back)
    end
  end

  defp op(node = %{op_type: "Concat"}, inputs), do: concatenate(inputs, attr(node, "axis"))

  defp op(node = %{op_type: "Unsqueeze"}, [a | rest]) do
    axes = values_or_attr(node, List.first(rest), "axes")
    out_rank = Nx.rank(a) + length(axes)

    axes
    |> Enum.map(&normalize_axis(&1, out_rank))
    |> Enum.sort()
    |> Enum.reduce(a, fn axis, acc ->
      acc |> Nx.shape() |> Tuple.insert_at(axis, 1) |> then(&Nx.reshape(acc, &1))
    end)
  end

  defp op(%{op_type: "Reshape"}, [a, shape]) do
    dims =
      shape
      |> values!()
      |> Enum.with_index()
      |> Enum.map(fn
        {0, i} -> elem(Nx.shape(a), i)
        {-1, _} -> :auto
        {d, _} -> d
      end)

    Nx.reshape(a, List.to_tuple(dims))
  end

  defp op(%{op_type: "Slice"}, [data, starts, ends | rest]) do
    starts = values!(starts)
    ends = values!(ends)

    axes = optional_ints(Enum.at(rest, 0), Enum.to_list(0..(length(starts) - 1)))
    steps = optional_ints(Enum.at(rest, 1), List.duplicate(1, length(starts)))

    [starts, ends, axes, steps]
    |> Enum.zip()
    |> Enum.reduce(data, fn {s, e, ax, step}, acc ->
      shape = Nx.shape(acc)
      ax = normalize_axis(ax, tuple_size(shape))
      dim = elem(shape, ax)
      s = if s < 0, do: s + dim, else: s
      e = if e < 0, do: e + dim, else: e

      indices =
        if step > 0,
          do: Enum.to_list(min(max(s, 0), dim)..(min(max(e, 0), dim) - 1)//step),
          else: Enum.to_list(min(max(s, 0), dim - 1)..(min(max(e, -1), dim - 1) + 1)//step)

      cond do
        indices == [] or empty?(acc) -> empty(put_elem(shape, ax, length(indices)), Nx.type(acc))
        step == 1 -> Nx.slice_along_axis(acc, hd(indices), length(indices), axis: ax)
        true -> Nx.take(acc, static_tensor(indices, :s64), axis: ax)
      end
    end)
  end

  defp op(node = %{op_type: "Transpose"}, [a]) do
    perm = attr(node, "perm", Enum.reverse(0..(Nx.rank(a) - 1)//1))
    Nx.transpose(a, axes: perm)
  end

  defp op(%{op_type: "Identity"}, [a]), do: a

  defp op(%{op_type: "CastLike"}, [a, like]), do: Nx.as_type(a, Nx.type(like))

  defp op(%{op_type: "Range"}, [start_t, limit, delta]) do
    [start, limit, delta] = Enum.map([start_t, limit, delta], &scalar!/1)
    n = max(ceil((limit - start) / delta), 0)

    static_tensor(Enum.map(0..(n - 1)//1, &(start + &1 * delta)), Nx.type(start_t))
  end

  defp op(node = %{op_type: "Split"}, [a | rest]) do
    axis = normalize_axis(attr(node, "axis", 0), Nx.rank(a))
    dim = Nx.axis_size(a, axis)
    n_out = length(node.output)
    chunk = ceil(dim / n_out)

    sizes =
      values_or_attr(node, List.first(rest), "split") ||
        Enum.map(0..(n_out - 1), &((dim - &1 * chunk) |> min(chunk) |> max(0)))

    split_along(a, sizes, axis)
  end

  defp op(node = %{op_type: "Pad"}, [a | rest]) do
    mode = attr(node, "mode", "constant")

    {pads, value, axes} =
      case rest do
        [] ->
          {attr(node, "pads"), attr(node, "value", 0.0), nil}

        [pads | more] ->
          {values!(pads), Enum.at(more, 0) || 0, Enum.at(more, 1) && values!(Enum.at(more, 1))}
      end

    rank = Nx.rank(a)
    axes = Enum.map(axes || Enum.to_list(0..(rank - 1)), &normalize_axis(&1, rank))
    {lo, hi} = Enum.split(pads, length(axes))
    by_axis = Map.new(Enum.zip([axes, lo, hi]), fn {ax, l, h} -> {ax, {l, h, 0}} end)

    if mode == "constant" do
      Nx.pad(
        a,
        value |> Nx.as_type(Nx.type(a)) |> Nx.reshape({}),
        Enum.map(0..(rank - 1), &Map.get(by_axis, &1, {0, 0, 0}))
      )
    else
      # As in ONNX Runtime, negative pads crop first, and the padding repeats the cropped
      # values. Each output position reads one input position.
      Enum.reduce(by_axis, a, fn {ax, {l, h, 0}}, acc ->
        start = max(-l, 0)
        n = Nx.axis_size(acc, ax) - start - max(-h, 0)
        indices = for i <- -max(l, 0)..(n + max(h, 0) - 1)//1, do: start + pad_index(mode, i, n)
        Nx.take(acc, static_tensor(indices, :s64), axis: ax)
      end)
    end
  end

  defp op(node = %{op_type: "DepthToSpace"}, [a]) do
    b = attr(node, "blocksize")
    {n, c, h, w} = Nx.shape(a)

    case attr(node, "mode", "DCR") do
      "DCR" ->
        a |> Nx.reshape({n, b, b, div(c, b * b), h, w}) |> Nx.transpose(axes: [0, 3, 4, 1, 5, 2])

      "CRD" ->
        a |> Nx.reshape({n, div(c, b * b), b, b, h, w}) |> Nx.transpose(axes: [0, 1, 4, 2, 5, 3])

      mode ->
        raise ArgumentError, "DepthToSpace mode #{inspect(mode)} is unknown"
    end
    |> Nx.reshape({n, div(c, b * b), h * b, w * b})
  end

  defp op(node = %{op_type: "SpaceToDepth"}, [x]) do
    b = attr(node, "blocksize")
    {n, c, h, w} = Nx.shape(x)

    x
    |> Nx.reshape({n, c, div(h, b), b, div(w, b), b})
    |> Nx.transpose(axes: [0, 3, 5, 1, 2, 4])
    |> Nx.reshape({n, c * b * b, div(h, b), div(w, b)})
  end

  # Each update goes to its own coordinates with the index replacing the axis coordinate.
  # Scatter is the old name of ScatterElements.
  defp op(node = %{op_type: scatter}, [data, indices, updates])
       when scatter in ["ScatterElements", "Scatter"] do
    rank = Nx.rank(data)
    axis = normalize_axis(attr(node, "axis", 0), rank)
    # A reduction other than add reads the coordinates on the host, so known indices make
    # static coordinates.
    reduction = attr(node, "reduction", "none")

    indices =
      if reduction not in ["none", "add"] and known?(indices),
        do: known!(indices, "the scatter indices"),
        else: indices

    iota_opts = if static?(indices), do: [backend: Nx.BinaryBackend], else: []
    indices = wrap_negative(indices, Nx.axis_size(data, axis))
    shape = Nx.shape(indices)

    coords =
      for a <- 0..(rank - 1) do
        if a == axis,
          do: Nx.as_type(indices, :s64),
          else: Nx.iota(shape, [axis: a, type: :s64] ++ iota_opts)
      end
      |> Nx.stack(axis: -1)
      |> Nx.reshape({:auto, rank})

    scatter(data, coords, Nx.reshape(updates, {:auto}), reduction, [])
  end

  defp op(node = %{op_type: "GatherND"}, [data, indices]) do
    batch_dims = attr(node, "batch_dims", 0)
    k = elem(Nx.shape(indices), Nx.rank(indices) - 1)

    dims =
      data |> Nx.shape() |> Tuple.to_list() |> Enum.slice(batch_dims, k) |> static_tensor(:s64)

    indices = indices |> Nx.as_type(:s64) |> wrap_negative(dims)
    outer = indices |> Nx.shape() |> Tuple.delete_at(Nx.rank(indices) - 1)

    batch_coords =
      for a <- 0..(batch_dims - 1)//1,
          do: outer |> Nx.iota(axis: a, type: :s64) |> Nx.new_axis(-1)

    full = Nx.concatenate(batch_coords ++ [indices], axis: -1)
    Nx.gather(data, full, axes: Enum.to_list(0..(batch_dims + k - 1)))
  end

  defp op(node = %{op_type: "ScatterND"}, [data, indices, updates]) do
    k = elem(Nx.shape(indices), Nx.rank(indices) - 1)
    n = div(Nx.size(indices), k)
    slice = data |> Nx.shape() |> Tuple.to_list() |> Enum.drop(k)

    scatter(
      data,
      Nx.reshape(indices, {n, k}),
      Nx.reshape(updates, List.to_tuple([n | slice])),
      attr(node, "reduction", "none"),
      axes: Enum.to_list(0..(k - 1))
    )
  end

  defp op(node = %{op_type: "Flatten"}, [a]) do
    axis = normalize_axis(attr(node, "axis", 1), Nx.rank(a))
    {outer, inner} = a |> Nx.shape() |> Tuple.to_list() |> Enum.split(axis)
    Nx.reshape(a, {Enum.product(outer), Enum.product(inner)})
  end

  defp op(node = %{op_type: "Trilu"}, [x | k]) do
    k =
      case k do
        [k] when k != nil -> Nx.reshape(k, {})
        _ -> 0
      end

    rank = Nx.rank(x)
    shape = Nx.shape(x)
    diff = Nx.subtract(Nx.iota(shape, axis: rank - 1), Nx.iota(shape, axis: rank - 2))

    keep =
      if attr(node, "upper", 1) == 1, do: Nx.greater_equal(diff, k), else: Nx.less_equal(diff, k)

    Nx.select(keep, x, Nx.tensor(0, type: Nx.type(x)))
  end

  defp op(node = %{op_type: "OneHot"}, [indices, depth, values]) do
    [depth] = depth |> known!("the OneHot depth") |> Nx.to_flat_list() |> Enum.map(&trunc/1)
    axis = normalize_axis(attr(node, "axis", -1), Nx.rank(indices) + 1)
    indices = wrap_negative(indices, depth)
    expanded = Nx.new_axis(indices, axis)
    shape = expanded |> Nx.shape() |> put_elem(axis, depth)
    hot = Nx.equal(Nx.broadcast(expanded, shape), Nx.iota(shape, axis: axis))
    Nx.select(hot, values[1], values[0])
  end

  defp op(node = %{op_type: "GatherElements"}, [data, indices]) do
    axis = normalize_axis(attr(node, "axis", 0), Nx.rank(data))
    Nx.take_along_axis(data, wrap_negative(indices, Nx.axis_size(data, axis)), axis: axis)
  end

  defp op(node = %{op_type: "EyeLike"}, [a]) do
    {r, c} = Nx.shape(a)
    type = if t = attr(node, "dtype"), do: dtype(t), else: Nx.type(a)
    Nx.equal(Nx.add(Nx.iota({r, 1}), attr(node, "k", 0)), Nx.iota({1, c})) |> Nx.as_type(type)
  end

  # The output shape depends on the data, so NonZero only works on values known at trace time.
  defp op(%{op_type: "NonZero"}, [a]) do
    a = known!(a, "the NonZero input")
    rank = Nx.rank(a)
    a = if rank == 0, do: Nx.reshape(a, {1}), else: a

    coords =
      a
      |> Nx.to_flat_list()
      |> Enum.with_index()
      |> Enum.reject(fn {v, _} -> v == 0 end)
      |> Enum.map(&unravel(elem(&1, 1), Nx.shape(a)))

    if coords == [],
      do: empty({Nx.rank(a), 0}, :s64),
      else: coords |> Enum.zip_with(& &1) |> static_tensor(:s64)
  end

  # Slices along the axis (or values of the flattened input) are compared as lists, in
  # the same lexicographic order as ONNX Runtime.
  defp op(node = %{op_type: "Unique"}, [x]) do
    x = known!(x, "the Unique input")

    {x, axis} =
      case attr(node, "axis") do
        nil -> {Nx.reshape(x, {:auto}), 0}
        axis -> {x, normalize_axis(axis, Nx.rank(x))}
      end

    rows =
      x
      |> Nx.transpose(axes: [axis | Enum.to_list(0..(Nx.rank(x) - 1)) -- [axis]])
      |> Nx.reshape({Nx.axis_size(x, axis), :auto})
      |> Nx.to_list()
      |> Enum.with_index()

    groups =
      Enum.reduce(rows, %{}, fn {row, i}, acc ->
        Map.update(acc, row, {i, 1}, fn {first, n} -> {first, n + 1} end)
      end)

    order =
      if attr(node, "sorted", 1) == 1,
        do: groups |> Map.keys() |> Enum.sort(),
        else: groups |> Enum.sort_by(fn {_, {first, _}} -> first end) |> Enum.map(&elem(&1, 0))

    position = order |> Enum.with_index() |> Map.new()
    firsts = Enum.map(order, &elem(groups[&1], 0))

    [
      Nx.take(x, static_tensor(firsts, :s64), axis: axis),
      static_tensor(firsts, :s64),
      static_tensor(Enum.map(rows, fn {row, _} -> position[row] end), :s64),
      static_tensor(Enum.map(order, &elem(groups[&1], 1)), :s64)
    ]
  end

  # Only the condition decides the output size, so the data can be traced.
  defp op(node = %{op_type: "Compress"}, [x, condition]) do
    condition = known!(condition, "the Compress condition")

    {x, axis} =
      case attr(node, "axis") do
        nil -> {Nx.reshape(x, {:auto}), 0}
        axis -> {x, normalize_axis(axis, Nx.rank(x))}
      end

    indices =
      condition
      |> Nx.to_flat_list()
      |> Enum.take(Nx.axis_size(x, axis))
      |> Enum.with_index()
      |> Enum.flat_map(fn {keep, i} -> if keep != 0, do: [i], else: [] end)

    if indices == [],
      do: empty(put_elem(Nx.shape(x), axis, 0), Nx.type(x)),
      else: Nx.take(x, static_tensor(indices, :s64), axis: axis)
  end

  defp op(node = %{op_type: "ReverseSequence"}, [x, lens]) do
    {batch_axis, time_axis} = {attr(node, "batch_axis", 1), attr(node, "time_axis", 0)}
    shape = Nx.shape(x)
    t = Nx.iota(shape, axis: time_axis, type: :s64)

    lens = lens |> Nx.as_type(:s64) |> on_axis(tuple_size(shape), batch_axis)
    index = Nx.select(Nx.less(t, lens), Nx.subtract(Nx.subtract(lens, 1), t), t)
    Nx.take_along_axis(x, index, axis: time_axis)
  end

  defp wrap_negative(indices, dim),
    do: Nx.select(Nx.less(indices, 0), Nx.add(indices, dim), indices)

  defp optional_ints(nil, default), do: default
  defp optional_ints(t, _default), do: values!(t)

  # The input position that position i of a padded axis of size n reads: the nearest
  # edge, the mirror image that does not repeat the edge, or i modulo n.
  defp pad_index("edge", i, n), do: i |> max(0) |> min(n - 1)
  defp pad_index("wrap", i, n), do: Integer.mod(i, n)
  defp pad_index("reflect", _i, 1), do: 0

  defp pad_index("reflect", i, n) do
    j = Integer.mod(i, 2 * (n - 1))
    if j < n, do: j, else: 2 * (n - 1) - j
  end

  defp pad_index(mode, _i, _n), do: raise(ArgumentError, "Pad mode #{inspect(mode)} is unknown")

  @doc """
  Concatenates tensors and zero-size values along `axis`. Zero-size values add nothing, so they are left out.
  """
  def concatenate(values, axis) do
    shapes = Enum.map(values, &Nx.shape/1)
    axis = normalize_axis(axis, tuple_size(hd(shapes)))

    case Enum.reject(values, &empty?/1) do
      [] ->
        size = shapes |> Enum.map(&elem(&1, axis)) |> Enum.sum()
        empty(put_elem(hd(shapes), axis, size), Nx.type(hd(values)))

      tensors ->
        Nx.concatenate(tensors, axis: axis)
    end
  end

  defp unravel(index, shape) do
    shape
    |> Tuple.to_list()
    |> Enum.reverse()
    |> Enum.map_reduce(index, fn dim, rest -> {rem(rest, dim), div(rest, dim)} end)
    |> elem(0)
    |> Enum.reverse()
  end

  # A scatter without updates gives the data, and zero-size updates stay on the host.
  defp scatter(data, coords, updates, reduction, opts) do
    if empty?(updates), do: data, else: update(data, coords, updates, reduction, opts)
  end

  # Updates to one position apply in order. A reduction other than add reads the value
  # that the updates before it left, so with known indices each round applies the next
  # update of every position.
  defp update(data, coords, updates, "none", opts), do: put(data, coords, updates, opts)
  defp update(data, coords, updates, "add", opts), do: indexed_add(data, coords, updates, opts)

  defp update(data, coords, updates, reduction, opts) do
    combine =
      case reduction do
        "mul" -> &Nx.multiply/2
        "max" -> &Nx.max/2
        "min" -> &Nx.min/2
        _ -> raise ArgumentError, "scatter reduction #{inspect(reduction)} is unknown"
      end

    coords
    |> known!("the indices of a scatter with reduction #{reduction}")
    |> Nx.to_list()
    |> Enum.with_index()
    |> Enum.map_reduce(%{}, fn {row, j}, seen ->
      {{Map.get(seen, row, 0), j}, Map.update(seen, row, 1, &(&1 + 1))}
    end)
    |> elem(0)
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Enum.sort()
    |> Enum.reduce(data, fn {_round, updated}, acc ->
      updated = static_tensor(updated, :s64)
      at = Nx.take(coords, updated, axis: 0)
      new = combine.(Nx.gather(acc, at, opts), Nx.take(updates, updated, axis: 0))
      put(acc, at, new, opts)
    end)
  end

  # EMLX 0.6 (MLX 0.32.4) does not scatter 64-bit integers on the GPU: "GPU scatter does not
  # yet support int64". A 64-bit add scatters the four
  # 16-bit limbs of the updates as 32-bit sums and adds them back, which is exact while
  # fewer than 2^15 updates go to one position.
  defp indexed_add(data, coords, updates, opts) do
    case Nx.type(data) do
      {kind, 64} when kind in [:s, :u] ->
        zeros = Nx.broadcast(Nx.tensor(0, type: :s32), Nx.shape(data))

        for k <- 0..3, reduce: data do
          acc ->
            limb = updates |> Nx.right_shift(16 * k) |> Nx.bitwise_and(0xFFFF) |> Nx.as_type(:s32)
            sums = zeros |> Nx.indexed_add(coords, limb, opts) |> Nx.as_type(Nx.type(data))
            Nx.add(acc, Nx.left_shift(sums, 16 * k))
        end

      _type ->
        Nx.indexed_add(data, coords, updates, opts)
    end
  end

  # EMLX 0.6 does not scatter 64-bit integers on the GPU. For them, the scatter writes the
  # number of each update into a map of 32-bit integers, and a gather takes the values. The
  # indices address the leading axes of data, all of them without :axes.
  defp put(data, indices, updates, opts) do
    case Nx.type(data) do
      {kind, 64} when kind in [:s, :u] ->
        {outer, _inner} =
          data |> Nx.shape() |> Tuple.to_list() |> Enum.split(Nx.axis_size(indices, 1))

        count = Nx.axis_size(indices, 0)

        source =
          Nx.tensor(-1, type: :s32)
          |> Nx.broadcast(List.to_tuple(outer))
          |> Nx.indexed_put(indices, Nx.iota({count}, type: :s32), opts)

        written =
          source
          |> Nx.greater_equal(0)
          |> Nx.broadcast(Nx.shape(data), axes: Enum.to_list(0..(length(outer) - 1)))

        Nx.select(written, Nx.take(updates, Nx.max(source, 0), axis: 0), data)

      _type ->
        Nx.indexed_put(data, indices, updates, opts)
    end
  end

  @doc false
  # The output shape of Expand, the numpy broadcast of the shape of x and the target, aligned
  # from the last axis. Two dimensions broadcast when they are equal or one of them is 1, so a
  # dimension of 0 takes only 0 or 1. Other dimensions raise, as in ONNX Runtime: a silent
  # shape gives wrong values far from its cause, such as the causal mask of the
  # onnxruntime-genai export of DeepSeek-R1-Distill-Qwen, a [seq, seq] triangle that it
  # expands to [seq, past + seq].
  def expand_shape(dims, target) do
    rank = max(length(dims), length(target))
    pad = &(List.duplicate(1, rank - length(&1)) ++ &1)

    pad.(dims)
    |> Enum.zip_with(pad.(target), fn
      d, d ->
        d

      1, t ->
        t

      d, 1 ->
        d

      _d, _t ->
        raise ArgumentError,
              "Expand cannot broadcast the shape #{inspect(List.to_tuple(dims))} to #{inspect(List.to_tuple(target))}"
    end)
    |> List.to_tuple()
  end
end
