defmodule Transmuter.Ops.Transformer do
  @moduledoc """
  Attention, linear attention, KV cache writes, rotary embedding and normalization. The same op type can be the ONNX standard op (opset 23) or the com.microsoft op from ORT exporters, so the domain decides the input layout.

  On EMLX (see `Transmuter.Ops.emlx?/1`), the normalizations and the attention core run as fused kernels of `EMLX.Fast`. The kernels take f16 and bf16 values as they are and accumulate in f32. Attention with a softcap keeps the Nx operations, because the kernel has no softcap. The Nx operations compute f16 and bf16 values in f32 (see `Transmuter.Ops.widen/2`).

  All attention ops share one attention core with the scale, the softcap, the masks and the grouping of key and value heads. When the causal mask is the only mask, it runs as the causal kernel, which builds no mask. Other masks become one additive mask for the kernel. The attention core is the `Nx.block/4` of `Transmuter.Ops.Attention` on every backend, so a compiler can run it as one kernel, such as the cuDNN flash attention on EXLA CUDA.

  Without the kernel, the attention core builds the scores of the query rows, in f32 or in the wider float type of q and k. When the scores of all rows take more than 256 MiB, the core runs on chunks of query rows, one chunk at a time. The rows split into the fewest chunks whose scores fit in 256 MiB, with the same number of rows in each chunk. A chunk has at least one row, so when the scores of one row take more than 256 MiB, the scores of a chunk take more too. Each row has its own softmax over all keys, so the chunks give the values of all rows at once. For example, a 1540x1540 image in the vision encoder of Ministral 3 has 12100 query rows and scores of 9.4 GB, which become 35 chunks of 346 rows and 268 MB.

  `AttentionCore` (domain `transmuter`) is the attention core that `Transmuter.Fusion` finds in a graph: `softmax(where(keep, q · k * scale / divisor, fill) + mask) · v`, with the `MatMul` broadcasting of ONNX and the softmax along its `axis` attribute. When `inverted` is 1, a true mask value hides the key. Its inputs are q, k, v and the optional mask, keep, divisor, the two shapes of a `Reshape` pair of the probabilities, the key mask of a KV buffer (see `Transmuter.Generation.MergedDecoder`) and the factors of q and k, which multiply q and k before their product. Its `k` is the right operand of the first `MatMul`. A factor that the host can read becomes part of the scale. It runs as the shared attention core, the kernel on EMLX or the chunks of query rows, when q, k and v are 4-D heads of the same batch, or 3-D with the heads in the batch, the softmax is along the last axis, the masks broadcast to the scores, the host can read the divisor and the `Reshape` pair gives back the shape of the probabilities. The other layouts keep the plain operations of the graph and build the scores of all rows at once: the `MatMul` broadcasting, a divisor tensor, a softmax along another axis and a `Reshape` pair do not split by query row.
  """

  @compile {:no_warn_undefined, EMLX.Fast}

  alias Nx.Defn.Expr
  alias Transmuter.Ops
  alias Transmuter.Ops.Attention

  import Transmuter.Ops,
    only: [
      add_optional: 2,
      along_axis: 3,
      attr: 2,
      attr: 3,
      broadcast_shape: 1,
      emlx?: 1,
      emlx_norm: 4,
      mlx_attention: 4,
      empty?: 1,
      known!: 2,
      known?: 1,
      matmul: 2,
      normalize: 3,
      normalize_axis: 2,
      on_axis: 3,
      optional: 2,
      scalar!: 1,
      softmax_last: 1,
      split_along: 3,
      widen: 2
    ]

  # The scores of the Nx attention core take at most this many bytes at a time, see
  # chunk_rows/3.
  @scores_budget 256 * 1024 * 1024

  @doc false
  # The bytes of the scores of one chunk of query rows, at most (see chunk_rows/3).
  def scores_budget, do: @scores_budget

  @op_types ~w(Attention AttentionCore GroupQueryAttention MultiHeadAttention RotaryEmbedding RMSNormalization
               SimplifiedLayerNormalization SkipSimplifiedLayerNormalization SkipLayerNormalization
               EmbedLayerNormalization TensorScatter LinearAttention)

  @doc false
  def op_types, do: @op_types

  @doc false
  def apply(node = %{op_type: "AttentionCore"}, inputs, opset),
    do: [attention_core(node, inputs, opset)]

  def apply(node, inputs, _opset), do: node |> op(inputs) |> List.wrap()

  defp op(node = %{op_type: "Attention", domain: "com.microsoft"}, inputs),
    do: packed_attention(node, inputs)

  defp op(node = %{op_type: "Attention"}, [q, k, v | optional]) do
    [mask, past_k, past_v] = optional(optional, 3)
    rank = Nx.rank(q)
    q = to_heads(q, attr(node, "q_num_heads"))
    k = to_heads(k, attr(node, "kv_num_heads"))
    v = to_heads(v, attr(node, "kv_num_heads"))
    k = if past_k, do: Nx.concatenate([past_k, k], axis: 2), else: k
    v = if past_v, do: Nx.concatenate([past_v, v], axis: 2), else: v

    opts = %{
      scale: scale(node, q),
      softcap: attr(node, "softcap", 0.0),
      bias: mask,
      hidden: nil,
      causal: attr(node, "is_causal", 0) == 1
    }

    out = attend(q, k, v, opts)
    out = if rank == 3, do: from_heads(out), else: out

    # The fourth output is one stage of the scores, by qk_matmul_output_mode.
    qk =
      if Enum.at(node.output, 3, "") != "" do
        [q, k, mask]
        |> widen(fn [q, k, mask] ->
          [scores(q, k, %{opts | bias: mask}, attr(node, "qk_matmul_output_mode", 0))]
        end)
        |> hd()
      end

    [out, k, v, qk]
  end

  # GroupQueryAttention with a KV buffer per sequence. seqlens_k holds each sequence's
  # total length minus one, so new keys are written at seqlens_k + 1 - seq_len. When the
  # buffer is as long as total_sequence_length it is a static cache, and every decode
  # step keeps the same shapes.
  #
  # Transmuter.Generation can add the chunk rows and a mask that bounds the
  # decode reads. A ragged sequence has one token per row, then one chunk of
  # width C per selected row. Each row writes its token at seqlens_k. Its
  # chunk starts at seqlens_k - C. Regular steps ignore the chunk rows.
  defp op(node = %{op_type: "GroupQueryAttention", domain: "transmuter"}, inputs) do
    {inputs, extra} = Enum.split(inputs, 11)
    [row, window] = optional(extra, 2)
    group_query_attention(node, inputs, row, window)
  end

  defp op(node = %{op_type: "GroupQueryAttention"}, inputs),
    do: group_query_attention(node, inputs, nil, nil)

  # com.microsoft MultiHeadAttention: query {B, S, N*H}, key/value {B, L, N*H} or {B, N, L, H}.
  defp op(node = %{op_type: "MultiHeadAttention"}, [q, k, v | optional]) do
    [bias, key_padding_mask, attention_bias, past_k, past_v] = optional(optional, 5)
    heads = attr(node, "num_heads")
    {q, k, v} = add_qkv_bias(q, k, v, bias)
    q = to_heads(q, heads)
    k = if Nx.rank(k) == 4, do: k, else: to_heads(k, heads)
    v = if Nx.rank(v) == 4, do: v, else: to_heads(v, heads)
    k = if past_k, do: Nx.concatenate([past_k, k], axis: 2), else: k
    v = if past_v, do: Nx.concatenate([past_v, v], axis: 2), else: v

    opts = %{
      scale: scale(node, q),
      softcap: 0.0,
      bias: attention_bias,
      hidden: padding_mask(key_padding_mask, Nx.axis_size(q, 0), Nx.axis_size(k, 2)),
      causal: attr(node, "unidirectional", 0) == 1
    }

    out = q |> attend(k, v, opts) |> from_heads()
    [out, k, v]
  end

  # Writes update into the cache along the sequence axis from each batch's write index.
  # Circular mode wraps the positions around the cache length.
  defp op(node = %{op_type: "TensorScatter"}, [cache, update | write_indices]) do
    rank = Nx.rank(cache)
    axis = normalize_axis(attr(node, "axis", -2), rank)
    shape = Nx.shape(update)
    batch = elem(shape, 0)

    start =
      (List.first(write_indices) || Nx.broadcast(Nx.tensor(0, type: :s64), {batch}))
      |> Nx.as_type(:s64)
      |> on_axis(rank, 0)

    positions = Nx.add(Nx.iota(shape, axis: axis, type: :s64), start)

    positions =
      if attr(node, "mode", "linear") == "circular",
        do: Nx.remainder(positions, Nx.axis_size(cache, axis)),
        else: positions

    coords =
      for a <- 0..(rank - 1) do
        if a == axis, do: positions, else: Nx.iota(shape, axis: a, type: :s64)
      end
      |> Nx.stack(axis: -1)
      |> Nx.reshape({:auto, rank})

    Nx.indexed_put(cache, coords, Nx.reshape(update, {:auto}))
  end

  # The recurrence runs token by token in f32 on a {B, H_kv, d_k, d_v} state. Gated rules
  # decay the state by exp(decay), delta rules add beta * (v - S^T k) in place of v.
  defp op(node = %{op_type: "LinearAttention"}, [query, key, value | optional]) do
    [past, decay, beta] = optional(optional, 3)
    heads = attr(node, "q_num_heads")
    kv_heads = attr(node, "kv_num_heads")
    rule = attr(node, "update_rule", "gated_delta")
    q = f32_heads(query, heads)
    k = f32_heads(key, kv_heads)
    v = f32_heads(value, kv_heads)
    {b, _, t, d_k} = Nx.shape(q)
    scale = scale(node, q)
    decay = rule in ["gated", "gated_delta"] && f32_heads(decay, kv_heads)
    beta = rule in ["delta", "gated_delta"] && f32_heads(beta, Nx.axis_size(beta, 2))

    state =
      if past,
        do: Nx.as_type(past, :f32),
        else: Nx.broadcast(Nx.tensor(0.0, type: :f32), {b, kv_heads, d_k, Nx.axis_size(v, 3)})

    at = fn x, i -> x |> Nx.slice_along_axis(i, 1, axis: 2) |> Nx.squeeze(axes: [2]) end

    {outputs, state} =
      Enum.map_reduce(0..(t - 1), state, fn i, state ->
        state =
          if decay,
            do: Nx.multiply(state, decay |> at.(i) |> Nx.exp() |> Nx.new_axis(-1)),
            else: state

        k_i = at.(k, i)
        v_i = at.(v, i)

        v_i =
          if beta do
            retrieved = Nx.dot(state, [2], [0, 1], k_i, [2], [0, 1])
            Nx.multiply(at.(beta, i), Nx.subtract(v_i, retrieved))
          else
            v_i
          end

        state = Nx.add(state, Nx.multiply(Nx.new_axis(k_i, -1), Nx.new_axis(v_i, -2)))
        out = q |> at.(i) |> Nx.dot([2], [0, 1], repeat_kv(state, heads), [2], [0, 1])
        {Nx.multiply(out, scale), state}
      end)

    out = outputs |> Nx.stack(axis: 2) |> from_heads() |> Nx.as_type(Nx.type(query))
    [out, Nx.as_type(state, Nx.type(past || query))]
  end

  defp op(node = %{op_type: "RotaryEmbedding", domain: "com.microsoft"}, [
         x,
         position_ids,
         cos_cache,
         sin_cache
       ]),
       do: rotary_embedding(node, x, cos_cache, sin_cache, position_ids)

  defp op(node = %{op_type: "RotaryEmbedding"}, [x, cos_cache, sin_cache | position_ids]),
    do: rotary_embedding(node, x, cos_cache, sin_cache, List.first(position_ids))

  defp op(node = %{op_type: norm}, [x, w])
       when norm in ["RMSNormalization", "SimplifiedLayerNormalization"],
       do: rms_norm(x, w, attr(node, "epsilon", 1.0e-5), attr(node, "axis", -1))

  defp op(node = %{op_type: "SkipSimplifiedLayerNormalization"}, [x, skip, w | bias]) do
    sum = add_optional(Nx.add(x, skip), List.first(bias))
    [rms_norm(sum, w, attr(node, "epsilon", 1.0e-5), -1), nil, nil, sum]
  end

  defp op(node = %{op_type: "SkipLayerNormalization"}, [x, skip, gamma | rest]) do
    [beta, bias] = optional(rest, 2)
    sum = add_optional(Nx.add(x, skip), bias)
    [layer_norm(sum, gamma, beta, attr(node, "epsilon", 1.0e-12)), nil, nil, sum]
  end

  defp op(node = %{op_type: "EmbedLayerNormalization"}, [
         ids,
         segments,
         words,
         positions,
         segment_table,
         gamma,
         beta | rest
       ]) do
    [mask, position_ids] = optional(rest, 2)
    {b, s} = Nx.shape(ids)
    position_ids = position_ids || Nx.iota({b, s}, axis: 1)

    sum =
      words
      |> Nx.take(ids)
      |> Nx.add(Nx.take(positions, position_ids))
      |> add_optional(segments && Nx.take(segment_table, segments))

    mask_index =
      if mask,
        do: mask |> Nx.sum(axes: [1]) |> Nx.as_type(:s32),
        else: Nx.broadcast(Nx.tensor(0, type: :s32), {b})

    [layer_norm(sum, gamma, beta, attr(node, "epsilon", 1.0e-12)), mask_index, sum]
  end

  # k has the head size before the keys. 4-D heads with the softmax over the keys take the
  # shared attention core with the transpose of k. Exports such as Whisper and TrOCR put the
  # heads in the batch, {B * N, S, d}, which are the heads of a batch of one. Other shapes
  # keep the MatMul broadcasting.
  # A divisor that the host can read becomes part of the scale. The keys where keep is 0 get
  # the fill, at most -1.0e4, which the shared core replaces with the smallest finite value.
  defp attention_core(node, [q, k, v | optional], opset) do
    [mask, keep, divisor, split, merge, keys, q_factor, k_factor] = optional(optional, 8)
    bias_after_where? = mask != nil and keep != nil
    keep = if attr(node, "inverted", 0) == 1, do: Nx.equal(keep, 0), else: keep
    keep = keep_keys(keep, keys, scores_shape(q, k))
    {scale, q} = factored(attr(node, "scale"), q, q_factor)
    {scale, k} = factored(scale, k, k_factor)

    {scale, divisor} = score_divisor(scale, divisor)

    batched? = Enum.all?([q, k, v], &(Nx.rank(&1) == 3))
    [q4, k4, v4] = if batched?, do: Enum.map([q, k, v], &Nx.new_axis(&1, 0)), else: [q, k, v]
    last? = attr(node, "axis") in [-1, Nx.rank(q) - 1]

    # A bias after Where can restore a hidden key's weight. Preserve that order.
    if divisor == nil and last? and not bias_after_where? and
         fused_core?(q4, k4, v4, [mask, keep]) and
         same_shape?(scores_shape(q, k), [split, merge]) do
      {q4, masks} = core_mask(q4, mask, keep)
      opts = Map.merge(masks, %{scale: scale, softcap: 0.0, causal: false})
      {kt, values} = compact_kv(k4, v4)
      out = attend(q4, kt, values, opts)
      if batched?, do: Nx.squeeze(out, axes: [0]), else: out
    else
      plain_core(node, [q, k, v, mask, keep, divisor, split, merge], scale, opset)
    end
  end

  # The key operand of the first dot is transposed. Keep the compact heads
  # only when both operands repeat each head the same number of times.
  defp compact_kv(k, v) do
    with %Expr{op: :transpose, args: [keys, [0, 1, 3, 2]]} <- k.data,
         {n, keys} <- compact_heads(keys),
         {^n, values} <- compact_heads(v) do
      {keys, values}
    else
      _ -> {Nx.transpose(k, axes: [0, 1, 3, 2]), v}
    end
  end

  defp compact_heads(t) do
    with %Expr{op: :reshape, args: [expanded]} <- t.data,
         %Expr{op: :broadcast, args: [source, {b, n, group, s, d}, [0, 1, 2, 3, 4]]} <-
           expanded.data,
         {^b, ^n, 1, ^s, ^d} <- Nx.shape(source),
         true <- Nx.shape(t) == {b, n * group, s, d} do
      {n, Nx.reshape(source, {b, n, s, d})}
    else
      _ -> nil
    end
  end

  defp score_divisor(scale, divisor) do
    case divisor && known?(divisor) && Nx.size(divisor) == 1 &&
           divisor |> known!("the divisor") |> Nx.reshape({}) |> Nx.to_number() do
      d when is_number(d) and d != 0 -> {scale / d, nil}
      _other -> {scale, divisor}
    end
  end

  # cuDNN accepts an additive bias. Where gives a fully hidden row equal scores,
  # so clear its query and let it attend to all keys with uniform weights.
  defp core_mask(q, nil, keep) when keep != nil and q.type in [{:f, 16}, {:bf, 16}] do
    keep = Nx.reshape(keep, rank4(keep))
    hidden = Nx.equal(keep, 0)
    visible = Nx.any(keep, axes: [-1], keep_axes: true)
    q = Nx.multiply(q, visible)

    bias =
      Nx.select(
        Nx.logical_and(hidden, visible),
        Nx.Constants.neg_infinity(q.type),
        Nx.tensor(0, type: q.type)
      )

    {q, %{bias: nil, hidden: nil, mask_bias: bias}}
  end

  defp core_mask(q, mask, keep), do: {q, %{bias: mask, hidden: keep && Nx.equal(keep, 0)}}

  # A factor of q or k that the host can read joins the scale. Another factor multiplies
  # the operand, as the Mul of the graph did.
  defp factored(scale, x, nil), do: {scale, x}

  defp factored(scale, x, factor) do
    case known?(factor) && Nx.size(factor) == 1 &&
           factor |> known!("the factor") |> Nx.reshape({}) |> Nx.to_number() do
      f when is_number(f) -> {scale * f, x}
      _other -> {scale, Nx.multiply(x, factor)}
    end
  end

  # The key mask of a KV buffer, [batch, keys] with 1 for the keys to keep, joins keep in the
  # layout of the scores: [batch, 1, 1, keys], or [batch * heads, 1, keys] when the heads are
  # in the batch, as in the Whisper exports.
  defp keep_keys(keep, nil, _scores), do: keep

  defp keep_keys(keep, keys, scores) do
    {batch, size} = Nx.shape(keys)
    kept = keys |> Nx.not_equal(0) |> Nx.reshape({batch, 1, 1, size})

    kept =
      if tuple_size(scores) == 3,
        do:
          kept
          |> Nx.broadcast({batch, div(elem(scores, 0), batch), 1, size})
          |> Nx.reshape({elem(scores, 0), 1, size}),
        else: kept

    if keep, do: Nx.logical_and(Nx.not_equal(keep, 0), kept), else: kept
  end

  # The scores q · k of a core whose q and k have the same batch axes.
  defp scores_shape(q, k), do: put_elem(Nx.shape(q), Nx.rank(q) - 1, Nx.axis_size(k, -1))

  # Whether the reshapes with these ONNX shapes give back a value of this shape.
  defp same_shape?(shape, shapes) do
    shapes = Enum.reject(shapes, &is_nil/1)

    with true <- Enum.all?(shapes, &known?/1) do
      steps = Enum.scan(shapes, shape, &reshaped(&2, &1))

      Enum.all?(steps, &(Tuple.product(&1) == Tuple.product(shape))) and
        List.last(steps, shape) == shape
    end
  end

  # The shape of an ONNX Reshape of a value of `shape`: 0 copies the axis and -1 takes the
  # rest of the size.
  defp reshaped(shape, target) do
    dims =
      target
      |> Transmuter.Ops.values!()
      |> Enum.with_index(fn
        0, i -> elem(shape, i)
        d, _i -> d
      end)

    rest = div(Tuple.product(shape), dims |> Enum.reject(&(&1 == -1)) |> Enum.product())
    dims |> Enum.map(&if(&1 == -1, do: rest, else: &1)) |> List.to_tuple()
  end

  defp plain_core(node, [q, k, v, mask, keep, divisor, split, merge], scale, opset) do
    [q, k, v, mask, divisor]
    |> widen(fn [q, k, v, mask, divisor] ->
      scores = matmul(q, k)
      scores = if scale == 1, do: scores, else: Nx.multiply(scores, scale)
      scores = if divisor, do: Nx.divide(scores, divisor), else: scores

      scores
      |> where_kept(keep, attr(node, "fill") || Nx.Constants.min_finite(Nx.type(scores)))
      |> add_optional(mask)
      |> then(&along_axis(%{node | op_type: "Softmax"}, &1, opset))
      |> reshape_optional(split)
      |> reshape_optional(merge)
      |> matmul(v)
      |> List.wrap()
    end)
    |> hd()
  end

  defp reshape_optional(x, nil), do: x
  defp reshape_optional(x, shape), do: Nx.reshape(x, reshaped(Nx.shape(x), shape))

  defp where_kept(scores, nil, _fill), do: scores

  defp where_kept(scores, keep, fill) do
    shape = broadcast_shape([Nx.shape(scores), Nx.shape(keep)])
    Nx.select(Nx.broadcast(keep, shape), Nx.broadcast(scores, shape), fill)
  end

  defp fused_core?(q, k, v, masks) do
    with true <- Enum.all?([q, k, v], &(Nx.rank(&1) == 4 and Nx.type(&1) == Nx.type(q))),
         {b, heads, s, _head_size} <- Nx.shape(q),
         true <-
           Enum.all?([k, v], &(&1 |> Nx.shape() |> Tuple.to_list() |> Enum.take(2) == [b, heads])) do
      scores = {b, heads, s, Nx.axis_size(k, 3)}
      Enum.all?(masks, &(&1 == nil or broadcast_shape([scores, Nx.shape(&1)]) == scores))
    end
  end

  # com.microsoft Attention from BERT exports: one input projected to Q, K and V.
  defp packed_attention(node, [x, weights, bias | rest]) do
    [mask, past, attention_bias] = optional(rest, 3)

    if past do
      raise ArgumentError, "Attention (com.microsoft) with the past input is not supported"
    end

    heads = attr(node, "num_heads")
    {b, s, _} = Nx.shape(x)
    qkv = x |> Nx.dot([2], weights, [0]) |> add_optional(bias)
    sizes = attr(node, "qkv_hidden_sizes") || List.duplicate(div(Nx.axis_size(weights, 1), 3), 3)
    [q, k, v] = split_along(qkv, sizes, 2)
    [q, k, v] = Enum.map([q, k, v], &to_heads(&1, heads))
    # ONNX Runtime adds mask_filter_value to the scores of the hidden keys.
    hidden =
      any_hidden([
        attr(node, "unidirectional", 0) == 1 && causal_hidden(s, s, 0),
        padding_mask(mask, b, s)
      ])

    filter =
      hidden &&
        Nx.multiply(Nx.as_type(hidden, Nx.type(q)), attr(node, "mask_filter_value", -10_000.0))

    opts = %{
      scale: scale(node, q),
      softcap: 0.0,
      bias: any_bias([filter, attention_bias]),
      hidden: nil,
      causal: false
    }

    out = q |> attend(k, v, opts) |> from_heads()
    [out]
  end

  # Hidden keys from a mask of key lengths {B}, of keys {B, T}, or of queries and keys
  # {B, S, T}. A zero in the mask hides a key.
  defp padding_mask(nil, _b, _t), do: nil

  defp padding_mask(mask, b, s) do
    case Nx.rank(mask) do
      1 -> Nx.greater_equal(Nx.iota({1, 1, 1, s}, axis: 3), Nx.reshape(mask, {b, 1, 1, 1}))
      2 -> mask |> Nx.equal(0) |> Nx.reshape({b, 1, 1, :auto})
      3 -> mask |> Nx.equal(0) |> Nx.new_axis(1)
    end
  end

  defp rotary_embedding(node, x, cos_cache, sin_cache, position_ids) do
    half = Nx.axis_size(cos_cache, -1)
    {x4, restore} = rotary_heads(x, attr(node, "num_heads", 0), 2 * half)
    {b, _, s, _} = Nx.shape(x4)

    {cos, sin} =
      cond do
        position_ids == nil ->
          {cos_cache, sin_cache}

        Nx.size(position_ids) == 1 and b * s > 1 ->
          positions = Nx.add(Nx.iota({b, s}, axis: 1), Nx.reshape(position_ids, {}))
          {Nx.take(cos_cache, positions), Nx.take(sin_cache, positions)}

        true ->
          positions = Nx.broadcast(position_ids, {b, s})
          {Nx.take(cos_cache, positions), Nx.take(sin_cache, positions)}
      end

    x4 |> rotate(cos, sin, attr(node, "interleaved", 0)) |> restore.()
  end

  # Rotary ops take {B, N, S, H} or {B, S, N * H}. Returns the 4-D view and the way back.
  defp rotary_heads(x, num_heads, rotary_dim) do
    case Nx.shape(x) do
      {_, _, _, _} ->
        {x, & &1}

      {b, s, hidden} ->
        heads = if num_heads > 0, do: num_heads, else: div(hidden, rotary_dim)

        {to_heads(x, heads),
         &(&1 |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, s, hidden}))}
    end
  end

  # Rotates the first 2 * half features of x {B, N, S, H} with cos and sin {B, S, half}.
  defp rotate(x, cos, sin, interleaved) do
    {b, n, s, head_size} = Nx.shape(x)
    half = Nx.axis_size(cos, -1)
    rot = 2 * half
    cos = Nx.new_axis(cos, 1)
    sin = Nx.new_axis(sin, 1)
    xr = Nx.slice_along_axis(x, 0, rot, axis: 3)

    rotated =
      if interleaved == 1 do
        pairs = Nx.reshape(xr, {b, n, s, half, 2})
        x1 = Nx.squeeze(Nx.slice_along_axis(pairs, 0, 1, axis: 4), axes: [4])
        x2 = Nx.squeeze(Nx.slice_along_axis(pairs, 1, 1, axis: 4), axes: [4])

        [
          Nx.subtract(Nx.multiply(x1, cos), Nx.multiply(x2, sin)),
          Nx.add(Nx.multiply(x2, cos), Nx.multiply(x1, sin))
        ]
        |> Nx.stack(axis: 4)
        |> Nx.reshape({b, n, s, rot})
      else
        x1 = Nx.slice_along_axis(xr, 0, half, axis: 3)
        x2 = Nx.slice_along_axis(xr, half, half, axis: 3)

        Nx.concatenate(
          [
            Nx.subtract(Nx.multiply(x1, cos), Nx.multiply(x2, sin)),
            Nx.add(Nx.multiply(x2, cos), Nx.multiply(x1, sin))
          ],
          axis: 3
        )
      end

    if rot == head_size,
      do: rotated,
      else:
        Nx.concatenate([rotated, Nx.slice_along_axis(x, rot, head_size - rot, axis: 3)], axis: 3)
  end

  defp group_query_attention(node, inputs, row, window) do
    [q, k, v, past_k, past_v, seqlens_k, total_len | optional] = inputs
    [cos_cache, sin_cache, position_ids, attention_bias] = optional(optional, 4)
    heads = attr(node, "num_heads")
    kv_heads = attr(node, "kv_num_heads")
    {q, k, v} = split_packed_qkv(q, k, v, heads, kv_heads)
    {b, s, _} = Nx.shape(q)
    rows = Nx.axis_size(past_k, 0)
    total_len = scalar!(total_len)

    q = to_heads(q, heads)
    k = to_heads(k, kv_heads)
    v = to_heads(v, kv_heads)
    seqlens = seqlens_k |> Nx.as_type(:s64) |> Nx.reshape({:auto})
    ragged? = row != nil and b != rows

    # The row of the buffers of each token, its position, and the row where it writes, {b, s},
    # and the position offset of the first query of each sequence of the attention.
    {token_rows, positions, writes, offsets} =
      if ragged? do
        count = Nx.axis_size(row, 0)
        width = div(s - rows, count)
        row = Nx.as_type(row, :s64)
        start = seqlens |> Nx.take(row) |> Nx.subtract(width)
        chunk_rows = Nx.broadcast(Nx.new_axis(row, 1), {count, width})
        token_rows = Nx.concatenate([Nx.iota({rows}, type: :s64), Nx.flatten(chunk_rows)])
        chunk_positions = Nx.add(Nx.new_axis(start, 1), Nx.iota({width}, type: :s64))
        positions = Nx.concatenate([seqlens, Nx.flatten(chunk_positions)]) |> Nx.new_axis(0)
        {Nx.new_axis(token_rows, 0), positions, positions, {seqlens, start}}
      else
        offsets = Nx.add(seqlens, 1 - s)
        steps = Nx.iota({b, s}, type: :s64, axis: 1)
        positions = Nx.add(Nx.new_axis(offsets, 1), steps)
        writes = Nx.add(Nx.new_axis(Nx.max(offsets, 0), 1), steps)
        {Nx.iota({b, s}, type: :s64, axis: 0), positions, writes, offsets}
      end

    {q, k} =
      if attr(node, "do_rotary", 0) == 1 do
        positions = if position_ids, do: Nx.reshape(position_ids, {b, s}), else: positions
        {cos, sin} = {Nx.take(cos_cache, positions), Nx.take(sin_cache, positions)}
        interleaved = attr(node, "rotary_interleaved", 0)
        {rotate(q, cos, sin, interleaved), rotate(k, cos, sin, interleaved)}
      else
        {q, k}
      end

    capacity = max(Nx.axis_size(past_k, 2), total_len)
    present_k = write_cache(past_k, k, token_rows, writes, capacity)
    present_v = write_cache(past_v, v, token_rows, writes, capacity)

    out =
      case offsets do
        {seqlens, start} ->
          # Decode once for all rows. Batch the equal-width chunks on their
          # own KV rows so the causal mask starts at each row's own offset.
          count = Nx.axis_size(row, 0)
          head_size = elem(Nx.shape(q), 3)
          tokens = q |> Nx.slice_along_axis(0, rows, axis: 2) |> Nx.transpose(axes: [2, 1, 0, 3])

          chunk =
            q
            |> Nx.slice_along_axis(rows, s - rows, axis: 2)
            |> Nx.reshape({heads, count, :auto, head_size})
            |> Nx.transpose(axes: [1, 0, 2, 3])

          [row_k, row_v] = for t <- [present_k, present_v], do: Nx.take(t, row, axis: 0)
          {token_bias, chunk_bias} = ragged_bias(attention_bias, rows, row, s)
          tokens = attend_sequences(node, tokens, present_k, present_v, seqlens, token_bias)
          chunk = attend_sequences(node, chunk, row_k, row_v, start, chunk_bias)
          tokens = tokens |> from_heads() |> Nx.reshape({1, rows, heads * head_size})
          chunk = chunk |> from_heads() |> Nx.reshape({1, s - rows, heads * head_size})
          Nx.concatenate([tokens, chunk], axis: 1)

        offsets ->
          width = if window && Nx.axis_size(window, 1) < capacity, do: Nx.axis_size(window, 1)

          node
          |> attend_sequences(q, present_k, present_v, offsets, attention_bias, width)
          |> from_heads()
      end

    [out, present_k, present_v]
  end

  # The bias has axes {rows, heads, queries, keys}, some of which can broadcast.
  # Decode token r takes query r of row r. Chunk i takes its own row and the
  # query range that starts at rows + i * width.
  defp ragged_bias(nil, _rows, _row, _s), do: {nil, nil}

  defp ragged_bias(bias, rows, row, s) do
    {batch, heads, queries, keys} =
      case Nx.shape(bias) do
        {b, n, q, k} when b in [1, rows] and q in [1, s] ->
          {b, n, q, k}

        shape ->
          raise ArgumentError,
                "the attention bias of a ragged step of #{rows} rows and #{s} tokens must have the shape {1 or #{rows}, heads, 1 or #{s}, keys}, got: #{inspect(shape)}"
      end

    tokens = Nx.broadcast(bias, {rows, heads, queries, keys})

    tokens =
      if queries == s do
        index = Nx.broadcast(Nx.iota({rows, 1, 1, 1}), {rows, heads, 1, keys})
        Nx.take_along_axis(tokens, index, axis: 2)
      else
        tokens
      end

    chunk = if batch == rows, do: Nx.take(bias, row, axis: 0), else: bias

    chunk =
      if queries == s do
        count = Nx.axis_size(row, 0)
        width = div(s - rows, count)
        index = Nx.add(Nx.iota({count, 1, width, 1}), rows)
        index = Nx.broadcast(index, {count, heads, width, keys})
        Nx.take_along_axis(Nx.broadcast(chunk, {count, heads, s, keys}), index, axis: 2)
      else
        chunk
      end

    {tokens, chunk}
  end

  # The attention of the queries q, {B, N, S, H}, whose rows have the positions offsets + i,
  # {B}, on the buffers k and v. Each sequence has offsets + S live keys, which the lengths
  # give. A query does not see the keys after its position or, with a local window, the keys
  # window or more before it. These keys get the lowest bias, so the masks of the core are one
  # float bias and the lengths, for all query rows alike. The bias needs only the keys that the
  # lengths do not hide: the keys after the position of a query and before the lengths, at
  # most S - 1 of them, and the keys of the window. So with one query row and no window, there
  # is no bias.
  defp attend_sequences(node, q, k, v, offsets, attention_bias, width \\ nil) do
    {b, _heads, s, _head_size} = Nx.shape(q)
    offsets = Nx.as_type(offsets, :s32)
    positions = query_positions(s, Nx.reshape(offsets, {b, 1, 1, 1}))
    keys = key_positions(width || Nx.axis_size(k, 2))
    window = attr(node, "local_window_size", -1)
    after_query = s - 1

    hidden =
      any_hidden([
        after_query > 0 && Nx.greater(keys, positions),
        window > 0 && Nx.less_equal(keys, Nx.add(positions, -window))
      ])

    opts = %{
      scale: scale(node, q),
      softcap: attr(node, "softcap", 0.0),
      bias: any_bias([attention_bias, hidden && Nx.select(hidden, lowest(Nx.type(q)), 0)]),
      hidden: nil,
      causal: false,
      lengths: Nx.add(offsets, s)
    }

    # cuDNN needs a bias with the same width as the keys.
    if opts.bias do
      {k, v} = read_keys(k, v, width)
      attend(q, k, v, opts)
    else
      attend(q, k, v, Map.put(opts, :read_width, width))
    end
  end

  defp read_keys(k, v, nil), do: {k, v}

  defp read_keys(k, v, width),
    do: {Nx.slice_along_axis(k, 0, width, axis: 2), Nx.slice_along_axis(v, 0, width, axis: 2)}

  # Writes new {B, N, S, H} into a {R, N, capacity, H} buffer: token j of sequence i goes to the
  # buffer of token_rows[i][j], at the row writes[i][j], and the other rows keep the past. In
  # an ONNX step, R is B, sequence i writes its own buffer, and row offset + j takes its token
  # j. One scatter writes all tokens, and it reads and writes only their rows. ONNX Runtime
  # gives zeros after the new rows, which no query reads, because each key after the newest
  # row of its sequence is hidden. A negative offset writes at 0, as the first prompt of ONNX
  # Runtime does. Generation gives buffers with room for the new rows, so none falls after
  # the buffer.
  defp write_cache(past, new, token_rows, writes, capacity) do
    {rows, heads, past_len, head_size} = Nx.shape(past)
    {b, _heads, s, _head_size} = Nx.shape(new)
    zero = Nx.tensor(0, type: Nx.type(new))

    past =
      cond do
        empty?(past) ->
          Nx.broadcast(zero, {rows, heads, capacity, head_size})

        past_len < capacity ->
          Nx.pad(past, zero, [{0, 0, 0}, {0, 0, 0}, {0, capacity - past_len, 0}, {0, 0, 0}])

        true ->
          past
      end

    # The scatter writes only the rows of the tokens, so with a donated buffer the step does not
    # read or write the other rows.
    # The indices name the leading axes (sequence, head, row), so each update is one row of
    # head_size values. Indices on the axes [0, 2] alone would give fewer updates, but the hex
    # release of EMLX 0.5.0 raises for indexed_put on axes that are not contiguous. EMLX
    # c10b272 (#145) fixes it, so this form can go after a release of EMLX with that commit.
    shape = {b, heads, s}
    spread = &(&1 |> Nx.as_type(:s64) |> Nx.new_axis(1) |> Nx.broadcast(shape))
    leading = [spread.(token_rows), Nx.iota(shape, type: :s64, axis: 1), spread.(writes)]
    indices = leading |> Nx.stack(axis: -1) |> Nx.reshape({b * heads * s, 3})
    updates = new |> Nx.as_type(Nx.type(past)) |> Nx.reshape({b * heads * s, head_size})

    Nx.indexed_put(past, indices, updates)
  end

  defp split_packed_qkv(qkv, nil, nil, heads, kv_heads) do
    head_size = div(Nx.axis_size(qkv, 2), heads + 2 * kv_heads)

    List.to_tuple(
      split_along(qkv, [heads * head_size, kv_heads * head_size, kv_heads * head_size], 2)
    )
  end

  defp split_packed_qkv(q, k, v, _heads, _kv_heads), do: {q, k, v}

  # The bias of MultiHeadAttention holds the biases of q, k and v, in this order. v can
  # have another hidden size than q and k.
  defp add_qkv_bias(q, k, v, nil), do: {q, k, v}

  defp add_qkv_bias(q, k, v, bias) do
    unless Nx.rank(k) == 3 and Nx.rank(v) == 3 do
      raise ArgumentError, "MultiHeadAttention with a bias needs key and value of rank 3"
    end

    hidden = Nx.axis_size(q, -1)
    [qb, kb, vb] = split_along(bias, [hidden, hidden, Nx.size(bias) - 2 * hidden], 0)
    {Nx.add(q, qb), Nx.add(k, kb), Nx.add(v, vb)}
  end

  # The attention core of the attention ops: softmax(q · k * scale + masks) · v, for q
  # {B, N, S, H} and k and v {B, N_kv, T, H}. The options are:
  #
  #   * :scale and :softcap (0 for none). As in ONNX Runtime, the softcap comes before the
  #     masks.
  #   * :bias - nil, a float mask to add, or a u8 mask with 1 for the keys to keep.
  #   * :hidden - nil, or a u8 mask with 1 for the hidden keys.
  #   * :causal - whether query i sees only the keys up to T - S + i. ONNX Runtime aligns the
  #     causal mask to the last query, so past keys stay visible.
  #   * :lengths - optional, nil or the s32 {B} live keys of each row. The keys at or after
  #     them are hidden. Without lengths, all T keys are live.
  #
  # The masks broadcast to {B, N, S, T}. The core is the Nx.block of Transmuter.Ops.Attention
  # on every backend, so a compiler can run it as one kernel. Its default function is
  # attention/2. It is public for its test.
  @doc false
  def attend(q, k, v, opts) do
    # Leading axes of 1 keep the values of a mask that broadcasts to {B, N, S, T}.
    bias = opts.bias && Nx.reshape(opts.bias, rank4(opts.bias))
    {b, _heads, s, _head_size} = Nx.shape(q)
    lengths = opts[:lengths] && opts.lengths |> Nx.as_type(:s32) |> Nx.reshape({b})
    query_lengths = lengths && Nx.broadcast(Nx.tensor(s, type: :s32), {b})

    masks =
      for {name, mask} <- [
            bias: bias,
            mask_bias: opts[:mask_bias],
            hidden: opts.hidden,
            query_lengths: query_lengths,
            key_lengths: lengths
          ],
          mask,
          do: {name, mask}

    attention =
      struct!(
        Attention,
        opts
        |> Map.take([:scale, :softcap, :causal, :read_width])
        |> Map.put(:masks, Keyword.keys(masks))
      )

    args = [q, k, v | Keyword.values(masks)]

    out =
      {Nx.template(put_elem(Nx.shape(q), 3, Nx.axis_size(v, 3)), Nx.type(q)),
       Nx.template({0}, :u8)}

    {out, _workspace} = Nx.block(attention, args, out, attention_fun(length(args)))
    out
  end

  defp attention_fun(3), do: &attention(&1, [&2, &3, &4])
  defp attention_fun(4), do: &attention(&1, [&2, &3, &4, &5])
  defp attention_fun(5), do: &attention(&1, [&2, &3, &4, &5, &6])
  defp attention_fun(6), do: &attention(&1, [&2, &3, &4, &5, &6, &7])
  defp attention_fun(7), do: &attention(&1, [&2, &3, &4, &5, &6, &7, &8])

  # The default function of the attention block. On EMLX without softcap, one kernel of MLX
  # computes it when it takes the shapes, or when the head size padded with zeros takes it
  # (see Transmuter.Ops.mlx_attention/4): the causal kernel when the causal mask is the only
  # mask, or else the kernel with one additive mask in the type of q. Otherwise the Nx core
  # runs in chunks of query rows, because the fallback of MLX builds the scores of all rows
  # at once. The second output is the empty workspace of the block (see
  # Transmuter.Ops.Attention).
  # The fallback must replace hidden scores. Adding -inf to a score that overflowed
  # to +inf in an f16 dot would give NaN.
  defp attention(block = %{masks: [:mask_bias]}, [q, k, v, bias]) do
    attention(%{block | masks: [:hidden]}, [q, k, v, Nx.not_equal(bias, 0)])
  end

  defp attention(attention, [q, k, v | masks]) do
    # cuDNN reads only the live keys. Slice inside the default function so XLA
    # does not copy both prefixes before each cuDNN call.
    {k, v} = read_keys(k, v, attention.read_width)

    opts =
      attention
      |> Map.take([:scale, :softcap, :causal])
      |> Map.merge(%{bias: nil, hidden: nil, query_lengths: nil, key_lengths: nil})
      |> Map.merge(Map.new(Enum.zip(attention.masks, masks)))
      |> Map.delete(:query_lengths)
      |> live_keys(Nx.axis_size(k, 2))

    type = Nx.type(q)

    out =
      case emlx?(q) and opts.softcap == 0 and
             mlx_attention(Nx.shape(q), Nx.shape(k), Nx.axis_size(v, 3), mask_kind(opts)) do
        :fused ->
          fused_attention(q, Nx.as_type(k, type), Nx.as_type(v, type), opts)

        {:pad, size} ->
          pad =
            &Nx.pad(&1, 0, [{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, size - Nx.axis_size(&1, 3), 0}])

          out =
            fused_attention(pad.(q), pad.(Nx.as_type(k, type)), pad.(Nx.as_type(v, type)), opts)

          Nx.slice_along_axis(out, 0, Nx.axis_size(v, 3), axis: 3)

        _plain ->
          plain_attention(q, k, v, Map.delete(opts, :key_lengths))
      end

    {out, Nx.broadcast(Nx.tensor(0, type: :u8), {0})}
  end

  # An f16 cache stays f16: the dots run in f16, and the scores, the masks and the softmax in
  # f32 (see scores/4), so the core makes no f32 copy of K and V. A bf16 cache runs in f32
  # through widen/2, because the scores of a bf16 dot lose too much.
  defp plain_attention(q, k = %Nx.Tensor{type: {:f, 16}}, v, opts),
    do: attend_rows(q, k, v, opts, @scores_budget)

  defp plain_attention(q, k, v, opts) do
    [q, k, v, opts.bias]
    |> widen(fn [q, k, v, bias] ->
      [attend_rows(q, k, v, %{opts | bias: bias}, @scores_budget)]
    end)
    |> hd()
  end

  # The key lengths as a mask of hidden keys: every query of a row sees the keys before its
  # key length. The opts keep the key lengths for fused_attention/4. The query lengths are for
  # kernels that take them, and are all S.
  defp live_keys(opts = %{key_lengths: nil}, _t), do: opts

  defp live_keys(opts, t) do
    last = opts.key_lengths |> Nx.reshape({:auto, 1, 1, 1}) |> Nx.subtract(1)
    %{opts | hidden: any_hidden([opts.hidden, causal_hidden(1, t, last)])}
  end

  defp rank4(mask),
    do: List.to_tuple(List.duplicate(1, 4 - Nx.rank(mask)) ++ Tuple.to_list(Nx.shape(mask)))

  # The mask that fused_attention/4 gives the kernel: the masks of opts become one array.
  defp mask_kind(%{bias: nil, hidden: nil, causal: true}), do: :causal
  defp mask_kind(%{bias: nil, hidden: nil}), do: :none
  defp mask_kind(_opts), do: :array

  @doc false
  # The attention core of the Nx operations. It is public for the tests of the chunks. When
  # the scores of all query rows take more than `budget` bytes, the core runs on chunks of
  # query rows (see chunk_rows/3), so that only the scores of one chunk exist at a time. Each
  # row has its own softmax over all keys, so a chunk computes the same values. The last
  # chunk starts at S - rows and computes some rows again, so every chunk has the same
  # shape. A traced core runs the chunks in an Nx while loop, whose state holds the tensors
  # that a chunk reads. An eager core runs the chunks one after the other.
  def attend_rows(q, k, v, opts, budget) do
    {b, heads, s, _head_size} = Nx.shape(q)
    t = Nx.axis_size(k, 2)
    type = Nx.Type.to_floating(Nx.Type.merge(Nx.type(q), Nx.type(k)))

    # The scores are at least f32 (see scores/4).
    case chunk_rows({b, heads, s, t}, Nx.Type.merge(type, {:f, 32}), budget) do
      nil ->
        q |> scores(k, opts, 3) |> grouped_values(q, k, v)

      {count, rows} ->
        # The chunks write all rows of the output (see Transmuter.Ops.loop_buffer/3).
        shape = put_elem(Nx.shape(q), 3, Nx.axis_size(v, 3))
        out = Ops.loop_buffer(q, shape, Nx.Type.merge(type, Nx.type(v)))

        masks =
          Map.reject(%{bias: opts.bias, hidden: opts.hidden}, fn {_name, mask} -> is_nil(mask) end)

        state = Map.merge(%{out: out, q: q, k: k, v: v}, masks)

        # The start is a tensor in both loops, so an eager chunk runs the same device
        # operations as the other chunks instead of compiling a slice for each start.
        step = fn i, acc ->
          start = Nx.min(Nx.multiply(i, rows), s - rows)
          opts = %{opts | bias: acc[:bias], hidden: acc[:hidden]}

          %{
            acc
            | out: Nx.put_slice(acc.out, [0, 0, start, 0], query_chunk(acc, opts, start, rows))
          }
        end

        range = 0..(count - 1)//1

        if Enum.any?(Map.values(state), &traced?/1) do
          body = fn :body, {i, acc} -> step.(i, acc) end
          Expr.defn_while(__ENV__.file, __ENV__.line, state, {:while, range}, body, []).out
        else
          Enum.reduce(range, state, step).out
        end
    end
  end

  @doc false
  # The chunks of query rows of attention scores of this shape and type: nil when the scores
  # of all rows take at most `budget` bytes, which includes a zero size, or else {count,
  # rows} for the fewest chunks whose scores fit in the budget, with the same number of rows
  # in each chunk. A chunk has at least one row, so the scores of one row can go over the
  # budget. It is public for its test.
  def chunk_rows({b, heads, s, t}, type, budget) do
    bytes = b * heads * t * div(elem(type, 1), 8)

    if s * bytes <= budget do
      nil
    else
      max_rows = max(div(budget, bytes), 1)
      count = div(s + max_rows - 1, max_rows)
      {count, div(s + count - 1, count)}
    end
  end

  # The values of `rows` query rows from `start`, which can be a tensor. The causal mask of
  # the chunk comes from its offset, so no mask of all rows is built.
  defp query_chunk(%{q: q, k: k, v: v}, opts, start, rows) do
    {s, t} = {Nx.axis_size(q, 2), Nx.axis_size(k, 2)}

    hidden =
      any_hidden([
        opts.hidden && query_rows(opts.hidden, s, start, rows),
        opts.causal && causal_hidden(rows, t, Nx.add(start, t - s))
      ])

    opts = %{opts | bias: opts.bias && query_rows(opts.bias, s, start, rows), hidden: hidden}

    q
    |> Nx.slice_along_axis(start, rows, axis: 2)
    |> scores(k, %{opts | causal: false}, 3)
    |> grouped_values(q, k, v)
  end

  # The rows of the queries from start, for a mask with a query axis of S rows. A mask with
  # one row is the same for all queries.
  defp query_rows(mask, s, start, rows) do
    axis = Nx.rank(mask) - 2

    if axis >= 0 and Nx.axis_size(mask, axis) == s,
      do: Nx.slice_along_axis(mask, start, rows, axis: axis),
      else: mask
  end

  defp traced?(%Nx.Tensor{data: %Expr{}}), do: true
  defp traced?(_tensor), do: false

  defp fused_attention(q, k, v, opts = %{bias: nil, hidden: nil}) do
    if opts.causal,
      do: EMLX.Fast.scaled_dot_product_attention_causal(q, k, v, opts.scale),
      else: EMLX.Fast.scaled_dot_product_attention(q, k, v, opts.scale)
  end

  # The kernel takes one additive mask of rank 4 in the type of q. It is built from the masks
  # without a tensor of zeros, which an eager run would allocate on the default backend. The
  # GPU kernel multiplies the mask by log2(e), which is less than 2, for its exp2. So a mask
  # value below half the smallest finite value becomes -inf there, and a row whose keys are
  # all hidden gives NaN. The mask stops at half the smallest finite value, which still gives
  # a hidden key no weight, and a row whose keys are all hidden gets the uniform softmax of
  # the graph.
  #
  # The keys at or after the key length of a row get -inf in place of that value. The vector
  # kernels of MLX, which run the steps of at most 8 query rows, do not read a key with -inf,
  # but they read and compute a key with a finite value. So a decode step reads the live keys
  # of each row and not the whole buffers. From 1024 keys on an M2 Pro, MLX runs the two-pass
  # vector kernel, which reads the keys and values before it checks the mask, so there the -inf skips
  # only the computation. A row without live keys keeps the finite value on all keys, so it
  # gets the uniform softmax and no NaN.
  defp fused_attention(q, k, v, opts) do
    {s, t} = {Nx.axis_size(q, 2), Nx.axis_size(k, 2)}
    type = Nx.type(q)
    {bias, hidden} = masks(opts, s, t)
    lowest = lowest(type)
    bias = bias && bias |> Nx.as_type(type) |> Nx.max(lowest)

    dead = opts.key_lengths && dead_keys(opts.key_lengths, t)
    shape = broadcast_shape([{1, 1, 1, t} | for(m <- [bias, hidden, dead], m, do: Nx.shape(m))])

    mask =
      if hidden,
        do: Nx.select(Nx.broadcast(hidden, shape), lowest, bias || 0),
        else: Nx.broadcast(bias, shape)

    mask =
      if dead,
        do: Nx.select(Nx.broadcast(dead, shape), Nx.Constants.neg_infinity(type), mask),
        else: mask

    EMLX.Fast.scaled_dot_product_attention(q, k, v, opts.scale, mask)
  end

  # The keys at or after the key length of each row that has live keys.
  defp dead_keys(lengths, t) do
    lengths = Nx.reshape(lengths, {:auto, 1, 1, 1})
    Nx.greater_equal(key_positions(t), Nx.select(Nx.greater(lengths, 0), lengths, t))
  end

  # The scores after each stage, in the order of ONNX Runtime: 0 after the matmul, 1 after
  # the softcap, 2 after the masks and 3 after the softmax.
  defp scores(q, k, opts, stage) do
    {s, t} = {Nx.axis_size(q, 2), Nx.axis_size(k, 2)}

    # The scores are at least f32, so the softcap, the masks and the softmax of an f16 core
    # run in f32.
    scores = grouped_scores(q, k, opts.scale)
    scores = Nx.as_type(scores, Nx.Type.merge(Nx.type(scores), {:f, 32}))

    [&softcap(&1, opts.softcap), &mask_scores(&1, opts, s, t), &softmax_last/1]
    |> Enum.take(stage)
    |> Enum.reduce(scores, & &1.(&2))
  end

  # A float bias adds to the scores, and the hidden keys get the smallest finite value.
  defp mask_scores(scores, opts, s, t) do
    {bias, hidden} = masks(opts, s, t)

    scores
    |> add_optional(bias && Nx.as_type(bias, Nx.type(scores)))
    |> mask_where(hidden)
  end

  # The float bias and the u8 mask of hidden keys that opts give, or nil.
  defp masks(opts, s, t) do
    keep? = opts.bias != nil and Nx.type(opts.bias) == {:u, 8}

    hidden =
      any_hidden([
        opts.hidden,
        opts.causal && causal_hidden(s, t, t - s),
        keep? && Nx.equal(opts.bias, 0)
      ])

    {if(not keep?, do: opts.bias), hidden}
  end

  # True where key j is after the query at row i, which has the position offset + i.
  defp causal_hidden(s, t, offset),
    do: Nx.greater(key_positions(t), query_positions(s, offset))

  defp key_positions(t), do: Nx.iota({1, 1, 1, t}, axis: 3)
  defp query_positions(s, offset), do: Nx.add(Nx.iota({1, 1, s, 1}, axis: 2), offset)

  defp any_hidden(masks) do
    case Enum.filter(masks, & &1) do
      [] -> nil
      masks -> Enum.reduce(masks, &Nx.logical_or/2)
    end
  end

  # Half the smallest finite value of type: a bias that gives a key no weight, and that a sum
  # of two such biases or the exp2 of the MLX kernel (see fused_attention/4) keeps finite.
  defp lowest(type) do
    Nx.tensor(Nx.to_number(Nx.Constants.min_finite(type, backend: Nx.BinaryBackend)) / 2,
      type: type
    )
  end

  defp any_bias(masks) do
    case Enum.filter(masks, & &1) do
      [] -> nil
      masks -> Enum.reduce(masks, &Nx.add/2)
    end
  end

  # Query head h uses key and value head div(h, group). Folding each group of query heads
  # into the rows of one batched dot avoids copying the keys and values for every head.
  # The scale multiplies q before the dot, as in PyTorch SDPA, so the dot of an f16 core does
  # not pass the f16 range where only the unscaled q · k is that large.
  defp grouped_scores(q, k, scale) do
    {b, heads, s, head_size} = Nx.shape(q)
    {_b, kv_heads, t, _head_size} = Nx.shape(k)

    q
    |> Nx.multiply(scale)
    |> Nx.reshape({b, kv_heads, div(heads, kv_heads) * s, head_size})
    |> Nx.dot([3], [0, 1], k, [3], [0, 1])
    |> Nx.reshape({b, heads, s, t})
  end

  # The second dot runs in the type of the output: the type of q and k with the type of V. So
  # the f32 probabilities of an f16 core meet its f16 V in f16, and f32 queries keep f32.
  defp grouped_values(probs, q, k, v) do
    {b, heads, s, t} = Nx.shape(probs)
    {_b, kv_heads, _t, head_size} = Nx.shape(v)
    type = Nx.Type.merge(Nx.Type.to_floating(Nx.Type.merge(Nx.type(q), Nx.type(k))), Nx.type(v))

    probs
    |> Nx.as_type(type)
    |> Nx.reshape({b, kv_heads, div(heads, kv_heads) * s, t})
    |> Nx.dot([3], [0, 1], v, [2], [0, 1])
    |> Nx.reshape({b, heads, s, head_size})
  end

  defp softcap(scores, cap) when cap > 0,
    do: scores |> Nx.divide(cap) |> Nx.tanh() |> Nx.multiply(cap)

  defp softcap(scores, _cap), do: scores

  defp mask_where(scores, nil), do: scores

  defp mask_where(scores, hidden),
    do:
      Nx.select(
        Nx.broadcast(hidden, Nx.shape(scores)),
        Nx.Constants.min_finite(Nx.type(scores)),
        scores
      )

  defp to_heads(t, nil), do: t

  defp to_heads(t, heads) do
    case Nx.shape(t) do
      {_, _, _, _} -> t
      {b, s, _} -> t |> Nx.reshape({b, s, heads, :auto}) |> Nx.transpose(axes: [0, 2, 1, 3])
    end
  end

  defp f32_heads(t, heads), do: t |> to_heads(heads) |> Nx.as_type(:f32)

  defp from_heads(t) do
    {b, heads, s, head_size} = Nx.shape(t)
    t |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, s, heads * head_size})
  end

  defp repeat_kv(kv, heads) do
    {b, kv_heads, t, head_size} = Nx.shape(kv)

    if kv_heads == heads,
      do: kv,
      else:
        kv
        |> Nx.new_axis(2)
        |> Nx.broadcast({b, kv_heads, div(heads, kv_heads), t, head_size})
        |> Nx.reshape({b, heads, t, head_size})
  end

  defp rms_norm(x, w, eps, axis) do
    axes = norm_axes(x, axis)

    if emlx?(x) do
      emlx_norm(&EMLX.Fast.rms_norm(&1, &2, eps), x, axes, [w])
    else
      [x, w]
      |> widen(fn [x, w] ->
        inv = x |> Nx.pow(2) |> Nx.mean(axes: axes, keep_axes: true) |> Nx.add(eps) |> Nx.rsqrt()
        [x |> Nx.multiply(inv) |> Nx.multiply(w)]
      end)
      |> hd()
    end
  end

  defp layer_norm(x, gamma, beta, eps) do
    if emlx?(x) do
      beta = beta || Nx.tensor(0, type: Nx.type(x))
      emlx_norm(&EMLX.Fast.layer_norm(&1, &2, &3, eps), x, [Nx.rank(x) - 1], [gamma, beta])
    else
      [x, gamma, beta]
      |> widen(fn [x, gamma, beta] ->
        [x |> normalize([-1], eps) |> Nx.multiply(gamma) |> add_optional(beta)]
      end)
      |> hd()
    end
  end

  defp norm_axes(x, axis) do
    Enum.to_list(normalize_axis(axis, Nx.rank(x))..(Nx.rank(x) - 1))
  end

  # The scale attribute, where 0 or no attribute means 1 / sqrt(head size) of q {B, N, S, H}.
  defp scale(node, q) do
    case attr(node, "scale", 0.0) do
      scale when scale == 0 -> 1 / :math.sqrt(Nx.axis_size(q, 3))
      scale -> scale
    end
  end
end
