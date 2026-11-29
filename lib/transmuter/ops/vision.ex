defmodule Transmuter.Ops.Vision do
  @moduledoc """
  Spatial operators: sampling grids, crops, patch folding, region pooling, deformable convolution and image decoding. Sizes that decide output shapes must be known: static, or read while the model runs eagerly, as at a graph break of `Transmuter.compile/3`.
  """

  import Transmuter.Ops,
    only: [
      empty: 2,
      attr: 2,
      attr: 3,
      known!: 2,
      normalize_axis: 2,
      optional: 2,
      scalar!: 1,
      static_tensor: 2,
      values!: 1
    ]

  @compile {:no_warn_undefined, StbImage}

  @op_types ~w(AffineGrid CenterCropPad Col2Im RoiAlign MaxRoiPool DeformConv ImageDecoder
               NonMaxSuppression)

  @doc false
  def op_types, do: @op_types

  @doc false
  def apply(node, inputs, opset), do: node |> version_defaults(opset) |> op(inputs) |> List.wrap()

  # RoiAlign before opset 16 has no coordinate_transformation_mode and works as output_half_pixel.
  defp version_defaults(node = %{op_type: "RoiAlign"}, opset) when opset < 16 do
    if attr(node, "coordinate_transformation_mode") do
      node
    else
      mode = %Transmuter.Onnx.AttributeProto{
        name: "coordinate_transformation_mode",
        type: :STRING,
        s: "output_half_pixel"
      }

      %{node | attribute: [mode | node.attribute]}
    end
  end

  defp version_defaults(node, _opset), do: node

  # Sampling grid {N, H, W, 2} (or {N, D, H, W, 3}) of theta times the normalized
  # coordinates (x, y[, z], 1) of every output pixel.
  defp op(node = %{op_type: "AffineGrid"}, [theta, size]) do
    [n, _c | spatial] = values!(size)
    align = attr(node, "align_corners", 0) == 1

    axes =
      Enum.map(spatial, fn dim -> for i <- 0..(dim - 1), do: grid_coordinate(i, dim, align) end)

    # Coordinates are listed fastest axis first: x for width, then y, then z.
    points =
      axes
      |> Enum.reduce([[]], fn values, acc -> for prefix <- acc, v <- values, do: prefix ++ [v] end)
      |> Enum.map(&(Enum.reverse(&1) ++ [1.0]))

    base = points |> static_tensor(:f32) |> Nx.as_type(Nx.type(theta))
    grid = Nx.dot(theta, [2], base, [1]) |> Nx.transpose(axes: [0, 2, 1])
    Nx.reshape(grid, List.to_tuple([n | spatial] ++ [length(spatial)]))
  end

  defp op(node = %{op_type: "CenterCropPad"}, [x, shape]) do
    targets = values!(shape)
    rank = Nx.rank(x)

    axes =
      node
      |> attr("axes", Enum.to_list(0..(rank - 1)))
      |> Enum.map(&normalize_axis(&1, rank))

    Enum.zip(axes, targets)
    |> Enum.reduce(x, fn {axis, target}, acc ->
      dim = Nx.axis_size(acc, axis)
      start = div(abs(dim - target), 2)

      cond do
        target == dim ->
          acc

        target < dim ->
          Nx.slice_along_axis(acc, start, target, axis: axis)

        true ->
          config =
            List.replace_at(
              List.duplicate({0, 0, 0}, rank),
              axis,
              {start, target - dim - start, 0}
            )

          Nx.pad(acc, Nx.tensor(0, type: Nx.type(acc)), config)
      end
    end)
  end

  # Sums sliding blocks {N, C * prod(block), L} back into images {N, C, image...}.
  defp op(node = %{op_type: "Col2Im"}, [x, image_shape, block_shape]) do
    image = values!(image_shape)
    block = values!(block_shape)
    spatial = length(image)
    dilations = attr(node, "dilations", List.duplicate(1, spatial))
    strides = attr(node, "strides", List.duplicate(1, spatial))
    pads = attr(node, "pads", List.duplicate(0, 2 * spatial))
    {lo, hi} = Enum.split(pads, spatial)
    padded = Enum.zip_with([image, lo, hi], fn [d, l, h] -> d + l + h end)

    counts =
      Enum.zip_with([padded, block, dilations, strides], fn [p, k, d, s] ->
        div(p - d * (k - 1) - 1, s) + 1
      end)

    {n, cols, l} = Nx.shape(x)
    c = div(cols, Enum.product(block))
    ^l = Enum.product(counts)

    # Target pixel (in the padded image) of every (kernel offset, block position) pair.
    targets =
      for k <- product_indices(block), b <- product_indices(counts) do
        [k, b, strides, dilations, padded]
        |> Enum.zip_with(fn [ki, bi, s, d, _] -> bi * s + ki * d end)
        |> flat_index(padded)
      end

    values = x |> Nx.reshape({n * c, :auto}) |> Nx.transpose()
    sums = Nx.broadcast(Nx.tensor(0, type: Nx.type(x)), {Enum.product(padded), n * c})
    sums = Nx.indexed_add(sums, targets |> static_tensor(:s64) |> Nx.new_axis(1), values)

    sums
    |> Nx.transpose()
    |> Nx.reshape(List.to_tuple([n, c | padded]))
    |> crop(lo, image)
  end

  # Bilinear region-of-interest pooling, as ONNX Runtime and torchvision do it.
  defp op(node = %{op_type: "RoiAlign"}, [x, rois, batch_indices]) do
    {out_h, out_w} = {attr(node, "output_height", 1), attr(node, "output_width", 1)}
    ratio = attr(node, "sampling_ratio", 0)
    scale = attr(node, "spatial_scale", 1.0)
    half_pixel? = attr(node, "coordinate_transformation_mode", "half_pixel") == "half_pixel"
    max? = attr(node, "mode", "avg") == "max"

    # With an adaptive sampling ratio the grid size depends on each ROI, so the ROIs must be known.
    known =
      if ratio == 0,
        do: rois |> known!("the RoiAlign ROIs with sampling_ratio 0") |> Nx.to_list()

    count = Nx.axis_size(rois, 0)
    {n, c, h, w} = Nx.shape(x)
    pixels = x |> Nx.transpose(axes: [0, 2, 3, 1]) |> Nx.reshape({n * h * w, c})
    opts = {{out_h, out_w}, scale, half_pixel?, max?, {h, w}}

    # The ROIs with the same sampling grid run together, and the output keeps their order.
    groups =
      0..(count - 1)
      |> Enum.group_by(
        &sampling_grid(known && Enum.at(known, &1), {out_h, out_w}, ratio, scale, half_pixel?)
      )
      |> Enum.sort()

    case groups do
      [{grid, _all}] ->
        roi_align(pixels, rois, batch_indices, grid, opts)

      groups ->
        order = groups |> Enum.flat_map(&elem(&1, 1)) |> Enum.with_index() |> Enum.sort()

        groups
        |> Enum.map(fn {grid, members} ->
          ids = static_tensor(members, :s64)
          roi_align(pixels, Nx.take(rois, ids), Nx.take(batch_indices, ids), grid, opts)
        end)
        |> Nx.concatenate()
        |> Nx.take(static_tensor(Enum.map(order, &elem(&1, 1)), :s64))
    end
  end

  # Max pooling over bins of each ROI; rois are {batch, x1, y1, x2, y2} in input pixels.
  # ONNX Runtime rounds the scaled corners half away from zero. The pooling reduces the
  # columns of one bin at a time, then the rows, so the largest value is {R, C, H, W}.
  defp op(node = %{op_type: "MaxRoiPool"}, [x, rois]) do
    [ph, pw] = attr(node, "pooled_shape")
    scale = attr(node, "spatial_scale", 1.0)
    {_n, _c, h, w} = Nx.shape(x)
    scaled = rois |> Nx.slice_along_axis(1, 4, axis: 1) |> Nx.multiply(scale)
    coords = scaled |> Nx.abs() |> Nx.add(0.5) |> Nx.floor() |> Nx.multiply(Nx.sign(scaled))

    image =
      Nx.take(
        x,
        rois |> Nx.slice_along_axis(0, 1, axis: 1) |> Nx.reshape({:auto}) |> Nx.as_type(:s32),
        axis: 0
      )

    col = &Nx.slice_along_axis(coords, &1, 1, axis: 1)
    {x1, y1, x2, y2} = {col.(0), col.(1), col.(2), col.(3)}

    bins = fn start, stop, bins_count, size ->
      length = Nx.max(Nx.add(Nx.subtract(stop, start), 1), 1) |> Nx.as_type(:f32)
      i = Nx.iota({1, bins_count}, type: :f32)

      bin_size = f32_quotient(length, bins_count)

      bin_start =
        i
        |> Nx.multiply(bin_size)
        |> Nx.floor()
        |> Nx.add(start)
        |> Nx.clip(0, size)

      bin_end =
        i
        |> Nx.add(1)
        |> Nx.multiply(bin_size)
        |> Nx.ceil()
        |> Nx.add(start)
        |> Nx.clip(0, size)

      positions = Nx.iota({1, 1, size}, type: :f32)

      Nx.logical_and(
        Nx.greater_equal(positions, Nx.new_axis(bin_start, 2)),
        Nx.less(positions, Nx.new_axis(bin_end, 2))
      )
    end

    # {R, bins, H} and {R, bins, W}: whether a row or a column is in each bin.
    {in_rows, in_cols} = {bins.(y1, y2, ph, h), bins.(x1, x2, pw, w)}
    {r, c, _, _} = Nx.shape(image)
    neg = Nx.Constants.min_finite(Nx.type(x))

    columns =
      for j <- 0..(pw - 1) do
        on = in_cols |> Nx.slice_along_axis(j, 1, axis: 1) |> Nx.reshape({r, 1, 1, w})
        on |> Nx.broadcast(Nx.shape(image)) |> Nx.select(image, neg) |> Nx.reduce_max(axes: [3])
      end
      |> Nx.stack(axis: 3)

    pooled =
      for i <- 0..(ph - 1) do
        on = in_rows |> Nx.slice_along_axis(i, 1, axis: 1) |> Nx.reshape({r, 1, h, 1})

        on
        |> Nx.broadcast(Nx.shape(columns))
        |> Nx.select(columns, neg)
        |> Nx.reduce_max(axes: [2])
      end
      |> Nx.stack(axis: 2)

    empty =
      Nx.logical_or(
        in_rows |> Nx.any(axes: [2]) |> Nx.logical_not() |> Nx.new_axis(2),
        in_cols |> Nx.any(axes: [2]) |> Nx.logical_not() |> Nx.new_axis(1)
      )

    Nx.select(
      Nx.broadcast(Nx.new_axis(empty, 1), {r, c, ph, pw}),
      Nx.tensor(0, type: Nx.type(x)),
      pooled
    )
  end

  defp op(node = %{op_type: "DeformConv"}, [x, w, offset | rest]) do
    [bias, mask] = optional(rest, 2)
    {n, c, h, wd} = Nx.shape(x)
    {m, c_per_group, kh, kw} = Nx.shape(w)
    groups = attr(node, "group", 1)
    offset_groups = attr(node, "offset_group", 1)
    [sh, sw] = attr(node, "strides", [1, 1])
    [dh, dw] = attr(node, "dilations", [1, 1])
    [pt, pl, _pb, _pr] = attr(node, "pads", [0, 0, 0, 0])
    {_, _, oh, ow} = Nx.shape(offset)
    taps = kh * kw

    # Base sampling position of every tap at every output pixel, {taps, oh, ow}.
    ky = Nx.iota({kh, kw, 1, 1}, axis: 0) |> Nx.multiply(dh) |> Nx.reshape({taps, 1, 1})
    kx = Nx.iota({kh, kw, 1, 1}, axis: 1) |> Nx.multiply(dw) |> Nx.reshape({taps, 1, 1})
    base_y = Nx.add(ky, Nx.iota({1, oh, 1}, axis: 1) |> Nx.multiply(sh) |> Nx.subtract(pt))
    base_x = Nx.add(kx, Nx.iota({1, 1, ow}, axis: 2) |> Nx.multiply(sw) |> Nx.subtract(pl))

    # offset is {N, offset_groups * taps * 2, oh, ow} with (dy, dx) pairs per tap.
    pairs = Nx.reshape(offset, {n, offset_groups, taps, 2, oh, ow})
    y = Nx.add(base_y, Nx.squeeze(Nx.slice_along_axis(pairs, 0, 1, axis: 3), axes: [3]))
    xs = Nx.add(base_x, Nx.squeeze(Nx.slice_along_axis(pairs, 1, 1, axis: 3), axes: [3]))

    # Sample each offset group's channels at that group's positions: {N, C, taps, oh, ow}.
    channels_per_offset_group = div(c, offset_groups)
    image = Nx.reshape(x, {n, offset_groups, channels_per_offset_group, h * wd})

    columns =
      bilinear(
        image,
        h,
        wd,
        Nx.reshape(y, {n, offset_groups, 1, taps * oh * ow}),
        Nx.reshape(xs, {n, offset_groups, 1, taps * oh * ow})
      )
      |> Nx.reshape({n, offset_groups, channels_per_offset_group, taps, oh, ow})

    columns =
      if mask,
        do: Nx.multiply(columns, Nx.reshape(mask, {n, offset_groups, 1, taps, oh, ow})),
        else: columns

    # Groups lead, because Nx batches dot products on leading axes.
    columns =
      columns
      |> Nx.reshape({n, groups, c_per_group, taps, oh, ow})
      |> Nx.transpose(axes: [1, 0, 2, 3, 4, 5])

    kernel = Nx.reshape(w, {groups, div(m, groups), c_per_group, taps})
    # {groups, N, oh, ow, M / groups} -> {N, M, oh, ow}
    out = Nx.dot(columns, [2, 3], [0], kernel, [2, 3], [0])
    out = out |> Nx.transpose(axes: [1, 0, 4, 2, 3]) |> Nx.reshape({n, m, oh, ow})
    if bias, do: Nx.add(out, Nx.reshape(bias, {1, m, 1, 1})), else: out
  end

  # Decodes to {H, W, C} u8. An image that cannot be decoded gives an empty tensor, as the spec says.
  defp op(node = %{op_type: "ImageDecoder"}, [encoded]) do
    unless Code.ensure_loaded?(StbImage) do
      raise ArgumentError,
            ~s(ImageDecoder needs the optional stb_image dependency, add {:stb_image, "~> 1.0"} to your deps)
    end

    encoded = known!(encoded, "the ImageDecoder input")

    # stb_image 1.0 returns the wrong shape when asked to convert channels, so the
    # source channels (gray, gray and alpha, RGB or RGBA) become RGB here.
    case StbImage.read_binary(Nx.to_binary(encoded)) do
      {:ok, %{data: data, shape: shape}} ->
        rgb =
          data
          |> Nx.from_binary(:u8, backend: Nx.BinaryBackend)
          |> Nx.reshape(shape)
          |> Transmuter.Featurizer.rgb()

        case attr(node, "pixel_format", "RGB") do
          "RGB" -> rgb
          "BGR" -> Nx.reverse(rgb, axes: [2])
          "Grayscale" -> luma(rgb)
        end

      {:error, _reason} ->
        empty({0}, :u8)
    end
  end

  # Greedy per batch and class, as the ONNX Runtime CPU kernel does it. The number of
  # selected boxes depends on the values, so the boxes and scores must be known.
  defp op(node = %{op_type: "NonMaxSuppression"}, [boxes, scores | rest]) do
    [boxes, scores | rest] =
      for value <- [boxes, scores | rest],
          do: value && known!(value, "the NonMaxSuppression input")

    [max_boxes, iou, score_threshold] = optional(rest, 3)
    limit = if max_boxes, do: max(scalar!(max_boxes), 0), else: 0
    iou = if iou, do: scalar!(iou), else: 0.0
    score_threshold = score_threshold && scalar!(score_threshold)
    center? = attr(node, "center_point_box", 0) == 1
    {_batches, classes, count} = Nx.shape(scores)

    corners =
      boxes
      |> Nx.to_flat_list()
      |> Enum.chunk_every(4)
      |> Enum.map(&box_corners(&1, center?))
      |> Enum.chunk_every(count)
      |> Enum.map(&List.to_tuple/1)

    selected =
      scores
      |> Nx.to_flat_list()
      |> Enum.chunk_every(count)
      |> Enum.with_index()
      |> Enum.flat_map(fn {class_scores, row} ->
        batch = div(row, classes)
        batch_boxes = Enum.at(corners, batch)

        class_scores
        |> Enum.with_index()
        |> Enum.filter(fn {s, _} -> score_threshold == nil or s > score_threshold end)
        |> Enum.sort_by(fn {s, i} -> {-s, i} end)
        |> Enum.reduce_while([], fn {_, i}, kept ->
          cond do
            length(kept) == limit ->
              {:halt, kept}

            Enum.any?(kept, &suppress?(elem(batch_boxes, i), elem(batch_boxes, &1), iou)) ->
              {:cont, kept}

            true ->
              {:cont, [i | kept]}
          end
        end)
        |> Enum.reverse()
        |> Enum.map(&[batch, rem(row, classes), &1])
      end)

    if selected == [], do: empty({0, 3}, :s64), else: static_tensor(selected, :s64)
  end

  # Corners and area in f32 arithmetic, so IoU ties fall the same way as in ONNX Runtime.
  defp box_corners([y1, x1, y2, x2], false),
    do: corners_area(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

  defp box_corners([xc, yc, w, h], true) do
    {half_w, half_h} = {f32(w / 2), f32(h / 2)}
    corners_area(f32(xc - half_w), f32(yc - half_h), f32(xc + half_w), f32(yc + half_h))
  end

  defp corners_area(x_min, y_min, x_max, y_max),
    do: {x_min, y_min, x_max, y_max, f32(f32(x_max - x_min) * f32(y_max - y_min))}

  defp suppress?({ax0, ay0, ax1, ay1, area_a}, {bx0, by0, bx1, by1, area_b}, threshold) do
    {x0, x1} = {max(ax0, bx0), min(ax1, bx1)}
    {y0, y1} = {max(ay0, by0), min(ay1, by1)}

    if x1 <= x0 or y1 <= y0 or area_a <= 0 or area_b <= 0 do
      false
    else
      inter = f32(f32(x1 - x0) * f32(y1 - y0))
      union = f32(f32(area_a + area_b) - inter)
      union > 0 and f32(inter / union) > threshold
    end
  end

  defp f32(x) do
    <<y::float-32>> = <<x::float-32>>
    y
  end

  # Samples per bin: the fixed sampling ratio, or ceil(bin size) from the known ROI.
  defp sampling_grid(nil, _out, ratio, _scale, _half_pixel?), do: {ratio, ratio}

  defp sampling_grid([x1, y1, x2, y2], {out_h, out_w}, _ratio, scale, half_pixel?) do
    min_size = if half_pixel?, do: 0.0, else: 1.0
    roi_h = max((y2 - y1) * scale, min_size)
    roi_w = max((x2 - x1) * scale, min_size)
    {max(ceil(roi_h / out_h), 1), max(ceil(roi_w / out_w), 1)}
  end

  # The ROIs {R, 4} of the images that batch_indices name, on the pixels {N * H * W, C} of
  # x. Each output bin averages (or takes the largest of) grid_h * grid_w bilinear samples.
  defp roi_align(pixels, rois, batch_indices, {grid_h, grid_w}, opts) do
    {{out_h, out_w}, scale, half_pixel?, max?, {h, w}} = opts
    r = Nx.axis_size(rois, 0)
    offset = if half_pixel?, do: 0.5, else: 0.0
    rois = rois |> Nx.multiply(scale) |> Nx.subtract(offset)
    [x1, y1, x2, y2] = for i <- 0..3, do: rois |> Nx.slice_along_axis(i, 1, axis: 1)
    min_size = if half_pixel?, do: 0.0, else: 1.0
    bin_h = y2 |> Nx.subtract(y1) |> Nx.max(min_size) |> Nx.divide(out_h) |> Nx.reshape({r, 1, 1})
    bin_w = x2 |> Nx.subtract(x1) |> Nx.max(min_size) |> Nx.divide(out_w) |> Nx.reshape({r, 1, 1})

    # Sample positions {R, out, grid} along each axis.
    samples = fn start, bin, out, grid ->
      Nx.iota({1, out, 1})
      |> Nx.multiply(bin)
      |> Nx.add(Nx.reshape(start, {r, 1, 1}))
      |> Nx.add(Nx.multiply(Nx.add(Nx.iota({1, 1, grid}), 0.5), Nx.divide(bin, grid)))
    end

    {y_lo, y_hi, wy, y_ok} = roi_axis_taps(samples.(y1, bin_h, out_h, grid_h), h)
    {x_lo, x_hi, wx, x_ok} = roi_axis_taps(samples.(x1, bin_w, out_w, grid_w), w)
    rows = &Nx.reshape(&1, {r, out_h, grid_h, 1, 1})
    columns = &Nx.reshape(&1, {r, 1, 1, out_w, grid_w})
    image = batch_indices |> Nx.as_type(:s32) |> Nx.multiply(h * w) |> Nx.reshape({r, 1, 1, 1, 1})

    # {R, out_h, grid_h, out_w, grid_w, C}
    at = fn yi, xi ->
      index = image |> Nx.add(Nx.multiply(rows.(yi), w)) |> Nx.add(columns.(xi))
      Nx.take(pixels, index, axis: 0)
    end

    [wy, wx, y_ok, x_ok] =
      Enum.map([rows.(wy), columns.(wx), rows.(y_ok), columns.(x_ok)], &Nx.new_axis(&1, -1))

    ok = Nx.logical_and(y_ok, x_ok)

    corners = [
      Nx.multiply(at.(y_lo, x_lo), Nx.multiply(Nx.subtract(1, wy), Nx.subtract(1, wx))),
      Nx.multiply(at.(y_lo, x_hi), Nx.multiply(Nx.subtract(1, wy), wx)),
      Nx.multiply(at.(y_hi, x_lo), Nx.multiply(wy, Nx.subtract(1, wx))),
      Nx.multiply(at.(y_hi, x_hi), Nx.multiply(wy, wx))
    ]

    zero = Nx.tensor(0, type: Nx.type(pixels))
    shape = put_elem(Nx.shape(hd(corners)), 5, Nx.axis_size(pixels, 1))
    ok = Nx.broadcast(ok, shape)

    pooled =
      if max? do
        # ONNX Runtime takes the largest weighted corner, which is the bilinear value for one sample per bin.
        corners
        |> Enum.map(&Nx.select(ok, &1, zero))
        |> Enum.reduce(&Nx.max/2)
        |> Nx.reduce_max(axes: [2, 4])
      else
        corners
        |> Enum.reduce(&Nx.add/2)
        |> then(&Nx.select(ok, &1, zero))
        |> Nx.sum(axes: [2, 4])
        |> Nx.divide(grid_h * grid_w)
      end

    Nx.transpose(pooled, axes: [0, 3, 1, 2])
  end

  # Low and high neighbors, the high weight, and validity of each sample position along one axis.
  defp roi_axis_taps(pos, size) do
    ok = Nx.logical_and(Nx.greater_equal(pos, -1.0), Nx.less_equal(pos, size))
    pos = Nx.max(pos, 0.0)
    low = pos |> Nx.floor() |> Nx.min(size - 1)
    at_edge = Nx.greater_equal(Nx.floor(pos), size - 1)
    high = Nx.select(at_edge, low, Nx.add(low, 1))
    pos = Nx.select(at_edge, low, pos)
    {Nx.as_type(low, :s32), Nx.as_type(high, :s32), Nx.subtract(pos, low), ok}
  end

  # Samples image {N, G, C, H * W} at positions y, x {N, G, 1, P}; outside corners are zero.
  defp bilinear(image, h, w, y, x) do
    y0 = Nx.floor(y)
    x0 = Nx.floor(x)
    wy = Nx.subtract(y, y0)
    wx = Nx.subtract(x, x0)

    inside =
      Nx.logical_and(
        Nx.logical_and(Nx.greater(y, -1), Nx.less(y, h)),
        Nx.logical_and(Nx.greater(x, -1), Nx.less(x, w))
      )

    {n, g, c, _} = Nx.shape(image)
    {_, _, _, p} = Nx.shape(y)

    sample = fn yi, xi, weight ->
      valid =
        Nx.logical_and(
          Nx.logical_and(Nx.greater_equal(yi, 0), Nx.less(yi, h)),
          Nx.logical_and(Nx.greater_equal(xi, 0), Nx.less(xi, w))
        )

      index =
        Nx.add(Nx.multiply(Nx.clip(yi, 0, h - 1), w), Nx.clip(xi, 0, w - 1))
        |> Nx.as_type(:s32)
        |> Nx.broadcast({n, g, c, p})

      image
      |> Nx.take_along_axis(index, axis: 3)
      |> Nx.multiply(Nx.multiply(weight, Nx.as_type(valid, Nx.type(image))))
    end

    [
      sample.(y0, x0, Nx.multiply(Nx.subtract(1, wy), Nx.subtract(1, wx))),
      sample.(y0, Nx.add(x0, 1), Nx.multiply(Nx.subtract(1, wy), wx)),
      sample.(Nx.add(y0, 1), x0, Nx.multiply(wy, Nx.subtract(1, wx))),
      sample.(Nx.add(y0, 1), Nx.add(x0, 1), Nx.multiply(wy, wx))
    ]
    |> Enum.reduce(&Nx.add/2)
    |> Nx.multiply(Nx.as_type(inside, Nx.type(image)))
  end

  # ITU-R 601-2 luma in 16-bit fixed point, rounded, as Pillow converts RGB to L.
  defp luma(rgb) do
    rgb
    |> Nx.as_type(:u32)
    |> Nx.dot(static_tensor([19_595, 38_470, 7_471], :u32))
    |> Nx.add(32_768)
    |> Nx.right_shift(16)
    |> Nx.as_type(:u8)
    |> Nx.new_axis(-1)
  end

  # Normalized coordinate of pixel i of dim pixels, in [-1, 1].
  defp grid_coordinate(_i, 1, true), do: -1.0
  defp grid_coordinate(i, dim, true), do: -1 + 2 * i / (dim - 1)
  defp grid_coordinate(i, dim, false), do: -1 + (2 * i + 1) / dim

  defp crop(t, starts, sizes) do
    starts
    |> Enum.zip(sizes)
    |> Enum.with_index(2)
    |> Enum.reduce(t, fn {{start, size}, axis}, acc ->
      Nx.slice_along_axis(acc, start, size, axis: axis)
    end)
  end

  defp product_indices(dims) do
    Enum.reduce(Enum.reverse(dims), [[]], fn d, acc ->
      for i <- 0..(d - 1), rest <- acc, do: [i | rest]
    end)
  end

  defp flat_index(coords, dims) do
    coords |> Enum.zip(dims) |> Enum.reduce(0, fn {i, d}, acc -> acc * d + i end)
  end

  # The correctly rounded f32 quotient of an integer number of pixels by n, as ONNX Runtime
  # computes the bin size of MaxRoiPool. A compiled f32 division can be one ulp off: XLA
  # divides by the reciprocal, and the CUDA division is approximate. Then a bin edge moves by
  # one pixel. The integer operations here are exact on every backend. f32 holds the integers
  # below 2^24.
  defp f32_quotient(pixels, n) do
    l = pixels |> Nx.min(2 ** 24 - 1) |> Nx.as_type(:s64)

    # e with 2^e <= l / n < 2^(e + 1). n * 2^-bits < 1 <= l, so e is at least -bits.
    bits = n |> Integer.digits(2) |> length()
    scaled = Nx.left_shift(l, bits)

    # The limits pass 2^32, so they are s64 tensors. An integer literal would be an s32 constant.
    e =
      Enum.reduce((1 - bits)..23//1, Nx.tensor(-bits, type: :s64), fn j, e ->
        limit = Nx.tensor(n * 2 ** (j + bits), type: :s64)
        Nx.add(e, scaled |> Nx.greater_equal(limit) |> Nx.as_type(:s64))
      end)

    # The quotient of l * 2^s by n has 24 bits. It rounds half to even, as IEEE division.
    s = Nx.subtract(23, e)
    numerator = Nx.left_shift(l, s)
    {q, r} = {Nx.quotient(numerator, n), Nx.remainder(numerator, n)}
    twice = Nx.multiply(r, 2)
    odd = Nx.equal(Nx.remainder(q, 2), 1)
    up = Nx.logical_or(Nx.greater(twice, n), Nx.logical_and(Nx.equal(twice, n), odd))
    q = Nx.add(q, Nx.as_type(up, :s64))

    # 2^-s from its f32 exponent bits. q <= 2^24, so both factors and the product are exact.
    pow2 = Nx.subtract(127, s) |> Nx.as_type(:s32) |> Nx.left_shift(23) |> Nx.bitcast(:f32)
    Nx.multiply(Nx.as_type(q, :f32), pow2)
  end
end
