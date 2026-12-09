defmodule Transmuter.Vision.Qwen2VLProcessor do
  @moduledoc """
  Prepares the images and the prompt of Qwen2-VL, Qwen2.5-VL and Qwen3-VL, as `Qwen2VLImageProcessor`, `Qwen2VLImageProcessorFast`, `Qwen2VLProcessor`, `Qwen2_5_VLProcessor` and `Qwen3VLProcessor` of Python transformers do for images. `Transmuter.Vision.image_text_to_text/2` uses it.

  The steps for each image are:

    1. The image gets 3 channels, as in `Transmuter.Featurizer.rgb/1`.
    2. Each side gets the nearest multiple of `patch_size * merge_size` pixels: 28 for Qwen2-VL and 32 for Qwen3-VL. When the image then has more than `max_pixels` or fewer than `min_pixels` pixels, the sides get smaller or larger with the same aspect ratio, as `smart_resize` of Python transformers. The resize uses the `resample` filter of the configuration, bicubic by default, on the 8-bit image. The weights are those of Pillow, or of torchvision for `Qwen2VLImageProcessorFast`, see `Transmuter.Featurizer.resize/4`.
    3. The image is rescaled and normalized, as in `Transmuter.Featurizer`.
    4. The image is repeated `temporal_patch_size` (2) times, as a video of 2 frames, and splits into patches of `patch_size` pixels (14x14 for Qwen2-VL). Each patch is one row of `3 * 2 * patch_size * patch_size` values. Each group of 2x2 patches, which the vision encoder merges into one feature, comes in consecutive rows.

  The grid of an image is `[1, height / patch_size, width / patch_size]`, as `image_grid_thw` of Python transformers. In the prompt, each image is a placeholder `<|image_pad|>`, which becomes one `<|image_pad|>` for each feature: the number of patches divided by 4.

  The image tokens of the prompt take 3-D positions for M-RoPE, as `get_rope_index` of Python transformers. The text tokens have the same position on the 3 axes. The image tokens of an image have the positions of their frame, row and column after the text before them, and the text after the image continues from the largest of these positions.

  ## Buckets of patches

  The vision encoder compiles for each count of patches, and the export of Qwen3-VL also for each largest side of the grids, because a `Range` over that side makes a graph break. A compile takes about 7 s on EXLA CUDA. With `:buckets`, each image runs with padding up to a bucket: the smallest bucket that holds the patches of the image and of a padding image. The grid of the call has 3 rows:

    1. the grid of the image;
    2. a padding image of zeros, of `merge_size` rows of patches, which fills the bucket;
    3. an image of no frames and no patches, whose side is the bucket divided by `merge_size`. Each image and padding image of the bucket has a smaller side, so the largest side of the grids is the same for all calls of the bucket.

  The images of a bucket thus share one compiled shape, and `start/3` compiles each bucket when the encoder starts. An image that no bucket holds runs alone, with a compile for each new shape.

  The padding is safe only when the features of an image do not depend on the other images of the call. With an encoder that is not safe, the features of an image change when it has padding.

    * Qwen3-VL (`onnx-community/Qwen3-VL-2B-Instruct-ONNX`) is safe. Each attention of its vision encoder has a mask that stops each patch from attending to the patches of other images.
    * Qwen2-VL (`onnx-community/Qwen2-VL-2B-Instruct`) is not safe. Its vision encoder computes the rotary positions from the first row of the grid only, and the mask of each attention has one block, for the first image. The 8-bit encoder also quantizes all patches of a call with one scale (`DynamicQuantizeLinear`).
    * Qwen2.5-VL (`onnx-community/Qwen2.5-VL-3B-Instruct-ONNX`) is not safe. Its vision encoder takes the rotary positions from the first row of the grid, and its 4 layers with full attention have no mask.
  """

  alias Transmuter.{Featurizer, Hub, Repo, Serving}
  alias Transmuter.Vision.ImageTextToText

  defstruct [
    :featurizer,
    :resize?,
    :min_pixels,
    :max_pixels,
    :patch_size,
    :merge_size,
    :temporal_patch_size,
    :image_token,
    :grid_input,
    buckets: []
  ]

  @placeholder "<|image_pad|>"

  @doc """
  Loads the processor of a `Transmuter.Repo` from its `preprocessor_config.json` and `config.json`.

  ## Options

    * `:inputs` - the input names of the vision encoder, such as `model.inputs` of the `vision_encoder` component. The input whose name ends in `grid_thw` takes the grid: `"grid_thw"` in the export of Qwen2-VL, and `"image_grid_thw"` in the export of Qwen3-VL. The default is `["pixel_values", "grid_thw"]`.
    * `:buckets` - the counts of patches that the images pad to, such as `[512, 1024, 2048, 4096]` (see "Buckets of patches"). Each count must be a positive multiple of `merge_size ** 2`. The default is `[]`: each image runs alone.
  """
  def load!(repo, opts \\ []) do
    opts = Keyword.validate!(opts, inputs: ["pixel_values", "grid_thw"], buckets: [])
    inputs = opts[:inputs]

    grid_input =
      Enum.find(inputs, &String.ends_with?(&1, "grid_thw")) ||
        raise ArgumentError,
              "the vision encoder has no input whose name ends in grid_thw, got: #{inspect(inputs)}"

    config =
      Hub.json(repo.source, "preprocessor_config.json", repo.opts) ||
        raise ArgumentError, "#{inspect(repo.source)} has no preprocessor_config.json"

    # The defaults are those of Python transformers. The featurizer gives the bicubic resample
    # of Qwen2VLImageProcessor. min_pixels and max_pixels take precedence over the size.
    size = config["size"] || %{}
    merge = config["merge_size"] || 2

    %__MODULE__{
      featurizer: config |> Map.put("do_resize", false) |> Map.delete("size") |> Featurizer.new(),
      resize?: Map.get(config, "do_resize", true),
      min_pixels: config["min_pixels"] || size["shortest_edge"] || 56 * 56,
      max_pixels: config["max_pixels"] || size["longest_edge"] || 28 * 28 * 1280,
      patch_size: config["patch_size"] || 14,
      merge_size: merge,
      temporal_patch_size: config["temporal_patch_size"] || 2,
      image_token: Repo.image_token_id(repo),
      grid_input: grid_input,
      buckets: buckets!(opts[:buckets], merge)
    }
  end

  # The padding image and the image of no patches of a bucket have merge_size rows of patches,
  # so a bucket is a multiple of merge_size ** 2, as the patches of each image are.
  defp buckets!(buckets, merge) do
    valid? = &(is_integer(&1) and &1 > 0 and rem(&1, merge ** 2) == 0)

    unless is_list(buckets) and Enum.all?(buckets, valid?) do
      raise ArgumentError,
            "the buckets must be positive multiples of merge_size ** 2 (#{merge ** 2}), got: #{inspect(buckets)}"
    end

    buckets |> Enum.uniq() |> Enum.sort()
  end

  @doc """
  The text of an image in the prompt before `process/3` expands it.
  """
  def placeholder(_processor), do: @placeholder

  @doc """
  Turns an image into patches and gives the text of the image in the prompt.

  Returns `{tensors, text}`. `tensors` has `"pixel_values"` of shape `{patches, 3 * 2 * patch_size * patch_size}` (1176 for Qwen2-VL) and type `:f32` on `backend`, and `"image_grid_thw"` of shape `{1, 3}` and type `:s64`.
  """
  def process(processor, image, backend),
    do: processor |> process_on_host(image, backend) |> ImageTextToText.on_backend(backend)

  @doc false
  # process/3 with the tensors on the host. The resize, the steps of the featurizer and the
  # patches run in one compiled function for each bucket of image size, see
  # Transmuter.Featurizer.process_image_on_host/3.
  def process_on_host(processor, image, backend) do
    {:ok, tensor} = Featurizer.tensor(image)
    {height, width, _channels} = Nx.shape(tensor)
    %{patch_size: patch, temporal_patch_size: temporal, merge_size: merge} = processor
    factor = patch * merge

    {height, width} =
      if processor.resize?,
        do: smart_resize(height, width, factor, processor.min_pixels, processor.max_pixels),
        else: {height, width}

    patches =
      Featurizer.process_image_on_host(processor.featurizer, image,
        backend: backend,
        before: [{:resize, {height, width}}],
        layout: {:patches, patch, temporal, merge}
      )

    grid = [1, div(height, patch), div(width, patch)]
    count = div(Enum.product(grid), merge ** 2)

    tensors = %{
      "pixel_values" => patches,
      "image_grid_thw" => Nx.tensor([grid], type: :s64, backend: Nx.BinaryBackend)
    }

    {tensors, String.duplicate(@placeholder, count)}
  end

  @doc """
  Runs the vision encoder `encode`, a function from `Transmuter.compile/3`, on the images of a batch, and gives the inputs of `Transmuter.Generation.generate/5`.

  `tensors` has the `"pixel_values"` of each row, of shape `{batch, rows, values}`, and the `"image_grid_thw"` of each row, of shape `{batch, rows, 3}`. Rows of zeros follow the patches and the grids of the images. `prompts` are the token ids of each row.

  Each image runs in its own call, with padding up to a bucket when the processor has buckets (see "Buckets of patches"). Returns `%{image_features: features, position_ids: positions}`: the features of the images of all rows, in order, and the 3-D positions of each prompt.
  """
  def encode(processor, encode, tensors, prompts, _backend) do
    %{"pixel_values" => pixels, "image_grid_thw" => grids} = tensors
    images = ImageTextToText.images(pixels, grids, &Enum.product/1)

    # All calls start before the first read, so on CUDA they wait in the queue of the device.
    calls =
      for row <- images, {grid, pixels} <- row do
        {inputs, count} = encoder_inputs(processor, grid, pixels)
        {encode.(inputs)["image_features"], count}
      end

    features =
      Enum.map(calls, fn {features, count} -> ImageTextToText.host_rows(features, 0, count) end)

    # The padding rows of a batch have prompts and no tensors.
    grids = Enum.map(images, fn row -> Enum.map(row, &elem(&1, 0)) end)
    grids = grids ++ List.duplicate([], length(prompts) - length(grids))

    %{
      image_features: ImageTextToText.join_rows(features),
      position_ids: Enum.zip_with(prompts, grids, &positions(processor, &1, &2))
    }
  end

  @doc """
  Runs the vision encoder `encode` of a server for the first time, with `template`, the inputs of the example image from `encode/5`. With buckets, each bucket compiles here, one for each scheduler at a time, so no request waits for a compile of an image that a bucket holds (see "Buckets of patches").
  """
  def start(%{buckets: []}, encode, template), do: encode.(template)

  def start(processor, encode, template) do
    [grid | _padding] = Nx.to_list(template[processor.grid_input])
    pixels = Nx.slice_along_axis(template["pixel_values"], 0, Enum.product(grid), axis: 0)

    # The calls run on the queue of the caller, as the compiles of
    # Transmuter.Generation.compile_steps/4.
    queue = Serving.caller_queue()

    processor.buckets
    |> Task.async_stream(
      fn bucket ->
        Serving.bind_queue(queue)
        image_features(%{processor | buckets: [bucket]}, encode, grid, pixels)
      end,
      max_concurrency: System.schedulers_online(),
      ordered: false,
      timeout: :infinity
    )
    |> Stream.run()
  end

  defp image_features(processor, encode, grid, pixels) do
    {inputs, count} = encoder_inputs(processor, grid, pixels)
    ImageTextToText.host_rows(encode.(inputs)["image_features"], 0, count)
  end

  # The inputs of the encoder for an image of `grid` and `pixels` on the host, and the count of
  # its features: the image alone, or with padding up to the smallest bucket that holds it (see
  # "Buckets of patches"). The patches of an image and of a bucket are multiples of
  # merge_size ** 2, so the padding image has merge_size rows of a multiple of merge_size
  # patches.
  defp encoder_inputs(processor, grid, pixels) do
    %{merge_size: merge, grid_input: input} = processor
    patches = Enum.product(grid)

    {pixels, grids} =
      case Enum.find(processor.buckets, &(&1 >= patches + merge ** 2)) do
        nil ->
          {pixels, [grid]}

        bucket ->
          padding = [[1, merge, div(bucket - patches, merge)], [0, merge, div(bucket, merge)]]
          {ImageTextToText.join_padded([pixels], bucket), [grid | padding]}
      end

    grids = Nx.tensor(grids, type: :s64, backend: Nx.BinaryBackend)
    {%{"pixel_values" => pixels, input => grids}, div(patches, merge ** 2)}
  end

  @doc """
  The 3-D positions of the tokens `ids` of a prompt with the images of grids `grids`, as `get_rope_index` of Python transformers. Returns a list of the positions on each of the 3 axes.
  """
  def positions(processor, ids, grids) do
    {done, rest, start} =
      Enum.reduce(grids, {[], ids, 0}, fn [frames, rows, columns], {done, rest, start} ->
        {text, rest} = Enum.split_while(rest, &(&1 != processor.image_token))
        {rows, columns} = {div(rows, processor.merge_size), div(columns, processor.merge_size)}
        offset = start + length(text)

        image =
          for t <- 0..(frames - 1),
              h <- 0..(rows - 1),
              w <- 0..(columns - 1),
              do: {offset + t, offset + h, offset + w}

        rest = Enum.drop(rest, frames * rows * columns)

        {[done, text_positions(start, length(text)), image], rest,
         offset + Enum.max([frames, rows, columns])}
      end)

    positions = List.flatten([done, text_positions(start, length(rest))])
    for axis <- 0..2, do: Enum.map(positions, &elem(&1, axis))
  end

  defp text_positions(start, count), do: for(i <- start..(start + count - 1)//1, do: {i, i, i})

  # As smart_resize of Python transformers. round/1 of Python rounds half to even.
  defp smart_resize(height, width, factor, min_pixels, max_pixels) do
    if max(height, width) / min(height, width) > 200 do
      raise ArgumentError,
            "the aspect ratio of the image must be smaller than 200, got: #{max(height, width) / min(height, width)}"
    end

    {h, w} = {round_even(height / factor) * factor, round_even(width / factor) * factor}

    cond do
      h * w > max_pixels ->
        beta = :math.sqrt(height * width / max_pixels)

        {max(factor, floor(height / beta / factor) * factor),
         max(factor, floor(width / beta / factor) * factor)}

      h * w < min_pixels ->
        beta = :math.sqrt(min_pixels / (height * width))
        {ceil(height * beta / factor) * factor, ceil(width * beta / factor) * factor}

      true ->
        {h, w}
    end
  end

  defp round_even(x) do
    down = floor(x)

    cond do
      x - down > 0.5 -> down + 1
      x - down < 0.5 -> down
      rem(down, 2) == 0 -> down
      true -> down + 1
    end
  end
end
