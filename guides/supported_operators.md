# Supported Operators and Data Types

This guide lists the operators and data types that Transmuter supports, and describes known limits.

## Standard domain operators

Transmuter supports all 203 operators in the ONNX standard domain (`ai.onnx`). It also supports the ONNX Runtime contrib operators that Hugging Face exports use, including:

- `MatMulNBits`: 4-bit and 8-bit quantized matrix multiply
- `GatherBlockQuantized`: block-quantized gather
- `DynamicQuantizeLinear`: dynamic int8 quantization
- `MatMulInteger`: integer matrix multiply
- `ConvInteger`: integer convolution
- `Attention`: multi-head attention with fused QKV
- `GroupQueryAttention`: grouped-query attention
- `MultiHeadAttention`: multi-head attention with separate QKV
- `BiasGelu`: fused bias and GELU activation
- `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization`: fused residual add and layer norm
- `EmbedLayerNormalization`: fused embedding and layer norm
- `RMSNormalization`, `SimplifiedLayerNormalization`: RMS normalization variants
- `MoE`: mixture-of-experts with SiLU and SwiGLU activation, top-k routing, optional normalize
- `QMoE`: quantized mixture-of-experts with 4-bit and 8-bit block-wise weights and top-k routing

The [Tested models](tested_models.md) guide lists the models that Transmuter runs and their results against ONNX Runtime. `test/fixtures/ops` has one test graph for each operator variant.

## Data types

Transmuter supports these numeric Nx types: `f32`, `f64`, `f16`, `bf16`, `s8`, `s16`, `s32`, `s64`, `u8`, `u16`, `u32`, `u64`. It does not load the complex types of ONNX.

A tensor with a dimension of 0 is an `Nx.BinaryBackend` tensor that stays on the host. Operators that pass a zero-size tensor through (such as `Reshape`, `Transpose`, `MatMul`) give a zero-size tensor of the output shape without computing.

Non-tensor types have the following representations:

| ONNX type | Elixir representation |
|---|---|
| String tensor | `{:strings, shape, values}` with `values` as a flat list of binaries |
| Sequence | `{:sequence, tensors}`. An eager run of `Transmuter.run/4` returns it as a list of tensors |
| Empty optional | `:none` |

Compiled functions can only return `Nx.Tensor` values. To read a string or sequence output, call `Transmuter.run/4` without compilation. Give string and sequence inputs as static inputs with `:static_inputs`.

`ImageDecoder` needs the optional `stb_image` dependency.

## Random operators

Random operators draw from `Nx.Random`. Each call of a compiled model draws new values. A node with a `seed` attribute draws the same values on each call.

## Precision notes

In native f16 and bf16 (the default), sums, normalizations, softmax, and attention scores run in f32 when the input is f16 or bf16. The output is cast back to f16 or bf16. This matches the precision behavior of standard transformer libraries. Use `compute_type: :f32` when loading to match ONNX Runtime on the CPU.

## Missing operators

If you load a model and get an error about an unimplemented operator, open an issue on [GitHub](https://github.com/georgeguimaraes/transmuter) with the operator name and a link to the ONNX file.
