// moe/dequant.hpp — weight dequantization to F32.
//
// Turns a quantized weight view (from the GGUF loader) into plain F32 that the
// reference CPU backend can matmul against. The block layouts and arithmetic
// mirror ggml's reference dequantizers exactly — ggml-produced files are the
// oracle, so bit-for-bit agreement is the correctness bar (M1 rule).
//
// Supported: F32, F16, Q4_0, Q8_0, and the k-quants Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K.
// Unsupported dtypes throw (fail closed) rather than emitting garbage weights.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "moe/tensor.hpp"

namespace moe {

// Dequantize `n` elements of `dtype` starting at `src` into `dst` (room for n
// floats). For quantized types `n` must be a whole number of blocks
// (block_geom(dtype).elems); k-quants therefore require n % 256 == 0.
// Throws std::runtime_error on an unsupported dtype or a non-block-aligned n.
void dequantize(DType dtype, const void* src, int64_t n, float* dst);

// Whole-tensor convenience: resizes `out` to t.numel() and fills it.
void dequantize(const Tensor& t, std::vector<float>& out);

}  // namespace moe
