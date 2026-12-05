// src/cpu_backend.cpp — reference CPU backend implementation.
#include "moe/cpu_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "moe/dequant.hpp"

namespace moe {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("cpu_backend: " + m); }

// Bytes occupied by one in_features-long weight row of the given dtype. Also
// validates that a quantized row begins on a block boundary (ggml quantizes
// along the contiguous in_features dimension, so in must be a block multiple).
std::size_t row_stride_bytes(DType dt, int64_t in) {
    if (dt == DType::F32) return static_cast<std::size_t>(in) * 4;
    if (dt == DType::F16) return static_cast<std::size_t>(in) * 2;
    const BlockGeom g = block_geom(dt);
    if (g.elems == 0) fail("unsupported weight dtype");
    if (in % static_cast<int64_t>(g.elems) != 0)
        fail("in_features " + std::to_string(in) + " not a multiple of block size "
             + std::to_string(g.elems));
    return static_cast<std::size_t>(in / static_cast<int64_t>(g.elems)) * g.bytes;
}

float dot(const float* a, std::span<const float> b, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

// Fused dequant+dot for one weight row (dtype != F32): dequantize one block at
// a time into a small stack tile and accumulate immediately, instead of
// materializing the whole row in F32. The running sum advances in ascending
// index order across blocks, so the result is BIT-FOR-BIT identical to
// dequantize(whole row) followed by dot() — it just never writes the row out.
// Max block is 256 (k-quants); Q4_0/Q8_0 use 32; F16 is tiled at 256.
float fused_row_dot(DType dt, const uint8_t* row, const float* x, int64_t in) {
    float tile[256];
    float acc = 0.0f;

    if (dt == DType::F16) {
        for (int64_t done = 0; done < in; ) {
            const int64_t c = std::min<int64_t>(256, in - done);
            dequantize(DType::F16, row + static_cast<std::size_t>(done) * 2, c, tile);
            for (int64_t k = 0; k < c; ++k) acc += tile[k] * x[done + k];
            done += c;
        }
        return acc;
    }

    const BlockGeom g = block_geom(dt);          // caller has validated in % elems == 0
    const int64_t bs = static_cast<int64_t>(g.elems);
    const int64_t nblocks = in / bs;
    for (int64_t b = 0; b < nblocks; ++b) {
        dequantize(dt, row + static_cast<std::size_t>(b) * g.bytes, bs, tile);
        const float* xb = x + b * bs;
        for (int64_t k = 0; k < bs; ++k) acc += tile[k] * xb[k];
    }
    return acc;
}

inline float silu(float v) { return v / (1.0f + std::exp(-v)); }

}  // namespace

// Output rows are independent and each y[o] is summed in a fixed order, so
// parallelizing over rows is bit-for-bit identical to the serial result — the
// threaded backend stays checkable against the reference. OpenMP is optional;
// without it (pragmas absent) this compiles and runs serially. Thread count
// follows OMP_NUM_THREADS.
void CpuBackendF32::matvec(const Tensor& W, std::span<const float> x, std::span<float> y) {
    if (W.shape.size() != 2) fail("matvec expects a 2-D weight");
    const int64_t out = W.rows();   // out_features
    const int64_t in  = W.cols();   // in_features
    if (static_cast<int64_t>(x.size()) != in)  fail("x length != in_features");
    if (static_cast<int64_t>(y.size()) != out) fail("y length != out_features");
    if (!W.data) fail("weight has no data");

    const auto* base = static_cast<const uint8_t*>(W.data);

    // F32: dot straight out of the mmap, no copy.
    if (W.dtype == DType::F32) {
        const auto* w = reinterpret_cast<const float*>(base);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t o = 0; o < out; ++o)
            y[o] += dot(w + o * in, x, in);
        return;
    }

    // F16 / quantized: fuse dequant with the dot, one block at a time — no
    // full-row F32 buffer. Bit-identical to dequant-then-dot (see fused_row_dot).
    const std::size_t stride = row_stride_bytes(W.dtype, in);
    const DType dt = W.dtype;
    const float* xp = x.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t o = 0; o < out; ++o)
        y[o] += fused_row_dot(dt, base + static_cast<std::size_t>(o) * stride, xp, in);
}

void CpuBackendF32::expert_ffn(const Tensor& W_gate, const Tensor& W_up, const Tensor& W_down,
                               std::span<const float> x, std::span<float> y) {
    if (W_gate.shape.size() != 2 || W_up.shape.size() != 2 || W_down.shape.size() != 2)
        fail("expert_ffn expects 2-D weights");
    const int64_t ff = W_gate.rows();
    if (W_up.rows() != ff)   fail("W_up rows != W_gate rows (d_ff mismatch)");
    if (W_down.cols() != ff) fail("W_down cols != d_ff");
    if (static_cast<int64_t>(y.size()) != W_down.rows()) fail("y length != d_model");

    std::vector<float> gate(static_cast<std::size_t>(ff), 0.0f);
    std::vector<float> up(static_cast<std::size_t>(ff), 0.0f);
    matvec(W_gate, x, gate);   // gate = W_gate * x
    matvec(W_up,   x, up);     // up   = W_up   * x

    std::vector<float> hidden(static_cast<std::size_t>(ff));
    for (int64_t j = 0; j < ff; ++j)
        hidden[static_cast<std::size_t>(j)] =
            silu(gate[static_cast<std::size_t>(j)]) * up[static_cast<std::size_t>(j)];

    matvec(W_down, hidden, y);  // y += W_down * hidden
}

}  // namespace moe
