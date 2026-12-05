// Asserts the CPU backend's fused dequant+dot matvec is BIT-FOR-BIT identical
// to the explicit "dequantize whole row, then dot" path, for F16 and for quant
// types with 32- and 256-element blocks. This is the invariant that lets the
// fused path replace the reference without changing results.
#include "moe/cpu_backend.hpp"
#include "moe/dequant.hpp"
#include "moe/tensor.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using std::uint8_t; using std::uint16_t;

static moe::Tensor mk(moe::DType dt, std::vector<int64_t> shape, const void* data) {
    moe::Tensor t; t.dtype = dt; t.shape = std::move(shape); t.data = data; return t;
}

// Reference: y_ref[o] = dot(dequantize(row o), x), using the public dequantize
// into a full-row F32 buffer — the path the fused matvec must match exactly.
static std::vector<float> ref_matvec(moe::DType dt, const uint8_t* W, size_t row_bytes,
                                     int64_t out, int64_t in, const std::vector<float>& x) {
    std::vector<float> y(static_cast<size_t>(out), 0.0f), row(static_cast<size_t>(in));
    for (int64_t o = 0; o < out; ++o) {
        moe::dequantize(dt, W + static_cast<size_t>(o) * row_bytes, in, row.data());
        float acc = 0.0f;
        for (int64_t i = 0; i < in; ++i) acc += row[static_cast<size_t>(i)] * x[static_cast<size_t>(i)];
        y[static_cast<size_t>(o)] = acc;
    }
    return y;
}

static void check(moe::CpuBackendF32& be, moe::DType dt, const std::vector<uint8_t>& W,
                  size_t row_bytes, int64_t out, int64_t in, const std::vector<float>& x,
                  const char* tag) {
    auto Wt = mk(dt, {out, in}, W.data());
    std::vector<float> y_fused(static_cast<size_t>(out), 0.0f);
    be.matvec(Wt, x, y_fused);
    auto y_ref = ref_matvec(dt, W.data(), row_bytes, out, in, x);
    assert(std::memcmp(y_fused.data(), y_ref.data(), y_fused.size() * 4) == 0);
    std::printf("  [ok] %s: fused matvec bit-identical to dequant-then-dot (%lld rows)\n",
                tag, (long long)out);
}

int main() {
    moe::CpuBackendF32 be;
    const int64_t OUT = 37;

    std::vector<float> x;  // sized per case below

    // --- Q8_0, block 32, in = 256 ---
    {
        const int64_t IN = 256, blocks = IN / 32;
        const size_t rb = static_cast<size_t>(blocks) * 34;
        std::vector<uint8_t> W(static_cast<size_t>(OUT) * rb, 0);
        uint16_t d = 0x3C00;  // 1.0
        for (int64_t o = 0; o < OUT; ++o)
            for (int64_t b = 0; b < blocks; ++b) {
                uint8_t* blk = W.data() + static_cast<size_t>(o) * rb + static_cast<size_t>(b) * 34;
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 32; ++j) blk[2 + j] = uint8_t(int8_t((o * 7 + b * 3 + j) % 23 - 11));
            }
        x.assign(static_cast<size_t>(IN), 0.f);
        for (int64_t i = 0; i < IN; ++i) x[static_cast<size_t>(i)] = 0.03f * std::sin(0.21 * double(i));
        check(be, moe::DType::Q8_0, W, rb, OUT, IN, x, "Q8_0 (block 32)");
    }

    // --- Q4_K, block 256, in = 512 (safe scale config: sc=1, m=0) ---
    {
        const int64_t IN = 512, blocks = IN / 256;
        const size_t rb = static_cast<size_t>(blocks) * 144;
        std::vector<uint8_t> W(static_cast<size_t>(OUT) * rb, 0);
        const uint8_t sc[12] = {1,1,1,1, 0,0,0,0, 1,1,1,1};
        uint16_t d = 0x3C00, dmin = 0x0000;
        for (int64_t o = 0; o < OUT; ++o)
            for (int64_t b = 0; b < blocks; ++b) {
                uint8_t* blk = W.data() + static_cast<size_t>(o) * rb + static_cast<size_t>(b) * 144;
                std::memcpy(blk + 0, &d, 2); std::memcpy(blk + 2, &dmin, 2);
                std::memcpy(blk + 4, sc, 12);
                for (int j = 0; j < 128; ++j) blk[16 + j] = uint8_t((o * 5 + b * 2 + j) & 0xFF);
            }
        x.assign(static_cast<size_t>(IN), 0.f);
        for (int64_t i = 0; i < IN; ++i) x[static_cast<size_t>(i)] = 0.02f * std::cos(0.13 * double(i) + 0.5);
        check(be, moe::DType::Q4_K, W, rb, OUT, IN, x, "Q4_K (block 256)");
    }

    // --- F16, tiled path, in = 300 (not a multiple of the 256 tile) ---
    {
        const int64_t IN = 300;
        const size_t rb = static_cast<size_t>(IN) * 2;
        std::vector<uint8_t> W(static_cast<size_t>(OUT) * rb, 0);
        for (int64_t o = 0; o < OUT; ++o)
            for (int64_t i = 0; i < IN; ++i) {
                // finite fp16: exponent field fixed (0x3000 => 2^-3), vary mantissa
                uint16_t h = uint16_t(0x3000 + ((o * 13 + i) & 0x3FF));
                std::memcpy(W.data() + static_cast<size_t>(o) * rb + static_cast<size_t>(i) * 2, &h, 2);
            }
        x.assign(static_cast<size_t>(IN), 0.f);
        for (int64_t i = 0; i < IN; ++i) x[static_cast<size_t>(i)] = 0.04f * std::sin(0.09 * double(i));
        check(be, moe::DType::F16, W, rb, OUT, IN, x, "F16 (tiled, in=300)");
    }

    std::printf("\nFUSED MATVEC TESTS PASSED\n");
    return 0;
}
