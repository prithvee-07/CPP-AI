// Tests for moe::CpuBackendF32 (matvec + expert_ffn).
#include "moe/cpu_backend.hpp"
#include "moe/tensor.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using std::uint8_t;

static moe::Tensor mk(moe::DType dt, std::vector<int64_t> shape, const void* data) {
    moe::Tensor t; t.dtype = dt; t.shape = std::move(shape); t.data = data; return t;
}
static bool close(float a, float b) { return std::fabs(a - b) < 1e-5f; }

int main() {
    moe::CpuBackendF32 be;
    assert(be.device() == moe::Device::CPU);

    // ---- F32 matvec + accumulation ----
    // W = [[1,2,3],[4,5,6]], x=[1,1,1] -> [6,15]; called twice -> [12,30].
    {
        float W[6] = {1,2,3, 4,5,6};
        auto Wt = mk(moe::DType::F32, {2,3}, W);
        std::vector<float> x = {1,1,1}, y = {0,0};
        be.matvec(Wt, x, y);
        assert(y[0] == 6 && y[1] == 15);
        be.matvec(Wt, x, y);                 // accumulates
        assert(y[0] == 12 && y[1] == 30);
        std::printf("  [ok] F32 matvec + accumulate\n");
    }

    // ---- F16 matvec: W=[[1.5, 2.0]], x=[2,3] -> 1.5*2 + 2*3 = 9 ----
    {
        uint8_t W[4];
        uint16_t h15 = 0x3E00, h2 = 0x4000;  // fp16 1.5, 2.0
        std::memcpy(W + 0, &h15, 2); std::memcpy(W + 2, &h2, 2);
        auto Wt = mk(moe::DType::F16, {1,2}, W);
        std::vector<float> x = {2,3}, y = {0};
        be.matvec(Wt, x, y);
        assert(close(y[0], 9.0f));
        std::printf("  [ok] F16 matvec\n");
    }

    // ---- Q8_0 matvec: 1 row x 32 cols, d=1, qs[i]=i-16, x=1 -> sum = -16 ----
    {
        uint8_t blk[34] = {0};
        uint16_t d = 0x3C00;  // 1.0
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = uint8_t(int8_t(i - 16));
        auto Wt = mk(moe::DType::Q8_0, {1,32}, blk);
        std::vector<float> x(32, 1.0f), y = {0};
        be.matvec(Wt, x, y);
        assert(close(y[0], -16.0f));
        std::printf("  [ok] Q8_0 matvec (dequant per row)\n");
    }

    // ---- expert_ffn SwiGLU wiring ----
    // W_gate = I (gate=x), W_up = ones (up[j]=x0+x1), W_down = I (y=hidden).
    // x=[1,2] -> gate=[1,2], up=[3,3], hidden=[silu(1)*3, silu(2)*3].
    {
        float Wg[4] = {1,0, 0,1};
        float Wu[4] = {1,1, 1,1};
        float Wd[4] = {1,0, 0,1};
        auto g = mk(moe::DType::F32, {2,2}, Wg);
        auto u = mk(moe::DType::F32, {2,2}, Wu);
        auto d = mk(moe::DType::F32, {2,2}, Wd);
        std::vector<float> x = {1,2}, y = {0,0};
        be.expert_ffn(g, u, d, x, y);
        auto silu = [](float v){ return v / (1.0f + std::exp(-v)); };
        assert(close(y[0], silu(1.0f) * 3.0f));
        assert(close(y[1], silu(2.0f) * 3.0f));
        std::printf("  [ok] expert_ffn SwiGLU: y=[%.6f, %.6f]\n", y[0], y[1]);

        // accumulation: a second expert call sums into y.
        std::vector<float> y2 = y;
        be.expert_ffn(g, u, d, x, y2);
        assert(close(y2[0], 2 * y[0]) && close(y2[1], 2 * y[1]));
        std::printf("  [ok] expert_ffn accumulates (MoE sum)\n");
    }

    // ---- dimension mismatch is rejected ----
    {
        float W[6] = {1,2,3, 4,5,6};
        auto Wt = mk(moe::DType::F32, {2,3}, W);
        std::vector<float> x = {1,1}, y = {0,0};   // x too short
        bool threw = false;
        try { be.matvec(Wt, x, y); } catch (const std::exception& e) { threw = true; std::printf("  [ok] rejected bad dims: %s\n", e.what()); }
        assert(threw);
    }

    std::printf("\nALL BACKEND TESTS PASSED\n");
    return 0;
}
