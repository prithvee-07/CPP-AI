// Verifies the CPU backend's matvec is bit-for-bit deterministic across thread
// counts — the property that lets the threaded backend stay checkable against
// the serial reference. Without OpenMP the test runs serially and still checks
// the computation is self-consistent.
#include "moe/cpu_backend.hpp"
#include "moe/tensor.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using std::uint8_t;

static moe::Tensor mk(moe::DType dt, std::vector<int64_t> shape, const void* data) {
    moe::Tensor t; t.dtype = dt; t.shape = std::move(shape); t.data = data; return t;
}

static std::vector<float> run_matvec(moe::CpuBackendF32& be, const moe::Tensor& W,
                                     const std::vector<float>& x, int64_t out, int threads) {
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
    std::vector<float> y(static_cast<size_t>(out), 0.0f);
    be.matvec(W, x, y);
    return y;
}

int main() {
    moe::CpuBackendF32 be;

    // Big enough that rows are split across threads: 257 out x 512 in.
    const int64_t OUT = 257, IN = 512;

    // --- F32 weight ---
    {
        std::vector<float> W(static_cast<size_t>(OUT * IN));
        for (size_t i = 0; i < W.size(); ++i) W[i] = 0.01f * std::sin(0.3 * double(i) + 1.0);
        std::vector<float> x(static_cast<size_t>(IN));
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.02f * std::cos(0.17 * double(i));
        auto Wt = mk(moe::DType::F32, {OUT, IN}, W.data());

        auto y1 = run_matvec(be, Wt, x, OUT, 1);
        auto y4 = run_matvec(be, Wt, x, OUT, 4);
        auto y8 = run_matvec(be, Wt, x, OUT, 8);
        assert(std::memcmp(y1.data(), y4.data(), y1.size() * 4) == 0);
        assert(std::memcmp(y1.data(), y8.data(), y1.size() * 4) == 0);
        std::printf("  [ok] F32 matvec bit-identical across 1/4/8 threads (y[0]=%g)\n", y1[0]);
    }

    // --- Q8_0 weight (dequant-per-row path, per-thread scratch) ---
    {
        const int64_t blocks = IN / 32;                     // 16 blocks/row
        const size_t  row_bytes = static_cast<size_t>(blocks) * 34;
        std::vector<uint8_t> W(static_cast<size_t>(OUT) * row_bytes, 0);
        uint16_t d = 0x3C00;                                // fp16 1.0
        for (int64_t o = 0; o < OUT; ++o)
            for (int64_t b = 0; b < blocks; ++b) {
                uint8_t* blk = W.data() + static_cast<size_t>(o) * row_bytes + static_cast<size_t>(b) * 34;
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 32; ++j) blk[2 + j] = uint8_t(int8_t((o + b + j) % 19 - 9));
            }
        std::vector<float> x(static_cast<size_t>(IN));
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.05f * std::sin(0.11 * double(i) + 0.4);
        auto Wt = mk(moe::DType::Q8_0, {OUT, IN}, W.data());

        auto y1 = run_matvec(be, Wt, x, OUT, 1);
        auto y4 = run_matvec(be, Wt, x, OUT, 4);
        assert(std::memcmp(y1.data(), y4.data(), y1.size() * 4) == 0);
        std::printf("  [ok] Q8_0 matvec bit-identical across 1/4 threads (y[0]=%g)\n", y1[0]);
    }

#ifdef _OPENMP
    std::printf("  (built with OpenMP; max threads = %d)\n", omp_get_max_threads());
#else
    std::printf("  (built without OpenMP; serial)\n");
#endif
    std::printf("\nTHREAD DETERMINISM TEST PASSED\n");
    return 0;
}
