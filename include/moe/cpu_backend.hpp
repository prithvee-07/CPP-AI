// moe/cpu_backend.hpp — naive F32 reference CPU backend (M1).
//
// The oracle backend: correctness over speed. Every weight — F32, F16, or any
// supported quant — is dequantized to F32 one row at a time (see dequant.hpp)
// and dotted against the activation. No SIMD, no threads, no fusion; those are
// M3. Later backends are validated against this one's output.
#pragma once
#include <span>
#include <vector>
#include "moe/backend.hpp"

namespace moe {

class CpuBackendF32 final : public Backend {
public:
    Device device() const override { return Device::CPU; }

    // y[o] += sum_i W[o,i] * x[i].  W is {out_features, in_features}, row-major;
    // x has in_features, y has out_features. ACCUMULATES into y (does not clear
    // it), so callers zero y first. Quantized W is dequantized per row.
    void matvec(const Tensor& W,
                std::span<const float> x,
                std::span<float> y) override;

    // SwiGLU expert FFN, accumulated into y (consistent with matvec's +=):
    //   y += W_down * ( silu(W_gate*x) ⊙ (W_up*x) )
    // so an MoE layer can sum experts by zeroing y once, then calling per
    // expert. W_gate/W_up are {d_ff, d_model}; W_down is {d_model, d_ff}.
    void expert_ffn(const Tensor& W_gate,
                    const Tensor& W_up,
                    const Tensor& W_down,
                    std::span<const float> x,
                    std::span<float> y) override;

private:
    std::vector<float> row_;   // reused dequant scratch (one weight row)
    std::vector<float> gate_, up_, hidden_;  // expert_ffn intermediates
};

}  // namespace moe
