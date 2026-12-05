// moe/backend.hpp — compute backend abstraction (CPU now, CUDA later).
//
// The whole point of the abstraction: the forward pass is written once against
// this interface. M1 ships a naive F32 CPU backend; M3 swaps in a SIMD one;
// M4 adds a CUDA backend. The scheduler (see moe_layer.hpp) decides *where*
// each expert runs and calls the matching backend.
#pragma once
#include <cstdint>
#include <span>
#include "moe/tensor.hpp"

namespace moe {

enum class Device : uint8_t { CPU, GPU };

class Backend {
public:
    virtual ~Backend() = default;
    virtual Device device() const = 0;

    // y[out] += W[out,in] * x[in]   (W possibly quantized; dequant internally).
    // The single hottest primitive in the engine — everything else is glue.
    virtual void matvec(const Tensor& W,
                        std::span<const float> x,
                        std::span<float> y) = 0;

    // Fused SwiGLU expert FFN: y = W_down * (silu(W_gate*x) ⊙ (W_up*x)).
    // Kept as one call so a backend can fuse and reuse intermediates.
    virtual void expert_ffn(const Tensor& W_gate,
                            const Tensor& W_up,
                            const Tensor& W_down,
                            std::span<const float> x,
                            std::span<float> y) = 0;
};

}  // namespace moe
