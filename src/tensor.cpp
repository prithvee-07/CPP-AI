// src/tensor.cpp — dtype geometry helpers.
#include "moe/tensor.hpp"

namespace moe {

std::size_t dtype_size(DType t) {
    switch (t) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        default:         return 0;  // quant types: use block_geom()
    }
}

BlockGeom block_geom(DType t) {
    switch (t) {
        // elems per block, bytes per block (ggml-style layouts)
        case DType::Q8_0: return {32, 34};    // 32 int8 + 1 f16 scale
        case DType::Q4_0: return {32, 18};    // 32 x 4-bit + 1 f16 scale
        // k-quants: QK_K = 256 elements per super-block.
        case DType::Q2_K: return {256, 84};   // 16B scales + 64B qs + d + dmin
        case DType::Q3_K: return {256, 110};  // 32B hmask + 64B qs + 12B scales + d
        case DType::Q4_K: return {256, 144};  // d + dmin + 12B scales + 128B qs
        case DType::Q5_K: return {256, 176};  // d + dmin + 12B scales + 32B qh + 128B qs
        case DType::Q6_K: return {256, 210};  // 128B ql + 64B qh + 16B scales + d
        case DType::Q8_K: return {256, 292};  // f32 d + 256B qs + 32B bsums
        default:          return {0, 0};      // dense
    }
}

}  // namespace moe
